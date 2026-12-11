/*
 * Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 *
 * AGX3B has the 8x8 matmad but no 16x16 GEMM. A 16x16 cooperative matrix
 * there is four 8x8 tiles in the 8x8 lane layout, tile (i, j) in elements
 * 2 i + 4 j and 2 i + 4 j + 1, so a 16x16x16 product must lower to eight
 * 2-component matmads, C(i, j) += A(i, k) B(k, j), with no lane exchange,
 * and compile to eight 8x8 matmads.
 */

#include "agx3_compose/agx3_decode.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_nir.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const struct glsl_type *
cmat16(enum glsl_base_type elem, enum glsl_cmat_use use)
{
   const struct glsl_cmat_description desc = {
      .rows = 16,
      .cols = 16,
      .element_type = (uint16_t)elem,
      .scope = (uint8_t)SCOPE_SUBGROUP,
      .use = (uint8_t)use,
   };
   return glsl_cmat_type(&desc);
}

static nir_deref_instr *
global_ptr(nir_builder *b, nir_def *addr, unsigned offset,
           enum glsl_base_type type)
{
   return nir_build_deref_cast(b, nir_iadd_imm(b, addr, offset),
                               nir_var_mem_global, glsl_scalar_type(type),
                               glsl_base_type_bit_size(type) / 8);
}

/* D = A B + C from memory: A row-major, B column-major, C and D row-major,
 * then D transposed and converted to an A operand and stored again. */
static nir_shader *
build(enum glsl_base_type ta, enum glsl_base_type tb, enum glsl_base_type tc)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b cmat16");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_deref_instr *da = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, cmat16(ta, GLSL_CMAT_USE_A), "a"));
   nir_deref_instr *db = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, cmat16(tb, GLSL_CMAT_USE_B), "b"));
   nir_deref_instr *dc = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl,
                                    cmat16(tc, GLSL_CMAT_USE_ACCUMULATOR), "c"));
   nir_deref_instr *dd = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl,
                                    cmat16(tc, GLSL_CMAT_USE_ACCUMULATOR), "d"));
   nir_deref_instr *dt = nir_build_deref_var(
      &b, nir_local_variable_create(b.impl, cmat16(ta, GLSL_CMAT_USE_A), "t"));

   nir_def *addr = nir_pack_64_2x32(&b, nir_load_preamble(&b, 2, 32));
   nir_def *stride = nir_imm_int(&b, 16);
   nir_cmat_load(&b, &da->def, &global_ptr(&b, addr, 0, ta)->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_load(&b, &db->def, &global_ptr(&b, addr, 1024, tb)->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   nir_cmat_load(&b, &dc->def, &global_ptr(&b, addr, 2048, tc)->def, stride,
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_muladd(&b, &dd->def, &da->def, &db->def, &dc->def);
   nir_cmat_store(&b, &global_ptr(&b, addr, 4096, tc)->def, &dd->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_transpose(&b, &dt->def, &dd->def);
   nir_cmat_store(&b, &global_ptr(&b, addr, 8192, ta)->def, &dt->def, stride,
                  .matrix_layout = GLSL_MATRIX_LAYOUT_COLUMN_MAJOR);
   return b.shader;
}

/* The variable and component a product's operand component comes from */
static const char *
operand(nir_def *def, unsigned c, unsigned *comp)
{
   nir_scalar s = nir_scalar_resolved(def, c);
   *comp = s.comp;
   if (!nir_scalar_is_intrinsic(s) ||
       nir_scalar_intrinsic_op(s) != nir_intrinsic_load_deref)
      return NULL;
   nir_variable *var =
      nir_deref_instr_get_variable(nir_src_as_deref(nir_def_as_intrinsic(s.def)->src[0]));
   return var ? var->name : NULL;
}

/* Whether the products are the eight tile products, each C(i, j) summed over
 * k in order; where `trace`, follow each operand to its tile in A, B and C. */
static bool
check_products(nir_shader *nir, bool trace, unsigned bits, const char *name)
{
   unsigned count = 0;
   bool seen[2][2][2] = {{{false}}};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            /* The transpose after the products moves elements between
             * lanes; the loads and products before them must not. */
            if (count < 8 && (intr->intrinsic == nir_intrinsic_shuffle_xor ||
                              intr->intrinsic == nir_intrinsic_shuffle)) {
               fprintf(stderr, "%s: lanes exchanged before the products\n",
                       name);
               return false;
            }
            if (intr->intrinsic != nir_intrinsic_cmat_muladd_agx)
               continue;
            count++;
            if (intr->def.num_components != 2 || intr->def.bit_size != bits) {
               fprintf(stderr, "%s: product of %u x %u bits\n", name,
                       intr->def.num_components, intr->def.bit_size);
               return false;
            }
            if (!trace)
               continue;
            unsigned a0, a1, b0, b1, c0, c1;
            const char *va = operand(intr->src[0].ssa, 0, &a0);
            const char *vb = operand(intr->src[1].ssa, 0, &b0);
            operand(intr->src[0].ssa, 1, &a1);
            operand(intr->src[1].ssa, 1, &b1);
            if (!va || strcmp(va, "a") || !vb || strcmp(vb, "b") ||
                a1 != a0 + 1 || b1 != b0 + 1 || (a0 & 1) || (b0 & 1)) {
               fprintf(stderr, "%s: operand not a whole A/B tile\n", name);
               return false;
            }
            unsigned i = (a0 >> 1) & 1, k = a0 >> 2, j = b0 >> 2;
            if (((b0 >> 1) & 1) != k) {
               fprintf(stderr, "%s: A column tile %u with B row tile %u\n",
                       name, k, (b0 >> 1) & 1);
               return false;
            }
            const char *vc = operand(intr->src[2].ssa, 0, &c0);
            operand(intr->src[2].ssa, 1, &c1);
            nir_scalar acc = nir_scalar_resolved(intr->src[2].ssa, 0);
            bool from_c = vc && !strcmp(vc, "c") && c0 == 2 * i + 4 * j &&
                          c1 == c0 + 1 && k == 0;
            bool chained = k == 1 && nir_scalar_is_intrinsic(acc) &&
                           nir_scalar_intrinsic_op(acc) ==
                              nir_intrinsic_cmat_muladd_agx &&
                           acc.comp == 0;
            if (chained) {
               nir_intrinsic_instr *prev = nir_def_as_intrinsic(acc.def);
               unsigned p0;
               operand(prev->src[0].ssa, 0, &p0);
               unsigned q0;
               operand(prev->src[1].ssa, 0, &q0);
               chained = p0 == 2 * i && q0 == 4 * j;
            }
            if (!from_c && !chained) {
               fprintf(stderr, "%s: C(%u, %u) k %u not accumulated in order\n",
                       name, i, j, k);
               return false;
            }
            seen[i][j][k] = true;
         }
      }
   }
   if (count != 8) {
      fprintf(stderr, "%s: %u products, expected 8\n", name, count);
      return false;
   }
   for (unsigned t = 0; t < 8; ++t) {
      if (trace && !seen[t & 1][(t >> 1) & 1][t >> 2]) {
         fprintf(stderr, "%s: tile product %u missing\n", name, t);
         return false;
      }
   }
   return true;
}

static unsigned
count_matmad8(const struct agx_shader_part *part)
{
   unsigned matches = 0;
   uint64_t f[AGX3_MAX_FIELDS];
   const uint8_t *bin = (const uint8_t *)part->binary;
   for (unsigned off = 0; off + 2 <= part->info.binary_size;) {
      unsigned step = 0;
      for (unsigned sz = 2; sz <= 14 && off + sz <= part->info.binary_size;
           sz += 2) {
         int32_t form = agx3_decode(&agx3b_table, bin + off, sz,
                                    AGX3_MN_NONE, f);
         if (form >= 0) {
            step = sz;
            enum agx3_mnemonic mn = agx3b_table.forms[form].mnemonic;
            matches += mn == AGX3_MN_f32matmad8x8 || mn == AGX3_MN_f16matmad8x8;
            break;
         }
      }
      if (!step)
         break;
      off += step;
   }
   return matches;
}

static bool
run(enum glsl_base_type ta, enum glsl_base_type tb, enum glsl_base_type tc,
    bool trace, unsigned bits, const char *name)
{
   nir_shader *nir = build(ta, tb, tc);
   bool ok = agx_nir_lower_cmat(nir, true, false, false, false);
   if (!ok)
      fprintf(stderr, "%s: lowering did not run\n", name);
   nir_validate_shader(nir, "after agx_nir_lower_cmat");
   ok = ok && check_products(nir, trace, bits, name);

   if (ok) {
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
               nir_address_format_64bit_global);
      agx_preprocess_nir(nir);
      struct agx_shader_key key = {0};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.no_preamble = true;
      struct agx_shader_part part = {0};
      ok = agx_compile_shader_nir(nir, &key, &part) && part.binary;
      unsigned mm = ok ? count_matmad8(&part) : 0;
      if (mm != 8) {
         fprintf(stderr, "%s: %u 8x8 matmads in the binary, expected 8\n",
                 name, mm);
         ok = false;
      }
      free(part.binary);
   }
   printf("%s %s\n", ok ? "PASS" : "FAIL", name);
   ralloc_free(nir);
   return ok;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   bool pass = true;
   pass &= run(GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT, true, 32,
               "f16 x f16 + f32");
   pass &= run(GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16, true,
               16, "f16 x f16 + f16");
   pass &= run(GLSL_TYPE_BFLOAT16, GLSL_TYPE_BFLOAT16, GLSL_TYPE_FLOAT, true,
               32, "bf16 x bf16 + f32");
   pass &= run(GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT,
               false, 32, "e4m3 x e4m3 + f32");
   pass &= run(GLSL_TYPE_FLOAT16, GLSL_TYPE_BFLOAT16, GLSL_TYPE_FLOAT, false,
               32, "f16 x bf16 + f32");
   glsl_type_singleton_decref();
   return pass ? 0 : 1;
}
