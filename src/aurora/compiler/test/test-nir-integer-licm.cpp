/* SPDX-License-Identifier: MIT */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
#include "agx_test_check.h"
extern "C" {
#include "aurora/isa/disasm.h"
#include "agx_compiler.h"
#include "agx_nir.h"
}

TEST(NirIntegerLICM, GuardsMemoryAndBranchLocalWork)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "licm");
   nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *take = nir_ine_imm(&b, x, 0);
   nir_loop *loop = nir_push_loop(&b);
   nir_push_if(&b, take);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *offset = nir_umin(&b, x, limit);
   nir_def *load = nir_load_global(&b, 1, 32, ptr, .access = ACCESS_VOLATILE,
                                   .align_mul = 4);
   nir_block *body = nir_def_instr(load)->block;
   nir_push_if(&b, nir_ine_imm(&b, load, 0));
   nir_def *product = nir_imul(&b, offset, limit);
   nir_intrinsic_instr *store = nir_store_global(&b, product, ptr, .align_mul = 4);
   nir_block *branch = store->instr.block;
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);

   EXPECT_TRUE(agx_nir_opt_licm_agx2_integer(b.shader, 256));
   nir_block *pre = nir_loop_predecessor_block(loop);
   EXPECT_EQ(nir_def_instr(limit)->block, pre);
   EXPECT_EQ(nir_def_instr(offset)->block, pre);
   EXPECT_EQ(nir_def_instr(load)->block, body);
   EXPECT_EQ(nir_def_instr(product)->block, branch);
   EXPECT_EQ(store->instr.block, branch);
   nir_validate_shader(b.shader, "AGX integer LICM");
   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, RespectsRegisterBudget)
{
   for (unsigned budget : {8u, 128u}) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "licm");
      nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *take = nir_ine_imm(&b, x, 0);
      nir_loop *loop = nir_push_loop(&b);
      nir_push_if(&b, take);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* Sequential stores reuse registers until their operands are hoisted
       * and become live together in the preheader. */
      nir_def *values[12];
      for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
         values[i] = nir_iadd_imm(&b, x, i + 1);
         nir_store_global(&b, values[i], ptr, .access = ACCESS_VOLATILE,
                          .align_mul = 4);
      }
      nir_block *body = nir_def_instr(values[0])->block;
      nir_pop_loop(&b, loop);

      bool fits = budget == 128;
      EXPECT_EQ(agx_nir_opt_licm_agx2_integer(b.shader, budget), fits);
      for (nir_def *value : values)
         EXPECT_EQ(nir_def_instr(value)->block,
                   fits ? nir_loop_predecessor_block(loop) : body);
      nir_validate_shader(b.shader, "AGX integer LICM pressure");
      ralloc_free(b.shader);
   }
}

TEST(NirIntegerLICM, HoistsWorkgroupIntrinsicsAndBitAddressOps)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "licm-ops");
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
   nir_loop *loop = nir_push_loop(&b);
   nir_push_if(&b, cond);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *sg = nir_load_subgroup_invocation(&b);
   nir_def *wg = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *bits = nir_ubitfield_extract_imm(&b, lid, 2, 4);
   nir_def *shifted = nir_ior(&b, nir_ishl_imm(&b, bits, 4),
                              nir_iand_imm(&b, sg, 15));
   nir_def *addr =
      nir_imadshl_agx(&b, wg, nir_imm_int(&b, 64), shifted, nir_imm_int(&b, 2));
   nir_store_global(&b, addr, ptr, .access = ACCESS_VOLATILE, .align_mul = 4);
   nir_pop_loop(&b, loop);

   EXPECT_TRUE(agx_nir_opt_licm_agx2_integer(b.shader, 256));
   nir_block *pre = nir_loop_predecessor_block(loop);
   EXPECT_EQ(nir_def_instr(lid)->block, pre);
   EXPECT_EQ(nir_def_instr(sg)->block, pre);
   EXPECT_EQ(nir_def_instr(wg)->block, pre);
   EXPECT_EQ(nir_def_instr(bits)->block, pre);
   EXPECT_EQ(nir_def_instr(shifted)->block, pre);
   EXPECT_EQ(nir_def_instr(addr)->block, pre);
   nir_validate_shader(b.shader, "AGX integer LICM bit/address ops");
   ralloc_free(b.shader);
}

static unsigned
count_loops(nir_shader *shader)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_cf_node *parent = block->cf_node.parent;
         if (parent->type == nir_cf_node_loop &&
             nir_loop_first_block(nir_cf_node_as_loop(parent)) == block)
            n++;
      }
   }
   return n;
}

static bool
is_memory_load(const nir_instr *instr, unsigned *words_out)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_agx:
   case nir_intrinsic_load_constant_agx:
      *words_out = intr->num_components;
      return true;
   default:
      return false;
   }
}

static bool
block_in_loop(const nir_block *block)
{
   for (const nir_cf_node *node = block->cf_node.parent; node;
        node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

static void
count_load_words(nir_shader *shader, unsigned *in_loops, unsigned *outside_loops)
{
   *in_loops = 0;
   *outside_loops = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         const bool in_loop = block_in_loop(block);
         nir_foreach_instr(instr, block) {
            unsigned words = 0;
            if (!is_memory_load(instr, &words))
               continue;
            if (in_loop)
               *in_loops += words;
            else
               *outside_loops += words;
         }
      }
   }
}

static nir_shader *
build_runtime_counted_loop(bool ray_queries, nir_loop_control control)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx2-runtime-unroll");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = ray_queries;

   nir_def *src = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *dst = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *n =
      nir_umin_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 1024);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_variable *sum =
      nir_local_variable_create(b.impl, glsl_uint_type(), "sum");
   nir_variable *idx =
      nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_store_var(&b, sum, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);

   nir_loop *loop = nir_push_loop(&b);
   loop->control = control;
   nir_def *i = nir_load_var(&b, idx);
   nir_push_if(&b, nir_uge(&b, i, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *off = nir_ishl_imm(&b, nir_iadd(&b, tid, i), 2);
   nir_def *val = nir_load_global(&b, 1, 32, nir_iadd(&b, src, nir_u2u64(&b, off)),
                                  .access = ACCESS_NON_WRITEABLE,
                                  .align_mul = 4);
   nir_store_var(&b, sum, nir_iadd(&b, nir_load_var(&b, sum), val), 1);
   nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
   nir_pop_loop(&b, loop);

   nir_def *out_addr =
      nir_iadd(&b, dst, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2)));
   nir_store_global(&b, nir_load_var(&b, sum), out_addr, .align_mul = 4);
   nir_lower_vars_to_ssa(b.shader);
   return b.shader;
}

TEST(AGX2PureNirOpts, Unrolls64IterAndRuntimeCountedLoops)
{
   for (bool soft_fault : {false, true}) {
      SCOPED_TRACE(soft_fault);

      /* 64-iteration constant loop: should fully unroll on AGX2. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "agx2-unroll64");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_variable *acc =
            nir_local_variable_create(b.impl, glsl_float_type(), "acc");
         nir_variable *idx =
            nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
         nir_store_var(&b, acc, nir_u2f32(&b, tid), 1);
         nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);

         nir_loop *loop = nir_push_loop(&b);
         nir_def *i = nir_load_var(&b, idx);
         nir_push_if(&b, nir_uge_imm(&b, i, 64));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *v = nir_load_var(&b, acc);
         v = nir_ffma(&b, v, nir_imm_float(&b, 1.0001f), nir_imm_float(&b, 0.5f));
         nir_store_var(&b, acc, v, 1);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
         nir_pop_loop(&b, loop);

         nir_def *out_addr =
            nir_iadd(&b, ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2)));
         nir_store_global(&b, nir_load_var(&b, acc), out_addr, .align_mul = 4);
         nir_lower_vars_to_ssa(b.shader);

         agx_shader_key key = {};
         key.dev.chip = soft_fault ? AGX_CHIP_G13G : AGX_CHIP_G14G;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.dev.soft_fault = soft_fault;
         key.no_preamble = true;

         agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         nir_shader *post_opt = NULL;
         ASSERT_TRUE(agx_compile_shader_nir_capture_ex(b.shader, &key, &part,
                                                       NULL, &post_opt));
         ASSERT_NE(post_opt, nullptr);
         EXPECT_GT(part.info.main_size, 0u);
         EXPECT_EQ(count_loops(post_opt), 0u);
         ralloc_free(post_opt);
         free(part.binary);
         ralloc_free(b.shader);
      }

      /* Runtime-bounded counted loop: should unroll into main + tail loops,
       * while staying a single loop when AGX2 compute opts or runtime
       * unrolling are disabled. */
      {
         nir_shader *s =
            build_runtime_counted_loop(false, nir_loop_control_none);
         ASSERT_EQ(count_loops(s), 1u);

         agx_shader_key key = {};
         key.dev.chip = soft_fault ? AGX_CHIP_G13G : AGX_CHIP_G14G;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.dev.soft_fault = soft_fault;
         key.no_preamble = true;

         agx_preprocess_nir_for_encoding(s, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         nir_shader *post_opt = NULL;
         ASSERT_TRUE(
            agx_compile_shader_nir_capture_ex(s, &key, &part, NULL, &post_opt));
         ASSERT_NE(post_opt, nullptr);
         EXPECT_GT(part.info.main_size, 0u);
         const unsigned loops = count_loops(post_opt);
         unsigned in_loops = 0, outside_loops = 0;
         count_load_words(post_opt, &in_loops, &outside_loops);
         EXPECT_GE(loops, 1u);
         EXPECT_LE(loops, 2u);
         /* Runtime unrolling splits the counted loop into an unrolled main
          * loop (multiple words loaded per iteration) plus either a tail loop
          * or a straight-line remainder tail outside the loop. */
         EXPECT_GE(in_loops, 4u);
         EXPECT_TRUE(loops == 2u || outside_loops >= 1u)
            << "loops=" << loops << " in_loops=" << in_loops
            << " outside_loops=" << outside_loops;

         ralloc_free(post_opt);
         free(part.binary);
         ralloc_free(s);
      }

      /* Controls: stay a single un-unrolled loop when runtime unrolling is
       * disabled (either via loop control or via the ray_queries AGX2 gate). */
      struct {
         bool ray_queries;
         nir_loop_control control;
      } controls[] = {
         {false, nir_loop_control_dont_unroll},
         {true, nir_loop_control_none},
      };
      for (const auto &ctrl : controls) {
         nir_shader *s =
            build_runtime_counted_loop(ctrl.ray_queries, ctrl.control);
         ASSERT_EQ(count_loops(s), 1u);

         agx_shader_key key = {};
         key.dev.chip = soft_fault ? AGX_CHIP_G13G : AGX_CHIP_G14G;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.dev.soft_fault = soft_fault;
         key.no_preamble = true;

         agx_preprocess_nir_for_encoding(s, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         nir_shader *post_opt = NULL;
         ASSERT_TRUE(
            agx_compile_shader_nir_capture_ex(s, &key, &part, NULL, &post_opt));
         ASSERT_NE(post_opt, nullptr);
         EXPECT_GT(part.info.main_size, 0u);
         unsigned in_loops = 0, outside_loops = 0;
         count_load_words(post_opt, &in_loops, &outside_loops);
         EXPECT_EQ(count_loops(post_opt), 1u);
         EXPECT_EQ(in_loops, 1u);
         EXPECT_EQ(outside_loops, 0u);

         ralloc_free(post_opt);
         free(part.binary);
         ralloc_free(s);
      }
   }
}

static unsigned
count_substring(const char *haystack, const char *needle)
{
   unsigned count = 0;
   size_t nlen = strlen(needle);
   for (const char *p = haystack; (p = strstr(p, needle)) != nullptr; p += nlen)
      count++;
   return count;
}

static char *
disassemble_agx2_main(const agx_shader_part *part)
{
   char *disasm = nullptr;
   size_t disasm_len = 0;
   FILE *fp = open_memstream(&disasm, &disasm_len);
   if (!fp)
      return nullptr;
   bool err = agx2_disassemble(
      static_cast<uint8_t *>(part->binary) + part->info.main_offset,
      part->info.main_size, fp);
   fclose(fp);
   EXPECT_FALSE(err);
   return disasm;
}

static nir_shader *
build_agx2_single_lane_select_shader(bool ray_queries)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx2-single-lane-select");
   b.shader->info.internal = false;
   b.shader->info.ray_queries = ray_queries;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *y = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_def *acc = x;
   for (unsigned i = 0; i < 16; i++)
      acc = nir_ffma(&b, acc, y, nir_imm_float(&b, (float)(i + 1) * 0.25f));

   nir_def *sel =
      nir_bcsel(&b, nir_ieq_imm(&b, tid, 0), acc, nir_imm_float(&b, 0.0f));
   nir_store_global(&b, sel,
                    nir_iadd(&b, out_addr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2))),
                    .align_mul = 4);
   return b.shader;
}

static nir_shader *
build_agx2_shared_flat_phase_cse_shader(bool ray_queries, bool closing_barrier)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx2-shared-flat-cse");
   b.shader->info.internal = false;
   b.shader->info.ray_queries = ray_queries;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *bounded = nir_iand_imm(&b, tid, 0x1f);
   nir_def *base_off = nir_ishl_imm(&b, bounded, 2);
   /* Distinct expressions during nir_opt_load_store_vectorize(), then both
    * fold to (bounded << 2) in agx_nir_opt_bitfield_slices() before
    * agx_nir_opt_shared_flat_phase_cse(). */
   nir_def *off1 = nir_ushr_imm(&b, nir_ishl_imm(&b, bounded, 5), 3);
   nir_def *off2 = nir_ushr_imm(&b, nir_ishl_imm(&b, bounded, 4), 2);
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_store_shared(&b, tid, base_off, .base = 0, .write_mask = 0x1, .align_mul = 4);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);

   nir_def *a = nir_load_shared(&b, 1, 32, off1, .base = 0, .align_mul = 4);
   nir_def *dup = nir_load_shared(&b, 1, 32, off2, .base = 0, .align_mul = 4);
   nir_def *res = nir_ffma(&b, a, nir_imm_float(&b, 1.5f), dup);

   if (closing_barrier) {
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }

   /* Keep the closing barrier live so barrier-elimination cannot drop it. */
   nir_store_shared(&b, res, base_off, .base = 128, .write_mask = 0x1, .align_mul = 4);
   nir_store_global(&b, res, nir_iadd(&b, out_addr, nir_u2u64(&b, base_off)),
                    .align_mul = 4);
   return b.shader;
}

TEST(AGX2PureNirOpts, ComputeSelectSinkAndSharedCseSkipRayQueries)
{
   for (bool soft_fault : {false, true}) {
      agx_shader_key key = {};
      key.dev.chip = soft_fault ? AGX_CHIP_G13G : AGX_CHIP_G14G;
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.dev.soft_fault = soft_fault;
      key.no_preamble = true;

      /* Single-lane select sinking runs on non-ray-query AGX2 compute shaders
       * (introducing an if/pop_exec branch) and is skipped when ray_queries is
       * set. */
      for (bool ray_queries : {false, true}) {
         nir_shader *s = build_agx2_single_lane_select_shader(ray_queries);
         agx_preprocess_nir_for_encoding(s, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part));
         ASSERT_GT(part.info.main_size, 0u);

         char *disasm = disassemble_agx2_main(&part);
         ASSERT_NE(disasm, nullptr);
         bool has_branch = strstr(disasm, " if ") != nullptr &&
                           strstr(disasm, "pop_exec") != nullptr;
         if (!ray_queries)
            EXPECT_TRUE(has_branch) << disasm;
         else
            EXPECT_FALSE(has_branch) << disasm;

         free(disasm);
         free(part.binary);
         ralloc_free(s);
      }

      /* Shared flat-phase CSE matches plain access==0 scalar shared loads
       * (soft_fault sets ACCESS_CAN_SPECULATE on loads). On soft_fault=false
       * AGX2 compute shaders it deduplicates matching loads between workgroup
       * shared barriers, refuses without a closing barrier, and is skipped
       * when ray_queries is set. */
      if (!soft_fault) {
         struct {
            bool ray_queries;
            bool closing_barrier;
            unsigned expect_lloads;
         } cse_cases[] = {
            {false, true, 1u},
            {false, false, 2u},
            {true, true, 2u},
         };
         for (const auto &c : cse_cases) {
            nir_shader *s = build_agx2_shared_flat_phase_cse_shader(
               c.ray_queries, c.closing_barrier);
            agx_preprocess_nir_for_encoding(s, AGX_ISA_ENCODING_AGX2);

            agx_shader_part part = {};
            ASSERT_TRUE(agx_compile_shader_nir(s, &key, &part));
            ASSERT_GT(part.info.main_size, 0u);

            char *disasm = disassemble_agx2_main(&part);
            ASSERT_NE(disasm, nullptr);
            EXPECT_EQ(count_substring(disasm, "lload"), c.expect_lloads)
               << "soft_fault=" << soft_fault << " ray_queries=" << c.ray_queries
               << " closing_barrier=" << c.closing_barrier << "\n"
               << disasm;

            free(disasm);
            free(part.binary);
            ralloc_free(s);
         }
      }
   }
}

TEST(NirIntegerLICM, SinkPastLoopsNestedIf)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-past-loops-nested-if");

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *in0 = nir_load_global(&b, 1, 32, ptr, .align_mul = 4);

   nir_push_if(&b, cond);
   nir_def *epilogue_only = nir_iadd_imm(&b, in0, 42);
   nir_block *pre_blk = nir_def_instr(epilogue_only)->block;

   nir_loop *loop = nir_push_loop(&b);
   /* Create >= 96 halves of live register demand inside the nested loop. */
   nir_def *live[52];
   for (unsigned i = 0; i < 52; ++i) {
      live[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ptr, (i + 1) * 4),
                                .access = ACCESS_VOLATILE, .align_mul = 4);
   }
   nir_def *acc = live[0];
   for (unsigned i = 1; i < 52; ++i)
      acc = nir_iadd(&b, acc, live[i]);
   nir_push_if(&b, nir_ine_imm(&b, acc, 0));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);

   nir_def *final_v = nir_iadd(&b, acc, epilogue_only);
   nir_block *after_blk = nir_def_instr(final_v)->block;
   nir_store_global(&b, final_v, ptr, .align_mul = 4);
   nir_pop_if(&b, NULL);

   EXPECT_TRUE(agx_nir_opt_sink_past_loops(b.shader));
   EXPECT_NE(nir_def_instr(epilogue_only)->block, pre_blk);
   EXPECT_EQ(nir_def_instr(epilogue_only)->block, after_blk);
   nir_validate_shader(b.shader, "sink-past-loops-nested-if");
   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, SinkToLcaSinksAcrossHotRegionAndAvoidsDeeperLoop)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-to-lca");

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *in0 = nir_load_global(&b, 1, 32, ptr, .align_mul = 4);

   /* Pure ALU + uniform constant load only used in the post-if epilogue. */
   nir_def *ubo = nir_load_constant_agx(
      &b, 1, 32, ptr, nir_imm_int(&b, 8),
      .access = (gl_access_qualifier)(ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE),
      .base = 0, .format = PIPE_FORMAT_R32_UINT);
   nir_def *epilogue_val = nir_fadd(&b, ubo, in0);
   /* Pure ALU used inside a deeper loop must NOT be sunk into that loop. */
   nir_def *loop_val = nir_fmul_imm(&b, in0, 3.0f);
   nir_block *entry_blk = nir_def_instr(epilogue_val)->block;

   /* Create a high-pressure intervening block (>= 152 halves) before epilogue. */
   nir_push_if(&b, cond);
   nir_def *live[80];
   for (unsigned i = 0; i < 80; ++i) {
      live[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ptr, (i + 4) * 4),
                                .access = ACCESS_VOLATILE, .align_mul = 4);
   }
   nir_def *acc = live[0];
   for (unsigned i = 1; i < 80; ++i)
      acc = nir_fadd(&b, acc, live[i]);
   nir_store_global(&b, acc, nir_iadd_imm(&b, ptr, 4), .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_push_if(&b, cond);
   nir_def *post = nir_fadd_imm(&b, epilogue_val, 1.0f);
   nir_block *epilogue_blk = nir_def_instr(post)->block;
   nir_store_global(&b, post, nir_iadd_imm(&b, ptr, 8), .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_store_global(&b, nir_fadd(&b, loop_val, in0), nir_iadd_imm(&b, ptr, 12),
                    .align_mul = 4);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_divergence_analysis(b.shader);
   EXPECT_TRUE(agx_nir_opt_sink_to_lca(b.shader));
   EXPECT_EQ(nir_def_instr(epilogue_val)->block, epilogue_blk);
   EXPECT_EQ(nir_def_instr(ubo)->block, epilogue_blk);
   EXPECT_EQ(nir_def_instr(loop_val)->block, entry_blk);
   nir_validate_shader(b.shader, "sink-to-lca");
   ralloc_free(b.shader);
}

TEST(NirSampleSetup, RepeatedConstantLoadsStayInsideEntryGuard)
{
   enum Case {
      Uniform, Volatile, Coherent, Mutable, Varying, Conditional, Short,
      NonzeroHigh, CoherentIndex, VolatileIndex, VaryingIndex, MutableIndex,
   };
   for (Case c : {Uniform, Volatile, Coherent, Mutable, Varying, Conditional,
                  Short, NonzeroHigh, CoherentIndex, VolatileIndex,
                  VaryingIndex, MutableIndex}) {
      SCOPED_TRACE(c);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "setup");
      b.shader->info.num_textures = 1;
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_def *take = nir_ine_imm(&b, id, 0);
      nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_push_if(&b, take);
      nir_loop *loop = nir_push_loop(&b);
      if (c == Conditional)
         nir_push_if(&b, take);
      nir_def *index = c == Varying ? id : nir_imm_int(&b, 8);
      gl_access_qualifier access = (gl_access_qualifier)(
         ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
         (c == Volatile ? ACCESS_VOLATILE : c == Coherent ? ACCESS_COHERENT : 0));
      nir_def *scale = c == Mutable
         ? nir_load_agx(&b, 4, 32, table, index, .base = 2,
                        .format = PIPE_FORMAT_R32_UINT)
         : nir_load_constant_agx(&b, 4, 32, table, index, .access = access,
                                 .base = 2, .format = PIPE_FORMAT_R32_UINT);
      nir_def *factor = nir_fmul(&b, nir_channel(&b, scale, 2),
                                 nir_load_preamble(&b, 1, 32, .base = 4));
      nir_def *offset = c == VaryingIndex ? id : nir_load_preamble(&b, 1, 32,
                                                                   .base = 6);
      gl_access_qualifier flags = (gl_access_qualifier)(
         c == CoherentIndex ? ACCESS_COHERENT :
         c == VolatileIndex ? ACCESS_VOLATILE : 0);
      nir_def *lo = c == MutableIndex
         ? nir_load_agx(&b, 1, 32, table, offset, .base = 2,
                        .format = PIPE_FORMAT_R32_UINT)
         : nir_load_constant_agx(&b, 1, 32, table, offset, .access = flags,
                                 .base = 2, .format = PIPE_FORMAT_R32_UINT);
      nir_def *handle = nir_pack_64_2x32_split(&b, lo,
                                               nir_imm_int(&b, c == NonzeroHigh));
      nir_block *body = nir_def_block(handle);
      for (int i = 0; i < (c == Short ? 2 : 4); ++i) {
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
         tex->op = nir_texop_txl;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                           nir_vec2(&b, factor, nir_imm_float(&b, i)));
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0));
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, handle);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, table);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
      }
      if (c == Conditional)
         nir_pop_if(&b, NULL);
      nir_push_if(&b, take);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, loop);
      nir_pop_if(&b, NULL);
      nir_opt_copy_prop(b.shader);
      nir_validate_shader(b.shader, "before sample setup");
      bool hoist_scale = c == Uniform || c == NonzeroHigh;
      EXPECT_EQ(agx_nir_opt_sample_setup(b.shader), hoist_scale);
      nir_validate_shader(b.shader, "after sample setup");
      nir_block *expected = hoist_scale ? nir_loop_predecessor_block(loop) : body;
      EXPECT_EQ(nir_def_block(lo), c == Uniform ? expected : body);
      EXPECT_EQ(nir_def_block(offset), c == VaryingIndex ? nir_def_block(id) :
                c == Uniform ? expected : body);
      EXPECT_EQ(nir_def_block(handle), body);
      EXPECT_EQ(nir_def_block(scale), expected);
      EXPECT_EQ(nir_def_block(factor), expected);
      EXPECT_FALSE(agx_nir_opt_sample_setup(b.shader));
      ralloc_free(b.shader);
   }
}

static nir_def *
emit_test_tex(nir_builder *b, nir_texop op, nir_def *coord, nir_def *lod,
              nir_def *tex_offset, nir_def *sampler_handle)
{
   unsigned num_srcs = 2 + (lod ? 1 : 0) + (sampler_handle ? 1 : 0);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   unsigned s = 0;
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (lod)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_offset);
   if (sampler_handle)
      tex->src[s++] =
         nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampler_handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

/* Build a side-effect-free high-pressure block (>= 96 halves) from
 * read-only non-volatile loads so texture sinking is not blocked by
 * volatile/memory barriers. */
static nir_def *
emit_readonly_pressure_chain(nir_builder *b, nir_def *base_ptr, nir_def *idx,
                             unsigned count)
{
   nir_def *vals[64];
   CHECK(count <= ARRAY_SIZE(vals));
   for (unsigned i = 0; i < count; ++i) {
      nir_def *off = nir_iadd_imm(b, idx, i * 4);
      vals[i] = nir_load_agx(b, 1, 32, base_ptr, off,
                             .access = (enum gl_access_qualifier)(
                                ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                             .base = 2, .format = PIPE_FORMAT_R32_UINT);
   }
   nir_def *acc = vals[0];
   for (unsigned i = 1; i < count; ++i)
      acc = nir_fadd(b, acc, vals[i]);
   return acc;
}

TEST(NirIntegerLICM, SinkToLcaSinksAcrossPeak96AndAvoidsDeeperLoop)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-to-lca-peak96");

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *in0 = nir_load_agx(&b, 1, 32, ptr, lid,
                               .access = (enum gl_access_qualifier)(
                                  ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                               .base = 2, .format = PIPE_FORMAT_R32_UINT);

   /* Pure ALU + uniform constant load only used in the post-if epilogue. */
   nir_def *ubo = nir_load_constant_agx(
      &b, 1, 32, ptr, nir_imm_int(&b, 8),
      .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE),
      .base = 0, .format = PIPE_FORMAT_R32_UINT);
   nir_def *epilogue_val = nir_fadd(&b, ubo, in0);
   /* Pure ALU used inside a deeper loop must NOT be sunk into that loop. */
   nir_def *loop_val = nir_fmul_imm(&b, in0, 3.0f);
   nir_block *entry_blk = nir_def_instr(epilogue_val)->block;

   /* Create a >= 96-half (and < 120-half) hot intervening block (~104 halves). */
   nir_push_if(&b, cond);
   nir_def *acc = emit_readonly_pressure_chain(&b, ptr, lid, 50);
   nir_store_global(&b, acc, nir_iadd_imm(&b, ptr, 4), .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_push_if(&b, cond);
   nir_def *post = nir_fadd_imm(&b, epilogue_val, 1.0f);
   nir_block *epilogue_blk = nir_def_instr(post)->block;
   nir_store_global(&b, post, nir_iadd_imm(&b, ptr, 8), .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_store_global(&b, nir_fadd(&b, loop_val, in0), nir_iadd_imm(&b, ptr, 12),
                    .align_mul = 4);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_divergence_analysis(b.shader);
   EXPECT_TRUE(agx_nir_opt_sink_to_lca(b.shader));
   EXPECT_EQ(nir_def_instr(epilogue_val)->block, epilogue_blk);
   EXPECT_EQ(nir_def_instr(ubo)->block, epilogue_blk);
   EXPECT_EQ(nir_def_instr(loop_val)->block, entry_blk);
   nir_validate_shader(b.shader, "sink-to-lca");
   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, SinkToLcaAdmitsExplicitLodTexAcrossPeak96)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-to-lca-tex");
   b.shader->info.num_textures = 1;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *samp = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_channel(&b, lid, 0);
   nir_def *y = nir_channel(&b, lid, 1);

   nir_def *txf_coord = nir_vec2(&b, x, y);
   nir_def *txf_val = emit_test_tex(&b, nir_texop_txf, txf_coord,
                                    nir_imm_int(&b, 0), ptr, NULL);
   nir_def *txl_coord = nir_vec2(&b, nir_u2f32(&b, x), nir_u2f32(&b, y));
   nir_def *txl_val = emit_test_tex(&b, nir_texop_txl, txl_coord,
                                    nir_imm_float(&b, 0.0f), ptr, samp);
   nir_block *entry_blk = nir_def_instr(txf_val)->block;

   /* Side-effect-free hot block with peak ~104 halves (>= 96, < 120). */
   nir_push_if(&b, cond);
   nir_def *hot_acc = emit_readonly_pressure_chain(&b, ptr, x, 50);
   nir_push_else(&b, NULL);
   nir_def *cold_acc = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, NULL);
   nir_def *merged = nir_if_phi(&b, hot_acc, cold_acc);

   /* LCA block consuming both explicit-LOD texture results. */
   nir_def *sum = nir_fadd(&b, merged,
                           nir_fadd(&b, nir_channel(&b, txf_val, 0),
                                    nir_channel(&b, txl_val, 0)));
   nir_block *lca_blk = nir_def_instr(sum)->block;
   nir_store_global(&b, sum, ptr, .align_mul = 4);

   nir_validate_shader(b.shader, "sink-to-lca-tex pre");
   EXPECT_TRUE(agx_nir_opt_sink_to_lca(b.shader));
   EXPECT_NE(nir_def_instr(txf_val)->block, entry_blk);
   EXPECT_EQ(nir_def_instr(txf_val)->block, lca_blk);
   EXPECT_NE(nir_def_instr(txl_val)->block, entry_blk);
   EXPECT_EQ(nir_def_instr(txl_val)->block, lca_blk);
   nir_validate_shader(b.shader, "sink-to-lca-tex post");
   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, SinkToLcaRejectsImplicitLodTexAndSideEffects)
{
   enum Case {
      ImplicitLodTex,
      InterveningBarrier,
      InterveningImageStore,
      SameBlockStoreBeforeAlu,
   };

   for (Case c : {ImplicitLodTex, InterveningBarrier, InterveningImageStore,
                  SameBlockStoreBeforeAlu}) {
      SCOPED_TRACE(c);
      mesa_shader_stage stage =
         c == ImplicitLodTex ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE;
      nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                     "sink-to-lca-tex-guard");
      b.shader->info.num_textures = 1;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *samp = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *cond =
         nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
      nir_def *idx =
         stage == MESA_SHADER_COMPUTE
            ? nir_channel(&b, nir_load_local_invocation_id(&b), 0)
            : nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0));

      nir_def *coord = nir_vec2(&b, nir_u2f32(&b, idx), nir_imm_float(&b, 0.5f));
      nir_def *tex_val =
         c == ImplicitLodTex
            ? emit_test_tex(&b, nir_texop_tex, coord, NULL, ptr, samp)
            : emit_test_tex(&b, nir_texop_txl, coord, nir_imm_float(&b, 0.0f),
                            ptr, samp);
      nir_block *entry_blk = nir_def_instr(tex_val)->block;

      nir_def *used_val = nir_channel(&b, tex_val, 0);
      if (c == SameBlockStoreBeforeAlu) {
         /* A store in the same block AFTER tex_val must block tex_val even
          * when a downstream pure ALU instruction after the store is sunk. */
         nir_store_global(&b, nir_imm_float(&b, 1.0f), ptr, .align_mul = 4);
         used_val = nir_fadd_imm(&b, used_val, 2.0f);
      }

      nir_push_if(&b, cond);
      nir_def *hot_acc = emit_readonly_pressure_chain(&b, ptr, idx, 50);
      if (c == InterveningBarrier) {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_global);
      } else if (c == InterveningImageStore) {
         nir_image_store(&b, nir_imm_int(&b, 0),
                         nir_vec4(&b, idx, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), nir_imm_int(&b, 0)),
                         nir_imm_int(&b, 0),
                         nir_vec4(&b, hot_acc, hot_acc, hot_acc, hot_acc),
                         nir_imm_int(&b, 0),
                         .image_dim = GLSL_SAMPLER_DIM_2D,
                         .src_type = nir_type_float32);
      }
      nir_push_else(&b, NULL);
      nir_def *cold_acc = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, NULL);
      nir_def *merged = nir_if_phi(&b, hot_acc, cold_acc);

      nir_def *sum = nir_fadd(&b, merged, used_val);
      nir_store_global(&b, sum, nir_iadd_imm(&b, ptr, 16), .align_mul = 4);

      nir_validate_shader(b.shader, "sink-to-lca-tex-guard pre");
      (void)agx_nir_opt_sink_to_lca(b.shader);
      EXPECT_EQ(nir_def_instr(tex_val)->block, entry_blk);
      nir_validate_shader(b.shader, "sink-to-lca-tex-guard post");
      ralloc_free(b.shader);
   }
}

TEST(NirIntegerLICM, SinkToLcaRejectsSiblingLoop)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink-to-lca-sibling-loop");
   b.shader->info.num_textures = 1;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *cond2 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_channel(&b, lid, 0);
   nir_def *y = nir_channel(&b, lid, 1);
   nir_def *in0 = nir_load_agx(&b, 1, 32, ptr, x,
                               .access = (enum gl_access_qualifier)(
                                  ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                               .base = 2, .format = PIPE_FORMAT_R32_UINT);

   /* First loop L1 (depth 1): defines both an explicit-LOD txf and a pure ALU
    * value in its header block (which dominates sibling loop L2), followed by
    * a side-effect-free >= 96-half hot block before exiting L1. */
   nir_loop *loop1 = nir_push_loop(&b);
   nir_def *txf_coord = nir_vec2(&b, x, y);
   nir_def *txf_val = emit_test_tex(&b, nir_texop_txf, txf_coord,
                                    nir_imm_int(&b, 0), ptr, NULL);
   nir_def *alu_val = nir_fmul_imm(&b, in0, 3.0f);
   nir_block *l1_header = nir_def_instr(txf_val)->block;

   nir_push_if(&b, cond);
   nir_def *hot_acc = emit_readonly_pressure_chain(&b, ptr, x, 50);
   nir_push_else(&b, NULL);
   nir_def *cold_acc = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, NULL);
   nir_def *l1_merged = nir_if_phi(&b, hot_acc, cold_acc);

   nir_push_if(&b, nir_fneu_imm(&b, l1_merged, 0.0f));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop1);

   /* Sibling loop L2 (also depth 1): consumes both txf_val and alu_val and
    * performs an image_store. Neither txf_val nor alu_val may sink from L1
    * into sibling L2. */
   nir_loop *loop2 = nir_push_loop(&b);
   nir_def *use = nir_fadd(&b, nir_fadd(&b, l1_merged, in0),
                           nir_fadd(&b, alu_val, nir_channel(&b, txf_val, 0)));
   nir_image_store(&b, nir_imm_int(&b, 0),
                   nir_vec4(&b, x, y, nir_imm_int(&b, 0), nir_imm_int(&b, 0)),
                   nir_imm_int(&b, 0),
                   nir_vec4(&b, use, use, use, use),
                   nir_imm_int(&b, 0),
                   .image_dim = GLSL_SAMPLER_DIM_2D,
                   .src_type = nir_type_float32);
   nir_push_if(&b, cond2);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop2);

   nir_validate_shader(b.shader, "sink-to-lca-sibling-loop pre");
   EXPECT_FALSE(agx_nir_opt_sink_to_lca(b.shader));
   EXPECT_EQ(nir_def_instr(txf_val)->block, l1_header);
   EXPECT_EQ(nir_def_instr(alu_val)->block, l1_header);
   nir_validate_shader(b.shader, "sink-to-lca-sibling-loop post");
   ralloc_free(b.shader);
}

static nir_shader *
build_agx3b_mid_high_occ_compute(bool add_blocking_barrier)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b-occ104-txl");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_textures = 1;
   b.shader->info.io_lowered = true;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *samp = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
   nir_def *cond2 =
      nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 10), 0);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_channel(&b, lid, 0);
   nir_def *y = nir_channel(&b, lid, 1);

   /* Emit 4 explicit-LOD txl fetches (32 halves total live-through) in the
    * entry block that are only consumed after a high-pressure (~100-half)
    * conditional diamond. Without LCA sinking, peak lands in ~128..144 halves
    * (704/768 threads, < 152 halves). With the lowered > 104 high_gpr_occ
    * trial + peak >= 96 txl LCA sinking, the 4 txl fetches sink past the hot
    * region and lift the AGX3B occupancy tier! */
   nir_def *txls[4];
   for (unsigned t = 0; t < 4; ++t) {
      nir_def *coord = nir_vec2(
         &b, nir_fadd_imm(&b, nir_u2f32(&b, x), (float)t * 0.25f),
         nir_u2f32(&b, y));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord);
      tex->src[1] = nir_tex_src_for_ssa(
         nir_tex_src_lod, nir_f2f16(&b, nir_imm_float(&b, (float)t)));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, ptr);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      txls[t] = &tex->def;
   }

   /* Build a side-effect-free hot diamond where 48 32-bit values (96 halves)
    * are live across an inner branch point, preventing local scheduling from
    * collapsing live ranges while leaving the region barrier-free unless
    * add_blocking_barrier is set. */
   nir_push_if(&b, cond);
   nir_def *vals[48];
   for (unsigned i = 0; i < ARRAY_SIZE(vals); ++i) {
      nir_def *off = nir_iadd_imm(&b, x, i * 4);
      vals[i] = nir_load_agx(&b, 1, 32, ptr, off,
                             .access = (enum gl_access_qualifier)(
                                ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                             .base = 2, .format = PIPE_FORMAT_R32_UINT);
   }
   if (add_blocking_barrier) {
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_global);
   }
   nir_push_if(&b, cond2);
   nir_def *then_acc = vals[0];
   for (unsigned i = 1; i < ARRAY_SIZE(vals); ++i)
      then_acc = nir_ffma(&b, then_acc, nir_imm_float(&b, 1.01f), vals[i]);
   nir_push_else(&b, NULL);
   nir_def *else_acc = vals[ARRAY_SIZE(vals) - 1];
   for (unsigned i = ARRAY_SIZE(vals) - 1; i-- > 0;)
      else_acc = nir_fsub(&b, else_acc, vals[i]);
   nir_pop_if(&b, NULL);
   nir_def *hot_acc = nir_if_phi(&b, then_acc, else_acc);
   nir_push_else(&b, NULL);
   nir_def *cold_acc = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, NULL);
   nir_def *merged = nir_if_phi(&b, hot_acc, cold_acc);

   nir_def *ep = merged;
   for (unsigned t = 0; t < 4; ++t) {
      for (unsigned c = 0; c < 4; ++c)
         ep = nir_fadd(&b, ep, nir_channel(&b, txls[t], c));
   }
   nir_store_global(&b, ep, nir_iadd_imm(&b, ptr, 512), .align_mul = 4);

   nir_validate_shader(b.shader, "agx3b-occ104-txl");
   return b.shader;
}

TEST(NirIntegerLICM, Agx3bMidHighGprOccTrialLiftsOccupancyTier)
{
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   nir_shader *ctrl_nir = build_agx3b_mid_high_occ_compute(true);
   struct agx_shader_part ctrl = {};
   struct agx_shader_key ctrl_key = key;
   ASSERT_TRUE(agx_compile_shader_nir(ctrl_nir, &ctrl_key, &ctrl));

   nir_shader *opt_nir = build_agx3b_mid_high_occ_compute(false);
   struct agx_shader_part opt = {};
   struct agx_shader_key opt_key = key;
   ASSERT_TRUE(agx_compile_shader_nir(opt_nir, &opt_key, &opt));

   /* Control shader sits in the mid-high AGX3B GPR band (104 < g < 152) where
    * the old >= 152 gate skipped trials; sinking the explicit-LOD txl fetches
    * under the > 104 gate strictly reduces nr_gprs and lifts occupancy with
    * zero spills. */
   EXPECT_GT(ctrl.info.nr_gprs, 104u);
   EXPECT_LT(ctrl.info.nr_gprs, 152u);
   EXPECT_EQ(ctrl.info.stats.spills + ctrl.info.stats.fills, 0u);
   EXPECT_EQ(opt.info.stats.spills + opt.info.stats.fills, 0u);
   EXPECT_LT(opt.info.nr_gprs, ctrl.info.nr_gprs);
   EXPECT_GT(opt.info.stats.threads, ctrl.info.stats.threads);

   free(ctrl.binary);
   free(opt.binary);
   ralloc_free(ctrl_nir);
   ralloc_free(opt_nir);
}

TEST(NirIntegerLICM, Agx3bAggressiveSinkPastLoopsSinksSysvalAndTxlInMidHighBand)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b-agg-loop-sink");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_textures = 1;
   b.shader->info.io_lowered = true;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *samp = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *gx = nir_channel(&b, gid, 0);
   nir_def *gy = nir_channel(&b, gid, 1);

   /* Derived from global_invocation_id (only remat-eligible in aggressive=true)
    * plus an explicit-LOD txl (only sinkable past loops in aggressive=true). */
   nir_def *ep_alu = nir_iadd(&b, nir_imul_imm(&b, gx, 7), gy);
   nir_def *coord = nir_vec2(&b, nir_u2f32(&b, gx), nir_u2f32(&b, gy));
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord);
   tex->src[1] =
      nir_tex_src_for_ssa(nir_tex_src_lod, nir_f2f16(&b, nir_imm_float(&b, 0.0f)));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, ptr);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_def *txl_val = &tex->def;
   nir_block *pre_blk = nir_def_instr(txl_val)->block;

   /* Wrap the high-pressure loop inside a depth-0 if (only recursed into in
    * aggressive=true mode) with >= 96 halves of live demand. */
   nir_push_if(&b, cond);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *hot = emit_readonly_pressure_chain(&b, ptr, gx, 50);
   nir_push_if(&b, nir_fneu_imm(&b, hot, 0.0f));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);

   nir_def *post = nir_fadd(&b, hot,
                            nir_fadd(&b, nir_u2f32(&b, ep_alu),
                                     nir_channel(&b, txl_val, 0)));
   nir_block *after_blk = nir_def_instr(post)->block;
   nir_store_global(&b, post, nir_iadd_imm(&b, ptr, 512), .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "agx3b-agg-loop-sink pre");
   /* Non-aggressive pass must leave the nested-if txl in pre_blk. */
   EXPECT_FALSE(agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B,
                                               false));
   EXPECT_EQ(nir_def_instr(txl_val)->block, pre_blk);

   /* Aggressive AGX3B pass sinks the txl past the high-pressure nested loop. */
   EXPECT_TRUE(agx_nir_opt_sink_past_loops_ex(b.shader, AGX_ISA_ENCODING_AGX3B,
                                              true));
   EXPECT_EQ(nir_def_instr(txl_val)->block, after_blk);
   nir_validate_shader(b.shader, "agx3b-agg-loop-sink post");
   ralloc_free(b.shader);
}

TEST(NirSampleSetup, AGX3BComputeHoistsSampleSetupInCompile)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b sample setup");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.num_textures = 1;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *id = nir_load_local_invocation_index(&b);
   nir_def *take = nir_ine_imm(&b, id, 0);
   nir_def *table = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *k = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *off = nir_load_preamble(&b, 1, 32, .base = 6);

   nir_push_if(&b, take);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *scale = nir_load_constant_agx(
      &b, 4, 32, table, nir_imm_int(&b, 8),
      .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_def *factor = nir_fmul(&b, nir_channel(&b, scale, 2), k);
   nir_def *lo = nir_load_constant_agx(&b, 1, 32, table, off, .base = 2,
                                       .format = PIPE_FORMAT_R32_UINT);
   nir_def *handle = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (int i = 0; i < 4; ++i) {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(
         nir_tex_src_backend1, nir_vec2(&b, factor, nir_imm_float(&b, i)));
      tex->src[1] = nir_tex_src_for_ssa(
         nir_tex_src_lod, nir_imm_float16(&b, 0.0f));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, handle);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, table);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      acc = nir_fadd(&b, acc, nir_channel(&b, &tex->def, 0));
   }
   nir_push_if(&b, nir_fneu_imm(&b, acc, 0.0f));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);
   nir_store_global(&b, acc, out_ptr, .write_mask = 1, .align_mul = 4);
   nir_pop_if(&b, NULL);

   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.reserved_preamble = 16;
   key.no_preamble = true;

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);

   /* Verify the loop header no longer contains the 4-component scale load_constant_agx
    * (hoisted into the loop preheader by agx_nir_opt_sample_setup on AGX3B). */
   unsigned header_vec4_const_loads = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_loop *l = nir_get_loop_from_first_loop_block(block);
      if (!l)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_constant_agx &&
             intr->def.num_components == 4)
            header_vec4_const_loads++;
      }
   }
   EXPECT_EQ(header_vec4_const_loads, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

TEST(NirIntegerLicm, Agx3SinkToLcaPeakBlockEarlyDef)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx3-sink-lca-peak-early");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.io_lowered = true;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *in0 = nir_load_agx(&b, 1, 32, ptr, x,
                               .access = (enum gl_access_qualifier)(
                                  ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                               .base = 2, .format = PIPE_FORMAT_R32_UINT);

   /* Early pure ALU in the >= 96-half peak block itself whose operand is
    * already live-out, used only in the dominated then-branch block directly
    * following it. */
   nir_def *early = nir_imul_imm(&b, in0, 17);
   nir_block *peak_blk = nir_def_instr(early)->block;
   nir_def *hot = emit_readonly_pressure_chain(&b, ptr, x, 54);

   nir_push_if(&b, cond);
   nir_def *then_use = nir_iadd(&b, early, nir_f2u32(&b, hot));
   nir_block *then_blk = nir_def_instr(then_use)->block;
   nir_store_global(&b, then_use, ptr, .align_mul = 4);
   nir_push_else(&b, NULL);
   nir_store_global(&b, nir_iadd(&b, in0, nir_f2u32(&b, hot)), ptr,
                    .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "agx3-sink-lca-peak-early pre");
   EXPECT_TRUE(agx_nir_opt_sink_to_lca_for_encoding(b.shader,
                                                    AGX_ISA_ENCODING_AGX3C));
   EXPECT_NE(nir_def_instr(early)->block, peak_blk);
   EXPECT_EQ(nir_def_instr(early)->block, then_blk);
   nir_validate_shader(b.shader, "agx3-sink-lca-peak-early post");
   ralloc_free(b.shader);
}

TEST(NirIntegerLicm, Agx3SinkConvIfConstLoads)
{
   for (bool divergent_cond : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3-sink-conv-if-ldc");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.io_lowered = true;

      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *cond = divergent_cond
         ? nir_ine_imm(&b, x, 0)
         : nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);

      /* Emit 6 convergent vec4 constant loads (48h) live across a 100-half
       * pressure chain in pre_blk (peak >= 148h >= 128h), used exclusively
       * inside the two arms of the immediately following if. */
      nir_def *ldcs[6];
      for (unsigned i = 0; i < 6; ++i) {
         ldcs[i] = nir_load_constant_agx(
            &b, 4, 32, ptr, nir_imm_int(&b, i * 4),
            .access = (enum gl_access_qualifier)(
               ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
               ACCESS_CAN_SPECULATE),
            .base = 2, .format = PIPE_FORMAT_R32_UINT);
      }
      nir_def *hot = emit_readonly_pressure_chain(&b, ptr, x, 50);
      nir_block *pre_blk = nir_def_instr(ldcs[0])->block;

      nir_push_if(&b, cond);
      nir_def *t_acc = hot;
      for (unsigned i = 0; i < 6; ++i)
         t_acc = nir_fadd(&b, t_acc, nir_channel(&b, ldcs[i], 0));
      nir_block *then_blk = nir_def_instr(t_acc)->block;
      nir_store_global(&b, t_acc, ptr, .align_mul = 4);
      nir_push_else(&b, NULL);
      nir_def *e_acc = hot;
      for (unsigned i = 0; i < 6; ++i)
         e_acc = nir_fadd(&b, e_acc, nir_channel(&b, ldcs[i], 1));
      nir_block *else_blk = nir_def_instr(e_acc)->block;
      nir_store_global(&b, e_acc, ptr, .align_mul = 4);
      nir_pop_if(&b, NULL);

      nir_divergence_analysis(b.shader);
      nir_validate_shader(b.shader, "agx3-sink-conv-if-ldc pre");
      bool changed = agx_nir_opt_sink_to_lca_for_encoding(
         b.shader, AGX_ISA_ENCODING_AGX3C);
      nir_validate_shader(b.shader, "agx3-sink-conv-if-ldc post");

      auto count_ldc = [](nir_block *blk) {
         unsigned n = 0;
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_constant_agx)
               n++;
         }
         return n;
      };

      if (!divergent_cond) {
         EXPECT_TRUE(changed);
         EXPECT_EQ(count_ldc(pre_blk), 0u);
         EXPECT_EQ(count_ldc(then_blk), 6u);
         EXPECT_EQ(count_ldc(else_blk), 6u);
      } else {
         EXPECT_EQ(count_ldc(pre_blk), 6u);
         EXPECT_EQ(count_ldc(then_blk), 0u);
         EXPECT_EQ(count_ldc(else_blk), 0u);
      }
      ralloc_free(b.shader);
   }
}
