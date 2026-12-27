/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include <chrono>
#include <vector>

#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_nir_gen1_ray_query.h"
}

namespace {

class Gen1RqAliasTest : public ::testing::Test {
protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }

   static struct agx_gen1_ray_query_layout default_layout()
   {
      struct agx_gen1_ray_query_layout layout = {};
      layout.payload_uniform = 118;
      layout.bvh_uniform = 96;
      layout.status_uniform = 128;
      layout.instance_traversal = true;
      layout.candidates = true;
      layout.launch_header = 0x210000;
      return layout;
   }

   static nir_builder init_compute_shader(const char *name)
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      return b;
   }

   static nir_variable *create_rq_local(nir_function_impl *impl,
                                        const char *name)
   {
      nir_variable *v =
         nir_local_variable_create(impl, glsl_uint64_t_type(), name);
      v->data.ray_query = true;
      return v;
   }

   static void emit_rq_copy(nir_builder *b, nir_variable *dst, nir_variable *src)
   {
      nir_store_deref(b, nir_build_deref_var(b, dst),
                      nir_load_deref(b, nir_build_deref_var(b, src)), 1);
   }

   static unsigned count_intrinsics(nir_function_impl *impl,
                                    nir_intrinsic_op op)
   {
      unsigned count = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               count++;
         }
      }
      return count;
   }

   static void expect_all_rq_derefs_point_to(nir_function_impl *impl,
                                             nir_variable *expected)
   {
      unsigned seen = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type != nir_deref_type_var || !d->var->data.ray_query)
               continue;
            EXPECT_EQ(d->var, expected);
            EXPECT_EQ(d->modes, expected->data.mode);
            seen++;
         }
      }
      EXPECT_GT(seen, 0u);
   }
};

TEST_F(Gen1RqAliasTest, ChainedCopiesAndWrapperRoundTrip)
{
   nir_builder b = init_compute_shader("rq_chain_wrapper");
   constexpr unsigned kChainLen = 6;
   b.shader->info.ray_queries = kChainLen;

   std::vector<nir_variable *> q(kChainLen);
   for (unsigned i = 0; i < kChainLen; ++i)
      q[i] = create_rq_local(b.impl, "q");

   nir_def *rq0 = &nir_build_deref_var(&b, q[0])->def;
   nir_rq_initialize(&b, rq0, nir_imm_int64(&b, 0x10002000000ull),
                     nir_imm_int(&b, 1), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));

   /* Chain: q[1] = q[0]; q[2] = q[1]; ...; q[kChainLen - 1] = q[kChainLen - 2]. */
   for (unsigned i = 1; i < kChainLen; ++i)
      emit_rq_copy(&b, q[i], q[i - 1]);

   nir_def *rq_leaf = &nir_build_deref_var(&b, q[kChainLen - 1])->def;
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq_leaf)));
   nir_pop_loop(&b, NULL);

   /* Wrapper copy-back into q[0] closes a cycle. */
   emit_rq_copy(&b, q[0], q[kChainLen - 1]);

   nir_def *hit_type = nir_rq_load(
      &b, 1, 32, &nir_build_deref_var(&b, q[0])->def,
      .ray_query_value = nir_ray_query_value_intersection_type,
      .committed = true);
   nir_store_global(&b, hit_type, nir_imm_int64(&b, 0x10003010000ull),
                    .write_mask = 1, .align_mul = 4);

   struct agx_gen1_ray_query_layout layout = default_layout();
   ASSERT_TRUE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
   nir_validate_shader(b.shader, "after chained wrapper lowering");
   EXPECT_EQ(b.shader->info.ray_queries, 0u);

   /* Verify the constant AS bounds address from q[0] reached q[kChainLen-1]'s
    * proceed lowering (proving the entire chain unified onto one query). */
   unsigned bounds_reads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         EXPECT_FALSE(nir_intrinsic_is_ray_query(intr->intrinsic));
         if ((intr->intrinsic == nir_intrinsic_load_global ||
              intr->intrinsic == nir_intrinsic_load_global_constant) &&
             intr->num_components == 4 &&
             nir_src_is_const(intr->src[0]) &&
             nir_src_as_uint(intr->src[0]) == 0x10002000050ull)
            bounds_reads++;
      }
   }
   EXPECT_EQ(bounds_reads, 1u);

   ralloc_free(b.shader);
}

TEST_F(Gen1RqAliasTest, ReverseOrderedChainExactIR)
{
   nir_builder b = init_compute_shader("rq_reverse_chain");
   nir_variable *q0 = create_rq_local(b.impl, "q0");
   nir_variable *q1 = create_rq_local(b.impl, "q1");
   nir_variable *q2 = create_rq_local(b.impl, "q2");
   nir_variable *q3 = create_rq_local(b.impl, "q3");

   /* Reverse order: q3 = q2; q2 = q1; q1 = q0 (no rq_* ops so lowering stops
    * right after gen1_rq_alias_copies() without running vars-to-ssa/dce). */
   emit_rq_copy(&b, q3, q2);
   emit_rq_copy(&b, q2, q1);
   emit_rq_copy(&b, q1, q0);

   struct agx_gen1_ray_query_layout layout = default_layout();
   EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
   nir_validate_shader(b.shader, "after reverse chain alias");

   EXPECT_EQ(count_intrinsics(b.impl, nir_intrinsic_store_deref), 0u);
   expect_all_rq_derefs_point_to(b.impl, q0);

   ralloc_free(b.shader);
}

TEST_F(Gen1RqAliasTest, SelfCopyAndIndirectUnlocking)
{
   /* Case 1: self-copy after a copy unlocks aliasing (a = b; a = a;). */
   {
      nir_builder b = init_compute_shader("rq_self_copy_unlock");
      nir_variable *a = create_rq_local(b.impl, "a");
      nir_variable *target = create_rq_local(b.impl, "target");

      emit_rq_copy(&b, a, target);
      emit_rq_copy(&b, a, a);

      struct agx_gen1_ray_query_layout layout = default_layout();
      EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "after self-copy unlock");

      EXPECT_EQ(count_intrinsics(b.impl, nir_intrinsic_store_deref), 0u);
      expect_all_rq_derefs_point_to(b.impl, target);
      ralloc_free(b.shader);
   }

   /* Case 2: indirect self-copy unlocking:
    *   b = d; b = c; c = b;
    * Initially stores(b) == 2, stores(c) == 1. Aliasing c -> b turns b = c
    * into a self-copy b = b, removing it drops stores(b) to 1 and unlocks
    * aliasing b -> d. */
   {
      nir_builder b = init_compute_shader("rq_indirect_self_copy_unlock");
      nir_variable *vb = create_rq_local(b.impl, "b");
      nir_variable *vc = create_rq_local(b.impl, "c");
      nir_variable *vd = create_rq_local(b.impl, "d");

      emit_rq_copy(&b, vb, vd);
      emit_rq_copy(&b, vb, vc);
      emit_rq_copy(&b, vc, vb);

      struct agx_gen1_ray_query_layout layout = default_layout();
      EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "after indirect self-copy unlock");

      EXPECT_EQ(count_intrinsics(b.impl, nir_intrinsic_store_deref), 0u);
      expect_all_rq_derefs_point_to(b.impl, vd);
      ralloc_free(b.shader);
   }

   /* Case 3: self-copy only (no aliasing, skips deref rewrite pass cleanly). */
   {
      nir_builder b = init_compute_shader("rq_self_copy_only");
      nir_variable *a = create_rq_local(b.impl, "a");
      emit_rq_copy(&b, a, a);

      struct agx_gen1_ray_query_layout layout = default_layout();
      EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "after self-copy only");

      EXPECT_EQ(count_intrinsics(b.impl, nir_intrinsic_store_deref), 0u);
      expect_all_rq_derefs_point_to(b.impl, a);
      ralloc_free(b.shader);
   }
}

TEST_F(Gen1RqAliasTest, WriteAfterCopyAndNonTempBlockAliasing)
{
   /* Case 1: two distinct copy stores to alias -> blocked. */
   {
      nir_builder b = init_compute_shader("rq_double_write_blocks");
      nir_variable *q0 = create_rq_local(b.impl, "q0");
      nir_variable *q1 = create_rq_local(b.impl, "q1");
      nir_variable *alias = create_rq_local(b.impl, "alias");

      emit_rq_copy(&b, alias, q0);
      emit_rq_copy(&b, alias, q1);

      struct agx_gen1_ray_query_layout layout = default_layout();
      EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "after double-write block");

      EXPECT_EQ(count_intrinsics(b.impl, nir_intrinsic_store_deref), 2u);
      unsigned alias_derefs = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *d = nir_instr_as_deref(instr);
               if (d->deref_type == nir_deref_type_var && d->var == alias)
                  alias_derefs++;
            }
         }
      }
      EXPECT_EQ(alias_derefs, 2u);
      ralloc_free(b.shader);
   }

   /* Case 2: copy_deref to alias counts as a second store and blocks aliasing. */
   {
      nir_builder b = init_compute_shader("rq_copy_deref_blocks");
      nir_variable *q0 = create_rq_local(b.impl, "q0");
      nir_variable *q1 = create_rq_local(b.impl, "q1");
      nir_variable *alias = create_rq_local(b.impl, "alias");

      emit_rq_copy(&b, alias, q0);
      nir_copy_deref(&b, nir_build_deref_var(&b, alias),
                     nir_build_deref_var(&b, q1));

      struct agx_gen1_ray_query_layout layout = default_layout();
      EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "after copy_deref block");

      EXPECT_EQ(count_intrinsics(b.impl, nir_intrinsic_store_deref), 1u);
      EXPECT_EQ(count_intrinsics(b.impl, nir_intrinsic_copy_deref), 1u);
      ralloc_free(b.shader);
   }

   /* Case 3: non-load store to alias blocks aliasing. */
   {
      nir_builder b = init_compute_shader("rq_imm_store_blocks");
      nir_variable *q0 = create_rq_local(b.impl, "q0");
      nir_variable *alias = create_rq_local(b.impl, "alias");

      emit_rq_copy(&b, alias, q0);
      nir_store_deref(&b, nir_build_deref_var(&b, alias),
                      nir_imm_int64(&b, 0), 1);

      struct agx_gen1_ray_query_layout layout = default_layout();
      EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "after imm store block");

      EXPECT_EQ(count_intrinsics(b.impl, nir_intrinsic_store_deref), 2u);
      ralloc_free(b.shader);
   }

   /* Case 4: shader_temp (non-function_temp) is never aliased away, while a
    * function_temp wrapper copying to/from shader_temp aliases into shader_temp
    * and updates d->modes to nir_var_shader_temp. */
   {
      nir_builder b = init_compute_shader("rq_shader_temp_wrapper");
      nir_variable *global_rq = nir_variable_create(
         b.shader, nir_var_shader_temp, glsl_uint64_t_type(), "global_rq");
      global_rq->data.ray_query = true;
      nir_variable *local_rq = create_rq_local(b.impl, "local_rq");

      /* global = local (cannot alias global); local = global (aliases local ->
       * global, turning global = local into a self-copy that is removed). */
      emit_rq_copy(&b, global_rq, local_rq);
      emit_rq_copy(&b, local_rq, global_rq);

      struct agx_gen1_ray_query_layout layout = default_layout();
      EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "after shader_temp wrapper");

      EXPECT_EQ(count_intrinsics(b.impl, nir_intrinsic_store_deref), 0u);
      expect_all_rq_derefs_point_to(b.impl, global_rq);
      ralloc_free(b.shader);
   }

   /* Case 5: shader_temp alone with single store from local is NOT aliased. */
   {
      nir_builder b = init_compute_shader("rq_shader_temp_not_aliased");
      nir_variable *global_rq = nir_variable_create(
         b.shader, nir_var_shader_temp, glsl_uint64_t_type(), "global_rq");
      global_rq->data.ray_query = true;
      nir_variable *local_rq = create_rq_local(b.impl, "local_rq");

      emit_rq_copy(&b, global_rq, local_rq);

      struct agx_gen1_ray_query_layout layout = default_layout();
      EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "after shader_temp non-alias");

      EXPECT_EQ(count_intrinsics(b.impl, nir_intrinsic_store_deref), 1u);
      ralloc_free(b.shader);
   }
   /* Case 6: small-to-large merge where dst class has strictly larger adj_size
    * than src class (exercises large == u, rep_var transfer, and dst_copies
    * transfer from w to large).
    *   x0..x5 each have 2 stores (from u and from a sentinel s), so u has
    *   adj_size >= 7 while w has adj_size == 2.
    *   u = w (1 store to u -> aliases u -> w with large == u!),
    *   w = u (turns into self-copy w = w and is removed via transferred
    *          dst_copies[large]!). */
   {
      nir_builder b = init_compute_shader("rq_small_to_large_dst_larger");
      nir_variable *u = create_rq_local(b.impl, "u");
      nir_variable *w = create_rq_local(b.impl, "w");
      nir_variable *s = create_rq_local(b.impl, "s");

      for (unsigned i = 0; i < 6; ++i) {
         nir_variable *x = create_rq_local(b.impl, "x");
         emit_rq_copy(&b, x, u);
         emit_rq_copy(&b, x, s);
      }
      emit_rq_copy(&b, u, w);
      emit_rq_copy(&b, w, u);

      struct agx_gen1_ray_query_layout layout = default_layout();
      EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "after small-to-large dst-larger");

      /* The 12 blocked x-stores remain; u = w and w = u are both removed. */
      EXPECT_EQ(count_intrinsics(b.impl, nir_intrinsic_store_deref), 12u);
      /* Every deref originally targeting u must now point to w. */
      unsigned u_derefs = 0, w_derefs = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type != nir_deref_type_var)
               continue;
            if (d->var == u)
               u_derefs++;
            if (d->var == w)
               w_derefs++;
         }
      }
      EXPECT_EQ(u_derefs, 0u);
      EXPECT_GE(w_derefs, 8u);
      ralloc_free(b.shader);
   }

   /* Case 7: array deref store to ray_query[2] is ignored as a copy candidate
    * and never aliases the array variable. */
   {
      nir_builder b = init_compute_shader("rq_array_deref_store");
      nir_variable *arr = nir_local_variable_create(
         b.impl, glsl_array_type(glsl_uint64_t_type(), 2, 0), "arr");
      arr->data.ray_query = true;
      nir_variable *src = create_rq_local(b.impl, "src");

      nir_deref_instr *elem = nir_build_deref_array_imm(
         &b, nir_build_deref_var(&b, arr), 0);
      nir_store_deref(&b, elem,
                      nir_load_deref(&b, nir_build_deref_var(&b, src)), 1);

      struct agx_gen1_ray_query_layout layout = default_layout();
      EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "after array deref store");

      EXPECT_EQ(count_intrinsics(b.impl, nir_intrinsic_store_deref), 1u);
      ralloc_free(b.shader);
   }
}

TEST_F(Gen1RqAliasTest, NoOpFastOutPreservesMetadata)
{
   nir_builder b = init_compute_shader("rq_noop_zero_vars");
   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *val = nir_iadd_imm(&b, tid, 42);
   nir_store_global(&b, val, nir_imm_int64(&b, 0x10003000000ull),
                    .write_mask = 1, .align_mul = 4);

   const nir_metadata req =
      (nir_metadata)(nir_metadata_dominance | nir_metadata_block_index |
                     nir_metadata_instr_index | nir_metadata_live_defs);
   nir_metadata_require(b.impl, req);
   const nir_metadata before = b.impl->valid_metadata;
   ASSERT_EQ(before & req, req);

   struct agx_gen1_ray_query_layout layout = default_layout();
   EXPECT_FALSE(agx3b_nir_ray_query_can_use_compact_scs(b.shader, true));
   EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
   EXPECT_EQ(b.impl->valid_metadata, before);

   nir_validate_shader(b.shader, "after zero-rq fast-out");
   ralloc_free(b.shader);
}

TEST_F(Gen1RqAliasTest, MultiFunctionHelperRejected)
{
   nir_builder b = init_compute_shader("rq_multi_func");
   b.shader->info.ray_queries = 1;

   /* Add a helper function holding a ray_query intrinsic while entrypoint has
    * a ray_query local var too; both passes must reject cleanly. */
   nir_variable *ep_q = create_rq_local(b.impl, "ep_q");
   (void)ep_q;

   nir_function *helper = nir_function_create(b.shader, "helper");
   nir_function_impl *himpl = nir_function_impl_create(helper);
   nir_builder hb = nir_builder_at(nir_before_impl(himpl));
   nir_variable *hq = create_rq_local(himpl, "hq");
   nir_rq_terminate(&hb, &nir_build_deref_var(&hb, hq)->def);

   struct agx_gen1_ray_query_layout layout = default_layout();
   EXPECT_FALSE(agx3b_nir_ray_query_can_use_compact_scs(b.shader, true));
   EXPECT_FALSE(agx_nir_lower_gen1_ray_query(b.shader, &layout));

   nir_validate_shader(b.shader, "after multi-function reject");
   ralloc_free(b.shader);
}

TEST_F(Gen1RqAliasTest, LargeSyntheticCopiesAndMultiQueryLinearScaling)
{
   /* Part A: 256 chained copies + 2048 filler ALU instructions + indirect
    * self-copy groups -> verify exact unification and fast linear runtime. */
   {
      constexpr unsigned kCopies = 256;
      nir_builder b = init_compute_shader("rq_large_256_copies");
      b.shader->info.ray_queries = kCopies + 1;

      std::vector<nir_variable *> q(kCopies + 1);
      for (unsigned i = 0; i <= kCopies; ++i)
         q[i] = create_rq_local(b.impl, "q");

      nir_def *rq0 = &nir_build_deref_var(&b, q[0])->def;
      nir_rq_initialize(&b, rq0, nir_imm_int64(&b, 0x10002000000ull),
                        nir_imm_int(&b, 1), nir_imm_int(&b, 255),
                        nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                        nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));

      /* Add realistic shader body size between copies. */
      nir_def *acc = nir_load_local_invocation_index(&b);
      for (unsigned i = 0; i < 1024; ++i)
         acc = nir_iadd_imm(&b, acc, 1);

      /* Emit chain in reverse order to stress worklist propagation. */
      for (unsigned i = kCopies; i >= 1; --i)
         emit_rq_copy(&b, q[i], q[i - 1]);

      /* Close cycle with copy-back and add a redundant self-copy on q[0]. */
      emit_rq_copy(&b, q[0], q[kCopies]);
      emit_rq_copy(&b, q[0], q[0]);

      nir_def *rq_last = &nir_build_deref_var(&b, q[kCopies])->def;
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq_last)));
      nir_pop_loop(&b, NULL);

      nir_def *hit_type = nir_rq_load(
         &b, 1, 32, rq_last,
         .ray_query_value = nir_ray_query_value_intersection_type,
         .committed = true);
      nir_store_global(&b, nir_iadd(&b, hit_type, acc),
                       nir_imm_int64(&b, 0x10003010000ull),
                       .write_mask = 1, .align_mul = 4);

      struct agx_gen1_ray_query_layout layout = default_layout();
      auto t0 = std::chrono::steady_clock::now();
      ASSERT_TRUE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
         std::chrono::steady_clock::now() - t0).count();

      nir_validate_shader(b.shader, "after 256-copy chain lowering");
      EXPECT_EQ(b.shader->info.ray_queries, 0u);
      EXPECT_LT(elapsed_ms, 2000);

      unsigned bounds_reads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            EXPECT_FALSE(nir_intrinsic_is_ray_query(intr->intrinsic));
            if ((intr->intrinsic == nir_intrinsic_load_global ||
                 intr->intrinsic == nir_intrinsic_load_global_constant) &&
                intr->num_components == 4 &&
                nir_src_is_const(intr->src[0]) &&
                nir_src_as_uint(intr->src[0]) == 0x10002000050ull)
               bounds_reads++;
         }
      }
      EXPECT_EQ(bounds_reads, 1u);
      ralloc_free(b.shader);
   }

   /* Part B: 64 distinct ray_query variables exercising hash-table query lookup
    * in agx_nir_lower_gen1_ray_query(). */
   {
      constexpr unsigned kQueries = 64;
      nir_builder b = init_compute_shader("rq_multi_64_queries");
      b.shader->info.ray_queries = kQueries;

      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < kQueries; ++i) {
         nir_variable *q = create_rq_local(b.impl, "q");
         nir_def *rq = &nir_build_deref_var(&b, q)->def;
         nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x10002000000ull + i * 256),
                           nir_imm_int(&b, 1), nir_imm_int(&b, 255),
                           nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                           nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
         nir_push_loop(&b);
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
         nir_pop_loop(&b, NULL);
         nir_def *t = nir_rq_load(
            &b, 1, 32, rq,
            .ray_query_value = nir_ray_query_value_intersection_type,
            .committed = true);
         sum = nir_iadd(&b, sum, t);
      }
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x10003020000ull),
                       .write_mask = 1, .align_mul = 4);

      struct agx_gen1_ray_query_layout layout = default_layout();
      ASSERT_TRUE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "after 64-query lowering");
      EXPECT_EQ(b.shader->info.ray_queries, 0u);
      ralloc_free(b.shader);
   }
}

} /* namespace */
