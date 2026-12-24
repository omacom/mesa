/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * hk_nir_lower_m5_ray_queries(): every rq_* operation lowers to ALU and
 * read-only global loads, and sequential queries share one state while
 * overlapping ones keep their own.
 */
#include "hk_agx3c_rt.h"
#include "hk_nir_agx3c_rt_packet.h"
#include "hk_nir_ray_tracing.h"
#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_debug.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/compiler/agx3_graphics_program.h"
#include "compiler/spirv/spirv.h"
#include <string.h>
#include "nir_builder.h"
#include <stdio.h>

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); return false; \
} } while (0)

static const nir_ray_query_value values[] = {
   nir_ray_query_value_intersection_type,
   nir_ray_query_value_intersection_t,
   nir_ray_query_value_intersection_instance_custom_index,
   nir_ray_query_value_intersection_instance_id,
   nir_ray_query_value_intersection_instance_sbt_index,
   nir_ray_query_value_intersection_geometry_index,
   nir_ray_query_value_intersection_primitive_index,
   nir_ray_query_value_intersection_barycentrics,
   nir_ray_query_value_intersection_front_face,
   nir_ray_query_value_intersection_object_ray_direction,
   nir_ray_query_value_intersection_object_ray_origin,
   nir_ray_query_value_intersection_object_to_world,
   nir_ray_query_value_intersection_world_to_object,
   nir_ray_query_value_flags,
   nir_ray_query_value_tmin,
   nir_ray_query_value_world_ray_direction,
   nir_ray_query_value_world_ray_origin,
};

static unsigned
value_components(nir_ray_query_value v)
{
   switch (v) {
   case nir_ray_query_value_intersection_barycentrics:
      return 2;
   case nir_ray_query_value_intersection_object_ray_direction:
   case nir_ray_query_value_intersection_object_ray_origin:
   case nir_ray_query_value_intersection_object_to_world:
   case nir_ray_query_value_intersection_world_to_object:
   case nir_ray_query_value_world_ray_direction:
   case nir_ray_query_value_world_ray_origin:
      return 3;
   default:
      return 1;
   }
}

static nir_def *
new_query(nir_builder *b, const char *name)
{
   nir_variable *var = nir_local_variable_create(b->impl, glsl_uint64_t_type(), name);
   var->data.ray_query = true;
   b->shader->info.ray_queries++;
   return &nir_build_deref_var(b, var)->def;
}

static void
init(nir_builder *b, nir_def *rq, nir_def *as)
{
   nir_rq_initialize(b, rq, as, nir_imm_int(b, 0), nir_imm_int(b, 0xff),
                     nir_imm_vec3(b, 0, 0, -1), nir_imm_float(b, 0),
                     nir_imm_vec3(b, 0, 0, 1), nir_imm_float(b, 10));
}

/* A proceed loop that confirms triangles, generates AABB hits and, on the
 * last pass, terminates; then every committed and candidate value. */
static nir_def *
use(nir_builder *b, nir_def *rq)
{
   nir_push_loop(b);
   {
      nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, rq)));
      nir_def *type = nir_rq_load(b, 1, 32, rq, .ray_query_value =
                                  nir_ray_query_value_intersection_type,
                                  .committed = false);
      nir_push_if(b, nir_ieq_imm(b, type, 0));
      nir_rq_confirm_intersection(b, rq);
      nir_push_else(b, NULL);
      nir_rq_generate_intersection(b, rq, nir_imm_float(b, 1));
      nir_pop_if(b, NULL);
      nir_rq_terminate(b, rq);
   }
   nir_pop_loop(b, NULL);

   nir_def *sum = nir_imm_int(b, 0);
   for (unsigned committed = 0; committed < 2; ++committed) {
      for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
         unsigned n = value_components(values[i]);
         bool boolean = values[i] == nir_ray_query_value_intersection_front_face;
         nir_def *v = nir_rq_load(b, n, boolean ? 1 : 32, rq,
                                  .ray_query_value = values[i],
                                  .committed = committed, .column = 1);
         if (boolean)
            v = nir_b2i32(b, v);
         for (unsigned c = 0; c < n; ++c)
            sum = nir_iadd(b, sum, nir_channel(b, v, c));
      }
   }
   nir_def *aabb_opaque = nir_rq_load(b, 1, 1, rq, .ray_query_value =
                                      nir_ray_query_value_intersection_candidate_aabb_opaque);
   return nir_iadd(b, sum, nir_b2i32(b, aabb_opaque));
}

static unsigned
count_queries(nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_temp_variable(var, nir_shader_get_entrypoint(nir))
      n += var->data.ray_query;
   return n;
}

static bool
check(bool overlapping, const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                                  "M5 ray query");
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *a = new_query(&b, "a"), *q2 = new_query(&b, "b");
   nir_def *sum;
   init(&b, a, as);
   if (overlapping) {
      /* b is initialized while a is still live: each keeps its state. */
      init(&b, q2, as);
      sum = nir_iadd(&b, use(&b, a), use(&b, q2));
   } else {
      sum = use(&b, a);
      init(&b, q2, as);
      sum = nir_iadd(&b, sum, use(&b, q2));
   }
   nir_store_global(&b, sum, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
   nir_validate_shader(b.shader, "built");

   NIR_PASS(_, b.shader, nir_opt_ray_queries);
   NIR_PASS(_, b.shader, nir_opt_ray_query_ranges);
   CHECK(count_queries(b.shader) == (overlapping ? 2 : 1));

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_lower_m5_ray_queries, hw);
   CHECK(progress);
   nir_validate_shader(b.shader, "lowered");

   unsigned loads = 0, stores = 0, intersect = 0, cont = 0, enter = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         CHECK(!nir_intrinsic_is_ray_query(intr->intrinsic));
         CHECK(intr->intrinsic != nir_intrinsic_load_scratch &&
               intr->intrinsic != nir_intrinsic_store_scratch);
         if (intr->intrinsic == nir_intrinsic_load_global) {
            CHECK(nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE);
            ++loads;
         }
         if (intr->intrinsic == nir_intrinsic_store_global)
            ++stores;
         if (intr->intrinsic == nir_intrinsic_intersect_ray_agx)
            ++intersect;
         if (intr->intrinsic == nir_intrinsic_continue_ray_agx)
            ++cont;
         if (intr->intrinsic == nir_intrinsic_enter_query_agx)
            ++enter;
      }
   }
   CHECK(loads > 0);
   /* Only the shader's own store: traversal never writes memory. */
   CHECK(stores == 1);
   CHECK(count_queries(b.shader) == 0);
   if (hw) {
      CHECK(enter == 1);
      CHECK(intersect > 0);
      CHECK(cont > 0);
   } else {
      CHECK(enter == 0);
      CHECK(intersect == 0);
      CHECK(cont == 0);
   }

   /* The M5 backend takes the traversal with the compute key the driver
    * uses. hk_lower_nir() clears the query count after lowering, as here. */
   b.shader->info.ray_queries = 0;
   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17S, .encoding = AGX_ISA_ENCODING_AGX3C},
      .reserved_preamble = hw ? 40 : 0,
      .agx3_native_cprog = true,
      .has_scratch = true,
      .max_scratch_B = 1u << 16,
   };
   struct agx_shader_part out = {0};
   if (!agx_compile_shader_nir(b.shader, &key, &out)) {
      const char *why = agx_last_compile_refusal();
      fprintf(stderr, "M5 backend refused: %s\n", why ? why : "(no reason)");
      return false;
   }
   printf("%s (%s) queries: %u bytes, %u registers, %u bytes scratch\n",
          overlapping ? "overlapping" : "sequential", hw ? "hw" : "sw",
          out.info.binary_size, out.info.nr_gprs, out.info.scratch_size);
   free(out.binary);
   ralloc_free(b.shader);
   return true;
}

static bool
def_depends_on_owner_phi(nir_def *def, unsigned depth)
{
   if (!def || depth > 16)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      bool has_zero = false, has_qid = false;
      nir_foreach_phi_src(src, phi) {
         if (nir_src_is_const(src->src)) {
            uint64_t v = nir_src_as_uint(src->src);
            if (v == 0)
               has_zero = true;
            else if (v == 1 || v == 2)
               has_qid = true;
         }
      }
      if (has_zero && has_qid)
         return true;
      nir_foreach_phi_src(src, phi) {
         if (def_depends_on_owner_phi(src->src.ssa, depth + 1))
            return true;
      }
      return false;
   }
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (def_depends_on_owner_phi(alu->src[i].src.ssa, depth + 1))
            return true;
      }
   }
   return false;
}

/* Verify that when a second ray query launches while a first query may still
 * own the per-invocation hardware slot (returned true from proceed), the
 * second query's intersect_ray_agx is guarded by the m5_hw_owner state phi
 * (0 vs non-zero query ID), whereas the first query is not. */
static bool
check_owner_guard(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "M5 owner guard");
   nir_def *as = nir_load_global_constant(&b, 1, 64,
                                          nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q1 = new_query(&b, "q1"), *q2 = new_query(&b, "q2");
   init(&b, q1, as);
   nir_def *p1 = nir_rq_proceed(&b, 1, q1);
   nir_push_if(&b, p1);
   {
      init(&b, q2, as);
      nir_def *p2 = nir_rq_proceed(&b, 1, q2);
      nir_rq_terminate(&b, q1);
      nir_def *t1 = nir_rq_load(&b, 1, 32, q1, .ray_query_value = nir_ray_query_value_intersection_type, .committed = true);
      nir_store_global(&b, nir_iadd(&b, nir_b2i32(&b, p2), t1),
                       nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
   }
   nir_pop_if(&b, NULL);
   nir_validate_shader(b.shader, "owner-guard built");

   NIR_PASS(_, b.shader, nir_opt_ray_queries);
   NIR_PASS(_, b.shader, nir_opt_ray_query_ranges);
   CHECK(count_queries(b.shader) == 2);

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_lower_m5_ray_queries, hw);
   CHECK(progress);
   nir_validate_shader(b.shader, "owner-guard lowered");

   unsigned seen = 0;
   bool first_guarded = false, second_guarded = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_intersect_ray_agx)
            continue;
         nir_cf_node *parent = block->cf_node.parent;
         CHECK(parent && parent->type == nir_cf_node_if);
         nir_if *nif = nir_cf_node_as_if(parent);
         bool guarded = def_depends_on_owner_phi(nif->condition.ssa, 0);
         if (seen == 0)
            first_guarded = guarded;
         else if (seen == 1)
            second_guarded = guarded;
         ++seen;
      }
   }
   CHECK(seen == 2);
   CHECK(!first_guarded);
   CHECK(second_guarded);
   ralloc_free(b.shader);
   printf("owner guard: ok\n");
   return true;
}

/* Verify that when two ray queries have disjoint active HW traversal intervals
 * but overlapping committed-hit lifetimes (q1 committed hit is read after q2
 * finishes tracing), coalescing keeps both variables separate yet HW lowering
 * avoids SW fallback (zero scratch, no hw_owner guard, eager_launch enabled). */
static void proceed_all(nir_builder *b, nir_def *rq);

static bool
check_disjoint_hw_traversal(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "M5 disjoint HW traversal");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64,
                                          nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q1 = new_query(&b, "q1"), *q2 = new_query(&b, "q2");
   init(&b, q1, as);
   proceed_all(&b, q1);
   init(&b, q2, as);
   proceed_all(&b, q2);
   nir_def *t1 = nir_rq_load(&b, 1, 32, q1,
                             .ray_query_value = nir_ray_query_value_intersection_t,
                             .committed = true);
   nir_def *t2 = nir_rq_load(&b, 1, 32, q2,
                             .ray_query_value = nir_ray_query_value_intersection_t,
                             .committed = true);
   nir_store_global(&b, nir_fadd(&b, t1, t2),
                    nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
   nir_validate_shader(b.shader, "disjoint-hw built");

   NIR_PASS(_, b.shader, nir_opt_ray_queries);
   NIR_PASS(_, b.shader, nir_opt_ray_query_ranges);
   CHECK(count_queries(b.shader) == 2);

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_lower_m5_ray_queries, hw);
   CHECK(progress);
   nir_validate_shader(b.shader, "disjoint-hw lowered");

   unsigned intersect_cnt = 0, scratch_ops = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_intersect_ray_agx) {
            nir_cf_node *parent = block->cf_node.parent;
            CHECK(parent && parent->type == nir_cf_node_if);
            nir_if *nif = nir_cf_node_as_if(parent);
            CHECK(!def_depends_on_owner_phi(nif->condition.ssa, 0));
            ++intersect_cnt;
         } else if (intr->intrinsic == nir_intrinsic_load_scratch ||
                    intr->intrinsic == nir_intrinsic_store_scratch) {
            ++scratch_ops;
         }
      }
   }
   CHECK(intersect_cnt == 2);
   CHECK(scratch_ops == 0);

   b.shader->info.ray_queries = 0;
   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17S, .encoding = AGX_ISA_ENCODING_AGX3C},
      .reserved_preamble = 40,
      .agx3_native_cprog = true,
      .has_scratch = true,
      .max_scratch_B = 1u << 16,
   };
   struct agx_shader_part out = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &out));
   CHECK(out.info.scratch_size == 0);
   printf("disjoint hw traversal: %u bytes, %u regs, %u scratch\n",
          out.info.binary_size, out.info.nr_gprs, out.info.scratch_size);
   free(out.binary);
   ralloc_free(b.shader);
   return true;
}

static bool
check_callback_chip(const char *name, enum agx_chip chip, nir_shader *nir)
{
   CHECK(nir != NULL);
   nir_validate_shader(nir, name);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dce);
   agx_preprocess_nir(nir);

   struct agx_shader_key key = {
      .dev = {.chip = chip, .encoding = AGX_ISA_ENCODING_AGX3C},
      .no_preamble = true,
   };
   struct agx_shader_part part = {0};
   if (!agx_compile_shader_nir(nir, &key, &part)) {
      const char *why = agx_last_compile_refusal();
      fprintf(stderr, "M5 callback %s compile failed: %s\n", name,
              why ? why : "(no reason)");
      ralloc_free(nir);
      return false;
   }
   CHECK(part.info.main_size > 0);
   CHECK(part.info.main_offset + part.info.main_size <= part.info.binary_size);
   /* Callbacks upload only main code; any compiler rodata would be lost. */
   CHECK(part.info.rodata.size_16 == 0);

   const struct agx3_g17p_graphics_program_desc desc = {
      .program_va = 0x100000,
      .shader_va = 0x101000,
      .shader_binary_size = part.info.main_size,
      .nr_gprs = part.info.nr_gprs,
      .compiler_d_valid = part.info.agx3_staging_known,
      .compiler_d = part.info.agx3_staging_halfs * 2,
      .usc_clusters = 1,
   };
   struct agx3_g17p_graphics_program program;
   CHECK(agx3_g17g_compute_program_generate(chip, &desc, &program));
   CHECK(program.length > 0);
   const unsigned threads =
      agx_occupancy_for_register_count(part.info.nr_gprs).max_threads;
   printf("callback %s (%s): %u bytes, %u registers (t%u), scratch=%u, "
          "spills=%u, %u entry bytes\n",
          name, chip == AGX_CHIP_G17C ? "g17c" : "g17s",
          part.info.main_size, part.info.nr_gprs, threads,
          part.info.scratch_size, part.info.ra_spill_ops, program.length);
   if (!strcmp(name, "tri")) {
      CHECK(part.info.nr_gprs <= 104);
      CHECK(threads == 1024);
      CHECK(part.info.scratch_size == 0);
      CHECK(part.info.ra_spill_ops == 0);
   }
   free(part.binary);
   ralloc_free(nir);
   return true;
}

static bool
check_callback(const char *name, nir_shader *nir)
{
   return check_callback_chip(name, AGX_CHIP_G17S, nir);
}

static bool
check_coalesced_opaque(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_coalesced");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q1 = new_query(&b, "q1");
   nir_def *q2 = new_query(&b, "q2");

   init(&b, q1, as);
   nir_loop *l1 = nir_push_loop(&b);
   nir_push_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q1)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, l1);
   nir_def *t1 = nir_rq_load(&b, 1, 32, q1, .committed = true,
                             .ray_query_value = nir_ray_query_value_intersection_t);

   init(&b, q2, as);
   nir_loop *l2 = nir_push_loop(&b);
   nir_push_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q2)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, l2);
   nir_def *t2 = nir_rq_load(&b, 1, 32, q2, .committed = true,
                             .ray_query_value = nir_ray_query_value_intersection_t);

   nir_store_global(&b, nir_fadd(&b, t1, t2), nir_imm_int64(&b, 0x200000000ull),
                    .align_mul = 4);
   nir_validate_shader(b.shader, "built coalesced");

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after coalesced opaque m5 ray query lowering");

   /* Disjoint opaque queries coalesce to a single query: no hw_owner variable,
    * no SW traversal stack variable. */
   nir_foreach_variable_with_modes(var, b.shader, nir_var_shader_temp) {
      CHECK(strcmp(var->name, "m5_hw_owner") != 0);
      CHECK(!strstr(var->name, "_stack"));
   }

   b.shader->info.ray_queries = 0;
   agx_preprocess_nir(b.shader);

   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17S, .encoding = AGX_ISA_ENCODING_AGX3C},
      .reserved_preamble = 40,
      .agx3_native_cprog = true,
      .has_scratch = true,
      .max_scratch_B = 1u << 16,
   };
   struct agx_shader_part part = {0};
   if (!agx_compile_shader_nir(b.shader, &key, &part)) {
      fprintf(stderr, "coalesced compile refused: %s\n", agx_last_compile_refusal());
      return false;
   }
   printf("coalesced opaque (hw): %u bytes, %u registers, %u bytes scratch\n",
          part.info.binary_size, part.info.nr_gprs, part.info.scratch_size);
   CHECK(part.info.scratch_size == 0);
   free(part.binary);
   ralloc_free(b.shader);
   return true;
}

static void
proceed_all(nir_builder *b, nir_def *rq)
{
   nir_loop *loop = nir_push_loop(b);
   nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, rq)));
   nir_pop_loop(b, loop);
}

static void
store_committed_t(nir_builder *b, nir_def *rq, unsigned slot)
{
   nir_def *t = nir_rq_load(b, 1, 32, rq, .committed = true,
                            .ray_query_value = nir_ray_query_value_intersection_t);
   nir_store_global(b, t, nir_imm_int64(b, 0x200000000ull + 4 * slot),
                    .align_mul = 4);
}

static nir_def *
opaque_condition(nir_builder *b, unsigned slot)
{
   return nir_ine_imm(b, nir_load_global(b, 1, 32,
                                         nir_imm_int64(b, 0x300000000ull + 4 * slot),
                                         .align_mul = 4), 0);
}

/* Two scalar queries around a loop: they share a state only when no value of
 * one can be read after the other's initialize, back edge included. */
static bool
check_loop_liveness(const struct hk_m5_rt_hw_config *hw, unsigned which)
{
   static const char *const names[] = {
      "live across loop", "live across back edge", "disjoint in loop",
      "read after second initialize",
   };
   const bool hw_overlap = which == 0 || which == 1;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_loop_liveness");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q1 = new_query(&b, "q1");
   nir_def *q2 = new_query(&b, "q2");

   if (which == 0)
      init(&b, q1, as);
   if (which == 1)
      init(&b, q2, as);
   nir_loop *loop = nir_push_loop(&b);
   {
      nir_break_if(&b, opaque_condition(&b, 0));
      switch (which) {
      case 0:
         init(&b, q2, as);
         proceed_all(&b, q2);
         store_committed_t(&b, q2, 0);
         break;
      case 1:
         proceed_all(&b, q2);
         store_committed_t(&b, q2, 0);
         init(&b, q2, as);
         init(&b, q1, as);
         proceed_all(&b, q1);
         store_committed_t(&b, q1, 1);
         break;
      case 2:
         init(&b, q1, as);
         proceed_all(&b, q1);
         store_committed_t(&b, q1, 0);
         init(&b, q2, as);
         proceed_all(&b, q2);
         store_committed_t(&b, q2, 1);
         break;
      case 3:
         init(&b, q1, as);
         proceed_all(&b, q1);
         init(&b, q2, as);
         proceed_all(&b, q2);
         store_committed_t(&b, q2, 1);
         store_committed_t(&b, q1, 0);
         break;
      }
   }
   nir_pop_loop(&b, loop);
   if (which == 0) {
      proceed_all(&b, q1);
      store_committed_t(&b, q1, 1);
   }

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after loop liveness lowering");
   unsigned launches = 0, stacks = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_intersect_ray_agx)
            ++launches;
      }
   }
   nir_foreach_function_temp_variable(var, nir_shader_get_entrypoint(b.shader))
      stacks += var->name && strstr(var->name, "_stack") != NULL;
   CHECK(launches == 2);
   if (stacks != (hw_overlap ? 2u : 0u)) {
      fprintf(stderr, "%s: %u software stacks\n", names[which], stacks);
      return false;
   }
   ralloc_free(b.shader);
   return true;
}

/* The internal culling flags reach the hardware only when no candidate can be
 * seen, and rayQueryGetRayFlagsEXT never returns them. */
static bool
check_candidate_elision(const struct hk_m5_rt_hw_config *hw, unsigned which)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_candidate_elision");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q = new_query(&b, "q");
   init(&b, q, as);
   nir_loop *loop = nir_push_loop(&b);
   {
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q)));
      if (which == 1)
         nir_rq_confirm_intersection(&b, q);
      if (which == 2)
         nir_rq_generate_intersection(&b, q, nir_imm_float(&b, 1));
      if (which == 3)
         nir_store_global(&b, nir_imm_int(&b, 1), nir_imm_int64(&b, 0x400000000ull),
                          .align_mul = 4);
   }
   nir_pop_loop(&b, loop);
   if (which == 4)
      nir_store_global(&b, nir_b2i32(&b, nir_rq_proceed(&b, 1, q)),
                       nir_imm_int64(&b, 0x400000000ull), .align_mul = 4);
   nir_def *flags = nir_rq_load(&b, 1, 32, q, .committed = true,
                                .ray_query_value = nir_ray_query_value_flags);
   nir_store_global(&b, flags, nir_imm_int64(&b, 0x500000000ull), .align_mul = 4);
   store_committed_t(&b, q, 0);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after candidate elision lowering");
   unsigned headers = 0, culled = 0, flag_stores = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
             nir_src_num_components(intr->src[0]) == 4) {
            nir_scalar f = nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4);
            f = nir_scalar_chase_movs(f);
            if (nir_scalar_is_const(f) && nir_scalar_as_uint(f) == 0x280)
               ++culled;
            ++headers;
         }
         if (intr->intrinsic == nir_intrinsic_store_global &&
             nir_src_is_const(intr->src[1]) &&
             nir_src_as_uint(intr->src[1]) == 0x500000000ull) {
            CHECK(nir_src_is_const(intr->src[0]) && nir_src_as_uint(intr->src[0]) == 0);
            ++flag_stores;
         }
      }
   }
   CHECK(headers > 0);
   CHECK(flag_stores == 1);
   CHECK(culled == (which == 0 ? 1 : 0));
   ralloc_free(b.shader);
   return true;
}

/* Verify subnormal direction rescaling, triangle-only SkipAABBs elision, and
 * zero-length direction handling for AABB-capable queries. */
static bool
check_direction_and_aabb_specialization(const struct hk_m5_rt_hw_config *hw,
                                        bool tri_only)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      tri_only ? "m5_rq_tri_only" : "m5_rq_zero_dir_aabb");
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *dir = nir_load_global(&b, 3, 32, nir_imm_int64(&b, 0x180000000ull),
                                  .align_mul = 4);
   nir_def *q = new_query(&b, "q");
   nir_rq_initialize(&b, q, as, nir_imm_int(&b, 0), nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f), nir_imm_float(&b, 0.0f),
                     dir, nir_imm_float(&b, 100.0f));
   nir_loop *loop = nir_push_loop(&b);
   {
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q)));
      if (tri_only) {
         nir_def *ctype = nir_rq_load(&b, 1, 32, q, .committed = false,
                                      .ray_query_value = nir_ray_query_value_intersection_type);
         nir_push_if(&b, nir_ieq_imm(&b, ctype, 0));
         nir_rq_confirm_intersection(&b, q);
         nir_pop_if(&b, NULL);
      } else {
         nir_rq_generate_intersection(&b, q, nir_imm_float(&b, 1.0f));
      }
   }
   nir_pop_loop(&b, loop);
   store_committed_t(&b, q, 0);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after direction/aabb specialization");

   bool saw_subnormal_thresh = false;
   bool saw_subnormal_scale = false;
   bool saw_skip_aabb_only = false;
   bool saw_skip_tri_zero = false;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_ult) {
               for (unsigned i = 0; i < 2; ++i) {
                  if (nir_src_num_components(alu->src[i].src) == 1 &&
                      nir_src_is_const(alu->src[i].src) &&
                      nir_src_as_uint(alu->src[i].src) == 0x00800000u)
                     saw_subnormal_thresh = true;
               }
            }
            if (alu->op == nir_op_fmul) {
               for (unsigned i = 0; i < 2; ++i) {
                  if (nir_src_num_components(alu->src[i].src) == 1 &&
                      nir_src_bit_size(alu->src[i].src) == 32 &&
                      nir_src_is_const(alu->src[i].src) &&
                      nir_src_as_float(alu->src[i].src) == 18446744073709551616.0f)
                     saw_subnormal_scale = true;
               }
            }
            if (alu->op == nir_op_bcsel) {
               for (unsigned i = 1; i <= 2; ++i) {
                  if (nir_src_num_components(alu->src[i].src) == 1 &&
                      nir_src_bit_size(alu->src[i].src) == 32 &&
                      nir_src_is_const(alu->src[i].src) &&
                      nir_src_as_uint(alu->src[i].src) == 0x100u)
                     saw_skip_tri_zero = true;
               }
            }
         }
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
                nir_src_num_components(intr->src[0]) == 4) {
               nir_scalar f = nir_scalar_chase_movs(
                  nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4));
               if (nir_scalar_is_const(f) && nir_scalar_as_uint(f) == 0x200u)
                  saw_skip_aabb_only = true;
            }
         }
      }
   }
   CHECK(saw_subnormal_thresh);
   CHECK(saw_subnormal_scale);
   CHECK(saw_skip_aabb_only == tri_only);
   CHECK(saw_skip_tri_zero == !tri_only);
   ralloc_free(b.shader);
   return true;
}

/* Verify triangle-only SkipAABBs + cand_in_scs recognition for early-continue
 * proceed loops (`if (cand_type != TRIANGLE) continue; ...`), loop-carried
 * phis, and pure instructions (e.g. phi load_const) before `break` in the
 * proceed-exit block:
 *   mode 0: early-continue `cand_type != 0` with loop-carried hit counter +
 *           exit-block phi constant (`opaque_hit` pattern)
 *   mode 1: early-continue `cand_type == 1` (AABB) with loop-carried hit counter
 *   mode 2: empty-else `cand_type == 0` with loop-carried hit counter
 *   mode 3 (negative): loop-carried counter incremented BEFORE `continue`
 *   mode 4 (negative): global store inside the AABB `continue` arm */
static bool
check_triangle_only_early_continue(const struct hk_m5_rt_hw_config *hw,
                                   unsigned mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_tri_early_continue");
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q = new_query(&b, "q");
   nir_variable *hits_var = nir_local_variable_create(b.impl, glsl_uint_type(), "hits");
   nir_variable *opaque_var = nir_local_variable_create(b.impl, glsl_bool_type(), "opaque");
   nir_store_var(&b, hits_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, opaque_var, nir_imm_false(&b), 1);

   nir_rq_initialize(&b, q, as, nir_imm_int(&b, 0), nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f), nir_imm_float(&b, 0.01f),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f), nir_imm_float(&b, 100.0f));

   nir_loop *loop = nir_push_loop(&b);
   if (mode != 2)
      nir_loop_add_continue_construct(loop);
   {
      nir_push_if(&b, nir_rq_proceed(&b, 1, q));
      {
         if (mode == 3) {
            nir_store_var(&b, hits_var,
                          nir_iadd_imm(&b, nir_load_var(&b, hits_var), 1), 1);
         }
         nir_def *ctype = nir_rq_load(&b, 1, 32, q, .committed = false,
                                      .ray_query_value = nir_ray_query_value_intersection_type);
         if (mode == 2) {
            nir_push_if(&b, nir_ieq_imm(&b, ctype, 0));
            {
               nir_def *t = nir_rq_load(&b, 1, 32, q, .committed = false,
                                        .ray_query_value = nir_ray_query_value_intersection_t);
               nir_store_var(&b, hits_var,
                             nir_iadd_imm(&b, nir_load_var(&b, hits_var), 1), 1);
               nir_store_global(&b, t, nir_imm_int64(&b, 0x200000010ull), .align_mul = 4);
               nir_rq_confirm_intersection(&b, q);
            }
            nir_pop_if(&b, NULL);
         } else {
            nir_def *is_aabb = (mode == 1) ? nir_ieq_imm(&b, ctype, 1)
                                           : nir_ine_imm(&b, ctype, 0);
            nir_push_if(&b, is_aabb);
            {
               if (mode == 4) {
                  nir_store_global(&b, nir_imm_int(&b, 1),
                                   nir_imm_int64(&b, 0x200000020ull), .align_mul = 4);
               }
               nir_jump(&b, nir_jump_continue);
            }
            nir_pop_if(&b, NULL);

            nir_def *t = nir_rq_load(&b, 1, 32, q, .committed = false,
                                     .ray_query_value = nir_ray_query_value_intersection_t);
            nir_store_var(&b, hits_var,
                          nir_iadd_imm(&b, nir_load_var(&b, hits_var), 1), 1);
            nir_store_global(&b, t, nir_imm_int64(&b, 0x200000010ull), .align_mul = 4);
            nir_rq_confirm_intersection(&b, q);
            if (mode == 0) {
               nir_push_if(&b, nir_flt_imm(&b, t, 5.0f));
               {
                  nir_store_var(&b, opaque_var, nir_imm_true(&b), 1);
                  nir_rq_terminate(&b, q);
                  nir_jump(&b, nir_jump_break);
               }
               nir_pop_if(&b, NULL);
            }
         }
      }
      nir_push_else(&b, NULL);
      {
         /* Mirrors spirv_to_nir placing a constant for the post-loop phi
          * right before `break` in the proceed-exit block. */
         nir_store_var(&b, opaque_var, nir_imm_false(&b), 1);
         nir_jump(&b, nir_jump_break);
      }
      nir_pop_if(&b, NULL);
   }
   if (mode != 2)
      nir_push_continue(&b, loop);
   nir_pop_loop(&b, loop);

   nir_def *res = nir_bcsel(&b, nir_load_var(&b, opaque_var),
                            nir_imm_int(&b, 0), nir_load_var(&b, hits_var));
   nir_store_global(&b, res, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   /* Match spirv_to_nir's continue-construct lowering + SSA conversion. */
   NIR_PASS(_, b.shader, nir_lower_continue_constructs);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "before early-continue lowering");

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   nir_validate_shader(b.shader, "after early-continue lowering");

   bool saw_skip_aabb = false;
   unsigned full_cand_loads = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
             nir_src_num_components(intr->src[0]) == 4) {
            nir_scalar f = nir_scalar_chase_movs(
               nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4));
            if (nir_scalar_is_const(f) &&
                (nir_scalar_as_uint(f) & SpvRayFlagsSkipAABBsKHRMask))
               saw_skip_aabb = true;
         }
         if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
             intr->def.num_components == 4 &&
             !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
            full_cand_loads++;
         }
      }
   }

   const bool expect_tri_only = (mode <= 2);
   CHECK(saw_skip_aabb == expect_tri_only);
   if (expect_tri_only)
      CHECK(full_cand_loads == 0);
   else
      CHECK(full_cand_loads > 0);
   ralloc_free(b.shader);
   return true;
}

/* A loop that does anything for an AABB candidate keeps AABBs enabled. */
static bool
check_aabb_side_effect(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_aabb_side_effect");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q = new_query(&b, "q");
   init(&b, q, as);
   nir_loop *loop = nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q)));
   nir_def *ctype = nir_rq_load(&b, 1, 32, q, .committed = false,
                                .ray_query_value = nir_ray_query_value_intersection_type);
   nir_push_if(&b, nir_ieq_imm(&b, ctype, 0));
   nir_rq_confirm_intersection(&b, q);
   nir_push_else(&b, NULL);
   nir_store_global(&b, nir_imm_int(&b, 1), nir_imm_int64(&b, 0x400000000ull),
                    .align_mul = 4);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);
   store_committed_t(&b, q, 0);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after aabb side effect lowering");
   unsigned headers = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_scs_indexed_agx ||
             nir_src_num_components(intr->src[0]) != 4)
            continue;
         nir_scalar f = nir_scalar_chase_movs(
            nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4));
         CHECK(!nir_scalar_is_const(f) || !(nir_scalar_as_uint(f) & 0x200u));
         ++headers;
      }
   }
   CHECK(headers > 0);
   ralloc_free(b.shader);
   return true;
}

/* The launch sits at rayQueryInitializeEXT (outside the proceed loop) only
 * when every initialize is directly followed by a proceed of the same query. */
static bool
check_eager_launch(const struct hk_m5_rt_hw_config *hw, unsigned which)
{
   static const char *const names[] = {
      "initialize then loop", "terminate first", "store first",
      "proceed under a condition", "second initialize on the back edge",
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_eager");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q = new_query(&b, "q");
   init(&b, q, as);
   if (which == 1)
      nir_rq_terminate(&b, q);
   if (which == 2)
      nir_store_global(&b, nir_imm_int(&b, 1), nir_imm_int64(&b, 0x400000000ull),
                       .align_mul = 4);
   if (which == 3)
      nir_push_if(&b, opaque_condition(&b, 0));
   nir_loop *loop = nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q)));
   if (which == 4)
      init(&b, q, as);
   nir_pop_loop(&b, loop);
   if (which == 3)
      nir_pop_if(&b, NULL);
   store_committed_t(&b, q, 0);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after eager launch lowering");
   unsigned launches = 0, in_loop = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_intersect_ray_agx)
            continue;
         ++launches;
         for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
            if (n->type == nir_cf_node_loop) {
               ++in_loop;
               break;
            }
         }
      }
   }
   CHECK(launches == 1);
   if (in_loop != (which != 0)) {
      fprintf(stderr, "%s: launch %s the loop\n", names[which],
              in_loop ? "inside" : "outside");
      return false;
   }
   ralloc_free(b.shader);
   return true;
}

/* A forced suspend makes the resume write closest.t back as the ray maximum,
 * so an opaque-only query that reads any field of the committed hit must load
 * the committed t at the launch and at every resume. */
static bool
check_resume_keeps_committed_t(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_resume_t");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q = new_query(&b, "q");
   init(&b, q, as);
   proceed_all(&b, q);
   nir_def *geom = nir_rq_load(&b, 1, 32, q, .committed = true,
                               .ray_query_value = nir_ray_query_value_intersection_geometry_index);
   nir_store_global(&b, geom, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after resume committed t lowering");

   unsigned t_loads = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_scs_indexed_agx ||
             intr->def.num_components != 1)
            continue;
         nir_scalar addr = nir_scalar_chase_movs(nir_get_scalar(intr->src[0].ssa, 0));
         if (nir_scalar_is_alu(addr) && nir_scalar_alu_op(addr) == nir_op_iadd) {
            nir_scalar off = nir_scalar_chase_alu_src(addr, 1);
            t_loads += nir_scalar_is_const(off) &&
                       nir_scalar_as_uint(off) == HK_M5_RT_S10_COMMITTED_B;
         }
      }
   }
   CHECK(t_loads == 2);
   ralloc_free(b.shader);
   return true;
}

/* Verify per-site usage specialization across coalesced queries: when an
 * opaque-only query coalesces with a candidate-observing query, the opaque
 * site still emits CullNoOpaque|SkipAABBs (0x280) and skips committed c1. */
static bool
check_coalesced_per_site(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_coalesced_per_site");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64, nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q_full = new_query(&b, "q_full");
   nir_def *q_opaque = new_query(&b, "q_opaque");

   init(&b, q_full, as);
   nir_loop *l1 = nir_push_loop(&b);
   {
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q_full)));
      nir_def *ctype = nir_rq_load(&b, 1, 32, q_full, .committed = false,
                                   .ray_query_value = nir_ray_query_value_intersection_type);
      nir_push_if(&b, nir_ieq_imm(&b, ctype, 0));
      nir_rq_confirm_intersection(&b, q_full);
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, l1);
   nir_def *geom = nir_rq_load(&b, 1, 32, q_full, .committed = true,
                               .ray_query_value = nir_ray_query_value_intersection_geometry_index);
   nir_store_global(&b, geom, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   init(&b, q_opaque, as);
   proceed_all(&b, q_opaque);
   nir_def *otype = nir_rq_load(&b, 1, 32, q_opaque, .committed = true,
                                .ray_query_value = nir_ray_query_value_intersection_type);
   nir_store_global(&b, otype, nir_imm_int64(&b, 0x200000004ull), .align_mul = 4);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after coalesced per-site lowering");

   unsigned saw_tri_only_hdr = 0, saw_opaque_hdr = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
             nir_src_num_components(intr->src[0]) == 4) {
            nir_scalar f = nir_scalar_chase_movs(
               nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4));
            if (nir_scalar_is_const(f)) {
               if (nir_scalar_as_uint(f) == 0x200u)
                  ++saw_tri_only_hdr;
               else if (nir_scalar_as_uint(f) == 0x280u)
                  ++saw_opaque_hdr;
            }
         }
      }
   }
   CHECK(saw_tri_only_hdr == 1);
   CHECK(saw_opaque_hdr == 1);
   ralloc_free(b.shader);
   return true;
}

static bool
check_workgroup_clique_fallback_case(const struct hk_m5_rt_hw_config *hw,
                                     uint16_t wg_x, uint16_t wg_y, uint16_t wg_z,
                                     bool variable, bool expect_hw)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "m5_rq_wg");
   b.shader->info.workgroup_size[0] = wg_x;
   b.shader->info.workgroup_size[1] = wg_y;
   b.shader->info.workgroup_size[2] = wg_z;
   b.shader->info.workgroup_size_variable = variable;

   nir_def *as = nir_imm_int64(&b, 0x100000);
   nir_def *rq = new_query(&b, "q");
   init(&b, rq, as);
   nir_def *res = use(&b, rq);
   nir_store_global(&b, res, nir_imm_int64(&b, 0x200000), .write_mask = 1);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after hk_nir_lower_m5_ray_queries wg check");

   unsigned enter_count = 0, intersect_count = 0, rq_left = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_enter_query_agx)
            ++enter_count;
         else if (op == nir_intrinsic_intersect_ray_agx)
            ++intersect_count;
         else if (op == nir_intrinsic_rq_initialize ||
                  op == nir_intrinsic_rq_proceed ||
                  op == nir_intrinsic_rq_load ||
                  op == nir_intrinsic_rq_confirm_intersection ||
                  op == nir_intrinsic_rq_generate_intersection ||
                  op == nir_intrinsic_rq_terminate)
            ++rq_left;
      }
   }
   CHECK(rq_left == 0);
   if (expect_hw) {
      CHECK(enter_count > 0);
      CHECK(intersect_count > 0);
   } else {
      CHECK(enter_count == 0);
      CHECK(intersect_count == 0);
   }
   ralloc_free(b.shader);
   return true;
}

static bool
check_workgroup_clique_fallback(const struct hk_m5_rt_hw_config *hw)
{
   const uint16_t max_threads = (uint16_t)(hw->cliques * 32u);
   return check_workgroup_clique_fallback_case(hw, max_threads, 1, 1, false, true) &&
          check_workgroup_clique_fallback_case(hw, hw->cliques, 32, 1, false, true) &&
          check_workgroup_clique_fallback_case(hw, max_threads + 1, 1, 1, false, false) &&
          check_workgroup_clique_fallback_case(hw, hw->cliques + 1, 32, 1, false, false) &&
          check_workgroup_clique_fallback_case(hw, 28, 32, 1, false, 28u <= hw->cliques) &&
          check_workgroup_clique_fallback_case(hw, 1024, 1, 1, false, 1024u <= max_threads) &&
          check_workgroup_clique_fallback_case(hw, 32, 32, 1, false, 32u <= hw->cliques) &&
          check_workgroup_clique_fallback_case(hw, 32, 1, 1, true, false) &&
          check_workgroup_clique_fallback_case(hw, 0, 0, 0, false, false);
}

/* Re-initializing a ray query inside a bounce loop must overwrite hit-payload
 * fields with undef so previous-iteration payload values do not stay live as
 * loop-carried phis across iterations. */
static bool
check_hit_payload_no_loop_carry(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_undef_loop_carry");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *as = nir_imm_int64(&b, 0x100000000ull);
   nir_def *rq = new_query(&b, "q");
   nir_variable *iter = nir_local_variable_create(b.impl, glsl_uint_type(), "iter");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, iter, nir_imm_int(&b, 0), 0x1);
   nir_store_var(&b, acc, nir_imm_int(&b, 0), 0x1);

   nir_loop *outer = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iter);
      nir_break_if(&b, nir_uge_imm(&b, i, 4));
      nir_store_var(&b, iter, nir_iadd_imm(&b, i, 1), 0x1);

      init(&b, rq, as);
      nir_loop *inner = nir_push_loop(&b);
      {
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
         nir_def *cprim = nir_rq_load(&b, 1, 32, rq, .committed = false,
                                      .ray_query_value = nir_ray_query_value_intersection_primitive_index);
         nir_push_if(&b, nir_ine_imm(&b, cprim, 0));
         nir_rq_confirm_intersection(&b, rq);
         nir_pop_if(&b, NULL);
      }
      nir_pop_loop(&b, inner);

      nir_def *hit = nir_ine_imm(&b,
         nir_rq_load(&b, 1, 32, rq, .committed = true,
                     .ray_query_value = nir_ray_query_value_intersection_type), 0);
      nir_push_if(&b, hit);
      {
         nir_def *prim = nir_rq_load(&b, 1, 32, rq, .committed = true,
                                     .ray_query_value = nir_ray_query_value_intersection_primitive_index);
         nir_def *geom = nir_rq_load(&b, 1, 32, rq, .committed = true,
                                     .ray_query_value = nir_ray_query_value_intersection_geometry_index);
         nir_def *bary = nir_rq_load(&b, 2, 32, rq, .committed = true,
                                     .ray_query_value = nir_ray_query_value_intersection_barycentrics);
         nir_def *sum = nir_iadd(&b, nir_iadd(&b, prim, geom),
                                 nir_f2u32(&b, nir_channel(&b, bary, 0)));
         nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), sum), 0x1);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, outer);

   nir_store_global(&b, nir_load_var(&b, acc), nir_imm_int64(&b, 0x200000000ull),
                    .align_mul = 4);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after hit payload undef lowering");
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_remove_phis(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after ssa/dce on bounce loop");

   /* In the outer loop header, only iter and acc (plus hw_owner) should be
    * loop-carried phis; none of the 6 committed/candidate hit-payload fields
    * (primitive, geometry, barycentrics, frontface, opaque, candidate.t) may
    * survive as loop-carried phis. */
   nir_block *outer_hdr = nir_loop_first_block(outer);
   unsigned hdr_phis = 0;
   nir_foreach_phi(phi, outer_hdr)
      ++hdr_phis;
   CHECK(hdr_phis <= 3);

   ralloc_free(b.shader);
   return true;
}

/* Verify triangle vertex position fetch lowers on both software and hardware
 * paths, pulls committed s10 c1 even when no other c1 field is queried, and
 * compiles cleanly through the M5 backend. */
static bool
check_position_fetch(const struct hk_m5_rt_hw_config *hw, bool candidate)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_rq_position_fetch");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *as = nir_load_global_constant(&b, 1, 64,
                                          nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q = new_query(&b, "q");
   init(&b, q, as);

   nir_variable *acc =
      nir_local_variable_create(b.impl, glsl_vector_type(GLSL_TYPE_FLOAT, 3), "acc");
   nir_store_var(&b, acc, nir_imm_zero(&b, 3, 32), 0x7);

   if (candidate) {
      nir_loop *loop = nir_push_loop(&b);
      {
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q)));
         nir_def *ctype = nir_rq_load(&b, 1, 32, q, .committed = false,
                                      .ray_query_value = nir_ray_query_value_intersection_type);
         nir_push_if(&b, nir_ieq_imm(&b, ctype, 0));
         {
            nir_def *sum = nir_load_var(&b, acc);
            for (unsigned col = 0; col < 3; ++col) {
               nir_def *v = nir_rq_load(
                  &b, 3, 32, q, .committed = false, .column = col,
                  .ray_query_value =
                     nir_ray_query_value_intersection_triangle_vertex_positions);
               sum = nir_fadd(&b, sum, v);
            }
            nir_store_var(&b, acc, sum, 0x7);
            nir_rq_confirm_intersection(&b, q);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_loop(&b, loop);
   } else {
      proceed_all(&b, q);
   }

   nir_def *sum = nir_load_var(&b, acc);
   for (unsigned col = 0; col < 3; ++col) {
      nir_def *v = nir_rq_load(
         &b, 3, 32, q, .committed = true, .column = col,
         .ray_query_value =
            nir_ray_query_value_intersection_triangle_vertex_positions);
      sum = nir_fadd(&b, sum, v);
   }
   nir_store_global(&b, sum, nir_imm_int64(&b, 0x200000000ull),
                    .align_mul = 4, .write_mask = 0x7);
   nir_validate_shader(b.shader, "position fetch built");

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "position fetch lowered");

   unsigned comm_c1_loads = 0, loads = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         CHECK(!nir_intrinsic_is_ray_query(intr->intrinsic));
         if (intr->intrinsic == nir_intrinsic_load_global) {
            CHECK(nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE);
            ++loads;
         }
         if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
             intr->def.num_components == 4) {
            nir_scalar addr =
               nir_scalar_chase_movs(nir_get_scalar(intr->src[0].ssa, 0));
            if (nir_scalar_is_alu(addr) &&
                nir_scalar_alu_op(addr) == nir_op_iadd) {
               nir_scalar off = nir_scalar_chase_alu_src(addr, 1);
               comm_c1_loads += nir_scalar_is_const(off) &&
                                nir_scalar_as_uint(off) == 16u;
            }
         }
      }
   }
   CHECK(loads > 0);
   if (hw)
      CHECK(comm_c1_loads > 0);

   b.shader->info.ray_queries = 0;
   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17S, .encoding = AGX_ISA_ENCODING_AGX3C},
      .reserved_preamble = hw ? 40 : 0,
      .agx3_native_cprog = true,
      .has_scratch = true,
      .max_scratch_B = 1u << 16,
   };
   struct agx_shader_part out = {0};
   if (!agx_compile_shader_nir(b.shader, &key, &out)) {
      const char *why = agx_last_compile_refusal();
      fprintf(stderr, "position fetch M5 backend refused: %s\n",
              why ? why : "(no reason)");
      return false;
   }
   free(out.binary);
   ralloc_free(b.shader);
   return true;
}

static bool
check_shared_sw_array(bool single_proceed)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  single_proceed
                                                     ? "m5_rq_shared_sw_array"
                                                     : "m5_rq_interleaved_sw_array");
   b.shader->info.workgroup_size[0] = 48;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const unsigned count = single_proceed ? 48u : 4u;
   nir_variable *arr = nir_local_variable_create(
      b.impl, glsl_array_type(glsl_uint64_t_type(), count, 0), "rqs");
   arr->data.ray_query = true;
   b.shader->info.ray_queries++;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *idx = nir_umod_imm(&b, gid, count);
   nir_def *as = nir_imm_int64(&b, 0x100000000ull);

   nir_variable *i_var = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, i_var, nir_imm_int(&b, 0), 0x1);
   nir_loop *init_loop = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, i_var);
      nir_break_if(&b, nir_uge_imm(&b, i, count));
      nir_def *q = &nir_build_deref_array(&b, nir_build_deref_var(&b, arr), i)->def;
      init(&b, q, as);
      nir_store_var(&b, i_var, nir_iadd_imm(&b, i, 1), 0x1);
   }
   nir_pop_loop(&b, init_loop);

   nir_def *hit = nir_imm_int(&b, 0);
   if (single_proceed) {
      nir_variable *res = nir_local_variable_create(b.impl, glsl_uint_type(), "res");
      nir_store_var(&b, res, nir_imm_int(&b, 0), 0x1);
      nir_loop *ploop = nir_push_loop(&b);
      {
         nir_def *q = &nir_build_deref_array(&b, nir_build_deref_var(&b, arr), idx)->def;
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q)));
         nir_store_var(&b, res, nir_imm_int(&b, 1), 0x1);
      }
      nir_pop_loop(&b, ploop);
      hit = nir_load_var(&b, res);
   } else {
      nir_def *q0 = &nir_build_deref_array(&b, nir_build_deref_var(&b, arr), idx)->def;
      nir_def *idx2 = nir_umod_imm(&b, nir_iadd_imm(&b, idx, 1), count);
      nir_def *q1 = &nir_build_deref_array(&b, nir_build_deref_var(&b, arr), idx2)->def;
      nir_def *p0 = nir_b2i32(&b, nir_rq_proceed(&b, 1, q0));
      nir_def *p1 = nir_b2i32(&b, nir_rq_proceed(&b, 1, q1));
      hit = nir_iadd(&b, p0, p1);
   }

   nir_store_global(&b, hit, nir_imm_int64(&b, 0x200000000ull),
                    .align_mul = 4, .write_mask = 0x1);
   nir_validate_shader(b.shader, "shared sw array built");

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, NULL));
   nir_validate_shader(b.shader, "shared sw array lowered");

   bool saw_stack = false, saw_2d_stack = false;
   nir_foreach_function_temp_variable(v, b.impl) {
      if (v->name && strstr(v->name, "_stack")) {
         saw_stack = true;
         if (glsl_type_is_array(v->type) &&
             glsl_type_is_array(glsl_get_array_element(v->type)))
            saw_2d_stack = true;
      }
   }
   CHECK(saw_stack);
   if (single_proceed) {
      CHECK(!saw_2d_stack);
      b.shader->info.ray_queries = 0;
      struct agx_shader_key key = {
         .has_scratch = true,
         .max_scratch_B = 4096u,
      };
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      agx_preprocess_nir_for_encoding(b.shader, key.dev.encoding);
      struct agx_shader_part out = {0};
      if (!agx_compile_shader_nir(b.shader, &key, &out)) {
         const char *why = agx_last_compile_refusal();
         fprintf(stderr, "shared sw array G18G compile refused: %s\n",
                 why ? why : "(no reason)");
         return false;
      }
      CHECK(out.info.scratch_size <= 4096u);
      free(out.binary);
   } else {
      CHECK(saw_2d_stack);
   }

   ralloc_free(b.shader);
   return true;
}

static bool
check_g18g_gfx_short_stack(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  "m5_rq_g18g_short_stack");
   nir_variable *rq = nir_local_variable_create(b.impl,
                                                glsl_uint_type(), "rq");
   rq->data.ray_query = 1;
   nir_def *q = &nir_build_deref_var(&b, rq)->def;
   nir_def *as = nir_imm_int64(&b, 0x100000000ull);
   init(&b, q, as);

   nir_variable *res = nir_local_variable_create(b.impl, glsl_float_type(), "res");
   nir_store_var(&b, res, nir_imm_float(&b, 0.0f), 0x1);
   nir_loop *loop = nir_push_loop(&b);
   {
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, q)));
      nir_def *t = nir_rq_load(&b, 1, 32, q, .committed = false,
                               .ray_query_value = nir_ray_query_value_intersection_t);
      nir_store_var(&b, res, t, 0x1);
      nir_rq_confirm_intersection(&b, q);
   }
   nir_pop_loop(&b, loop);
   nir_def *ct = nir_rq_load(&b, 1, 32, q, .committed = true,
                             .ray_query_value = nir_ray_query_value_intersection_t);
   nir_store_global(&b, nir_fadd(&b, nir_load_var(&b, res), ct),
                    nir_imm_int64(&b, 0x200000000ull),
                    .align_mul = 4, .write_mask = 0x1);
   nir_validate_shader(b.shader, "g18g short stack built");

   CHECK(hk_nir_lower_m5_ray_queries_ex(b.shader, NULL, true));
   nir_validate_shader(b.shader, "g18g short stack lowered");

   bool saw_short_stack = false;
   nir_foreach_function_temp_variable(v, b.impl) {
      if (v->name && strstr(v->name, "_stack") &&
          glsl_type_is_array(v->type) && glsl_get_length(v->type) == 8) {
         saw_short_stack = true;
      }
   }
   CHECK(saw_short_stack);

   b.shader->info.ray_queries = 0;
   struct agx_shader_key key = {
      .no_stop = true,
      .has_scratch = false,
      .max_scratch_B = 0,
   };
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   agx_preprocess_nir_for_encoding(b.shader, key.dev.encoding);
   struct agx_shader_part out = {0};
   if (!agx_compile_shader_nir(b.shader, &key, &out)) {
      const char *why = agx_last_compile_refusal();
      fprintf(stderr, "g18g gfx short stack compile refused: %s\n",
              why ? why : "(no reason)");
      ralloc_free(b.shader);
      return false;
   }
   CHECK(out.info.scratch_size == 0);
   free(out.binary);
   ralloc_free(b.shader);
   return true;
}

/* Verify recognition of dxil-spirv rotated do-while ray-query proceed loops:
 *   mode 0: empty rotated loop -> CullNoOpaque | SkipAABBs, 0 cand loads
 *   mode 1: triangle-only rotated loop -> SkipAABBs (no CullNoOpaque)
 *   mode 2: rotated loop with non-empty else branch -> neither flag added
 *   modes 3/4: empty/triangle loop with observable entry -> neither flag added */
static bool
check_unrotate_proceed_loops(const struct hk_m5_rt_hw_config *hw, unsigned mode)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "rq_unrotate");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *q = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
   q->data.ray_query = true;
   nir_def *rq = &nir_build_deref_var(&b, q)->def;
   nir_def *as = nir_imm_int64(&b, 0x100000000ull);
   init(&b, rq, as);

   nir_def *yes = nir_imm_int(&b, 1);
   nir_def *no = nir_imm_int(&b, 0);
   nir_def *p0 = nir_rq_proceed(&b, 1, rq);
   nir_push_if(&b, p0);
   {
      nir_loop *loop = nir_push_loop(&b);
      {
         if (mode == 1 || mode == 2 || mode == 4) {
            nir_def *ct = nir_rq_load(&b, 1, 32, rq, .committed = false,
                                      .ray_query_value = nir_ray_query_value_intersection_type);
            nir_push_if(&b, nir_ieq_imm(&b, ct, 0));
            {
               nir_rq_confirm_intersection(&b, rq);
               nir_rq_terminate(&b, rq);
            }
            nir_pop_if(&b, NULL);
         }
         nir_def *p1 = nir_rq_proceed(&b, 1, rq);
         nir_push_if(&b, p1);
         nir_push_else(&b, NULL);
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
      }
      nir_pop_loop(&b, loop);
   }
   if (mode == 2) {
      nir_push_else(&b, NULL);
      nir_store_global(&b, nir_imm_int(&b, 42), nir_imm_int64(&b, 0x300000000ull),
                       .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   if (mode >= 3) {
      nir_def *entered = nir_if_phi(&b, yes, no);
      nir_store_global(&b, entered, nir_imm_int64(&b, 0x300000000ull),
                       .align_mul = 4);
   }

   nir_def *ht = nir_rq_load(&b, 1, 32, rq, .committed = true,
                             .ray_query_value = nir_ray_query_value_intersection_type);
   nir_store_global(&b, ht, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after unrotate proceed loop lowering");

   unsigned continues = 0;
   unsigned cand_loads = 0;
   bool saw_cull_no_opaque = false;
   bool saw_skip_aabb = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_continue_ray_agx)
            continues++;
         if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
             nir_src_num_components(intr->src[0]) == 4 &&
             !nir_src_is_const(intr->src[1])) {
            /* SoA s10 header store: {tmax_hw, 0, s10_flags, tmin_hw}. */
            nir_scalar f1 = nir_scalar_chase_movs(
               nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_STATUS_B / 4));
            nir_scalar f2 = nir_scalar_chase_movs(
               nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4));
            if (nir_scalar_is_const(f1) && nir_scalar_as_uint(f1) == 0u &&
                nir_scalar_is_const(f2)) {
               uint32_t c2 = nir_scalar_as_uint(f2);
               if (c2 & SpvRayFlagsCullNoOpaqueKHRMask)
                  saw_cull_no_opaque = true;
               if (c2 & SpvRayFlagsSkipAABBsKHRMask)
                  saw_skip_aabb = true;
            }
         }
         if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
             intr->def.num_components == 4 &&
             !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
            cand_loads++;
         }
      }
   }

   if (mode == 0) {
      CHECK(continues == 2);
      CHECK(saw_cull_no_opaque);
      CHECK(saw_skip_aabb);
      CHECK(cand_loads == 0);
   } else if (mode == 1) {
      CHECK(continues == 2);
      CHECK(!saw_cull_no_opaque);
      CHECK(saw_skip_aabb);
   } else {
      CHECK(continues == 2);
      CHECK(!saw_cull_no_opaque);
      CHECK(!saw_skip_aabb);
   }

   ralloc_free(b.shader);
   return true;
}

static bool
check_visibility_only_case(const struct hk_m5_rt_hw_config *hw,
                           uint32_t ray_flags, bool any_hit,
                           nir_ray_query_value extra_comm_load,
                           bool read_extra_comm, bool expect_vis_only)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "rq_vis_only");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *q = nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
   q->data.ray_query = true;
   nir_def *rq = &nir_build_deref_var(&b, q)->def;
   nir_def *as = nir_imm_int64(&b, 0x100000000ull);
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, ray_flags),
                     nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f),
                     nir_imm_float(&b, 0.01f),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f),
                     nir_imm_float(&b, 100.0f));

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_push_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      if (any_hit)
         nir_rq_confirm_intersection(&b, rq);
   }
   nir_pop_loop(&b, loop);

   nir_def *ht = nir_rq_load(&b, 1, 32, rq, .committed = true,
                             .ray_query_value = nir_ray_query_value_intersection_type);
   nir_def *out_val = ht;
   if (read_extra_comm) {
      unsigned comps =
         extra_comm_load == nir_ray_query_value_intersection_barycentrics ? 2 : 1;
      unsigned bits =
         extra_comm_load == nir_ray_query_value_intersection_front_face ? 1 : 32;
      nir_def *extra = nir_rq_load(&b, comps, bits, rq, .committed = true,
                                   .ray_query_value = extra_comm_load);
      nir_def *ex32 = bits == 1 ? nir_b2i32(&b, extra) : nir_channel(&b, extra, 0);
      out_val = nir_iadd(&b, out_val, ex32);
   }
   nir_store_global(&b, out_val, nir_imm_int64(&b, 0x200000000ull),
                    .align_mul = 4);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after visibility-only check lowering");

   bool found_hdr_store = false;
   bool has_vis_bit = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
             nir_src_num_components(intr->src[0]) == 4 &&
             !nir_src_is_const(intr->src[1])) {
            nir_scalar f1 = nir_scalar_chase_movs(
               nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_STATUS_B / 4));
            nir_scalar f2 = nir_scalar_chase_movs(
               nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4));
            if (nir_scalar_is_const(f1) && nir_scalar_is_const(f2)) {
               uint32_t st = nir_scalar_as_uint(f1);
               /* Byte +0x07 (bits 24..31) must always stay zero. */
               CHECK((st >> 24) == 0u);
               found_hdr_store = true;
               if (st & HK_M5_RT_S10_VISIBILITY_ONLY)
                  has_vis_bit = true;
            }
         }
      }
   }
   CHECK(found_hdr_store);
   CHECK(has_vis_bit == expect_vis_only);

   ralloc_free(b.shader);
   return true;
}

static bool
check_visibility_only_detection(const struct hk_m5_rt_hw_config *hw)
{
   const uint32_t shadow_flags =
      SpvRayFlagsOpaqueKHRMask | SpvRayFlagsTerminateOnFirstHitKHRMask;

   /* Positive: shadow ray checking only CommittedIntersectionType. */
   CHECK(check_visibility_only_case(hw, shadow_flags, false,
                                    nir_ray_query_value_intersection_type,
                                    false, true));
   /* Positive: TerminateOnFirstHit with empty proceed loop (promoted opaque
    * via CullNoOpaque | SkipAABBs) checking only CommittedIntersectionType. */
   CHECK(check_visibility_only_case(hw, SpvRayFlagsTerminateOnFirstHitKHRMask,
                                    false, nir_ray_query_value_intersection_type,
                                    false, true));

   /* Negative: missing TerminateOnFirstHit must NOT set visibility-only. */
   CHECK(check_visibility_only_case(hw, SpvRayFlagsOpaqueKHRMask, false,
                                    nir_ray_query_value_intersection_type,
                                    false, false));
   /* Negative: reading committed t, barycentrics, primitive_index, front_face,
    * geometry_index, or instance_id must NOT set visibility-only. */
   CHECK(check_visibility_only_case(hw, shadow_flags, false,
                                    nir_ray_query_value_intersection_t,
                                    true, false));
   CHECK(check_visibility_only_case(hw, shadow_flags, false,
                                    nir_ray_query_value_intersection_barycentrics,
                                    true, false));
   CHECK(check_visibility_only_case(hw, shadow_flags, false,
                                    nir_ray_query_value_intersection_primitive_index,
                                    true, false));
   CHECK(check_visibility_only_case(hw, shadow_flags, false,
                                    nir_ray_query_value_intersection_front_face,
                                    true, false));
   CHECK(check_visibility_only_case(hw, shadow_flags, false,
                                    nir_ray_query_value_intersection_geometry_index,
                                    true, false));
   CHECK(check_visibility_only_case(hw, shadow_flags, false,
                                    nir_ray_query_value_intersection_instance_id,
                                    true, false));
   /* Negative: any-hit / confirm intersection must NOT set visibility-only. */
   CHECK(check_visibility_only_case(hw, SpvRayFlagsTerminateOnFirstHitKHRMask,
                                    true, nir_ray_query_value_intersection_type,
                                    false, false));
   return true;
}

static bool
check_trace_ray_drain_only_case(const struct hk_m5_rt_hw_config *hw,
                                uint32_t const_flags, bool dynamic_flags,
                                bool pipeline_has_isec, bool pipeline_has_ahit,
                                bool promote_opaque, bool expect_drain_only,
                                bool expect_vis_only)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "trace_ray_drain_only");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *as = nir_load_global_constant(&b, 1, 64,
                                          nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *flags = dynamic_flags
      ? nir_load_global_constant(&b, 1, 32, nir_imm_int64(&b, 0x100000008ull),
                                 .align_mul = 4)
      : nir_imm_int(&b, const_flags);

   bool has_isec = pipeline_has_isec;
   bool has_ahit = pipeline_has_ahit;
   bool drain_only = false;
   nir_def *qflags = hk_m5_rt_trace_ray_query_flags(
      &b, flags, false, false, &has_isec, &has_ahit, promote_opaque,
      &drain_only);
   CHECK(drain_only == expect_drain_only);

   nir_def *rq = new_query(&b, "rt.query");
   nir_rq_initialize(&b, rq, as, qflags, nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f),
                     nir_imm_float(&b, 0.01f),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f),
                     nir_imm_float(&b, 100.0f));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   if (!drain_only) {
      nir_rq_confirm_intersection(&b, rq);
      nir_push_if(&b, nir_test_mask(&b, flags,
                                    SpvRayFlagsTerminateOnFirstHitKHRMask));
      nir_rq_terminate(&b, rq);
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, NULL);

   nir_def *ht = nir_rq_load(&b, 1, 32, rq, .committed = true,
                             .ray_query_value = nir_ray_query_value_intersection_type);
   nir_store_global(&b, ht, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_dce);
   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   NIR_PASS(_, b.shader, nir_opt_dead_cf);
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   nir_validate_shader(b.shader, "after trace_ray_drain_only lowering");

   unsigned hdr_stores = 0, vis_stores = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
             nir_src_num_components(intr->src[0]) == 4 &&
             !nir_src_is_const(intr->src[1])) {
            nir_scalar f1 = nir_scalar_chase_movs(
               nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_STATUS_B / 4));
            if (nir_scalar_is_const(f1)) {
               uint32_t st = nir_scalar_as_uint(f1);
               if ((st & ~HK_M5_RT_S10_VISIBILITY_ONLY) == 0u) {
                  /* Match the initial s10 header store (which also writes
                   * tmin in lane 3). */
                  nir_scalar f3 = nir_scalar_chase_movs(
                     nir_get_scalar(intr->src[0].ssa, 3));
                  if (nir_scalar_is_const(f3) &&
                      nir_scalar_as_uint(f3) == fui(0.01f)) {
                     hdr_stores++;
                     if (st & HK_M5_RT_S10_VISIBILITY_ONLY)
                        vis_stores++;
                  }
               }
            }
         }
      }
   }
   CHECK(hdr_stores == 1);
   CHECK((vis_stores == 1) == expect_vis_only);
   ralloc_free(b.shader);
   return true;
}

static bool
check_trace_ray_drain_only(const struct hk_m5_rt_hw_config *hw)
{
   const uint32_t shadow_opaque =
      SpvRayFlagsOpaqueKHRMask | SpvRayFlagsTerminateOnFirstHitKHRMask |
      SpvRayFlagsSkipClosestHitShaderKHRMask;
   const uint32_t shadow_plain =
      SpvRayFlagsTerminateOnFirstHitKHRMask |
      SpvRayFlagsSkipClosestHitShaderKHRMask;

   /* Opaque shadow TraceRay in a pipeline WITH any-hit shaders: Opaque clears
    * has_ahit -> drain-only loop + VISIBILITY_ONLY. */
   CHECK(check_trace_ray_drain_only_case(hw, shadow_opaque, false, false, true,
                                         true, true, true));
   /* Plain shadow TraceRay in a triangle-only pipeline with no any-hit:
    * opaque promotion folds statically -> drain-only loop + VISIBILITY_ONLY. */
   CHECK(check_trace_ray_drain_only_case(hw, shadow_plain, false, false, false,
                                         true, true, true));
   /* CullNoOpaque shadow TraceRay even with pipeline any-hit shaders. */
   CHECK(check_trace_ray_drain_only_case(
      hw, SpvRayFlagsCullNoOpaqueKHRMask | shadow_plain, false, false, true,
      true, true, true));
   /* Opaque + SkipAABBs clears both has_isec and has_ahit -> VISIBILITY_ONLY. */
   CHECK(check_trace_ray_drain_only_case(
      hw, shadow_opaque | SpvRayFlagsSkipAABBsKHRMask, false, true, true, true,
      true, true));

   /* Negative: CullOpaque must NOT promote or drop candidate confirmation. */
   CHECK(check_trace_ray_drain_only_case(
      hw, SpvRayFlagsCullOpaqueKHRMask | shadow_plain, false, false, false,
      true, false, false));
   /* Negative: pipeline has any-hit and ray is NOT Opaque/CullNoOpaque. */
   CHECK(check_trace_ray_drain_only_case(hw, shadow_plain, false, false, true,
                                         true, false, false));
   /* Negative: dynamic ray flags must keep candidate confirmation. */
   CHECK(check_trace_ray_drain_only_case(hw, 0, true, false, false, true,
                                         false, false));
   /* Negative: pipeline has intersection shader and ray does not SkipAABBs. */
   CHECK(check_trace_ray_drain_only_case(hw, shadow_opaque, false, true, false,
                                         true, false, false));
   /* Negative: promote_opaque=false on plain ray keeps confirmation. */
   CHECK(check_trace_ray_drain_only_case(hw, shadow_plain, false, false, false,
                                         false, false, false));
   return true;
}

/* Verify mixed shadow (visibility-only) + reflection (reads t + barycentrics)
 * TraceRays in the same raygen shader in BOTH orders, both with distinct
 * per-site query variables and when sharing one variable: shadow gets
 * HK_M5_RT_S10_VISIBILITY_ONLY, reflection keeps full committed loads, and
 * both coalesce onto 1 HW query slot with needs_sw == false. */
static bool
check_trace_ray_mixed_order(const struct hk_m5_rt_hw_config *hw,
                            bool shadow_first, bool shared_var)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "trace_ray_mixed");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *as = nir_load_global_constant(&b, 1, 64,
                                          nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *q0 = new_query(&b, "rt.query.0");
   nir_def *q1 = shared_var ? q0 : new_query(&b, "rt.query.1");

   nir_def *shadow_out = NULL;
   nir_def *refl_out = NULL;
   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool is_shadow = shadow_first ? (pass == 0) : (pass == 1);
      nir_def *rq = pass == 0 ? q0 : q1;
      if (is_shadow) {
         bool has_isec = false, has_ahit = true, drain_only = false;
         nir_def *flags = nir_imm_int(&b,
            SpvRayFlagsOpaqueKHRMask | SpvRayFlagsTerminateOnFirstHitKHRMask |
            SpvRayFlagsSkipClosestHitShaderKHRMask);
         nir_def *qflags = hk_m5_rt_trace_ray_query_flags(
            &b, flags, false, false, &has_isec, &has_ahit, true, &drain_only);
         CHECK(drain_only);
         nir_rq_initialize(&b, rq, as, qflags, nir_imm_int(&b, 0xff),
                           nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f),
                           nir_imm_float(&b, 0.01f),
                           nir_imm_vec3(&b, 0.0f, 1.0f, 0.0f),
                           nir_imm_float(&b, 50.0f));
         nir_push_loop(&b);
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
         nir_pop_loop(&b, NULL);
         shadow_out = nir_rq_load(&b, 1, 32, rq, .committed = true,
                                  .ray_query_value = nir_ray_query_value_intersection_type);
      } else {
         bool has_isec = false, has_ahit = true, drain_only = false;
         nir_def *flags = nir_imm_int(&b, 0);
         nir_def *qflags = hk_m5_rt_trace_ray_query_flags(
            &b, flags, false, false, &has_isec, &has_ahit, true, &drain_only);
         CHECK(!drain_only);
         nir_rq_initialize(&b, rq, as, qflags, nir_imm_int(&b, 0xff),
                           nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f),
                           nir_imm_float(&b, 0.02f),
                           nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f),
                           nir_imm_float(&b, 100.0f));
         nir_push_loop(&b);
         nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
         nir_rq_confirm_intersection(&b, rq);
         nir_pop_loop(&b, NULL);
         nir_def *t = nir_rq_load(&b, 1, 32, rq, .committed = true,
                                  .ray_query_value = nir_ray_query_value_intersection_t);
         nir_def *bary = nir_rq_load(&b, 2, 32, rq, .committed = true,
                                     .ray_query_value = nir_ray_query_value_intersection_barycentrics);
         nir_def *geom = nir_rq_load(&b, 1, 32, rq, .committed = true,
                                     .ray_query_value = nir_ray_query_value_intersection_geometry_index);
         refl_out = nir_iadd(&b, nir_iadd(&b, t, nir_channel(&b, bary, 0)), geom);
      }
   }
   nir_store_global(&b, nir_iadd(&b, shadow_out, refl_out),
                    nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_dce);
   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   NIR_PASS(_, b.shader, nir_opt_dead_cf);
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   nir_validate_shader(b.shader, "after mixed trace_ray lowering");

   unsigned enters = 0, intersects = 0, shadow_vis = 0, refl_novis = 0;
   unsigned c0_full_loads = 0, c1_loads = 0;
   bool saw_owner_phi = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_enter_query_agx)
            enters++;
         if (intr->intrinsic == nir_intrinsic_intersect_ray_agx) {
            intersects++;
            nir_cf_node *parent = block->cf_node.parent;
            if (parent && parent->type == nir_cf_node_if &&
                def_depends_on_owner_phi(nir_cf_node_as_if(parent)->condition.ssa, 0))
               saw_owner_phi = true;
         }
         if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
             nir_src_num_components(intr->src[0]) == 4 &&
             !nir_src_is_const(intr->src[1])) {
            nir_scalar f1 = nir_scalar_chase_movs(
               nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_STATUS_B / 4));
            nir_scalar f3 = nir_scalar_chase_movs(
               nir_get_scalar(intr->src[0].ssa, 3));
            if (nir_scalar_is_const(f1) && nir_scalar_is_const(f3)) {
               uint32_t st = nir_scalar_as_uint(f1);
               uint32_t tmin_u = nir_scalar_as_uint(f3);
               if (tmin_u == fui(0.01f) && (st & HK_M5_RT_S10_VISIBILITY_ONLY))
                  shadow_vis++;
               if (tmin_u == fui(0.02f) && !(st & HK_M5_RT_S10_VISIBILITY_ONLY))
                  refl_novis++;
            }
         }
         if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
             intr->def.num_components == 4 &&
             !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
            nir_scalar addr = nir_scalar_chase_movs(nir_get_scalar(intr->src[0].ssa, 0));
            if (nir_scalar_is_alu(addr) && nir_scalar_alu_op(addr) == nir_op_iadd) {
               nir_scalar off = nir_scalar_chase_alu_src(addr, 1);
               if (nir_scalar_is_const(off)) {
                  uint32_t o = nir_scalar_as_uint(off);
                  if (o == HK_M5_RT_S10_COMMITTED_B)
                     c0_full_loads++;
                  else if (o == 16u)
                     c1_loads++;
               }
            }
         }
      }
   }
   CHECK(enters == 1);
   CHECK(intersects == 2);
   CHECK(shadow_vis == 1);
   CHECK(refl_novis == 1);
   CHECK(!saw_owner_phi);
   CHECK(c0_full_loads > 0);
   CHECK(c1_loads > 0);
   /* No software traversal fallback variable or scratch should exist. */
   nir_foreach_function_temp_variable(v, b.impl) {
      CHECK(!v->name || !strstr(v->name, "_stack"));
   }
   ralloc_free(b.shader);
   return true;
}

/* Verify >64 sequential per-site queries coalesce onto 1 HW slot without
 * triggering hw_overlap or losing per-site VISIBILITY_ONLY specialization. */
static bool
check_many_sequential_queries(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "many_seq_rq");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *as = nir_load_global_constant(&b, 1, 64,
                                          nir_imm_int64(&b, 0x100000000ull),
                                          .align_mul = 8);
   nir_def *acc = nir_imm_int(&b, 0);
   const unsigned total = 70;
   for (unsigned i = 0; i < total; ++i) {
      nir_def *rq = new_query(&b, "rt.query");
      const bool vis = (i & 1u) == 0u;
      nir_rq_initialize(&b, rq, as,
                        nir_imm_int(&b, vis
                           ? (SpvRayFlagsOpaqueKHRMask |
                              SpvRayFlagsTerminateOnFirstHitKHRMask)
                           : SpvRayFlagsOpaqueKHRMask),
                        nir_imm_int(&b, 0xff),
                        nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f),
                        nir_imm_float(&b, 0.01f),
                        nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f),
                        nir_imm_float(&b, 100.0f));
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      nir_pop_loop(&b, NULL);
      nir_def *v = nir_rq_load(&b, 1, 32, rq, .committed = true,
                               .ray_query_value = vis
                                  ? nir_ray_query_value_intersection_type
                                  : nir_ray_query_value_intersection_t);
      acc = nir_iadd(&b, acc, v);
   }
   nir_store_global(&b, acc, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   NIR_PASS(_, b.shader, nir_opt_dead_cf);
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   nir_validate_shader(b.shader, "after 70 sequential queries lowering");

   unsigned vis_hdrs = 0, full_hdrs = 0, intersects = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_intersect_ray_agx)
            intersects++;
         if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
             nir_src_num_components(intr->src[0]) == 4 &&
             !nir_src_is_const(intr->src[1])) {
            nir_scalar f1 = nir_scalar_chase_movs(
               nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_STATUS_B / 4));
            nir_scalar f3 = nir_scalar_chase_movs(
               nir_get_scalar(intr->src[0].ssa, 3));
            if (nir_scalar_is_const(f1) && nir_scalar_is_const(f3) &&
                nir_scalar_as_uint(f3) == fui(0.01f)) {
               if (nir_scalar_as_uint(f1) & HK_M5_RT_S10_VISIBILITY_ONLY)
                  vis_hdrs++;
               else
                  full_hdrs++;
            }
         }
      }
   }
   CHECK(intersects == total);
   CHECK(vis_hdrs == total / 2);
   CHECK(full_hdrs == total / 2);
   nir_foreach_function_temp_variable(v, b.impl) {
      CHECK(!v->name || !strstr(v->name, "_stack"));
   }
   ralloc_free(b.shader);
   return true;
}

/* Count load_scratch and store_scratch ops in a shader, splitting
 * constant-offset vs dynamic-offset accesses. */
static void
count_scratch_ops(nir_shader *shader, unsigned *const_ops, unsigned *dyn_ops)
{
   unsigned c = 0, d = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_scratch) {
               if (nir_src_is_const(intr->src[0]))
                  c++;
               else
                  d++;
            } else if (intr->intrinsic == nir_intrinsic_store_scratch) {
               if (nir_src_is_const(intr->src[1]))
                  c++;
               else
                  d++;
            }
         }
      }
   }
   if (const_ops)
      *const_ops = c;
   if (dyn_ops)
      *dyn_ops = d;
}

/* (a) Mixed static payload [0, 128) + bounded dynamic array [128, 160):
 * static payload words (32-bit vec4 + 64-bit) promote to SSA while the
 * dynamic array remains in scratch, and the shader compiles cleanly on AGX3C. */
static bool
check_partial_scratch_mixed(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "partial_scratch_mixed");
   b.shader->scratch_size = 160;
   nir_def *in_va = nir_imm_int64(&b, 0x100000000ull);
   nir_def *out_va = nir_imm_int64(&b, 0x200000000ull);
   nir_def *idx = nir_load_global_constant(&b, 1, 32, in_va, .align_mul = 4);
   nir_def *v0 = nir_load_global_constant(&b, 4, 32, nir_iadd_imm(&b, in_va, 16),
                                          .align_mul = 16);
   nir_def *p64 = nir_load_global_constant(&b, 1, 64, nir_iadd_imm(&b, in_va, 32),
                                           .align_mul = 8);

   /* Static payload writes across [0, 128). */
   for (unsigned off = 0; off < 112; off += 16)
      nir_store_scratch(&b, v0, nir_imm_int(&b, off), .align_mul = 16,
                        .write_mask = 0xf);
   nir_store_scratch(&b, p64, nir_imm_int(&b, 112), .align_mul = 8,
                     .write_mask = 0x1);
   nir_store_scratch(&b, nir_iadd_imm(&b, idx, 7), nir_imm_int(&b, 120),
                     .align_mul = 4, .write_mask = 0x1);

   /* Bounded dynamic array in [128, 160): 128 + umin(idx, 7) * 4. */
   nir_def *dyn_off =
      nir_iadd_imm(&b, nir_imul_imm(&b, nir_umin(&b, idx, nir_imm_int(&b, 7)), 4),
                   128);
   nir_store_scratch(&b, nir_channel(&b, v0, 0), dyn_off, .align_mul = 4,
                     .write_mask = 0x1);
   nir_def *dyn_off2 =
      nir_iadd_imm(&b, nir_ishl_imm(&b, nir_iand_imm(&b, idx, 7), 2), 128);
   nir_def *dyn_val = nir_load_scratch(&b, 1, 32, dyn_off2, .align_mul = 4);

   /* Static payload reads across [0, 128). */
   nir_def *acc = dyn_val;
   for (unsigned off = 0; off < 112; off += 16) {
      nir_def *lv = nir_load_scratch(&b, 4, 32, nir_imm_int(&b, off), .align_mul = 16);
      acc = nir_iadd(&b, acc, nir_channel(&b, lv, 0));
      acc = nir_iadd(&b, acc, nir_channel(&b, lv, 3));
   }
   nir_def *lp64 = nir_load_scratch(&b, 1, 64, nir_imm_int(&b, 112), .align_mul = 8);
   nir_def *l120 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 120), .align_mul = 4);
   acc = nir_iadd(&b, acc, nir_iadd(&b, nir_u2u32(&b, lp64), l120));
   nir_store_global(&b, acc, out_va, .align_mul = 4);

   unsigned before_c = 0, before_d = 0;
   count_scratch_ops(b.shader, &before_c, &before_d);
   CHECK(before_c == 18);
   CHECK(before_d == 2);

   CHECK(hk_nir_promote_disjoint_scratch(b.shader));
   nir_validate_shader(b.shader, "after partial scratch mixed");

   unsigned after_c = 0, after_d = 0;
   count_scratch_ops(b.shader, &after_c, &after_d);
   CHECK(after_c == 0);
   CHECK(after_d == 2);
   CHECK(b.shader->scratch_size == 160);

   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17S, .encoding = AGX_ISA_ENCODING_AGX3C},
      .agx3_native_cprog = true,
      .has_scratch = true,
      .max_scratch_B = 1u << 16,
   };
   struct agx_shader_part out = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &out));
   CHECK(out.info.nr_gprs <= 160);
   free(out.binary);
   ralloc_free(b.shader);
   return true;
}

/* (b) Unbounded dynamic scratch access (32-bit wrap possible): MUST fail
 * closed and leave all static scratch ops untouched. */
static bool
check_partial_scratch_unbounded_fail_closed(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "partial_scratch_unbounded");
   b.shader->scratch_size = 160;
   nir_def *in_va = nir_imm_int64(&b, 0x100000000ull);
   nir_def *idx = nir_load_global_constant(&b, 1, 32, in_va, .align_mul = 4);

   nir_store_scratch(&b, nir_imm_int(&b, 42), nir_imm_int(&b, 0),
                     .align_mul = 4, .write_mask = 0x1);
   /* Unbounded dynamic offset: idx * 4 + 128 can wrap mod 2^32 to 0! */
   nir_def *dyn_off = nir_iadd_imm(&b, nir_imul_imm(&b, idx, 4), 128);
   nir_store_scratch(&b, idx, dyn_off, .align_mul = 4, .write_mask = 0x1);
   nir_def *r = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
   nir_store_global(&b, r, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
   unsigned c = 0, d = 0;
   count_scratch_ops(b.shader, &c, &d);
   CHECK(c == 2);
   CHECK(d == 1);
   ralloc_free(b.shader);
   return true;
}

/* (c) Partial-width / unaligned overlapping static accesses & half-overlapping
 * 64-bit access: tainted words stay in scratch together; disjoint aligned
 * static words promote cleanly. */
static bool
check_partial_scratch_partial_width_and_unaligned(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "partial_scratch_subword");
   b.shader->scratch_size = 96;
   nir_def *in_va = nir_imm_int64(&b, 0x100000000ull);
   nir_def *idx = nir_load_global_constant(&b, 1, 32, in_va, .align_mul = 4);
   nir_def *p64 = nir_load_global_constant(&b, 1, 64, nir_iadd_imm(&b, in_va, 8),
                                           .align_mul = 8);

   /* Clean aligned static word 0 ([0, 4)). */
   nir_store_scratch(&b, nir_iadd_imm(&b, idx, 11), nir_imm_int(&b, 0),
                     .align_mul = 4, .write_mask = 0x1);
   /* Word 4 ([16, 20)) clean, word 5 ([20, 24)) tainted by 8-bit load at 21,
    * accessed together by a 64-bit store at 16 and 32-bit load at 16. */
   nir_store_scratch(&b, p64, nir_imm_int(&b, 16), .align_mul = 8,
                     .write_mask = 0x1);
   nir_def *b21 = nir_load_scratch(&b, 1, 8, nir_imm_int(&b, 21), .align_mul = 1);
   nir_def *w4 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 16), .align_mul = 4);

   /* Unaligned 32-bit store at 26 touches words 6 and 7 ([24, 32)):
    * aligned load at 24 must stay in scratch! */
   nir_store_scratch(&b, idx, nir_imm_int(&b, 26), .align_mul = 2,
                     .write_mask = 0x1);
   nir_def *w6 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 24), .align_mul = 4);

   /* Bounded dynamic array at [64, 96). */
   nir_def *dyn_off =
      nir_iadd_imm(&b, nir_ishl_imm(&b, nir_iand_imm(&b, idx, 7), 2), 64);
   nir_store_scratch(&b, idx, dyn_off, .align_mul = 4, .write_mask = 0x1);
   nir_def *dyn_v = nir_load_scratch(&b, 1, 32, dyn_off, .align_mul = 4);

   nir_def *w0 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, w0, w4),
                           nir_iadd(&b, nir_u2u32(&b, b21), nir_iadd(&b, w6, dyn_v)));
   nir_store_global(&b, sum, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   CHECK(hk_nir_promote_disjoint_scratch(b.shader));
   nir_validate_shader(b.shader, "after partial width scratch promo");

   /* Remaining constant-offset scratch ops must be ONLY:
    *   - store word 5 (offset 20, hi half of 64-bit store at 16)
    *   - load byte at 21
    *   - unaligned store at 26
    *   - load word 6 at 24
    * Word 0 (offset 0) and word 4 (offset 16) must have ZERO scratch ops! */
   unsigned c = 0, d = 0;
   count_scratch_ops(b.shader, &c, &d);
   CHECK(c == 4);
   CHECK(d == 2);
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scratch &&
             nir_src_is_const(intr->src[0])) {
            uint32_t off = nir_src_as_uint(intr->src[0]);
            CHECK(off != 0 && off != 16);
         } else if (intr->intrinsic == nir_intrinsic_store_scratch &&
                    nir_src_is_const(intr->src[1])) {
            uint32_t off = nir_src_as_uint(intr->src[1]);
            CHECK(off != 0 && off != 16);
         }
      }
   }
   ralloc_free(b.shader);
   return true;
}

/* (d) Small constant bcsel scratch offsets fold to constant accesses and then
 * full nir_lower_scratch_to_var(), eliminating 100% of scratch. */
static bool
check_partial_scratch_bcsel_fold(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "partial_scratch_bcsel");
   b.shader->scratch_size = 64;
   nir_def *in_va = nir_imm_int64(&b, 0x100000000ull);
   nir_def *v = nir_load_global_constant(&b, 1, 32, in_va, .align_mul = 4);
   nir_def *cond = nir_ine_imm(&b, v, 0);

   nir_store_scratch(&b, nir_imm_int(&b, 10), nir_imm_int(&b, 0),
                     .align_mul = 4, .write_mask = 0x1);
   nir_store_scratch(&b, nir_imm_int(&b, 20), nir_imm_int(&b, 16),
                     .align_mul = 4, .write_mask = 0x1);
   nir_def *sel_off = nir_bcsel(&b, cond, nir_imm_int(&b, 0), nir_imm_int(&b, 16));
   nir_store_scratch(&b, v, sel_off, .align_mul = 4, .write_mask = 0x1);
   nir_def *r = nir_load_scratch(&b, 1, 32, sel_off, .align_mul = 4);
   nir_store_global(&b, r, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   CHECK(hk_nir_promote_disjoint_scratch(b.shader));
   nir_validate_shader(b.shader, "after bcsel scratch fold");

   unsigned c = 0, d = 0;
   count_scratch_ops(b.shader, &c, &d);
   CHECK(c == 0);
   CHECK(d == 0);
   CHECK(b.shader->scratch_size == 0);
   ralloc_free(b.shader);
   return true;
}

/* (e) Proven strided dynamic access `base + stride * bounded_index + const`
 * (including NIR's `ior(ishl(idx, shift), field)` form) taints ONLY the
 * exact accessed word spans, promoting untouched struct fields in the gaps! */
static bool
check_partial_scratch_strided_gaps(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "partial_scratch_strided_gaps");
   b.shader->scratch_size = 64;
   nir_def *in_va = nir_imm_int64(&b, 0x100000000ull);
   nir_def *raw = nir_load_global_constant(&b, 1, 32, in_va, .align_mul = 4);
   nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 3));

   /* Dynamic field 0 at {0, 16, 32, 48} via imul + iadd. */
   nir_def *dyn_f0 = nir_iadd_imm(&b, nir_imul_imm(&b, idx, 16), 0);
   nir_store_scratch(&b, raw, dyn_f0, .align_mul = 4, .write_mask = 0x1);
   nir_def *r_f0 = nir_load_scratch(&b, 1, 32, dyn_f0, .align_mul = 4);

   /* Dynamic field 2 at {8, 24, 40, 56} via ior(ishl(idx & 3, 4), 8). */
   nir_def *dyn_f2 = nir_ior(&b, nir_ishl_imm(&b, nir_iand_imm(&b, raw, 3), 4),
                             nir_imm_int(&b, 8));
   nir_store_scratch(&b, nir_iadd_imm(&b, raw, 1), dyn_f2, .align_mul = 4,
                     .write_mask = 0x1);

   /* Static accesses to gap fields 1 and 3 ({4, 12, 20, 28, 36, 44, 52, 60}):
    * all strictly disjoint from {0, 8, 16, 24, 32, 40, 48, 56} -> MUST promote! */
   nir_def *acc = r_f0;
   const uint32_t gap_offs[] = {4, 12, 20, 28, 36, 44, 52, 60};
   for (unsigned i = 0; i < ARRAY_SIZE(gap_offs); ++i) {
      nir_store_scratch(&b, nir_iadd_imm(&b, raw, 100 + i),
                        nir_imm_int(&b, gap_offs[i]), .align_mul = 4,
                        .write_mask = 0x1);
   }
   /* Static access to tainted offset 16 MUST stay in scratch. */
   nir_store_scratch(&b, nir_imm_int(&b, 77), nir_imm_int(&b, 16),
                     .align_mul = 4, .write_mask = 0x1);
   nir_def *r_16 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 16),
                                    .align_mul = 4);
   acc = nir_iadd(&b, acc, r_16);
   for (unsigned i = 0; i < ARRAY_SIZE(gap_offs); ++i) {
      acc = nir_iadd(&b, acc,
                     nir_load_scratch(&b, 1, 32, nir_imm_int(&b, gap_offs[i]),
                                      .align_mul = 4));
   }
   nir_store_global(&b, acc, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   CHECK(hk_nir_promote_disjoint_scratch(b.shader));
   nir_validate_shader(b.shader, "after strided gap scratch promo");

   /* Only the 2 static ops at tainted offset 16 and the 3 dynamic ops remain. */
   unsigned c = 0, d = 0;
   count_scratch_ops(b.shader, &c, &d);
   CHECK(c == 2);
   CHECK(d == 3);
   CHECK(b.shader->scratch_size == 64);
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scratch &&
             nir_src_is_const(intr->src[0])) {
            CHECK(nir_src_as_uint(intr->src[0]) == 16);
         } else if (intr->intrinsic == nir_intrinsic_store_scratch &&
                    nir_src_is_const(intr->src[1])) {
            CHECK(nir_src_as_uint(intr->src[1]) == 16);
         }
      }
   }
   ralloc_free(b.shader);
   return true;
}

/* (f) Cross-word aliasing and partial 16-bit writes in strided dynamic ops:
 * overlapping boundary words MUST stay tainted; untouched gap words promote. */
static bool
check_partial_scratch_strided_cross_word_and_16bit(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "partial_scratch_strided_xword");
   b.shader->scratch_size = 64;
   nir_def *in_va = nir_imm_int64(&b, 0x100000000ull);
   nir_def *raw = nir_load_global_constant(&b, 1, 32, in_va, .align_mul = 4);
   nir_def *idx = nir_iand_imm(&b, raw, 3);

   /* 32-bit dynamic store at 2 + 16 * idx -> spans [2,6), [18,22), [34,38),
    * [50,54): taints BOTH word 0 ([0,4)) AND word 1 ([4,8)) of each 16B slot! */
   nir_def *xword_off = nir_iadd_imm(&b, nir_ishl_imm(&b, idx, 4), 2);
   nir_store_scratch(&b, raw, xword_off, .align_mul = 2, .write_mask = 0x1);

   /* 16-bit dynamic store at 10 + 16 * idx -> spans [10,12), [26,28), ...:
    * taints word 2 ([8,12)) of each 16B slot; word 3 ([12,16)) stays clean! */
   nir_def *sub16_off = nir_iadd_imm(&b, nir_ishl_imm(&b, idx, 4), 10);
   nir_store_scratch(&b, nir_u2u16(&b, raw), sub16_off, .align_mul = 2,
                     .write_mask = 0x1);

   /* Static word 1 (offset 4) and word 2 (offset 8) MUST stay in scratch;
    * static word 3 (offset 12) and word 7 (offset 28) MUST promote! */
   nir_store_scratch(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 4),
                     .align_mul = 4, .write_mask = 0x1);
   nir_store_scratch(&b, nir_imm_int(&b, 2), nir_imm_int(&b, 8),
                     .align_mul = 4, .write_mask = 0x1);
   nir_store_scratch(&b, nir_imm_int(&b, 3), nir_imm_int(&b, 12),
                     .align_mul = 4, .write_mask = 0x1);
   nir_store_scratch(&b, nir_imm_int(&b, 4), nir_imm_int(&b, 28),
                     .align_mul = 4, .write_mask = 0x1);

   nir_def *l4 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 4), .align_mul = 4);
   nir_def *l8 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 8), .align_mul = 4);
   nir_def *l12 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 12), .align_mul = 4);
   nir_def *l28 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 28), .align_mul = 4);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, l4, l8), nir_iadd(&b, l12, l28));
   nir_store_global(&b, sum, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

   CHECK(hk_nir_promote_disjoint_scratch(b.shader));
   nir_validate_shader(b.shader, "after strided cross-word promo");

   /* Offsets 4 and 8 stay (4 static ops), offsets 12 and 28 vanish! */
   unsigned c = 0, d = 0;
   count_scratch_ops(b.shader, &c, &d);
   CHECK(c == 4);
   CHECK(d == 2);
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scratch &&
             nir_src_is_const(intr->src[0])) {
            uint32_t off = nir_src_as_uint(intr->src[0]);
            CHECK(off == 4 || off == 8);
         } else if (intr->intrinsic == nir_intrinsic_store_scratch &&
                    nir_src_is_const(intr->src[1])) {
            uint32_t off = nir_src_as_uint(intr->src[1]);
            CHECK(off == 4 || off == 8);
         }
      }
   }
   ralloc_free(b.shader);
   return true;
}

/* (g) Masked 64-bit vectors interleaved with strided dynamic accesses:
 * untainted 32-bit halves in the gaps promote while tainted halves stay. */
static bool
check_partial_scratch_strided_masked_64bit(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "partial_scratch_strided_m64");
   b.shader->scratch_size = 64;
   nir_def *in_va = nir_imm_int64(&b, 0x100000000ull);
   nir_def *raw = nir_load_global_constant(&b, 1, 32, in_va, .align_mul = 4);
   nir_def *v64 = nir_load_global_constant(&b, 2, 64, nir_iadd_imm(&b, in_va, 8),
                                           .align_mul = 8);
   nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 3));

   /* Dynamic 32-bit access at {0, 16, 32, 48}: taints words 0, 4, 8, 12. */
   nir_def *dyn_off = nir_ishl_imm(&b, idx, 4);
   nir_store_scratch(&b, raw, dyn_off, .align_mul = 4, .write_mask = 0x1);

   /* Masked 64-bit vec2 store at offset 0 with write_mask=0x2 writes ONLY
    * component 1 at [8, 16) (words 2, 3 -> clean gap!). */
   nir_store_scratch(&b, v64, nir_imm_int(&b, 0), .align_mul = 8,
                     .write_mask = 0x2);
   /* Full 64-bit vec2 store at offset 16 writes word 4 (tainted) and words
    * 5, 6, 7 (clean gap!). */
   nir_store_scratch(&b, v64, nir_imm_int(&b, 16), .align_mul = 8,
                     .write_mask = 0x3);

   nir_def *l8 = nir_load_scratch(&b, 1, 64, nir_imm_int(&b, 8), .align_mul = 8);
   nir_def *l16 = nir_load_scratch(&b, 2, 64, nir_imm_int(&b, 16), .align_mul = 8);
   nir_def *sum = nir_iadd(&b, l8,
                           nir_iadd(&b, nir_channel(&b, l16, 0),
                                    nir_channel(&b, l16, 1)));
   nir_store_global(&b, sum, nir_imm_int64(&b, 0x200000000ull), .align_mul = 8);

   CHECK(hk_nir_promote_disjoint_scratch(b.shader));
   nir_validate_shader(b.shader, "after strided masked 64-bit promo");

   /* Only word 4 (offset 16, 1 store + 1 load) remains as constant scratch;
    * words 2, 3, 5, 6, 7 all promote! */
   unsigned c = 0, d = 0;
   count_scratch_ops(b.shader, &c, &d);
   CHECK(c == 2);
   CHECK(d == 1);
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_scratch &&
             nir_src_is_const(intr->src[0])) {
            CHECK(nir_src_as_uint(intr->src[0]) == 16);
         } else if (intr->intrinsic == nir_intrinsic_store_scratch &&
                    nir_src_is_const(intr->src[1])) {
            CHECK(nir_src_as_uint(intr->src[1]) == 16);
         }
      }
   }
   ralloc_free(b.shader);
   return true;
}

/* (h) Strided safety refusals: 32-bit wrap, phi cycles, unknown offsets,
 * out-of-frame spans, and > 8 index cardinalities all fall back safely. */
static bool
check_partial_scratch_strided_wrap_cycle_and_unknown(void)
{
   /* 1. 32-bit wrap: 0xfffffff0 + 16 * umin(raw, 3) wraps to {0xfffffff0, 0, 16, 32}. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "strided_wrap");
      b.shader->scratch_size = 64;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, 0x100000000ull),
                                              .align_mul = 4);
      nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 3));
      nir_def *wrap_off =
         nir_iadd_imm(&b, nir_imul_imm(&b, idx, 16), 0xfffffff0u);
      nir_store_scratch(&b, raw, wrap_off, .align_mul = 4, .write_mask = 0x1);
      nir_store_scratch(&b, nir_imm_int(&b, 5), nir_imm_int(&b, 4),
                        .align_mul = 4, .write_mask = 0x1);
      nir_def *r = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 4), .align_mul = 4);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Cyclic loop phi with no clamp: i = phi(0, i + 1), off = i * 16. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "strided_phi_cycle");
      b.shader->scratch_size = 64;
      nir_def *trip = nir_load_global_constant(&b, 1, 32,
                                               nir_imm_int64(&b, 0x100000000ull),
                                               .align_mul = 4);
      nir_store_scratch(&b, nir_imm_int(&b, 9), nir_imm_int(&b, 4),
                        .align_mul = 4, .write_mask = 0x1);

      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iv);
         nir_push_if(&b, nir_uge(&b, i, trip));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_store_scratch(&b, i, nir_imul_imm(&b, i, 16), .align_mul = 4,
                           .write_mask = 0x1);
         nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, NULL);
      nir_def *r = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 4), .align_mul = 4);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Unknown dynamic offset: raw directly -> fail closed. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "strided_unknown");
      b.shader->scratch_size = 64;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, 0x100000000ull),
                                              .align_mul = 4);
      nir_store_scratch(&b, raw, raw, .align_mul = 4, .write_mask = 0x1);
      nir_store_scratch(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 4),
                        .align_mul = 4, .write_mask = 0x1);
      nir_def *r = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 4), .align_mul = 4);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Out-of-frame strided range (max_end = 52 > scratch_size = 48):
    * refuses strided narrowing and falls back to full interval [0, 52),
    * tainting every word in [0, 48). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "strided_oob");
      b.shader->scratch_size = 48;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, 0x100000000ull),
                                              .align_mul = 4);
      nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 3));
      nir_store_scratch(&b, raw, nir_imul_imm(&b, idx, 16), .align_mul = 4,
                        .write_mask = 0x1);
      nir_store_scratch(&b, nir_imm_int(&b, 7), nir_imm_int(&b, 4),
                        .align_mul = 4, .write_mask = 0x1);
      nir_def *r = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 4), .align_mul = 4);
      nir_store_global(&b, r, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      ralloc_free(b.shader);
   }

   /* 5. > 8 index values (umin(raw, 8) -> 9 choices): refuses strided narrowing,
    * falls back to contiguous interval [0, 132) (keeping gap word 4 tainted),
    * while still promoting disjoint word at offset 144 above the interval! */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "strided_over_limit");
      b.shader->scratch_size = 160;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, 0x100000000ull),
                                              .align_mul = 4);
      nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 8));
      nir_store_scratch(&b, raw, nir_imul_imm(&b, idx, 16), .align_mul = 4,
                        .write_mask = 0x1);
      nir_store_scratch(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 4),
                        .align_mul = 4, .write_mask = 0x1);
      nir_store_scratch(&b, nir_imm_int(&b, 2), nir_imm_int(&b, 144),
                        .align_mul = 4, .write_mask = 0x1);
      nir_def *r4 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 4), .align_mul = 4);
      nir_def *r144 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 144),
                                       .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, r4, r144),
                       nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      nir_validate_shader(b.shader, "after strided >8 fallback");
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      /* Word at 4 stayed (2 ops), word at 144 promoted (0 ops). */
      CHECK(c == 2);
      CHECK(d == 1);
      ralloc_free(b.shader);
   }

   return true;
}

/* (i) nir_op_amul (emitted by nir_lower_explicit_io whenever options->has_amul
 * is true) works in interval bounds, strided gap tainting, and bcsel folding. */
static bool
check_partial_scratch_amul_interval_and_strided(void)
{
   /* Use 5-element arrays (> MAX_SMALL_ARRAY_BCSEL_ELEMS == 4) so read-only
    * dynamic loads stay dynamic and exercise interval & strided tainting. */
   /* 1. Interval tainting on vec3[5] (stride 12, 12-byte load at [64, 124)):
    * disjoint payload words in [0, 64) and [124, 144) MUST promote. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "amul_vec3_interval");
      b.shader->scratch_size = 144;
      nir_def *in_va = nir_imm_int64(&b, 0x100000000ull);
      nir_def *raw = nir_load_global_constant(&b, 1, 32, in_va, .align_mul = 4);
      nir_def *v3 = nir_load_global_constant(&b, 3, 32, nir_iadd_imm(&b, in_va, 16),
                                             .align_mul = 4);

      /* Disjoint payload before [0, 64) and after [124, 144). */
      nir_store_scratch(&b, raw, nir_imm_int(&b, 0), .align_mul = 4,
                        .write_mask = 0x1);
      nir_store_scratch(&b, nir_iadd_imm(&b, raw, 5), nir_imm_int(&b, 60),
                        .align_mul = 4, .write_mask = 0x1);
      nir_store_scratch(&b, nir_iadd_imm(&b, raw, 9), nir_imm_int(&b, 124),
                        .align_mul = 4, .write_mask = 0x1);
      /* Populate vec3[5] at [64, 124). */
      for (unsigned i = 0; i < 5; ++i)
         nir_store_scratch(&b, v3, nir_imm_int(&b, 64 + i * 12), .align_mul = 4,
                           .write_mask = 0x7);

      nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 4));
      nir_def *dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
      nir_def *lv3 = nir_load_scratch(&b, 3, 32, dyn_off, .align_mul = 4);

      nir_def *p0 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
      nir_def *p60 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 60), .align_mul = 4);
      nir_def *p124 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 124), .align_mul = 4);
      nir_def *sum = nir_iadd(&b, nir_iadd(&b, p0, p60),
                              nir_iadd(&b, p124, nir_channel(&b, lv3, 0)));
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      nir_validate_shader(b.shader, "after amul interval promo");

      /* Only the 5 static vec3 stores to [64, 124) and the 1 dynamic load stay. */
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 5);
      CHECK(d == 1);
      ralloc_free(b.shader);
   }

   /* 2. Strided gap tainting with nir_op_amul (stride 12, 4-byte dynamic load):
    * only offsets {0, 12, 24, 36, 48} are tainted; gap words {4, 8, 16, ...} promote. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "amul_vec3_strided");
      b.shader->scratch_size = 64;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, 0x100000000ull),
                                              .align_mul = 4);
      nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 4));
      nir_def *dyn_off = nir_amul_imm(&b, idx, 12);
      nir_def *dx = nir_load_scratch(&b, 1, 32, dyn_off, .align_mul = 4);

      /* Static write+read to tainted 12 stays; gap writes+reads at 4, 8, 16, 44 promote. */
      const uint32_t gaps[] = {4, 8, 16, 44};
      for (unsigned i = 0; i < ARRAY_SIZE(gaps); ++i)
         nir_store_scratch(&b, nir_iadd_imm(&b, raw, i + 1),
                           nir_imm_int(&b, gaps[i]), .align_mul = 4,
                           .write_mask = 0x1);
      nir_store_scratch(&b, nir_imm_int(&b, 33), nir_imm_int(&b, 12),
                        .align_mul = 4, .write_mask = 0x1);
      nir_def *acc = nir_iadd(&b, dx,
                              nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 12),
                                               .align_mul = 4));
      for (unsigned i = 0; i < ARRAY_SIZE(gaps); ++i)
         acc = nir_iadd(&b, acc,
                        nir_load_scratch(&b, 1, 32, nir_imm_int(&b, gaps[i]),
                                         .align_mul = 4));
      nir_store_global(&b, acc, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      nir_validate_shader(b.shader, "after amul strided promo");

      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 2);
      CHECK(d == 1);
      ralloc_free(b.shader);
   }

   /* 3. Small b2i32 + amul folds completely via fold_const_bcsel_scratch. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "amul_b2i32_fold");
      b.shader->scratch_size = 48;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, 0x100000000ull),
                                              .align_mul = 4);
      nir_def *cond = nir_ine_imm(&b, raw, 0);
      nir_store_scratch(&b, nir_imm_int(&b, 11), nir_imm_int(&b, 16),
                        .align_mul = 4, .write_mask = 0x1);
      nir_store_scratch(&b, nir_imm_int(&b, 22), nir_imm_int(&b, 28),
                        .align_mul = 4, .write_mask = 0x1);
      nir_def *off = nir_iadd_imm(&b, nir_amul_imm(&b, nir_b2i32(&b, cond), 12), 16);
      nir_def *v = nir_load_scratch(&b, 1, 32, off, .align_mul = 4);
      nir_store_global(&b, v, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      nir_validate_shader(b.shader, "after amul b2i32 fold");
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 0 && d == 0 && b.shader->scratch_size == 0);
      ralloc_free(b.shader);
   }

   return true;
}

/* (j) Condition-refined bcsel clamps: ult/uge unsigned clamps succeed (including
 * expressions inside bcsel); signed ilt without non-negative proof fails closed. */
static bool
check_partial_scratch_bcsel_clamp_patterns(void)
{
   /* 1. bcsel(ult(raw, 5), raw, 4) and bcsel(uge(raw, 5), 4, raw) with amul
    * (5 elements > MAX_SMALL_ARRAY_BCSEL_ELEMS so the dynamic load stays). */
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "bcsel_clamp");
      b.shader->scratch_size = 128;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, 0x100000000ull),
                                              .align_mul = 4);
      nir_def *dyn_off;
      if (mode == 0) {
         nir_def *idx = nir_bcsel(&b, nir_ult_imm(&b, raw, 5), raw,
                                  nir_imm_int(&b, 4));
         dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
      } else if (mode == 1) {
         nir_def *idx = nir_bcsel(&b, nir_uge_imm(&b, raw, 5),
                                  nir_imm_int(&b, 4), raw);
         dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
      } else {
         /* Expression inside bcsel true arm: bcsel(ult(raw, 5), 64 + raw*12, 112). */
         dyn_off = nir_bcsel(&b, nir_ult_imm(&b, raw, 5),
                             nir_iadd_imm(&b, nir_amul_imm(&b, raw, 12), 64),
                             nir_imm_int(&b, 112));
      }
      nir_def *dv = nir_load_scratch(&b, 1, 32, dyn_off, .align_mul = 4);

      /* Disjoint payload at offset 0 MUST promote; offset 68 (gap for mode 0/1)
       * also promotes in strided modes. */
      nir_store_scratch(&b, nir_iadd_imm(&b, raw, 7), nir_imm_int(&b, 0),
                        .align_mul = 4, .write_mask = 0x1);
      nir_store_scratch(&b, nir_iadd_imm(&b, raw, 13), nir_imm_int(&b, 68),
                        .align_mul = 4, .write_mask = 0x1);
      nir_def *p0 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
      nir_def *p68 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 68), .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, dv, nir_iadd(&b, p0, p68)),
                       nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      nir_validate_shader(b.shader, "after bcsel clamp promo");

      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(d == 1);
      if (mode < 2) {
         /* Strided: both offset 0 and gap offset 68 promoted! */
         CHECK(c == 0);
      } else {
         /* Interval [64, 116): offset 0 promoted, offset 68 stayed (2 ops). */
         CHECK(c == 2);
      }
      ralloc_free(b.shader);
   }

   /* 2. Signed ilt(raw, 4) WITHOUT non-negative proof MUST fail closed. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "bcsel_signed_unsafe");
      b.shader->scratch_size = 128;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, 0x100000000ull),
                                              .align_mul = 4);
      nir_def *idx = nir_bcsel(&b, nir_ilt_imm(&b, raw, 4), raw,
                               nir_imm_int(&b, 3));
      nir_def *dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
      nir_def *dv = nir_load_scratch(&b, 1, 32, dyn_off, .align_mul = 4);
      nir_store_scratch(&b, raw, nir_imm_int(&b, 0), .align_mul = 4,
                        .write_mask = 0x1);
      nir_def *p0 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, dv, p0),
                       nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Signed ilt(imax(raw, 0), 5) WITH non-negative proof succeeds. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "bcsel_signed_safe");
      b.shader->scratch_size = 128;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, 0x100000000ull),
                                              .align_mul = 4);
      nir_def *nn = nir_imax(&b, raw, nir_imm_int(&b, 0));
      nir_def *idx = nir_bcsel(&b, nir_ilt_imm(&b, nn, 5), nn,
                               nir_imm_int(&b, 4));
      nir_def *dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
      nir_def *dv = nir_load_scratch(&b, 1, 32, dyn_off, .align_mul = 4);
      nir_store_scratch(&b, raw, nir_imm_int(&b, 0), .align_mul = 4,
                        .write_mask = 0x1);
      nir_def *p0 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, dv, p0),
                       nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 0 && d == 1);
      ralloc_free(b.shader);
   }

   return true;
}

/* (k) u2u32/i2i32/b2i32 conversions, signed imin/imax clamp idioms, negative
 * safety checks (unclamped imin, 1-bit i2i32), and stack_ptr cancellation. */
static bool
check_partial_scratch_conversions_and_signed_clamps(void)
{
   /* 1. Positive cases: 16-bit u2u32, 64-bit u2u32/i2i32, b2i32, imin(imax),
    * imax(imin), and stack_ptr + (negative shader_call_data_offset + amul),
    * using 5-element ranges (0..4 > MAX_SMALL_ARRAY_BCSEL_ELEMS) so the
    * dynamic load remains dynamic and exercises disjoint scratch promotion. */
   for (unsigned mode = 0; mode < 7; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "conv_and_clamp");
      b.shader->scratch_size = 128;
      nir_def *in_va = nir_imm_int64(&b, 0x100000000ull);
      nir_def *raw32 = nir_load_global_constant(&b, 1, 32, in_va, .align_mul = 4);
      nir_def *raw16 = nir_load_global_constant(&b, 1, 16, in_va, .align_mul = 2);
      nir_def *raw64 = nir_load_global_constant(&b, 1, 64, in_va, .align_mul = 8);
      nir_def *dyn_off = NULL;

      switch (mode) {
      case 0: {
         nir_def *idx = nir_u2u32(&b, nir_umin(&b, raw16, nir_imm_intN_t(&b, 4, 16)));
         dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
         break;
      }
      case 1: {
         nir_def *idx = nir_u2u32(&b, nir_umin(&b, raw64, nir_imm_int64(&b, 4)));
         dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
         break;
      }
      case 2: {
         nir_def *idx = nir_i2i32(&b, nir_umin(&b, raw64, nir_imm_int64(&b, 4)));
         dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
         break;
      }
      case 3: {
         /* b2i32 added to a second bounded index so bcsel-folding doesn't hide it. */
         nir_def *bit = nir_b2i32(&b, nir_ine_imm(&b, raw32, 0));
         nir_def *idx = nir_iadd(&b, nir_umin(&b, raw32, nir_imm_int(&b, 3)), bit);
         dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
         break;
      }
      case 4: {
         nir_def *idx = nir_imin(&b, nir_imax(&b, raw32, nir_imm_int(&b, 0)),
                                 nir_imm_int(&b, 4));
         dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
         break;
      }
      case 5: {
         nir_def *idx = nir_imax(&b, nir_imin(&b, raw32, nir_imm_int(&b, 4)),
                                 nir_imm_int(&b, 0));
         dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
         break;
      }
      case 6: {
         /* Callee stack_ptr (128) + (shader_call_data_offset (-64) + amul(idx, 12))
          * == 64 + amul(idx, 12) in [64, 112], disjoint from payload word 0. */
         nir_def *idx = nir_umin(&b, raw32, nir_imm_int(&b, 4));
         nir_def *rel = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12),
                                     (uint32_t)-64);
         dyn_off = nir_iadd_imm(&b, rel, 128);
         break;
      }
      }

      nir_def *dv = nir_load_scratch(&b, 1, 32, dyn_off, .align_mul = 4);
      nir_store_scratch(&b, raw32, nir_imm_int(&b, 0), .align_mul = 4,
                        .write_mask = 0x1);
      nir_def *p0 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, dv, p0),
                       nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      nir_validate_shader(b.shader, "after conv/clamp promo");
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 0 && d == 1);
      ralloc_free(b.shader);
   }

   /* 2. Negative safety: unclamped signed imin(raw, 3) can be negative -> fail closed. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "imin_neg_unsafe");
      b.shader->scratch_size = 128;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, 0x100000000ull),
                                              .align_mul = 4);
      nir_def *idx = nir_imin(&b, raw, nir_imm_int(&b, 3));
      nir_def *dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
      nir_def *dv = nir_load_scratch(&b, 1, 32, dyn_off, .align_mul = 4);
      nir_store_scratch(&b, raw, nir_imm_int(&b, 0), .align_mul = 4,
                        .write_mask = 0x1);
      nir_def *p0 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, dv, p0),
                       nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Negative safety: i2i32(1-bit bool) sign-extends true to -1 -> fail closed. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "i2i32_bool_unsafe");
      b.shader->scratch_size = 128;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, 0x100000000ull),
                                              .align_mul = 4);
      nir_def *idx = nir_i2i32(&b, nir_ine_imm(&b, raw, 0));
      nir_def *dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
      nir_def *dv = nir_load_scratch(&b, 1, 32, dyn_off, .align_mul = 4);
      nir_store_scratch(&b, raw, nir_imm_int(&b, 0), .align_mul = 4,
                        .write_mask = 0x1);
      nir_def *p0 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, dv, p0),
                       nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      ralloc_free(b.shader);
   }

   return true;
}

/* (l) End-to-end nir_lower_explicit_io on vec3[4] / vec3[5] temp arrays +
 * disjoint scalar payload words: proves nir_lower_explicit_io emits nir_op_amul
 * under agx_nir_options and hk_nir_promote_disjoint_scratch eliminates 100% of
 * scratch for vec3[4] via small-array bcsel expansion and promotes all 8
 * payload words while keeping vec3[5] dynamic. */
static bool
check_partial_scratch_end_to_end_explicit_io_vec3_array(void)
{
   const unsigned arr_lens[] = {4, 5};
   for (unsigned t = 0; t < ARRAY_SIZE(arr_lens); ++t) {
      const unsigned arr_len = arr_lens[t];

      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "e2e_explicit_io_vec3_amul");
      nir_def *in_va = nir_imm_int64(&b, 0x100000000ull);
      nir_def *raw = nir_load_global_constant(&b, 1, 32, in_va, .align_mul = 4);
      nir_def *v3 = nir_load_global_constant(&b, 3, 32, nir_iadd_imm(&b, in_va, 16),
                                             .align_mul = 4);

      const struct glsl_type *vec3_arr_type =
         glsl_array_type(glsl_vec_type(3), arr_len, 0);
      nir_variable *arr =
         nir_local_variable_create(b.impl, vec3_arr_type, "local_vec3_arr");

      nir_variable *payload[8];
      for (unsigned i = 0; i < 8; ++i)
         payload[i] = nir_local_variable_create(b.impl, glsl_uint_type(), "payload");

      for (unsigned i = 0; i < 8; ++i)
         nir_store_var(&b, payload[i], nir_iadd_imm(&b, raw, 10 + i), 0x1);

      nir_deref_instr *arr_deref = nir_build_deref_var(&b, arr);
      for (unsigned i = 0; i < arr_len; ++i) {
         nir_deref_instr *elem =
            nir_build_deref_array_imm(&b, arr_deref, i);
         nir_store_deref(&b, elem, nir_iadd_imm(&b, v3, i), 0x7);
      }

      nir_def *clamped_idx = nir_umin(&b, raw, nir_imm_int(&b, arr_len - 1));
      nir_deref_instr *dyn_elem =
         nir_build_deref_array(&b, arr_deref, clamped_idx);
      nir_def *dyn_v3 = nir_load_deref(&b, dyn_elem);

      nir_def *acc = nir_channel(&b, dyn_v3, 0);
      for (unsigned i = 0; i < 8; ++i)
         acc = nir_iadd(&b, acc, nir_load_var(&b, payload[i]));
      nir_store_global(&b, acc, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

      NIR_PASS(_, b.shader, nir_lower_vars_to_explicit_types,
               nir_var_function_temp, glsl_get_natural_size_align_bytes);
      NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_function_temp,
               nir_address_format_32bit_offset);
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      NIR_PASS(_, b.shader, nir_opt_algebraic);
      NIR_PASS(_, b.shader, nir_opt_dce);

      /* Verify nir_lower_explicit_io actually emitted nir_op_amul for vec3[N]. */
      bool saw_amul = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_amul)
               saw_amul = true;
         }
      }
      CHECK(saw_amul);

      unsigned pre_c = 0, pre_d = 0;
      count_scratch_ops(b.shader, &pre_c, &pre_d);
      CHECK(pre_c == 16 + arr_len); /* 8 payload stores + 8 payload loads + arr_len vec3 stores */
      CHECK(pre_d == 1);            /* 1 dynamic vec3 load */

      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      nir_validate_shader(b.shader, "after e2e explicit_io vec3 amul promo");

      unsigned post_c = 0, post_d = 0;
      count_scratch_ops(b.shader, &post_c, &post_d);
      if (arr_len <= 4) {
         CHECK(post_c == 0);
         CHECK(post_d == 0);
         CHECK(b.shader->scratch_size == 0);
      } else {
         CHECK(post_c == arr_len);
         CHECK(post_d == 1);
      }

      ralloc_free(b.shader);
   }
   return true;
}

/* (m) Regression safety checks:
 * 1. 32<->64-bit phi cycle P = phi(0, u2u32(umin(u2u64(iadd(P, 1)), N))) must
 *    not recurse infinitely and must fail closed cleanly.
 * 2. bcsel hint on X whose arm reaches X through a loop phi must be dropped at
 *    the phi (prev = phi(0, X) holds the previous iteration's unbounded X).
 * 3. i2i32 of a possibly-negative 16-bit value must fail closed. */
static bool
check_partial_scratch_cycle_hint_and_i16_safety(void)
{
   /* 1. 32<->64-bit phi cycle: P = phi(0, u2u32(umin(u2u64(iadd(P, 1)), N))). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "phi_cycle_u32_u64");
      b.shader->scratch_size = 128;
      nir_def *in_va = nir_imm_int64(&b, 0x100000000ull);
      nir_def *raw64 = nir_load_global_constant(&b, 1, 64, in_va, .align_mul = 8);
      nir_def *trip = nir_load_global_constant(&b, 1, 32,
                                               nir_iadd_imm(&b, in_va, 8),
                                               .align_mul = 4);

      nir_store_scratch(&b, trip, nir_imm_int(&b, 0), .align_mul = 4,
                        .write_mask = 0x1);

      nir_variable *pv = nir_local_variable_create(b.impl, glsl_uint_type(), "p");
      nir_store_var(&b, pv, nir_imm_int(&b, 0), 0x1);
      nir_push_loop(&b);
      {
         nir_def *p = nir_load_var(&b, pv);
         nir_push_if(&b, nir_uge(&b, p, trip));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_def *dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, p, 12), 64);
         nir_def *dv = nir_load_scratch(&b, 1, 32, dyn_off, .align_mul = 4);
         nir_store_global(&b, dv, nir_imm_int64(&b, 0x200000004ull), .align_mul = 4);
         nir_def *next_p = nir_u2u32(
            &b, nir_umin(&b, nir_u2u64(&b, nir_iadd_imm(&b, p, 1)), raw64));
         nir_store_var(&b, pv, next_p, 0x1);
      }
      nir_pop_loop(&b, NULL);

      nir_def *p0 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
      nir_store_global(&b, p0, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      nir_validate_shader(b.shader, "32<->64 phi cycle");
      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Loop-carried bcsel hint: x = phi(raw, 0), prev = phi(0, x).
    * On iteration 1, x == 0 satisfies ult(x, 4), but prev holds iteration 0's
    * unbounded raw value; hints must be dropped at the phi so this fails closed. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "bcsel_loop_carried_hint");
      b.shader->scratch_size = 128;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, 0x100000000ull),
                                              .align_mul = 4);

      nir_store_scratch(&b, raw, nir_imm_int(&b, 0), .align_mul = 4,
                        .write_mask = 0x1);

      nir_variable *xv = nir_local_variable_create(b.impl, glsl_uint_type(), "x");
      nir_variable *prevv =
         nir_local_variable_create(b.impl, glsl_uint_type(), "prev");
      nir_store_var(&b, xv, raw, 0x1);
      nir_store_var(&b, prevv, nir_imm_int(&b, 0), 0x1);
      nir_push_loop(&b);
      {
         nir_def *x = nir_load_var(&b, xv);
         nir_def *prev = nir_load_var(&b, prevv);
         nir_def *idx =
            nir_bcsel(&b, nir_ult_imm(&b, x, 4), prev, nir_imm_int(&b, 3));
         nir_def *dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
         nir_def *dv = nir_load_scratch(&b, 1, 32, dyn_off, .align_mul = 4);
         nir_store_global(&b, dv, nir_imm_int64(&b, 0x200000004ull), .align_mul = 4);
         nir_push_if(&b, nir_ieq_imm(&b, x, 0));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_store_var(&b, prevv, x, 0x1);
         nir_store_var(&b, xv, nir_imm_int(&b, 0), 0x1);
      }
      nir_pop_loop(&b, NULL);

      nir_def *p0 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
      nir_store_global(&b, p0, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      nir_validate_shader(b.shader, "loop-carried bcsel hint");
      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. i2i32 of a possibly-negative 16-bit value (both unconstrained and
    * clamped at the sign-bit boundary 0x8000) must fail closed. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "i2i32_i16_neg_unsafe");
      b.shader->scratch_size = 128;
      nir_def *raw16 = nir_load_global_constant(&b, 1, 16,
                                                nir_imm_int64(&b, 0x100000000ull),
                                                .align_mul = 2);
      nir_def *src16 = mode == 0
         ? raw16
         : nir_umin(&b, raw16, nir_imm_intN_t(&b, 0x8000, 16));
      nir_def *idx = nir_i2i32(&b, src16);
      nir_def *dyn_off = nir_iadd_imm(&b, nir_amul_imm(&b, idx, 12), 64);
      nir_def *dv = nir_load_scratch(&b, 1, 32, dyn_off, .align_mul = 4);
      nir_store_scratch(&b, nir_imm_int(&b, 7), nir_imm_int(&b, 0),
                        .align_mul = 4, .write_mask = 0x1);
      nir_def *p0 = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, dv, p0),
                       nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);

      nir_validate_shader(b.shader, "i2i32 possibly-negative 16-bit");
      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      ralloc_free(b.shader);
   }

   return true;
}

/* Verify hk_nir_promote_disjoint_scratch() preserves shader->constant_data and
 * nir_intrinsic_load_constant untouched while promoting disjoint static scratch
 * slots alongside both constant-value and runtime-value residual scratch stores. */
static bool
check_partial_scratch_preserves_load_constant(void)
{
   /* Test both full elimination (4-element dynamic array, mask 3) and partial
    * promotion with residual scratch (8-element dynamic array, mask 7). */
   const uint32_t dyn_masks[] = {3, 7};
   for (unsigned t = 0; t < ARRAY_SIZE(dyn_masks); ++t) {
      const uint32_t dyn_mask = dyn_masks[t];

      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "rt_const_plus_scratch");
      const uint32_t lut[16] = {
         0x11110000u, 0x11110001u, 0x11110002u, 0x11110003u,
         0x11110004u, 0x11110005u, 0x11110006u, 0x11110007u,
         0x11110008u, 0x11110009u, 0x1111000au, 0x1111000bu,
         0x1111000cu, 0x1111000du, 0x1111000eu, 0x1111000fu,
      };
      b.shader->constant_data_size = sizeof(lut);
      b.shader->constant_data = ralloc_memdup(b.shader, lut, sizeof(lut));
      b.shader->scratch_size = 64;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *idx = nir_iand_imm(&b, nir_channel(&b, gid, 0), 15);
      nir_def *cval = nir_load_constant(&b, 1, 32, nir_imul_imm(&b, idx, 4),
                                        .base = 0, .range = sizeof(lut),
                                        .align_mul = 4);

      /* Disjoint static scratch at offset 0 (promotable to SSA). */
      nir_store_scratch(&b, cval, nir_imm_int(&b, 0), .align_mul = 4,
                        .write_mask = 0x1);

      /* Dynamic array at [16..32) or [16..48) with one constant-value store and
       * one runtime store, plus a dynamic load. */
      nir_store_scratch(&b, nir_imm_int(&b, 0x42u), nir_imm_int(&b, 16),
                        .align_mul = 4, .write_mask = 0x1);
      nir_store_scratch(&b, nir_channel(&b, gid, 1), nir_imm_int(&b, 20),
                        .align_mul = 4, .write_mask = 0x1);
      nir_def *dyn_idx = nir_iand_imm(&b, nir_channel(&b, gid, 2), dyn_mask);
      nir_def *dyn_off = nir_iadd_imm(&b, nir_imul_imm(&b, dyn_idx, 4), 16);
      nir_def *dval = nir_load_scratch(&b, 1, 32, dyn_off, .align_mul = 4);

      nir_def *sval = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0),
                                       .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, sval, dval),
                       nir_imm_int64(&b, 0x300000000ull), .align_mul = 4);
      nir_validate_shader(b.shader, "before_const_plus_scratch");

      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      nir_validate_shader(b.shader, "after_const_plus_scratch");

      CHECK(b.shader->constant_data_size == sizeof(lut));
      CHECK(memcmp(b.shader->constant_data, lut, sizeof(lut)) == 0);

      unsigned load_const_cnt = 0, const_ld = 0, const_st = 0, dyn_ld = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_constant) {
               CHECK(nir_intrinsic_base(intr) == 0);
               CHECK(nir_intrinsic_range(intr) == sizeof(lut));
               load_const_cnt++;
            } else if (intr->intrinsic == nir_intrinsic_load_scratch) {
               if (nir_src_is_const(intr->src[0]))
                  const_ld++;
               else
                  dyn_ld++;
            } else if (intr->intrinsic == nir_intrinsic_store_scratch) {
               if (nir_src_is_const(intr->src[1]))
                  const_st++;
            }
         }
      }
      CHECK(load_const_cnt == 1);
      CHECK(const_ld == 0);
      if (dyn_mask < 4) {
         CHECK(const_st == 0);
         CHECK(dyn_ld == 0);
         CHECK(b.shader->scratch_size == 0);
      } else {
         CHECK(const_st == 2); /* tainted offsets 16 and 20 kept */
         CHECK(dyn_ld == 1);
      }

      ralloc_free(b.shader);
   }
   return true;
}

/* Helper: substitute a specific constant index for load_global_constant at
 * idx_va (and optionally cond_va for branch condition), constant-fold a clone
 * of `shader`, and return the constant value stored to out_va. */
static bool
eval_promoted_store_global_u32(nir_shader *shader, uint64_t idx_va,
                               uint32_t idx_val, uint64_t cond_va,
                               uint32_t cond_val, uint64_t out_va,
                               uint32_t *out_res)
{
   nir_shader *clone = nir_shader_clone(NULL, shader);
   nir_function_impl *impl = nir_shader_get_entrypoint(clone);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_global_constant ||
             !nir_src_is_const(intr->src[0]))
            continue;
         uint64_t va = nir_src_as_uint(intr->src[0]);
         if (va == idx_va || (cond_va && va == cond_va)) {
            b.cursor = nir_before_instr(instr);
            uint32_t v = va == idx_va ? idx_val : cond_val;
            nir_def_rewrite_uses(&intr->def,
                                 nir_imm_intN_t(&b, v, intr->def.bit_size));
            nir_instr_remove(instr);
         }
      }
   }
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, clone, nir_opt_constant_folding);
      NIR_PASS(progress, clone, nir_opt_algebraic);
      NIR_PASS(progress, clone, nir_opt_copy_prop);
      NIR_PASS(progress, clone, nir_opt_dead_cf);
      NIR_PASS(progress, clone, nir_opt_remove_phis);
      NIR_PASS(progress, clone, nir_opt_undef);
      NIR_PASS(progress, clone, nir_opt_dce);
   } while (progress);

   bool found = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_global &&
             nir_src_is_const(intr->src[1]) &&
             nir_src_as_uint(intr->src[1]) == out_va &&
             nir_src_is_const(intr->src[0])) {
            *out_res = nir_src_as_uint(intr->src[0]);
            found = true;
         }
      }
   }
   ralloc_free(clone);
   return found;
}

/* Verify small read-only-dynamic array bcsel expansion on BOTH the
 * explicit-scratch path (hk_nir_promote_disjoint_scratch) and the per-stage
 * function_temp path (hk_nir_lower_small_readonly_temp_arrays). */
static bool
check_small_readonly_array_bcsel(void)
{
   const uint64_t idx_va = 0x100000000ull;
   const uint64_t cond_va = 0x100000008ull;
   const uint64_t out_va = 0x200000000ull;

   /* 1. 4-element read-only-dynamic runtime array via load/store_scratch ->
    * 0 remaining scratch ops, scratch_size == 0, exact values for idx 0..3. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "ro_small_4_runtime");
      b.shader->scratch_size = 32;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, idx_va),
                                              .align_mul = 4);
      nir_def *vals[4] = {
         nir_iadd_imm(&b, raw, 100u),
         nir_iadd_imm(&b, raw, 200u),
         nir_iadd_imm(&b, raw, 300u),
         nir_iadd_imm(&b, raw, 400u),
      };
      for (unsigned i = 0; i < 4; ++i)
         nir_store_scratch(&b, vals[i], nir_imm_int(&b, 16 + i * 4),
                           .align_mul = 4, .write_mask = 0x1);
      nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 3));
      nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, idx, 2), 16);
      nir_def *ld = nir_load_scratch(&b, 1, 32, off, .align_mul = 4);
      nir_store_global(&b, ld, nir_imm_int64(&b, out_va), .align_mul = 4);

      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      nir_validate_shader(b.shader, "ro_small_4_runtime");
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 0 && d == 0 && b.shader->scratch_size == 0);
      for (uint32_t k = 0; k < 5; ++k) {
         uint32_t got = 0;
         CHECK(eval_promoted_store_global_u32(b.shader, idx_va, k, 0, 0,
                                              out_va, &got));
         uint32_t clamped = k < 3 ? k : 3;
         CHECK(got == k + (clamped + 1u) * 100u);
      }
      ralloc_free(b.shader);
   }

   /* 2. Dynamic store aliasing the 4-element range MUST be refused (stays
    * dynamic scratch). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "ro_small_4_dyn_store");
      b.shader->scratch_size = 32;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, idx_va),
                                              .align_mul = 4);
      for (unsigned i = 0; i < 4; ++i)
         nir_store_scratch(&b, nir_imm_int(&b, 10 + i),
                           nir_imm_int(&b, 16 + i * 4), .align_mul = 4,
                           .write_mask = 0x1);
      nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 3));
      nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, idx, 2), 16);
      nir_store_scratch(&b, raw, off, .align_mul = 4, .write_mask = 0x1);
      nir_def *ld = nir_load_scratch(&b, 1, 32, off, .align_mul = 4);
      nir_store_global(&b, ld, nir_imm_int64(&b, out_va), .align_mul = 4);

      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 4 && d == 2);
      ralloc_free(b.shader);
   }

   /* 3. Unbounded index MUST be refused (stays dynamic scratch). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "ro_small_unbounded");
      b.shader->scratch_size = 32;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, idx_va),
                                              .align_mul = 4);
      for (unsigned i = 0; i < 4; ++i)
         nir_store_scratch(&b, nir_imm_int(&b, i + 1),
                           nir_imm_int(&b, i * 4), .align_mul = 4,
                           .write_mask = 0x1);
      nir_def *off = nir_imul_imm(&b, raw, 4);
      nir_def *ld = nir_load_scratch(&b, 1, 32, off, .align_mul = 4);
      nir_store_global(&b, ld, nir_imm_int64(&b, out_va), .align_mul = 4);

      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 4 && d == 1);
      ralloc_free(b.shader);
   }

   /* 4. > 4 choices (5 elements: umin(raw, 4)) MUST be refused. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "ro_small_5_elem");
      b.shader->scratch_size = 32;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, idx_va),
                                              .align_mul = 4);
      for (unsigned i = 0; i < 5; ++i)
         nir_store_scratch(&b, nir_imm_int(&b, i + 1),
                           nir_imm_int(&b, i * 4), .align_mul = 4,
                           .write_mask = 0x1);
      nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 4));
      nir_def *ld = nir_load_scratch(&b, 1, 32, nir_imul_imm(&b, idx, 4),
                                     .align_mul = 4);
      nir_store_global(&b, ld, nir_imm_int64(&b, out_va), .align_mul = 4);

      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 5 && d == 1);
      ralloc_free(b.shader);
   }

   /* 5. OOB candidate slot (base=8, stride=4, 4 elems -> end=24 > scratch=20),
    * volatile/coherent load, and misaligned 32-bit load (off=2+idx*4) MUST all
    * be refused. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "ro_small_refuse_sound");
      b.shader->scratch_size = mode == 0 ? 20 : 32;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, idx_va),
                                              .align_mul = 4);
      nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 3));
      uint32_t base = mode == 0 ? 8 : (mode == 3 ? 2 : 0);
      enum gl_access_qualifier acc =
         mode == 1 ? ACCESS_VOLATILE : (mode == 2 ? ACCESS_COHERENT : 0);
      nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, idx, 2), base);
      nir_def *ld = nir_load_scratch(&b, 1, 32, off, .access = acc,
                                     .align_mul = mode == 3 ? 2 : 4);
      nir_store_global(&b, ld, nir_imm_int64(&b, out_va), .align_mul = 4);

      CHECK(!hk_nir_promote_disjoint_scratch(b.shader));
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 0 && d == 1);
      ralloc_free(b.shader);
   }

   /* 6. Vector (vec4[4]), 16-bit (f16/u16[4]), 8-bit stride-1 (u8[4]), and
    * 64-bit (u64[4]) loads + cross-block if/else constant stores -> 0 scratch
    * ops, scratch_size == 0, and exact value preserved on every branch/index. */
   {
      /* 6a. Cross-block constant stores + vec4[4] dynamic load. */
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "ro_small_vec4_xblock");
      b.shader->scratch_size = 64;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, idx_va),
                                              .align_mul = 4);
      nir_def *cnd = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, cond_va),
                                              .align_mul = 4);
      nir_push_if(&b, nir_ine_imm(&b, cnd, 0));
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *v = nir_imm_ivec4(&b, 10 + i, 20 + i, 30 + i, 40 + i);
         nir_store_scratch(&b, v, nir_imm_int(&b, i * 16), .align_mul = 16,
                           .write_mask = 0xf);
      }
      nir_push_else(&b, NULL);
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *v = nir_imm_ivec4(&b, 110 + i, 120 + i, 130 + i, 140 + i);
         nir_store_scratch(&b, v, nir_imm_int(&b, i * 16), .align_mul = 16,
                           .write_mask = 0xf);
      }
      nir_pop_if(&b, NULL);

      nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 3));
      nir_def *v4 = nir_load_scratch(&b, 4, 32, nir_ishl_imm(&b, idx, 4),
                                     .align_mul = 16);
      nir_def *sum = nir_iadd(&b, nir_iadd(&b, nir_channel(&b, v4, 0),
                                           nir_channel(&b, v4, 1)),
                              nir_iadd(&b, nir_channel(&b, v4, 2),
                                       nir_channel(&b, v4, 3)));
      nir_store_global(&b, sum, nir_imm_int64(&b, out_va), .align_mul = 4);

      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      nir_validate_shader(b.shader, "ro_small_vec4_xblock");
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 0 && d == 0 && b.shader->scratch_size == 0);
      for (uint32_t branch = 0; branch < 2; ++branch) {
         for (uint32_t k = 0; k < 4; ++k) {
            uint32_t got = 0;
            CHECK(eval_promoted_store_global_u32(b.shader, idx_va, k, cond_va,
                                                 branch, out_va, &got));
            uint32_t base = branch ? 0u : 400u;
            CHECK(got == base + 100u + 4u * k);
         }
      }
      ralloc_free(b.shader);
   }
   {
      /* 6b. 16-bit u16[4] (offsets 0, 2, 4, 6) and 8-bit u8[4] (stride 1 at
       * offsets 8, 9, 10, 11) and 64-bit u64[4] (offsets 16..48). */
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "ro_small_subword_u64");
      b.shader->scratch_size = 48;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, idx_va),
                                              .align_mul = 4);
      nir_def *idx = nir_umin(&b, raw, nir_imm_int(&b, 3));
      for (unsigned i = 0; i < 4; ++i) {
         nir_store_scratch(&b, nir_imm_intN_t(&b, 0x100u + i, 16),
                           nir_imm_int(&b, i * 2), .align_mul = 2,
                           .write_mask = 0x1);
         nir_store_scratch(&b, nir_imm_intN_t(&b, 0x10u + i, 8),
                           nir_imm_int(&b, 8 + i), .align_mul = 1,
                           .write_mask = 0x1);
         nir_store_scratch(&b, nir_imm_int64(&b, 0x10000ull + i),
                           nir_imm_int(&b, 16 + i * 8), .align_mul = 8,
                           .write_mask = 0x1);
      }
      nir_def *l16 = nir_load_scratch(&b, 1, 16, nir_ishl_imm(&b, idx, 1),
                                      .align_mul = 2);
      nir_def *l8 = nir_load_scratch(&b, 1, 8, nir_iadd_imm(&b, idx, 8),
                                     .align_mul = 1);
      nir_def *l64 = nir_load_scratch(&b, 1, 64,
                                      nir_iadd_imm(&b, nir_ishl_imm(&b, idx, 3), 16),
                                      .align_mul = 8);
      nir_def *sum = nir_iadd(&b, nir_iadd(&b, nir_u2u32(&b, l16),
                                           nir_u2u32(&b, l8)),
                              nir_u2u32(&b, l64));
      nir_store_global(&b, sum, nir_imm_int64(&b, out_va), .align_mul = 4);

      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      nir_validate_shader(b.shader, "ro_small_subword_u64");
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 0 && d == 0 && b.shader->scratch_size == 0);
      for (uint32_t k = 0; k < 4; ++k) {
         uint32_t got = 0;
         CHECK(eval_promoted_store_global_u32(b.shader, idx_va, k, 0, 0,
                                              out_va, &got));
         CHECK(got == (0x100u + k) + (0x10u + k) + (0x10000u + k));
      }
      ralloc_free(b.shader);
   }

   /* 7. Mixed shader: 4-element read-only-dynamic array at [0..16) + disjoint
    * 8-element dynamic-store array at [32..64) -> [0..16) fully promoted to
    * SSA while [32..64) stays dynamic scratch. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "ro_small_mixed_disjoint");
      b.shader->scratch_size = 64;
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, idx_va),
                                              .align_mul = 4);
      for (unsigned i = 0; i < 4; ++i)
         nir_store_scratch(&b, nir_iadd_imm(&b, raw, 50 + i),
                           nir_imm_int(&b, i * 4), .align_mul = 4,
                           .write_mask = 0x1);
      nir_def *idx4 = nir_umin(&b, raw, nir_imm_int(&b, 3));
      nir_def *v4 = nir_load_scratch(&b, 1, 32, nir_ishl_imm(&b, idx4, 2),
                                     .align_mul = 4);

      nir_def *idx8 = nir_umin(&b, raw, nir_imm_int(&b, 7));
      nir_def *off8 = nir_iadd_imm(&b, nir_ishl_imm(&b, idx8, 2), 32);
      nir_store_scratch(&b, raw, off8, .align_mul = 4, .write_mask = 0x1);
      nir_def *v8 = nir_load_scratch(&b, 1, 32, off8, .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, v4, v8), nir_imm_int64(&b, out_va),
                       .align_mul = 4);

      CHECK(hk_nir_promote_disjoint_scratch(b.shader));
      nir_validate_shader(b.shader, "ro_small_mixed_disjoint");
      unsigned c = 0, d = 0;
      count_scratch_ops(b.shader, &c, &d);
      CHECK(c == 0 && d == 2);
      ralloc_free(b.shader);
   }

   /* 8. Per-stage Path A (hk_nir_lower_small_readonly_temp_arrays): lowers
    * float[4], f16[4], mat4 with const stores + dynamic load to SSA; refuses
    * dynamic-store float[4], float[5], and escaping copy_deref temp arrays. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "stage_ro_small_arrays");
      nir_def *raw = nir_load_global_constant(&b, 1, 32,
                                              nir_imm_int64(&b, idx_va),
                                              .align_mul = 4);
      nir_variable *f4 = nir_local_variable_create(
         b.impl, glsl_array_type(glsl_uint_type(), 4, 0), "f4");
      nir_variable *h4 = nir_local_variable_create(
         b.impl, glsl_array_type(glsl_uint16_t_type(), 4, 0), "h4");
      nir_variable *m4 = nir_local_variable_create(
         b.impl, glsl_matrix_type(GLSL_TYPE_FLOAT, 4, 4), "m4");
      nir_variable *dyn_st = nir_local_variable_create(
         b.impl, glsl_array_type(glsl_uint_type(), 4, 0), "dyn_st");
      nir_variable *f5 = nir_local_variable_create(
         b.impl, glsl_array_type(glsl_uint_type(), 5, 0), "f5");

      nir_deref_instr *f4_d = nir_build_deref_var(&b, f4);
      nir_deref_instr *h4_d = nir_build_deref_var(&b, h4);
      nir_deref_instr *m4_d = nir_build_deref_var(&b, m4);
      nir_deref_instr *ds_d = nir_build_deref_var(&b, dyn_st);
      nir_deref_instr *f5_d = nir_build_deref_var(&b, f5);
      for (unsigned i = 0; i < 4; ++i) {
         nir_store_deref(&b, nir_build_deref_array_imm(&b, f4_d, i),
                         nir_iadd_imm(&b, raw, 10 + i), 0x1);
         nir_store_deref(&b, nir_build_deref_array_imm(&b, h4_d, i),
                         nir_imm_intN_t(&b, 20 + i, 16), 0x1);
         nir_store_deref(&b, nir_build_deref_array_imm(&b, m4_d, i),
                         nir_imm_ivec4(&b, 30 + i, 0, 0, 0), 0xf);
      }
      nir_store_deref(&b, nir_build_deref_array(&b, ds_d, raw), raw, 0x1);
      for (unsigned i = 0; i < 5; ++i)
         nir_store_deref(&b, nir_build_deref_array_imm(&b, f5_d, i),
                         nir_imm_int(&b, 40 + i), 0x1);

      nir_def *r_f4 = nir_load_deref(&b, nir_build_deref_array(&b, f4_d, raw));
      nir_def *r_h4 = nir_load_deref(&b, nir_build_deref_array(&b, h4_d, raw));
      nir_def *r_m4 = nir_load_deref(&b, nir_build_deref_array(&b, m4_d, raw));
      nir_def *r_ds = nir_load_deref(&b, nir_build_deref_array(&b, ds_d, raw));
      nir_def *r_f5 = nir_load_deref(&b, nir_build_deref_array(&b, f5_d, raw));
      nir_def *acc = nir_iadd(&b, nir_iadd(&b, r_f4, nir_u2u32(&b, r_h4)),
                              nir_iadd(&b, nir_channel(&b, r_m4, 0),
                                       nir_iadd(&b, r_ds, r_f5)));
      nir_store_global(&b, acc, nir_imm_int64(&b, out_va), .align_mul = 4);

      unsigned expanded = 0;
      CHECK(hk_nir_lower_small_readonly_temp_arrays(b.shader, &expanded));
      CHECK(expanded == 3); /* f4, h4, m4 lowered; dyn_st and f5 untouched */
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);
      NIR_PASS(_, b.shader, nir_remove_dead_variables, nir_var_function_temp,
               NULL);
      nir_validate_shader(b.shader, "stage_ro_small_arrays");

      unsigned remaining = 0;
      nir_foreach_function_temp_variable(v, b.impl) {
         CHECK(v == dyn_st || v == f5);
         remaining++;
      }
      CHECK(remaining == 2);
      ralloc_free(b.shader);
   }

   return true;
}

static bool
check_unused_proceed_elision(const struct hk_m5_rt_hw_config *hw)
{
   /* Case 0: single unused rq_proceed with bcsel(cond, 0x19, 0x98) and
    * committed loads only -> must elide candidates (CullNoOpaque | SkipAABBs)
    * and drop dir_zero / candidate drain code. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "rq_unused_proceed");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x100000000ull), .align_mul = 8);
      nir_def *dir = nir_load_global(
         &b, 3, 32, nir_imm_int64(&b, 0x180000000ull), .align_mul = 4);
      nir_def *q = new_query(&b, "q");

      nir_def *flags;
      if (mode == 1) {
         flags = nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask |
                                    SpvRayFlagsTerminateOnFirstHitKHRMask);
      } else {
         nir_def *cond = opaque_condition(&b, 0);
         flags = nir_bcsel(&b, cond,
                           nir_imm_int(&b, SpvRayFlagsOpaqueKHRMask |
                                              SpvRayFlagsSkipClosestHitShaderKHRMask |
                                              SpvRayFlagsCullBackFacingTrianglesKHRMask),
                           nir_imm_int(&b, SpvRayFlagsSkipClosestHitShaderKHRMask |
                                              SpvRayFlagsCullBackFacingTrianglesKHRMask |
                                              SpvRayFlagsCullNoOpaqueKHRMask));
      }
      nir_rq_initialize(&b, q, as, flags, nir_imm_int(&b, 0xfc),
                        nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f), nir_imm_float(&b, 0.0f),
                        dir, nir_imm_float(&b, 100.0f));
      /* Single call with unused return value. */
      (void)nir_rq_proceed(&b, 1, q);

      if (mode == 2) {
         /* Negative: reading candidate intersection_type must keep candidates. */
         nir_def *ct = nir_rq_load(&b, 1, 32, q, .committed = false,
                                   .ray_query_value = nir_ray_query_value_intersection_type);
         nir_store_global(&b, ct, nir_imm_int64(&b, 0x300000000ull), .align_mul = 4);
      } else if (mode == 3) {
         /* Negative: second proceed with observed return value must keep candidates. */
         nir_def *p2 = nir_rq_proceed(&b, 1, q);
         nir_store_global(&b, nir_b2i32(&b, p2), nir_imm_int64(&b, 0x300000000ull),
                          .align_mul = 4);
      }

      nir_def *ht = nir_rq_load(&b, 1, 32, q, .committed = true,
                                .ray_query_value = nir_ray_query_value_intersection_type);
      nir_store_global(&b, ht, nir_imm_int64(&b, 0x200000000ull), .align_mul = 4);
      if (mode == 0)
         store_committed_t(&b, q, 4);

      CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
      nir_validate_shader(b.shader, "after unused proceed elision");

      bool saw_skip_aabb = false;
      bool saw_vis_only = false;
      bool saw_skip_tri_clear = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
                nir_src_num_components(intr->src[0]) == 4 &&
                !nir_src_is_const(intr->src[1])) {
               nir_scalar f1 = nir_scalar_chase_movs(
                  nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_STATUS_B / 4));
               nir_scalar f2 = nir_scalar_chase_movs(
                  nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4));
               if (nir_scalar_is_const(f1) &&
                   (nir_scalar_as_uint(f1) & HK_M5_RT_S10_VISIBILITY_ONLY))
                  saw_vis_only = true;
               struct hk_m5_rt_flag_bits fb = hk_m5_rt_analyze_flags(f2);
               if ((fb.ones & (SpvRayFlagsCullNoOpaqueKHRMask |
                               SpvRayFlagsSkipAABBsKHRMask)) ==
                   (SpvRayFlagsCullNoOpaqueKHRMask |
                    SpvRayFlagsSkipAABBsKHRMask))
                  saw_skip_aabb = true;
               if (fb.zeros & SpvRayFlagsSkipTrianglesKHRMask)
                  saw_skip_tri_clear = true;
            }
         }
      }
      if (mode == 0) {
         CHECK(saw_skip_aabb);
         CHECK(!saw_vis_only);
         CHECK(saw_skip_tri_clear);
      } else if (mode == 1) {
         CHECK(saw_skip_aabb);
         CHECK(saw_vis_only);
         CHECK(saw_skip_tri_clear);
      } else {
         CHECK(!saw_skip_aabb);
         CHECK(!saw_vis_only);
      }
      ralloc_free(b.shader);
   }
   return true;
}

static bool
check_rotated_pure_preheader_and_cand_coalesce(const struct hk_m5_rt_hw_config *hw)
{
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "rq_rot_prehdr");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *as = nir_load_global_constant(
         &b, 1, 64, nir_imm_int64(&b, 0x100000000ull), .align_mul = 8);
      nir_def *dir = nir_load_global(
         &b, 3, 32, nir_imm_int64(&b, 0x180000000ull), .align_mul = 4);
      nir_def *q = new_query(&b, "q");
      nir_rq_initialize(&b, q, as,
                        nir_imm_int(&b, SpvRayFlagsSkipClosestHitShaderKHRMask),
                        nir_imm_int(&b, 0xff),
                        nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f), nir_imm_float(&b, 0.0f),
                        dir, nir_imm_float(&b, 100.0f));

      nir_def *p0 = nir_rq_proceed(&b, 1, q);
      /* Pure constant emitted after p0 before `if (p0)` (matches NIR placement). */
      nir_def *scale = nir_imm_float(&b, 2.0f);
      nir_push_if(&b, p0);
      {
         /* Pure loop-invariant pre-header in n0 (mode 0) vs side-effecting store
          * in n0 (mode 1, must fail closed). */
         nir_def *len = nir_fmul(&b, nir_fsqrt(&b, nir_fdot3(&b, dir, dir)), scale);
         if (mode == 1) {
            nir_store_global(&b, len, nir_imm_int64(&b, 0x350000000ull),
                             .align_mul = 4);
         }
         nir_loop *loop = nir_push_loop(&b);
         {
            nir_def *ct = nir_rq_load(&b, 1, 32, q, .committed = false,
                                      .ray_query_value = nir_ray_query_value_intersection_type);
            nir_push_if(&b, nir_ieq_imm(&b, ct, 0));
            {
               /* Multi-field candidate reads including duplicate barycentrics. */
               nir_def *sbt = nir_rq_load(
                  &b, 1, 32, q, .committed = false,
                  .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
               nir_def *geom = nir_rq_load(
                  &b, 1, 32, q, .committed = false,
                  .ray_query_value = nir_ray_query_value_intersection_geometry_index);
               nir_def *prim = nir_rq_load(
                  &b, 1, 32, q, .committed = false,
                  .ray_query_value = nir_ray_query_value_intersection_primitive_index);
               nir_def *bary0 = nir_rq_load(
                  &b, 2, 32, q, .committed = false,
                  .ray_query_value = nir_ray_query_value_intersection_barycentrics);
               nir_def *bary1 = nir_rq_load(
                  &b, 2, 32, q, .committed = false,
                  .ray_query_value = nir_ray_query_value_intersection_barycentrics);
               nir_def *t = nir_rq_load(
                  &b, 1, 32, q, .committed = false,
                  .ray_query_value = nir_ray_query_value_intersection_t);
               nir_def *score = nir_fadd(
                  &b, nir_fadd(&b, nir_channel(&b, bary0, 0), nir_channel(&b, bary1, 1)),
                  nir_fmul(&b, t, len));
               nir_def *id_mix = nir_iadd(&b, sbt, nir_iadd(&b, geom, prim));
               nir_push_if(&b, nir_iand(&b, nir_fgt_imm(&b, score, 0.5f),
                                        nir_ine_imm(&b, id_mix, 0)));
               {
                  nir_rq_confirm_intersection(&b, q);
               }
               nir_pop_if(&b, NULL);
            }
            nir_pop_if(&b, NULL);

            nir_def *p1 = nir_rq_proceed(&b, 1, q);
            nir_push_if(&b, p1);
            nir_push_else(&b, NULL);
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);
         }
         nir_pop_loop(&b, loop);
      }
      nir_pop_if(&b, NULL);

      store_committed_t(&b, q, 0);

      CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
      nir_validate_shader(b.shader, "after rotated pure preheader lowering");

      bool saw_skip_aabb = false;
      unsigned total_non_touch_scs_loads = 0;
      unsigned vec4_non_touch_scs_loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_scs_indexed_agx &&
                nir_src_num_components(intr->src[0]) == 4 &&
                !nir_src_is_const(intr->src[1])) {
               nir_scalar f1 = nir_scalar_chase_movs(
                  nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_STATUS_B / 4));
               nir_scalar f2 = nir_scalar_chase_movs(
                  nir_get_scalar(intr->src[0].ssa, HK_M5_RT_S10_FLAGS_B / 4));
               if (nir_scalar_is_const(f1) && nir_scalar_as_uint(f1) == 0u &&
                   nir_scalar_is_const(f2)) {
                  uint32_t fl = nir_scalar_as_uint(f2);
                  if ((fl & SpvRayFlagsSkipAABBsKHRMask) &&
                      !(fl & SpvRayFlagsCullNoOpaqueKHRMask))
                     saw_skip_aabb = true;
               }
            }
            if (intr->intrinsic == nir_intrinsic_load_scs_indexed_agx &&
                !(nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH)) {
               total_non_touch_scs_loads++;
               if (intr->def.num_components == 4)
                  vec4_non_touch_scs_loads++;
            }
         }
      }
      if (mode == 0) {
         CHECK(saw_skip_aabb);
         /* Launch (2) + p0 drain (3) + p1 drain (3) + coalesced alpha body
          * (2 vec4 loads for 6 candidate reads + 1 scalar t in confirm) = 11
          * total (vs 15 uncoalesced), with exactly 2 vec4 candidate loads. */
         CHECK(vec4_non_touch_scs_loads == 2);
         CHECK(total_non_touch_scs_loads == 11);
      } else {
         CHECK(!saw_skip_aabb);
      }

      /* Verify compilation on G17S for the optimized rotated alpha-test loop. */
      if (mode == 0) {
         b.shader->info.ray_queries = 0;
         agx_preprocess_nir(b.shader);
         struct agx_shader_key key = {
            .dev = {.chip = AGX_CHIP_G17S, .encoding = AGX_ISA_ENCODING_AGX3C},
            .reserved_preamble = 40,
            .agx3_native_cprog = true,
            .has_scratch = true,
            .max_scratch_B = 1u << 16,
         };
         struct agx_shader_part part = {0};
         CHECK(agx_compile_shader_nir(b.shader, &key, &part));
         CHECK(part.info.scratch_size == 0);
         printf("rotated pure-preheader alpha-test (g17s): %u bytes, %u registers, "
                "%u total scs loads (%u vec4)\n",
                part.info.binary_size, part.info.nr_gprs,
                total_non_touch_scs_loads, vec4_non_touch_scs_loads);
         free(part.binary);
      }
      ralloc_free(b.shader);
   }
   return true;
}

static bool
check_instance_transform_loads(const struct hk_m5_rt_hw_config *hw)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "rq_inst_xform");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *as = nir_load_global_constant(
      &b, 1, 64, nir_imm_int64(&b, 0x100000000ull), .align_mul = 8);
   nir_def *q = new_query(&b, "q");
   init(&b, q, as);
   proceed_all(&b, q);

   nir_def *sbt = nir_rq_load(
      &b, 1, 32, q, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
   nir_def *otw = nir_rq_load(
      &b, 3, 32, q, .committed = true, .column = 3,
      .ray_query_value = nir_ray_query_value_intersection_object_to_world);
   nir_def *oorg = nir_rq_load(
      &b, 3, 32, q, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_object_ray_origin);
   nir_def *odir = nir_rq_load(
      &b, 3, 32, q, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_object_ray_direction);
   nir_def *sum = nir_fadd(&b, otw, nir_fadd(&b, oorg, odir));
   nir_store_global(&b, nir_vec4(&b, nir_channel(&b, sum, 0),
                                 nir_channel(&b, sum, 1),
                                 nir_channel(&b, sum, 2), sbt),
                    nir_imm_int64(&b, 0x200000000ull), .align_mul = 16);

   CHECK(hk_nir_lower_m5_ray_queries(b.shader, hw));
   nir_validate_shader(b.shader, "after instance transform loads lowering");

   unsigned vec4_wto_loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_global &&
             intr->def.num_components == 4 &&
             nir_intrinsic_align_mul(intr) == 16)
            vec4_wto_loads++;
      }
   }
   /* 3 vec4 loads from WTO (CSE'd between object_ray_origin and direction) +
    * 1 vec4 AS root bounds load = >= 3 aligned vec4 loads. */
   CHECK(vec4_wto_loads >= 3);

   b.shader->info.ray_queries = 0;
   agx_preprocess_nir(b.shader);
   struct agx_shader_key key = {
      .dev = {.chip = AGX_CHIP_G17S, .encoding = AGX_ISA_ENCODING_AGX3C},
      .reserved_preamble = 40,
      .agx3_native_cprog = true,
      .has_scratch = true,
      .max_scratch_B = 1u << 16,
   };
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(b.shader, &key, &part));
   free(part.binary);
   ralloc_free(b.shader);
   return true;
}

int
main(void)
{
   struct hk_m5_rt_layout layout = {
      .cliques = HK_M5_RT_SHIPPED_CLIQUES,
      .depth = 232,
      .levels = 1,
      .user_B = 0,
      .driver_B = HK_M5_RT_S10_STRIDE_B,
   };
   uint64_t packed = hk_m5_rt_pack_layout(&layout);
   uint32_t stacks_end = 0, driver_end = 0, total_B = 0;
   CHECK(hk_m5_rt_layout_ends(packed, &stacks_end, &driver_end, &total_B));
   struct hk_m5_rt_hw_config hw = {
      .scs_layout = packed,
      .cliques = layout.cliques,
      .stacks_end = stacks_end,
      .driver_end = driver_end,
      .user_start = driver_end + layout.cliques * 256u,
      .levels = layout.levels,
      .user_B = layout.user_B,
      .driver_B = layout.driver_B,
   };
   struct hk_m5_rt rt = {
      .layout = layout,
      .scs_layout = packed,
      .stacks_end = stacks_end,
      .driver_end = driver_end,
      .user_start = hw.user_start,
   };
   glsl_type_singleton_init_or_ref();
   bool ok = check(false, NULL) && check(true, NULL) &&
             check(false, &hw) && check(true, &hw) &&
             check_owner_guard(&hw) &&
             check_workgroup_clique_fallback(&hw) &&
             check_hit_payload_no_loop_carry(&hw) &&
             check_disjoint_hw_traversal(&hw) &&
             check_coalesced_opaque(&hw) &&
             check_loop_liveness(&hw, 0) && check_loop_liveness(&hw, 1) &&
             check_loop_liveness(&hw, 2) && check_loop_liveness(&hw, 3) &&
             check_candidate_elision(&hw, 0) && check_candidate_elision(&hw, 1) &&
             check_candidate_elision(&hw, 2) && check_candidate_elision(&hw, 3) &&
             check_candidate_elision(&hw, 4) &&
             check_direction_and_aabb_specialization(&hw, true) &&
             check_direction_and_aabb_specialization(&hw, false) &&
             check_triangle_only_early_continue(&hw, 0) &&
             check_triangle_only_early_continue(&hw, 1) &&
             check_triangle_only_early_continue(&hw, 2) &&
             check_triangle_only_early_continue(&hw, 3) &&
             check_triangle_only_early_continue(&hw, 4) &&
             check_coalesced_per_site(&hw) &&
             check_aabb_side_effect(&hw) &&
             check_resume_keeps_committed_t(&hw) &&
             check_eager_launch(&hw, 0) && check_eager_launch(&hw, 1) &&
             check_eager_launch(&hw, 2) && check_eager_launch(&hw, 3) &&
             check_eager_launch(&hw, 4) &&
             check_unrotate_proceed_loops(&hw, 0) &&
             check_unrotate_proceed_loops(&hw, 1) &&
             check_unrotate_proceed_loops(&hw, 2) &&
             check_unrotate_proceed_loops(&hw, 3) &&
             check_unrotate_proceed_loops(&hw, 4) &&
             check_unused_proceed_elision(&hw) &&
             check_rotated_pure_preheader_and_cand_coalesce(&hw) &&
             check_instance_transform_loads(&hw) &&
             check_visibility_only_detection(&hw) &&
             check_trace_ray_drain_only(&hw) &&
             check_trace_ray_mixed_order(&hw, true, false) &&
             check_trace_ray_mixed_order(&hw, false, false) &&
             check_trace_ray_mixed_order(&hw, true, true) &&
             check_trace_ray_mixed_order(&hw, false, true) &&
             check_many_sequential_queries(&hw) &&
             check_partial_scratch_mixed() &&
             check_partial_scratch_unbounded_fail_closed() &&
             check_partial_scratch_partial_width_and_unaligned() &&
             check_partial_scratch_bcsel_fold() &&
             check_partial_scratch_strided_gaps() &&
             check_partial_scratch_strided_cross_word_and_16bit() &&
             check_partial_scratch_strided_masked_64bit() &&
             check_partial_scratch_strided_wrap_cycle_and_unknown() &&
             check_partial_scratch_amul_interval_and_strided() &&
             check_partial_scratch_bcsel_clamp_patterns() &&
             check_partial_scratch_conversions_and_signed_clamps() &&
             check_partial_scratch_end_to_end_explicit_io_vec3_array() &&
             check_partial_scratch_cycle_hint_and_i16_safety() &&
             check_partial_scratch_preserves_load_constant() &&
             check_small_readonly_array_bcsel() &&
             check_position_fetch(NULL, false) &&
             check_position_fetch(NULL, true) &&
             check_position_fetch(&hw, false) &&
             check_position_fetch(&hw, true) &&
             check_shared_sw_array(true) &&
             check_shared_sw_array(false) &&
             check_g18g_gfx_short_stack() &&
             check_callback_chip("tri", AGX_CHIP_G17S, hk_m5_rt_build_tri_program(&rt)) &&
             check_callback_chip("tri", AGX_CHIP_G17C, hk_m5_rt_build_tri_program(&rt)) &&
             check_callback("aabb", hk_m5_rt_build_aabb_program(&rt)) &&
             check_callback("nop", hk_m5_rt_build_nop_program(&rt));
   glsl_type_singleton_decref();
   if (!ok)
      return 1;
   printf("m5 ray query lowering: ok\n");
   return 0;
}
