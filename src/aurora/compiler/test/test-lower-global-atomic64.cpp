/* SPDX-License-Identifier: MIT */
/*
 * Tests for agx_nir_lower_global_atomic64(): 64-bit global atomics and
 * ACCESS_ATOMIC 64-bit global loads/stores lowered to a striped 32-bit device
 * spinlock table.
 */
#include <cstdlib>
#include <gtest/gtest.h>
#include "agx3_pack.h"
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_debug.h"
#include "agx_nir.h"
}

namespace {

constexpr uint32_t kLockRootOffset = 0x400u;

nir_builder
make_cs(const char *name = "global_atomic64")
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                     "%s", name);
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.io_lowered = true;
   return b;
}

nir_builder
make_fs(const char *name = "global_atomic64_fs")
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                     "%s", name);
   b.shader->info.io_lowered = true;
   return b;
}

unsigned
count_intr(const nir_shader *s, nir_intrinsic_op op, unsigned bit_size = 0)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != op)
               continue;
            if (bit_size) {
               const unsigned bs = (op == nir_intrinsic_store_global)
                                      ? nir_src_bit_size(intr->src[0])
                                      : intr->def.bit_size;
               if (bs != bit_size)
                  continue;
            }
            ++n;
         }
      }
   }
   return n;
}

unsigned
count_device_fences(const nir_shader *s, unsigned sem)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_barrier)
               continue;
            if (nir_intrinsic_execution_scope(intr) == SCOPE_NONE &&
                nir_intrinsic_memory_scope(intr) == SCOPE_DEVICE &&
                (nir_intrinsic_memory_semantics(intr) & sem) == sem &&
                (nir_intrinsic_memory_modes(intr) &
                 (nir_var_mem_global | nir_var_mem_ssbo)) ==
                   (nir_var_mem_global | nir_var_mem_ssbo)) {
               ++n;
            }
         }
      }
   }
   return n;
}

bool
lower_root_for_compile(nir_builder *b, nir_intrinsic_instr *intr, void *)
{
   b->cursor = nir_before_instr(&intr->instr);
   if (intr->intrinsic == nir_intrinsic_load_root_agx) {
      nir_def_replace(&intr->def, nir_load_preamble(b, 1, 64, .base = 0));
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_depth_never_agx) {
      nir_def_replace(&intr->def, nir_imm_intN_t(b, 0, intr->def.bit_size));
      return true;
   }
   return false;
}

struct ChipTarget {
   const char *name;
   enum agx_chip chip;
   enum agx_isa_encoding encoding;
   bool emit_agx3d;
};

static const ChipTarget kAllTargets[] = {
   {"G13G-AGX2", AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2, false},
   {"G15S-AGX3B", AGX_CHIP_G15S, AGX_ISA_ENCODING_AGX3B, false},
   {"G16G-AGX3B", AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B, false},
   {"G17P-AGX3B", AGX_CHIP_G17P, AGX_ISA_ENCODING_AGX3B, false},
   {"G17S-AGX3C", AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C, false},
   {"G18G-AGX3D", AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C, true},
};

void
preprocess_for_target(nir_shader *s, const ChipTarget &t)
{
   if (t.emit_agx3d)
      agx_preprocess_nir_g18g(s);
   else if (t.encoding == AGX_ISA_ENCODING_AGX3C)
      agx_preprocess_nir_m5_chip(s, t.chip);
   else if (t.encoding == AGX_ISA_ENCODING_AGX3B)
      agx_preprocess_nir_native(s, t.chip);
   else
      agx_preprocess_nir_for_encoding(s, t.encoding);
}

TEST(GlobalAtomic64, NoOpWithoutAtomic64OrZeroOffset)
{
   nir_builder b = make_cs("noop");
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                            nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
   nir_def *v = nir_load_global(&b, 1, 64, addr, .align_mul = 8);
   nir_store_global(&b, v, addr, .write_mask = 1, .align_mul = 8);
   nir_def *a32 = nir_global_atomic(&b, 32, addr, nir_imm_int(&b, 1),
                                    .atomic_op = nir_atomic_op_iadd);
   nir_store_global(&b, a32, addr, .write_mask = 1, .align_mul = 4);

   EXPECT_FALSE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
   nir_validate_shader(b.shader, "noop");
   ralloc_free(b.shader);

   nir_builder b0 = make_cs("zero_offset");
   nir_def *zaddr = nir_imm_int64(&b0, 0x2000000);
   nir_def *old = nir_global_atomic(&b0, 64, zaddr, nir_imm_int64(&b0, 1),
                                    .atomic_op = nir_atomic_op_iadd);
   nir_store_global(&b0, old, zaddr, .write_mask = 1, .align_mul = 8);
   EXPECT_FALSE(agx_nir_lower_global_atomic64(b0.shader, 0));
   ralloc_free(b0.shader);
}

TEST(GlobalAtomic64, AllInt64AtomicOpsLowerCleanly)
{
   static const nir_atomic_op ops[] = {
      nir_atomic_op_iadd, nir_atomic_op_imin, nir_atomic_op_umin,
      nir_atomic_op_imax, nir_atomic_op_umax, nir_atomic_op_iand,
      nir_atomic_op_ior,  nir_atomic_op_ixor, nir_atomic_op_xchg,
      nir_atomic_op_cmpxchg,
   };

   for (nir_atomic_op op : ops) {
      nir_builder b = make_cs("all_int_ops");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                               nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
      nir_def *val = nir_u2u64(&b, idx);
      nir_def *old =
         op == nir_atomic_op_cmpxchg
            ? nir_global_atomic_swap(&b, 64, addr, val,
                                     nir_iadd_imm(&b, val, 1), .atomic_op = op)
            : nir_global_atomic(&b, 64, addr, val, .atomic_op = op);
      nir_store_global(&b, old, nir_iadd_imm(&b, addr, 1024), .write_mask = 1,
                       .align_mul = 8);

      EXPECT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
         << "op=" << op;
      nir_validate_shader(b.shader, "global_atomic64 op");

      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 64), 0u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 64), 0u);
      /* One 32-bit cmpxchg acquire and one 32-bit xchg release. */
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 32), 1u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 32), 1u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_root_agx), 1u);
      /* 1 TTAS lock-word load + 2x32-bit payload loads. */
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 32), 3u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_global, 32), 2u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_is_helper_invocation), 0u);
      /* 1 acquire fence + 1 backoff fence (+ 1 load-before-store fence for xchg). */
      EXPECT_EQ(count_device_fences(b.shader, NIR_MEMORY_ACQUIRE |
                                                 NIR_MEMORY_MAKE_VISIBLE),
                op == nir_atomic_op_xchg ? 3u : 2u);
      EXPECT_EQ(count_device_fences(b.shader, NIR_MEMORY_RELEASE |
                                                 NIR_MEMORY_MAKE_AVAILABLE),
                1u);
      EXPECT_TRUE(b.shader->info.writes_memory);

      /* Idempotent: second pass is a no-op. */
      EXPECT_FALSE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
      ralloc_free(b.shader);
   }
}

TEST(GlobalAtomic64, AtomicLoadAndStoreLowerWhilePlainAccessesStay)
{
   nir_builder b = make_cs("atomic_load_store");
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                            nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
   const enum gl_access_qualifier atomic_acc =
      (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT);
   nir_def *ld = nir_load_global(&b, 1, 64, addr, .access = atomic_acc,
                                 .align_mul = 8);
   nir_store_global(&b, nir_iadd_imm(&b, ld, 7), nir_iadd_imm(&b, addr, 64),
                    .write_mask = 1, .access = atomic_acc, .align_mul = 8);
   /* Plain 64-bit load and store without ACCESS_ATOMIC stay unlowered. */
   nir_def *plain = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, addr, 128),
                                    .align_mul = 8);
   nir_store_global(&b, plain, nir_iadd_imm(&b, addr, 192), .write_mask = 1,
                    .align_mul = 8);

   EXPECT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
   nir_validate_shader(b.shader, "atomic load/store");

   /* Two spinlocks (one for atomic load, one for atomic store). */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 32), 2u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 32), 2u);
   /* Two TTAS lock-word loads + two 32-bit loads for atomic load. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 32), 4u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_global, 32), 2u);
   /* Plain 64-bit load + 2 root lock-table 64-bit loads = 3; plain 64-bit store = 1. */
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 64), 3u);
   EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_global, 64), 1u);

   EXPECT_FALSE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
   ralloc_free(b.shader);

   /* Read-only shader with only 64-bit ACCESS_ATOMIC load must mark writes_memory
    * because acquiring the spinlock writes the lock table. */
   nir_builder bro = make_fs("atomic_load_only_fs");
   nir_def *ald = nir_load_global(&bro, 1, 64, nir_imm_int64(&bro, 0x2000000),
                                  .access = atomic_acc, .align_mul = 8);
   nir_io_semantics sem = {};
   sem.location = FRAG_RESULT_DATA0;
   nir_store_output(&bro, nir_u2f32(&bro, nir_unpack_64_2x32_split_x(&bro, ald)),
                    nir_imm_int(&bro, 0), .write_mask = 1, .io_semantics = sem);
   bro.shader->info.writes_memory = false;
   EXPECT_TRUE(agx_nir_lower_global_atomic64(bro.shader, kLockRootOffset));
   EXPECT_TRUE(bro.shader->info.writes_memory);
   EXPECT_EQ(count_intr(bro.shader, nir_intrinsic_is_helper_invocation), 1u);
   nir_validate_shader(bro.shader, "fs atomic load only");
   ralloc_free(bro.shader);
}

TEST(GlobalAtomic64, FragmentHelperGuardAndCompile)
{
   for (const ChipTarget &t : kAllTargets) {
      nir_builder b = make_fs("fs_helper_guard");
      nir_def *addr = nir_imm_int64(&b, 0x2000000);
      nir_def *old = nir_global_atomic(&b, 64, addr, nir_imm_int64(&b, 1),
                                       .atomic_op = nir_atomic_op_iadd);
      nir_def *swp = nir_global_atomic_swap(
         &b, 64, nir_iadd_imm(&b, addr, 8), old, nir_iadd_imm(&b, old, 2),
         .atomic_op = nir_atomic_op_cmpxchg);
      const enum gl_access_qualifier atomic_acc =
         (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT);
      nir_def *ald = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, addr, 16),
                                     .access = atomic_acc, .align_mul = 8);
      nir_store_global(&b, nir_iadd(&b, swp, ald), nir_iadd_imm(&b, addr, 24),
                       .write_mask = 1, .access = atomic_acc, .align_mul = 8);

      ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
         << t.name;
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_is_helper_invocation), 4u)
         << t.name;
      nir_validate_shader(b.shader, "fs helper guard");

      preprocess_for_target(b.shader, t);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_is_helper_invocation), 0u)
         << t.name;
      nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                                 nir_metadata_control_flow, nullptr);
      agx_nir_lower_discard_zs_emit(b.shader);
      agx_nir_lower_sample_mask(b.shader);

      struct agx_shader_key key = {};
      key.dev.chip = t.chip;
      key.dev.encoding = t.encoding;
      key.dev.emit_agx3d = t.emit_agx3d;
      key.dev.needs_g13x_coherency = U_TRISTATE_NO;
      key.reserved_preamble = 16;
      key.no_preamble = true;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
         << t.name << ": " << agx_last_compile_refusal();
      ASSERT_NE(part.binary, nullptr) << t.name;
      EXPECT_TRUE(part.info.uses_global_atomics) << t.name;
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(GlobalAtomic64, CompileToBinaryAcrossAllArchitectures)
{
   static const nir_atomic_op ops[] = {
      nir_atomic_op_iadd, nir_atomic_op_imin, nir_atomic_op_umin,
      nir_atomic_op_imax, nir_atomic_op_umax, nir_atomic_op_iand,
      nir_atomic_op_ior,  nir_atomic_op_ixor, nir_atomic_op_xchg,
      nir_atomic_op_cmpxchg,
   };

   for (const ChipTarget &t : kAllTargets) {
      for (nir_atomic_op op : ops) {
         nir_builder b = make_cs("compile_all_arch");
         nir_def *idx = nir_load_local_invocation_index(&b);
         nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                                  nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
         nir_def *val = nir_u2u64(&b, idx);
         nir_def *old =
            op == nir_atomic_op_cmpxchg
               ? nir_global_atomic_swap(&b, 64, addr, val,
                                        nir_iadd_imm(&b, val, 1),
                                        .atomic_op = op)
               : nir_global_atomic(&b, 64, addr, val, .atomic_op = op);
         nir_store_global(&b, old, nir_iadd_imm(&b, addr, 1024),
                          .write_mask = 1, .align_mul = 8);

         ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
            << t.name << " op=" << op;
         nir_validate_shader(b.shader, "compile_all_arch");
         preprocess_for_target(b.shader, t);
         nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                                    nir_metadata_control_flow, nullptr);

         struct agx_shader_key key = {};
         key.dev.chip = t.chip;
         key.dev.encoding = t.encoding;
         key.dev.emit_agx3d = t.emit_agx3d;
         key.dev.needs_g13x_coherency = U_TRISTATE_NO;
         key.reserved_preamble = 16;
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << " op=" << op << ": " << agx_last_compile_refusal();
         ASSERT_NE(part.binary, nullptr) << t.name << " op=" << op;
         EXPECT_TRUE(part.info.uses_global_atomics) << t.name << " op=" << op;
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(GlobalAtomic64, XchgOrdersLoadBeforeStore)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "xchg_order");
   nir_def *addr = nir_imm_int64(&b, UINT64_C(0x200000000));
   nir_def *old = nir_global_atomic(&b, 64, addr, nir_imm_int64(&b, 2),
                                    .access = (enum gl_access_qualifier)(
                                       ACCESS_ATOMIC | ACCESS_COHERENT),
                                    .atomic_op = nir_atomic_op_xchg);
   nir_store_global(&b, old, nir_imm_int64(&b, UINT64_C(0x300000000)),
                    .write_mask = 1, .align_mul = 8);

   ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
   nir_validate_shader(b.shader, "after xchg lowering");

   unsigned phase = 0; /* 0: cmpxchg, 1: 2 loads, 2: barrier, 3: 2 stores */
   unsigned loads = 0, stores = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (phase == 0 &&
                intr->intrinsic == nir_intrinsic_global_atomic_swap) {
               phase = 1;
            } else if (phase == 1 &&
                       intr->intrinsic == nir_intrinsic_load_global &&
                       intr->def.bit_size == 32) {
               if (++loads == 2)
                  phase = 2;
            } else if (phase == 2 && intr->intrinsic == nir_intrinsic_barrier) {
               phase = 3;
            } else if (phase == 3 &&
                       intr->intrinsic == nir_intrinsic_store_global &&
                       nir_src_bit_size(intr->src[0]) == 32) {
               if (++stores == 2)
                  phase = 4;
            }
         }
      }
   }
   EXPECT_EQ(phase, 4u);
   ralloc_free(b.shader);
}

TEST(GlobalAtomic64, G13XCoherencyCompile)
{
   nir_builder b = make_cs("g13x_coherency");
   nir_def *idx = nir_load_local_invocation_index(&b);
   nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                            nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
   nir_def *old = nir_global_atomic(&b, 64, addr, nir_u2u64(&b, idx),
                                    .access = ACCESS_COHERENT,
                                    .atomic_op = nir_atomic_op_iadd);
   nir_store_global(&b, old, nir_iadd_imm(&b, addr, 1024),
                    .write_mask = 1, .access = (enum gl_access_qualifier)(ACCESS_ATOMIC | ACCESS_COHERENT),
                    .align_mul = 8);

   ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
   nir_validate_shader(b.shader, "g13x_coherency");
   agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);
   nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                              nir_metadata_control_flow, nullptr);

   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G13X;
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.needs_g13x_coherency = U_TRISTATE_YES;
   key.reserved_preamble = 16;
   key.no_preamble = true;
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
      << agx_last_compile_refusal();
   ASSERT_NE(part.binary, nullptr);
   EXPECT_TRUE(part.info.uses_global_atomics);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(GlobalAtomic64, UnusedMinMaxEarlyOutAndCompile)
{
   static const nir_atomic_op ops[] = {
      nir_atomic_op_imin,
      nir_atomic_op_umin,
      nir_atomic_op_imax,
      nir_atomic_op_umax,
   };

   for (nir_atomic_op op : ops) {
      nir_builder b = make_cs("unused_minmax_cs");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                               nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
      nir_def *val = nir_u2u64(&b, idx);
      nir_global_atomic(&b, 64, addr, val, .atomic_op = op);

      ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
         << "op=" << op;
      nir_validate_shader(b.shader, "unused_minmax_cs");

      /* 2 high-word early-out loads (pre-loop + post-backoff retry) +
       * 1 TTAS lock-word load + 2x32-bit critical-section payload loads. */
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 32), 5u)
         << "op=" << op;
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_store_global, 32), 2u)
         << "op=" << op;
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 32), 1u)
         << "op=" << op;
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 32), 1u)
         << "op=" << op;
      ralloc_free(b.shader);
   }

   for (const ChipTarget &t : kAllTargets) {
      for (nir_atomic_op op : ops) {
         nir_builder b = make_fs("unused_minmax_fs");
         nir_def *addr = nir_imm_int64(&b, 0x2000000);
         nir_def *val = nir_imm_int64(&b, UINT64_C(0x3f80000000000001));
         nir_global_atomic(&b, 64, addr, val, .atomic_op = op);

         ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset))
            << t.name << " op=" << op;
         nir_validate_shader(b.shader, "unused_minmax_fs");
         preprocess_for_target(b.shader, t);
         nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                                    nir_metadata_control_flow, nullptr);
         agx_nir_lower_discard_zs_emit(b.shader);
         agx_nir_lower_sample_mask(b.shader);

         struct agx_shader_key key = {};
         key.dev.chip = t.chip;
         key.dev.encoding = t.encoding;
         key.dev.emit_agx3d = t.emit_agx3d;
         key.dev.needs_g13x_coherency = U_TRISTATE_NO;
         key.reserved_preamble = 16;
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << " op=" << op << ": " << agx_last_compile_refusal();
         ASSERT_NE(part.binary, nullptr) << t.name << " op=" << op;
         EXPECT_TRUE(part.info.uses_global_atomics) << t.name << " op=" << op;
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

TEST(GlobalAtomic64, DeadPhiWrapperStillEnablesMinMaxEarlyOut)
{
   /* Predicated image/buffer 64-bit atomics lowered before DCE often leave a
    * dead nir_if_phi(global, 0) consuming the atomic def. Verify early-out
    * still triggers when the phi is dead, and does not trigger when used. */
   for (bool phi_used : {false, true}) {
      nir_builder b = make_cs("dead_phi_minmax");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                               nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
      nir_def *val = nir_u2u64(&b, idx);
      nir_def *zero = nir_imm_int64(&b, 0);

      nir_push_if(&b, nir_ine_imm(&b, idx, 0));
      nir_def *res = nir_global_atomic(&b, 64, addr, val,
                                       .atomic_op = nir_atomic_op_umax);
      nir_pop_if(&b, NULL);
      nir_def *phi = nir_if_phi(&b, res, zero);
      if (phi_used) {
         nir_store_global(&b, phi, nir_iadd_imm(&b, addr, 1024),
                          .write_mask = 1, .align_mul = 8);
      }

      ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
      nir_validate_shader(b.shader, "dead_phi_minmax");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 32),
                phi_used ? 3u : 5u);
      ralloc_free(b.shader);
   }

   /* An ALU result consumed only by a nir_if condition (if_use) is live and
    * must NOT trigger the unused-result early-out. */
   {
      nir_builder b = make_cs("if_cond_use_minmax");
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_iadd(&b, nir_imm_int64(&b, 0x2000000),
                               nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
      nir_def *val = nir_u2u64(&b, idx);
      nir_def *old = nir_global_atomic(&b, 64, addr, val,
                                       .atomic_op = nir_atomic_op_umax);
      nir_push_if(&b, nir_ieq_imm(&b, old, 0));
      nir_store_global(&b, nir_imm_int(&b, 1), nir_iadd_imm(&b, addr, 1024),
                       .write_mask = 1, .align_mul = 4);
      nir_pop_if(&b, NULL);

      ASSERT_TRUE(agx_nir_lower_global_atomic64(b.shader, kLockRootOffset));
      nir_validate_shader(b.shader, "if_cond_use_minmax");
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_global, 32), 3u);
      ralloc_free(b.shader);
   }
}

TEST(GlobalAtomic64, NativeAgx3MinMaxEndToEnd)
{
   static const ChipTarget targets[] = {
      {"G16G", AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B, false},
      {"G17G", AGX_CHIP_G17G, AGX_ISA_ENCODING_AGX3C, false},
      {"G18G", AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3C, true},
   };
   static const nir_atomic_op ops[] = {
      nir_atomic_op_umin,
      nir_atomic_op_imin,
      nir_atomic_op_umax,
      nir_atomic_op_imax,
   };

   for (const ChipTarget &t : targets) {
      for (nir_atomic_op op : ops) {
         /* Compute shader with dynamic index, small constant offset, large
          * constant offset (> INT16_MAX bytes), and dead nir_if_phi wrapper. */
         nir_builder b = make_cs("native_agx3_minmax_cs");
         nir_def *idx = nir_load_local_invocation_index(&b);
         nir_def *base = nir_imm_int64(&b, 0x2000000);
         nir_def *val = nir_pack_64_2x32_split(&b, idx, nir_iadd_imm(&b, idx, 7));

         nir_def *addr_dyn =
            nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, idx, 3)));
         nir_global_atomic(&b, 64, addr_dyn, val, .atomic_op = op);
         nir_global_atomic(&b, 64, nir_iadd_imm(&b, base, 40), val,
                           .atomic_op = op);
         nir_global_atomic(&b, 64, nir_iadd_imm(&b, base, 262149 * 8), val,
                           .atomic_op = op);

         nir_def *zero = nir_imm_int64(&b, 0);
         nir_push_if(&b, nir_ine_imm(&b, idx, 0));
         nir_def *pred =
            nir_global_atomic(&b, 64, addr_dyn, val, .atomic_op = op);
         nir_pop_if(&b, NULL);
         (void)nir_if_phi(&b, pred, zero);

         /* Dead phi use is rewritten to undef, while all 4 atomics stay native. */
         ASSERT_TRUE(
            agx_nir_lower_global_atomic64_ex(b.shader, kLockRootOffset, true))
            << t.name << " op=" << op;
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 64), 4u)
            << t.name << " op=" << op;
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 32), 0u)
            << t.name << " op=" << op;
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_load_root_agx), 0u)
            << t.name << " op=" << op;
         nir_validate_shader(b.shader, "native_agx3_minmax_cs");

         preprocess_for_target(b.shader, t);
         struct agx_shader_key key = {};
         key.dev.chip = t.chip;
         key.dev.encoding = t.encoding;
         key.dev.emit_agx3d = t.emit_agx3d;
         key.dev.needs_g13x_coherency = U_TRISTATE_NO;
         key.reserved_preamble = 16;
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << " op=" << op << ": " << agx_last_compile_refusal();
         ASSERT_NE(part.binary, nullptr) << t.name << " op=" << op;
         EXPECT_TRUE(part.info.uses_global_atomics) << t.name << " op=" << op;
         free(part.binary);
         ralloc_free(b.shader);
      }

      /* Fragment shader with native unused-result 64-bit umax compiles cleanly
       * with helper-write protection. */
      {
         nir_builder b = make_fs("native_agx3_minmax_fs");
         nir_def *addr = nir_imm_int64(&b, 0x2000000);
         nir_global_atomic(&b, 64, addr, nir_imm_int64(&b, 0x123456789abcdef0ull),
                           .atomic_op = nir_atomic_op_umax);
         b.shader->info.writes_memory = true;

         EXPECT_FALSE(
            agx_nir_lower_global_atomic64_ex(b.shader, kLockRootOffset, true))
            << t.name;
         EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 64), 1u)
            << t.name;
         preprocess_for_target(b.shader, t);
         nir_shader_intrinsics_pass(b.shader, lower_root_for_compile,
                                    nir_metadata_control_flow, nullptr);
         agx_nir_lower_discard_zs_emit(b.shader);
         agx_nir_lower_sample_mask(b.shader);

         struct agx_shader_key key = {};
         key.dev.chip = t.chip;
         key.dev.encoding = t.encoding;
         key.dev.emit_agx3d = t.emit_agx3d;
         key.dev.needs_g13x_coherency = U_TRISTATE_NO;
         key.reserved_preamble = 16;
         key.no_preamble = true;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << t.name << ": " << agx_last_compile_refusal();
         ASSERT_NE(part.binary, nullptr) << t.name;
         EXPECT_TRUE(part.info.uses_global_atomics) << t.name;
         free(part.binary);
         ralloc_free(b.shader);
      }
   }

   /* Mixed shader (unused-result umax + returning iadd) must lower BOTH
    * through the spinlock so concurrent accesses to the same address cannot
    * tear. */
   {
      nir_builder b = make_cs("mixed_minmax_and_iadd");
      nir_def *addr = nir_imm_int64(&b, 0x2000000);
      nir_global_atomic(&b, 64, addr, nir_imm_int64(&b, 5),
                        .atomic_op = nir_atomic_op_umax);
      nir_def *old = nir_global_atomic(&b, 64, addr, nir_imm_int64(&b, 1),
                                       .atomic_op = nir_atomic_op_iadd);
      nir_store_global(&b, old, nir_iadd_imm(&b, addr, 64), .write_mask = 1,
                       .align_mul = 8);

      ASSERT_TRUE(agx_nir_lower_global_atomic64_ex(b.shader, kLockRootOffset, true));
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic, 64), 0u);
      EXPECT_EQ(count_intr(b.shader, nir_intrinsic_global_atomic_swap, 32), 2u);
      nir_validate_shader(b.shader, "mixed_minmax_and_iadd");
      ralloc_free(b.shader);
   }
}

} // namespace
