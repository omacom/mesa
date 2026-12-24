/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/*
 * AGX device atomics are 32-bit only across AGX2 and AGX3.  To support
 * VK_KHR_shader_atomic_int64 (shaderBufferInt64Atomics) and 64-bit float
 * buffer atomics (lowered via 64-bit global cmpxchg loops), lower 64-bit
 * integer global atomics and 64-bit ACCESS_ATOMIC global loads/stores to a
 * striped 32-bit spinlock array in device memory (65536 dwords = 256 KiB),
 * whose GPU virtual address is published through the root descriptor table.
 *
 * SIMT deadlock freedom & starvation avoidance: each active lane performs a
 * test-and-test-and-set (coherent load == 0 before issuing cmpxchg 0 -> 1).
 * The device acquire fence, 2x32-bit coherent/volatile critical section,
 * device release fence, and atomic xchg unlock (1 -> 0) complete within the
 * acquired branch, setting a per-lane completion flag.  Winning lanes break
 * out via a shallow top-level loop exit before any backoff runs, while
 * contending lanes execute bounded exponential device-fence backoff (1..64)
 * before retrying so spinning subgroups yield the core scheduler and never
 * saturate the L2 atomic unit or starve the lock holder.
 *
 * Unused-result 64-bit min/max atomics (such as UE5 Nanite VisBuffer depth
 * tests) additionally perform a lock-free coherent 32-bit high-word early-out
 * before acquiring the spinlock and after each backoff retry, and all 64-bit
 * min/max atomics skip redundant coherent stores when the value is unchanged.
 *
 * Fragment shaders guard the entire spinlock with !nir_is_helper_invocation()
 * so helper and demoted lanes never spin on or mutate memory (returning 0).
 */


static bool
atomic64_result_unused(const nir_def *def, unsigned depth)
{
   if (list_is_empty(&def->uses))
      return true;
   if (depth >= 4)
      return false;

   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src))
         return false;
      const nir_instr *parent = nir_src_use_instr(src);
      const nir_def *parent_def = NULL;
      if (parent->type == nir_instr_type_phi) {
         parent_def = &nir_instr_as_phi(parent)->def;
      } else if (parent->type == nir_instr_type_alu) {
         parent_def = &nir_instr_as_alu(parent)->def;
      } else {
         return false;
      }
      if (!atomic64_result_unused(parent_def, depth + 1))
         return false;
   }
   return true;
}

static bool
is_minmax_atomic_op(nir_atomic_op op)
{
   return op == nir_atomic_op_umax || op == nir_atomic_op_umin ||
          op == nir_atomic_op_imax || op == nir_atomic_op_imin;
}

static nir_def *
minmax_high_word_loses(nir_builder *b, nir_atomic_op op, nir_def *rhs_hi,
                       nir_def *cur_hi)
{
   switch (op) {
   case nir_atomic_op_umax:
      return nir_ult(b, rhs_hi, cur_hi);
   case nir_atomic_op_umin:
      return nir_ult(b, cur_hi, rhs_hi);
   case nir_atomic_op_imax:
      return nir_ilt(b, rhs_hi, cur_hi);
   case nir_atomic_op_imin:
      return nir_ilt(b, cur_hi, rhs_hi);
   default:
      UNREACHABLE("unexpected minmax atomic op");
   }
}

static bool
is_int_atomic_op(nir_atomic_op op)
{
   switch (op) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_imin:
   case nir_atomic_op_umin:
   case nir_atomic_op_imax:
   case nir_atomic_op_umax:
   case nir_atomic_op_iand:
   case nir_atomic_op_ior:
   case nir_atomic_op_ixor:
   case nir_atomic_op_xchg:
   case nir_atomic_op_cmpxchg:
      return true;
   default:
      return false;
   }
}

static bool
is_global_atomic64(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
      return intr->def.bit_size == 64 &&
             is_int_atomic_op(nir_intrinsic_atomic_op(intr));
   case nir_intrinsic_load_global:
      return intr->def.bit_size == 64 && intr->def.num_components == 1 &&
             (nir_intrinsic_access(intr) & ACCESS_ATOMIC);
   case nir_intrinsic_store_global:
      return nir_src_bit_size(intr->src[0]) == 64 &&
             intr->src[0].ssa->num_components == 1 &&
             (nir_intrinsic_access(intr) & ACCESS_ATOMIC);
   default:
      return false;
   }
}

static void
emit_device_fence(nir_builder *b, nir_memory_semantics semantics)
{
   nir_barrier(b, .execution_scope = SCOPE_NONE,
               .memory_scope = SCOPE_DEVICE,
               .memory_semantics = semantics,
               .memory_modes = nir_var_mem_global | nir_var_mem_ssbo);
}

static nir_def *
load_word(nir_builder *b, nir_def *addr, enum gl_access_qualifier extra_access)
{
   return nir_load_global(b, 1, 32, addr, .align_mul = 4,
                          .access = ACCESS_COHERENT | ACCESS_VOLATILE |
                                    extra_access);
}

static void
store_value(nir_builder *b, nir_def *value, nir_def *addr, nir_def *addr_hi,
            enum gl_access_qualifier extra_access)
{
   const enum gl_access_qualifier access =
      ACCESS_COHERENT | ACCESS_VOLATILE | extra_access;
   nir_store_global(b, nir_unpack_64_2x32_split_x(b, value), addr,
                    .write_mask = 1, .align_mul = 4, .access = access);
   nir_store_global(b, nir_unpack_64_2x32_split_y(b, value), addr_hi,
                    .write_mask = 1, .align_mul = 4, .access = access);
}

static nir_def *
build_lock_va(nir_builder *b, nir_def *addr, uint32_t lock_table_root_offset)
{
   nir_def *root_ptr =
      nir_iadd_imm(b, nir_load_root_agx(b), lock_table_root_offset);
   nir_def *table_va = nir_load_global(
      b, 1, 64, root_ptr, .align_mul = 8,
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                ACCESS_CAN_SPECULATE);

   nir_def *addr64 = nir_ushr_imm(b, addr, 3);
   nir_def *lo = nir_unpack_64_2x32_split_x(b, addr64);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, addr64);
   nir_def *h = nir_imul_imm(b, nir_ixor(b, lo, hi), 0x9e3779b1u);
   nir_def *slot = nir_iand_imm(b, nir_ixor(b, h, nir_ushr_imm(b, h, 16)),
                                AGX_GLOBAL_ATOMIC64_LOCKS - 1u);
   return nir_iadd(b, table_va, nir_u2u64(b, nir_ishl_imm(b, slot, 2)));
}

static nir_def *
emit_spinlock_body(nir_builder *b, nir_intrinsic_instr *intr, nir_def *addr,
                   uint32_t lock_table_root_offset,
                   enum gl_access_qualifier extra_access)
{
   const bool store = intr->intrinsic == nir_intrinsic_store_global;
   const bool swap = intr->intrinsic == nir_intrinsic_global_atomic_swap;
   const bool rmw = intr->intrinsic == nir_intrinsic_global_atomic;
   const enum gl_access_qualifier lock_access =
      ACCESS_COHERENT | ACCESS_VOLATILE | extra_access;
   const nir_atomic_op rmw_op =
      rmw ? nir_intrinsic_atomic_op(intr) : nir_atomic_op_iadd;
   const bool minmax = rmw && is_minmax_atomic_op(rmw_op);
   const bool minmax_unused = minmax && atomic64_result_unused(&intr->def, 0);

   nir_variable *result_var = NULL;
   if (!store) {
      result_var = nir_local_variable_create(b->impl, glsl_uint64_t_type(),
                                             "atomic64_old");
      nir_store_var(b, result_var, nir_imm_int64(b, 0), 1);
   }

   nir_def *addr_hi = nir_iadd_imm(b, addr, 4);
   nir_def *rhs_hi =
      minmax_unused ? nir_unpack_64_2x32_split_y(b, intr->src[1].ssa) : NULL;

   /* Lock-free 32-bit high-word early-out for unused-result 64-bit min/max:
    * if the coherent high word already beats rhs_hi strictly, the full 64-bit
    * comparison is guaranteed to be a no-op regardless of the low word, so
    * skip the lock-table lookup and spinlock completely. */
   nir_if *fast_if = NULL;
   if (minmax_unused) {
      nir_def *cur_hi = load_word(b, addr_hi, extra_access);
      nir_def *need_lock =
         nir_inot(b, minmax_high_word_loses(b, rmw_op, rhs_hi, cur_hi));
      fast_if = nir_push_if(b, need_lock);
   }

   nir_def *lock_addr = build_lock_va(b, addr, lock_table_root_offset);

   nir_variable *done_var =
      nir_local_variable_create(b->impl, glsl_bool_type(), "atomic64_done");
   nir_store_var(b, done_var, nir_imm_false(b), 1);

   nir_variable *backoff_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "atomic64_backoff");
   nir_store_var(b, backoff_var, nir_imm_int(b, 1), 1);

   nir_loop *loop = nir_push_loop(b);
   {
      /* Test-and-test-and-set: read the lock word with a coherent load before
       * issuing a write-intent cmpxchg so spinning subgroups do not saturate
       * the L2 atomic unit while another subgroup holds the lock. */
      nir_def *cur = load_word(b, lock_addr, extra_access);
      nir_if *maybe_free = nir_push_if(b, nir_ieq_imm(b, cur, 0));
      {
         nir_def *prev = nir_global_atomic_swap(
            b, 32, lock_addr, nir_imm_int(b, 0), nir_imm_int(b, 1),
            .atomic_op = nir_atomic_op_cmpxchg, .access = lock_access);

         nir_if *acquired = nir_push_if(b, nir_ieq_imm(b, prev, 0));
         {
            emit_device_fence(b, NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE);

            if (store) {
               store_value(b, intr->src[0].ssa, addr, addr_hi, extra_access);
            } else {
               nir_def *lo = load_word(b, addr, extra_access);
               nir_def *hi = load_word(b, addr_hi, extra_access);
               nir_def *old_val = nir_pack_64_2x32_split(b, lo, hi);
               nir_store_var(b, result_var, old_val, 1);

               if (swap) {
                  nir_def *cmp = intr->src[1].ssa;
                  nir_def *rep = intr->src[2].ssa;
                  nir_if *match = nir_push_if(b, nir_ieq(b, old_val, cmp));
                  {
                     store_value(b, rep, addr, addr_hi, extra_access);
                  }
                  nir_pop_if(b, match);
               } else if (rmw) {
                  nir_def *rhs = intr->src[1].ssa;
                  nir_def *next;
                  if (rmw_op == nir_atomic_op_xchg) {
                     /* xchg has no data dependency from old_val to rhs, so
                      * retire the 2x32-bit loads before issuing stores to the
                      * same VA. */
                     emit_device_fence(b, NIR_MEMORY_ACQUIRE |
                                          NIR_MEMORY_MAKE_VISIBLE);
                     next = rhs;
                  } else {
                     next = nir_build_alu2(b, nir_atomic_op_to_alu(rmw_op),
                                           old_val, rhs);
                  }
                  if (minmax) {
                     nir_if *changed = nir_push_if(b, nir_ine(b, next, old_val));
                     {
                        store_value(b, next, addr, addr_hi, extra_access);
                     }
                     nir_pop_if(b, changed);
                  } else {
                     store_value(b, next, addr, addr_hi, extra_access);
                  }
               }
            }

            emit_device_fence(b, NIR_MEMORY_RELEASE |
                                 NIR_MEMORY_MAKE_AVAILABLE);

            nir_global_atomic(b, 32, lock_addr, nir_imm_int(b, 0),
                              .atomic_op = nir_atomic_op_xchg,
                              .access = lock_access);

            nir_store_var(b, done_var, nir_imm_true(b), 1);
         }
         nir_pop_if(b, acquired);
      }
      nir_pop_if(b, maybe_free);

      /* Shallow top-level break: lanes that completed exit immediately without
       * paying any backoff; contending lanes yield before retrying. */
      nir_break_if(b, nir_load_var(b, done_var));

      nir_def *delay = nir_load_var(b, backoff_var);
      nir_variable *cnt_var =
         nir_local_variable_create(b->impl, glsl_uint_type(), "atomic64_cnt");
      nir_store_var(b, cnt_var, delay, 1);
      nir_loop *backoff_loop = nir_push_loop(b);
      {
         emit_device_fence(b, NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE);
         nir_def *rem = nir_iadd_imm(b, nir_load_var(b, cnt_var), -1);
         nir_store_var(b, cnt_var, rem, 1);
         nir_break_if(b, nir_ieq_imm(b, rem, 0));
      }
      nir_pop_loop(b, backoff_loop);

      nir_store_var(b, backoff_var,
                    nir_umin(b, nir_ishl_imm(b, delay, 1), nir_imm_int(b, 64)),
                    1);

      /* Re-check the high word after yielding so losing lanes exit lock-free
       * as soon as a winning lane publishes a strictly better value. */
      if (minmax_unused) {
         nir_def *cur_hi = load_word(b, addr_hi, extra_access);
         nir_break_if(b, minmax_high_word_loses(b, rmw_op, rhs_hi, cur_hi));
      }
   }
   nir_pop_loop(b, loop);

   if (fast_if)
      nir_pop_if(b, fast_if);

   return store ? NULL : nir_load_var(b, result_var);
}

static void
lower_global_atomic64_intr(nir_builder *b, nir_intrinsic_instr *intr,
                           uint32_t lock_table_root_offset)
{
   b->cursor = nir_before_instr(&intr->instr);

   const bool store = intr->intrinsic == nir_intrinsic_store_global;
   nir_def *addr = nir_get_io_offset_src(intr)->ssa;
   nir_def *old_val = NULL;

   if (b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      /* Guard the entire spinlock with !is_helper_invocation so helper and
       * demoted lanes never spin on or mutate memory. Mark the inner lock
       * atomics and payload accesses ACCESS_INCLUDE_HELPERS so
       * nir_lower_helper_writes() does not re-wrap them individually. */
      nir_def *active = nir_inot(b, nir_is_helper_invocation(b, 1));
      nir_def *zero = NULL;
      nir_if *active_if = nir_push_if(b, active);
      {
         old_val = emit_spinlock_body(b, intr, addr, lock_table_root_offset,
                                      ACCESS_INCLUDE_HELPERS);
      }
      if (!store) {
         nir_push_else(b, active_if);
         zero = nir_imm_int64(b, 0);
      }
      nir_pop_if(b, active_if);

      if (!store)
         old_val = nir_if_phi(b, old_val, zero);
   } else {
      old_val = emit_spinlock_body(b, intr, addr, lock_table_root_offset, 0);
   }

   if (store) {
      nir_instr_remove(&intr->instr);
   } else {
      nir_def_replace(&intr->def, old_val);
   }
}

static bool
is_native_minmax64(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_global_atomic &&
          intr->def.bit_size == 64 &&
          is_minmax_atomic_op(nir_intrinsic_atomic_op(intr)) &&
          atomic64_result_unused(&intr->def, 0);
}

bool
agx_nir_lower_global_atomic64_ex(nir_shader *shader,
                                 uint32_t lock_table_root_offset,
                                 bool native_minmax64)
{
   if (lock_table_root_offset == 0)
      return false;

   struct util_dynarray targets = UTIL_DYNARRAY_INIT;
   bool has_sw_atomic64 = false;

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!is_global_atomic64(intr))
               continue;
            util_dynarray_append(&targets, intr);
            if (!native_minmax64 || !is_native_minmax64(intr))
               has_sw_atomic64 = true;
         }
      }
   }

   if (util_dynarray_num_elements(&targets, nir_intrinsic_instr *) == 0) {
      util_dynarray_fini(&targets);
      return false;
   }

   /* If every 64-bit global atomic in this shader is an unused-result
    * UMIN/IMIN/UMAX/IMAX and the target supports native 64-bit min/max
    * device atomics (AGX3B f90=3), keep them native so they never spinlock.
    * Rewrite any dead phi/ALU uses of the atomic def to undef so backend
    * emission sees list_is_empty(&intr->def.uses) and emits a non-returning
    * atomic.  If the shader also contains a spinlock-lowered 64-bit atomic,
    * lower every 64-bit atomic in the shader through the spinlock so mixed
    * operations on the same address cannot tear. */
   if (!has_sw_atomic64) {
      bool progress = false;
      util_dynarray_foreach(&targets, nir_intrinsic_instr *, intr_ptr) {
         nir_intrinsic_instr *intr = *intr_ptr;
         if (list_is_empty(&intr->def.uses))
            continue;
         nir_function_impl *impl =
            nir_cf_node_get_function(&intr->instr.block->cf_node);
         nir_builder b = nir_builder_at(nir_after_instr(&intr->instr));
         nir_def_rewrite_uses(&intr->def, nir_undef(&b, 1, 64));
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
      util_dynarray_fini(&targets);
      return progress;
   }

   util_dynarray_foreach(&targets, nir_intrinsic_instr *, intr_ptr) {
      nir_intrinsic_instr *intr = *intr_ptr;
      nir_function_impl *impl =
         nir_cf_node_get_function(&intr->instr.block->cf_node);
      nir_builder b = nir_builder_create(impl);
      lower_global_atomic64_intr(&b, intr, lock_table_root_offset);
   }
   util_dynarray_fini(&targets);

   shader->info.writes_memory = true;

   nir_foreach_function_impl(impl, shader) {
      nir_progress(true, impl, nir_metadata_none);
   }

   nir_lower_vars_to_ssa(shader);
   return true;
}

bool
agx_nir_lower_global_atomic64(nir_shader *shader,
                              uint32_t lock_table_root_offset)
{
   return agx_nir_lower_global_atomic64_ex(shader, lock_table_root_offset,
                                           false);
}
