/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Merge reads and stores of consecutive 8/16/32-bit elements of one buffer
 * into vector loads and vector stores.
 *
 * Buffer reads address base + u2u64(X + c) with a 32-bit offset X + c. Two
 * such reads of words c and c + 4 are adjacent in memory unless X + c wraps
 * 2^32 between them; such an offset lies past the end of any buffer, so a
 * shader that executes both reads has undefined behaviour whenever they are
 * not adjacent. nir_opt_load_store_vectorize cannot use that argument, since
 * it does not know that every read it merges executes: it asks for a proof
 * that X + c does not wrap, which a loop's induction variable never has.
 *
 * This pass merges only reads that all execute together: plain (unbounded,
 * robustness-free, neither volatile, coherent nor speculatable, so never
 * hoisted out of the code that guarded them) reads in one block, with
 * nothing between them that can end the invocation and, unless they may be
 * reordered, nothing that writes memory. The merged load sits at the earliest of the
 * reads and takes its offset from that read's own offset term, so it needs
 * no value computed later.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "agx_nir_linear.h"

struct word_read {
   nir_intrinsic_instr *load;
   nir_def *base;
   nir_scalar offset_scalar;
   struct lin offset;
   bool is_binding_base;
   bool is_64bit_const;
};

static bool
is_op(nir_scalar s, nir_op op)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == op;
}

/* Split an address into either:
 * 1. base + u2u64(offset32) for a buffer binding (agx_lin_binding_base),
 * 2. base + u2u64(offset32) for a 64-bit BDA pointer (agx_lin_bda_base,
 *    requiring a 32-bit no-wrap proof before merging), or
 * 3. base + imm64 (or bare base) for a 64-bit BDA pointer (no 32-bit wrap). */
static bool
split_address(nir_def *addr, nir_def **base, nir_scalar *offset,
              bool *is_binding_base, bool *is_64bit_const, int32_t *const64)
{
   nir_scalar s = nir_scalar_resolved(addr, 0);
   if (addr->bit_size != 64 || addr->num_components != 1)
      return false;

   if (is_op(s, nir_op_iadd)) {
      for (unsigned i = 0; i < 2; i++) {
         nir_scalar u = nir_scalar_chase_alu_src(s, i);
         nir_scalar other = nir_scalar_chase_alu_src(s, 1 - i);
         if (is_op(u, nir_op_u2u64) && !is_op(other, nir_op_u2u64) &&
             other.def->num_components == 1) {
            nir_scalar off = nir_scalar_chase_alu_src(u, 0);
            if (off.def->bit_size == 32) {
               if (agx_lin_binding_base(other.def)) {
                  *base = other.def;
                  *offset = off;
                  *is_binding_base = true;
                  *is_64bit_const = false;
                  *const64 = 0;
                  return true;
               }
               if (agx_lin_bda_base(other.def)) {
                  *base = other.def;
                  *offset = off;
                  *is_binding_base = false;
                  *is_64bit_const = false;
                  *const64 = 0;
                  return true;
               }
            }
         }
      }

      for (unsigned i = 0; i < 2; i++) {
         nir_scalar k = nir_scalar_chase_alu_src(s, i);
         nir_scalar other = nir_scalar_chase_alu_src(s, 1 - i);
         if (nir_scalar_is_const(k) && !nir_scalar_is_const(other) &&
             other.def->num_components == 1) {
            const int64_t c = nir_scalar_as_int(k);
            if (c >= INT32_MIN && c <= INT32_MAX && agx_lin_bda_base(other.def)) {
               *base = other.def;
               *offset = (nir_scalar){0};
               *is_binding_base = false;
               *is_64bit_const = true;
               *const64 = (int32_t)c;
               return true;
            }
         }
      }
      return false;
   }

   if (agx_lin_bda_base(addr)) {
      *base = addr;
      *offset = (nir_scalar){0};
      *is_binding_base = false;
      *is_64bit_const = true;
      *const64 = 0;
      return true;
   }

   return false;
}

static bool
peel_iadd_nuw_const(nir_scalar s, nir_scalar *base_out, uint32_t *const_out)
{
   s = nir_scalar_chase_movs(s);
   if (!is_op(s, nir_op_iadd) || !nir_def_as_alu(s.def)->no_unsigned_wrap)
      return false;
   for (unsigned i = 0; i < 2; i++) {
      nir_scalar k = nir_scalar_chase_alu_src(s, i);
      nir_scalar rest = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
      if (nir_scalar_is_const(k) && !nir_scalar_is_const(rest)) {
         *base_out = rest;
         *const_out = (uint32_t)nir_scalar_as_uint(k);
         return true;
      }
   }
   return false;
}

static bool
peel_scaled_nuw(nir_scalar s, nir_scalar *idx_out, uint32_t *scale_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;
   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->op == nir_op_ishl && alu->no_unsigned_wrap) {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh)) {
         unsigned amt = nir_scalar_as_uint(sh) & 31u;
         if (amt > 0 && amt < 31) {
            *idx_out = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
            *scale_out = 1u << amt;
            return true;
         }
      }
   } else if (alu->op == nir_op_amul ||
              (alu->op == nir_op_imul && alu->no_unsigned_wrap)) {
      for (unsigned i = 0; i < 2; i++) {
         nir_scalar k = nir_scalar_chase_alu_src(s, i);
         nir_scalar idx =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
         if (nir_scalar_is_const(k) && !nir_scalar_is_const(idx)) {
            uint64_t sc = nir_scalar_as_uint(k);
            if (sc > 0 && sc <= 65536) {
               *idx_out = idx;
               *scale_out = (uint32_t)sc;
               return true;
            }
         }
      }
   }
   return false;
}

/* For ACCESS_IN_BOUNDS BDA accesses (where no bounds check tests wrapped 32-bit
 * offsets), verify that first_off + span cannot wrap 32 bits via no_unsigned_wrap
 * on the last element's offset expression. */
static bool
bda_nuw_span_ok(nir_scalar first_off, nir_scalar last_off, uint64_t span)
{
   first_off = nir_scalar_chase_movs(first_off);
   last_off = nir_scalar_chase_movs(last_off);

   nir_scalar last_base;
   uint32_t last_c = 0;
   if (peel_iadd_nuw_const(last_off, &last_base, &last_c)) {
      if (nir_scalar_equal(first_off, last_base) && (uint64_t)last_c == span)
         return true;
      nir_scalar first_base;
      uint32_t first_c = 0;
      if (peel_iadd_nuw_const(first_off, &first_base, &first_c) &&
          nir_scalar_equal(first_base, last_base) &&
          (uint64_t)first_c + span == (uint64_t)last_c)
         return true;
   }

   nir_scalar first_idx, last_idx;
   uint32_t first_s = 0, last_s = 0;
   if (peel_scaled_nuw(first_off, &first_idx, &first_s) &&
       peel_scaled_nuw(last_off, &last_idx, &last_s) && first_s == last_s) {
      nir_scalar lbase;
      uint32_t lk = 0;
      if (peel_iadd_nuw_const(last_idx, &lbase, &lk)) {
         if (nir_scalar_equal(first_idx, lbase) &&
             (uint64_t)lk * first_s == span)
            return true;
         nir_scalar fbase;
         uint32_t fk = 0;
         if (peel_iadd_nuw_const(first_idx, &fbase, &fk) &&
             nir_scalar_equal(fbase, lbase) && fk <= lk &&
             (uint64_t)(lk - fk) * first_s == span)
            return true;
      }
   }

   return false;
}

static bool
bda_run_cannot_wrap(nir_shader *shader, struct hash_table **ranges,
                    nir_intrinsic_instr *first_intr, nir_scalar first_off,
                    nir_scalar last_off, uint64_t span)
{
   if ((nir_intrinsic_access(first_intr) & ACCESS_IN_BOUNDS) &&
       bda_nuw_span_ok(first_off, last_off, span))
      return true;
   if (!*ranges)
      *ranges = _mesa_pointer_hash_table_create(NULL);
   if (agx_lin_u32_offset_cannot_wrap(shader, *ranges, first_off, span))
      return true;
   return false;
}

static int
read_cmp(const void *pa, const void *pb)
{
   const struct word_read *a = pa, *b = pb;
#define CMP(u, v)                                                             \
   if ((u) != (v))                                                            \
      return (u) < (v) ? -1 : 1
   CMP(a->load->intrinsic, b->load->intrinsic);
   CMP(a->load->def.bit_size, b->load->def.bit_size);
   CMP(a->is_binding_base, b->is_binding_base);
   CMP(a->is_64bit_const, b->is_64bit_const);
   CMP(a->base->index, b->base->index);
   CMP(nir_intrinsic_access(a->load), nir_intrinsic_access(b->load));
   int t = lin_cmp_terms(&a->offset, &b->offset);
   if (t)
      return t;
   CMP((int32_t)a->offset.constant, (int32_t)b->offset.constant);
   CMP(a->load->instr.index, b->load->instr.index);
#undef CMP
   return 0;
}

static bool
same_record(const struct word_read *a, const struct word_read *b)
{
   return a->load->intrinsic == b->load->intrinsic &&
          a->load->def.bit_size == b->load->def.bit_size &&
          a->is_binding_base == b->is_binding_base &&
          a->is_64bit_const == b->is_64bit_const &&
          a->base == b->base &&
          nir_intrinsic_access(a->load) == nir_intrinsic_access(b->load) &&
          !lin_cmp_terms(&a->offset, &b->offset);
}

/* Nothing between the reads may end the invocation early, nor, for reads
 * that may not be reordered, write memory. */
static bool
all_execute(nir_instr *first, nir_instr *last, bool reorderable)
{
   for (nir_instr *instr = nir_instr_next(first); instr != last;
        instr = nir_instr_next(instr)) {
      if (instr->type == nir_instr_type_call || instr->type == nir_instr_type_jump)
         return false;
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (!reorderable &&
          !(nir_intrinsic_infos[intr->intrinsic].flags & NIR_INTRINSIC_CAN_ELIMINATE))
         return false;
      switch (intr->intrinsic) {
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
         return false;
      default:
         break;
      }
   }
   return true;
}

static bool
block_in_any_loop(nir_block *block)
{
   for (nir_cf_node *p = block->cf_node.parent; p; p = p->parent) {
      if (p->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

/* Soft-fault robust buffer loads (hk_shader.c:lower_load_global_constant_offset_instr)
 * lower load_global[_constant]_bounded to a plain load_global at base + u2u64(off)
 * followed by a per-load bounds check (bounds_agx for 32-bit, bcsel(..., val, 0) for
 * 8/16-bit) with nir_uadd_sat(off, size) on non-constant offsets. Such loads may
 * legally carry a wrapping 32-bit offset (e.g. X - 4 at X = 0 wraps to 0xFFFFFFFC)
 * where channel 0 is OOB (zeroed) while channel 1 (at X = 0) is in-bounds. Merging
 * them into one vector load at base + u2u64(X - 4) would read channel 1 from
 * base + 2^32 instead of base + 0, so keep per-channel addresses for bounded reads. */
static bool
load_feeds_bounds_check(nir_intrinsic_instr *load, nir_scalar offset_scalar)
{
   nir_foreach_use(src, &load->def) {
      nir_instr *use = nir_src_use_instr(src);
      if (use->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(use);
         if (alu->op == nir_op_bounds_agx || alu->op == nir_op_bounds_lt_agx)
            return true;
         if (alu->op == nir_op_bcsel) {
            nir_scalar s1 =
               nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
            nir_scalar s2 =
               nir_scalar_resolved(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
            if ((nir_scalar_is_const(s1) && nir_scalar_as_uint(s1) == 0) ||
                (nir_scalar_is_const(s2) && nir_scalar_as_uint(s2) == 0))
               return true;
         }
      }
   }
   if (offset_scalar.def) {
      nir_foreach_use(src, offset_scalar.def) {
         nir_instr *use = nir_src_use_instr(src);
         if (use->type == nir_instr_type_alu &&
             nir_instr_as_alu(use)->op == nir_op_uadd_sat)
            return true;
      }
   }
   return false;
}

static bool
u8_load_has_free_unpack(nir_intrinsic_instr *load)
{
   if (list_is_empty(&load->def.uses))
      return false;
   nir_foreach_use_including_if(src, &load->def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *use = nir_src_use_instr(src);
      if (use->type != nir_instr_type_alu)
         return false;
      nir_op op = nir_instr_as_alu(use)->op;
      if (op != nir_op_u2f32 && op != nir_op_u2f16 &&
          op != nir_op_i2f32 && op != nir_op_i2f16 &&
          op != nir_op_u2u32 && op != nir_op_i2i32)
         return false;
   }
   return true;
}

static bool
merge_block(nir_shader *shader, struct hash_table **ranges, nir_block *block,
            struct util_dynarray *reads, bool checked_offsets)
{
   const bool in_loop = block_in_any_loop(block);
   util_dynarray_clear(reads);
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      if ((in->intrinsic != nir_intrinsic_load_global &&
           in->intrinsic != nir_intrinsic_load_global_constant) ||
          in->num_components != 1 ||
          (in->def.bit_size != 8 && in->def.bit_size != 16 && in->def.bit_size != 32) ||
          (nir_intrinsic_access(in) &
           (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_CAN_SPECULATE)) ||
          (checked_offsets && !(nir_intrinsic_access(in) & ACCESS_IN_BOUNDS)) ||
          nir_intrinsic_align(in) < in->def.bit_size / 8)
         continue;
      /* Merging 8-bit loads inside loops into vector loads requires scalar
       * unpacking per byte; only profitable when every byte flows directly
       * into a float conversion (which folds byte extraction) or outside loops. */
      if (in->def.bit_size == 8 && in_loop && !u8_load_has_free_unpack(in))
         continue;

      struct word_read r = {.load = in};
      int32_t const64 = 0;
      if (!split_address(in->src[0].ssa, &r.base, &r.offset_scalar,
                         &r.is_binding_base, &r.is_64bit_const, &const64))
         continue;
      if (load_feeds_bounds_check(in, r.offset_scalar))
         continue;
      r.offset = (struct lin){.valid = true};
      if (r.is_64bit_const) {
         r.offset.constant = (uint32_t)const64;
         util_dynarray_append(reads, r);
      } else {
         lin_parse(&r.offset, r.offset_scalar, 1, 12);
         if (r.offset.valid && r.offset.n) {
            lin_normalize(&r.offset);
            util_dynarray_append(reads, r);
         }
      }
   }

   unsigned n = util_dynarray_num_elements(reads, struct word_read);
   if (n < 2)
      return false;

   struct word_read *r = reads->data;
   qsort(r, n, sizeof(*r), read_cmp);

   bool progress = false;

   /* Deduplicate identical readonly loads at the same linear address so they
    * neither execute redundantly nor fragment contiguous vector runs. */
   unsigned out_n = 0;
   for (unsigned i = 0; i < n;) {
      unsigned end = i + 1;
      while (end < n && same_record(&r[i], &r[end]) &&
             r[end].offset.constant == r[i].offset.constant)
         end++;
      if (end - i == 1) {
         r[out_n++] = r[i];
         i = end;
         continue;
      }
      unsigned first = i;
      for (unsigned j = i + 1; j < end; j++) {
         if (r[j].load->instr.index < r[first].load->instr.index)
            first = j;
      }
      r[out_n++] = r[first];
      for (unsigned j = i; j < end; j++) {
         if (j == first)
            continue;
         bool reorder = nir_intrinsic_can_reorder(r[first].load) &&
                        nir_intrinsic_can_reorder(r[j].load);
         if (all_execute(&r[first].load->instr, &r[j].load->instr, reorder)) {
            nir_def_replace(&r[j].load->def, &r[first].load->def);
            progress = true;
         } else {
            r[out_n++] = r[j];
         }
      }
      i = end;
   }
   n = out_n;
   for (unsigned i = 0; i < n;) {
      const unsigned elem_bytes = r[i].load->def.bit_size / 8;
      unsigned count = 1;
      while (i + count < n && count < 4 && same_record(&r[i], &r[i + count]) &&
             (r[i].is_64bit_const
                 ? (int64_t)(int32_t)r[i + count - 1].offset.constant +
                         elem_bytes ==
                      (int64_t)(int32_t)r[i + count].offset.constant
                 : r[i + count].offset.constant ==
                      r[i + count - 1].offset.constant + elem_bytes))
         count++;

      /* Raw BDA pointers with 32-bit offsets have no binding-range upper bound;
       * shrink/reject unless zero 32-bit wraparound is proven across the run. */
      if (!r[i].is_binding_base && !r[i].is_64bit_const) {
         while (count >= 2) {
            const uint64_t span = (uint64_t)(count - 1) * elem_bytes;
            if (bda_run_cannot_wrap(shader, ranges, r[i].load,
                                    r[i].offset_scalar,
                                    r[i + count - 1].offset_scalar, span))
               break;
            count--;
         }
      }

      if (count < 2) {
         i++;
         continue;
      }

      unsigned first = i, last = i;
      for (unsigned j = i + 1; j < i + count; j++) {
         if (r[j].load->instr.index < r[first].load->instr.index)
            first = j;
         if (r[j].load->instr.index > r[last].load->instr.index)
            last = j;
      }
      bool reorderable = true;
      for (unsigned j = i; j < i + count; j++)
         reorderable &= nir_intrinsic_can_reorder(r[j].load);
      if (!all_execute(&r[first].load->instr, &r[last].load->instr, reorderable)) {
         i++;
         continue;
      }

      /* An earlier merge may have replaced the value an address was built
       * from (an offset that is itself a merged read): read the base and the
       * offset from the live address, not from the list. */
      nir_def *live_base;
      nir_scalar live_offset;
      bool live_binding = false, live_64bit = false;
      int32_t live_const64 = 0;
      if (!split_address(r[first].load->src[0].ssa, &live_base, &live_offset,
                         &live_binding, &live_64bit, &live_const64) ||
          live_64bit != r[i].is_64bit_const) {
         i++;
         continue;
      }
      nir_builder b = nir_builder_at(nir_before_instr(&r[first].load->instr));
      nir_def *addr;
      if (r[i].is_64bit_const) {
         const int64_t off64 = (int32_t)r[i].offset.constant;
         addr = off64 ? nir_iadd_imm(&b, live_base, off64) : live_base;
      } else {
         nir_def *off_val = nir_channel(&b, live_offset.def, live_offset.comp);
         nir_def *x = nir_iadd_imm(&b, off_val,
                                   (uint32_t)(r[i].offset.constant -
                                              r[first].offset.constant));
         addr = nir_iadd(&b, live_base, nir_u2u64(&b, x));
      }
      nir_intrinsic_instr *proto = r[i].load;
      nir_def *vec;
      if (proto->intrinsic == nir_intrinsic_load_global_constant)
         vec = nir_load_global_constant(&b, count, proto->def.bit_size, addr,
                                        .align_mul = elem_bytes,
                                        .access = nir_intrinsic_access(proto));
      else
         vec = nir_load_global(&b, count, proto->def.bit_size, addr,
                               .align_mul = elem_bytes,
                               .access = nir_intrinsic_access(proto));

      for (unsigned j = 0; j < count; j++) {
         nir_def_replace(&r[i + j].load->def, nir_channel(&b, vec, j));
      }
      progress = true;
      i += count;
   }
   return progress;
}

struct word_store {
   nir_intrinsic_instr *store;
   nir_def *base;
   nir_scalar offset_scalar;
   struct lin offset;
   unsigned elem_bits;
   unsigned order;
   bool is_binding_base;
   bool is_64bit_const;
};

static int
store_cmp(const void *pa, const void *pb)
{
   const struct word_store *a = pa, *b = pb;
#define CMP(u, v)                                                             \
   if ((u) != (v))                                                            \
      return (u) < (v) ? -1 : 1
   CMP(a->elem_bits, b->elem_bits);
   CMP(a->is_binding_base, b->is_binding_base);
   CMP(a->is_64bit_const, b->is_64bit_const);
   CMP(a->base->index, b->base->index);
   CMP(nir_intrinsic_access(a->store), nir_intrinsic_access(b->store));
   int t = lin_cmp_terms(&a->offset, &b->offset);
   if (t)
      return t;
   CMP((int32_t)a->offset.constant, (int32_t)b->offset.constant);
   CMP(a->order, b->order);
#undef CMP
   return 0;
}

static bool
same_store_record(const struct word_store *a, const struct word_store *b)
{
   return a->elem_bits == b->elem_bits &&
          a->is_binding_base == b->is_binding_base &&
          a->is_64bit_const == b->is_64bit_const &&
          a->base == b->base &&
          nir_intrinsic_access(a->store) == nir_intrinsic_access(b->store) &&
          !lin_cmp_terms(&a->offset, &b->offset);
}

/* Moving earlier stores in `group[0..count-1]` down to `last` requires that
 * every instruction strictly between `first` and `last` (other than the stores
 * being merged) neither terminates/branches nor writes or reads mutable memory. */
static bool
stores_can_merge(nir_instr *first, nir_instr *last,
                 const struct word_store *group, unsigned count)
{
   for (nir_instr *instr = nir_instr_next(first); instr != last;
        instr = nir_instr_next(instr)) {
      bool in_group = false;
      for (unsigned j = 0; j < count; j++) {
         if (&group[j].store->instr == instr) {
            in_group = true;
            break;
         }
      }
      if (in_group)
         continue;
      if (instr->type == nir_instr_type_call ||
          instr->type == nir_instr_type_jump ||
          instr->type == nir_instr_type_tex)
         return false;
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
         return false;
      default:
         break;
      }
      if (!(nir_intrinsic_infos[intr->intrinsic].flags &
            NIR_INTRINSIC_CAN_ELIMINATE))
         return false;
      if (!nir_intrinsic_can_reorder(intr))
         return false;
   }
   return true;
}

static bool
merge_block_stores(nir_shader *shader, struct hash_table **ranges,
                   nir_block *block, struct util_dynarray *stores,
                   bool checked_offsets)
{
   util_dynarray_clear(stores);
   unsigned order = 0;
   nir_foreach_instr(instr, block) {
      order++;
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      if (in->intrinsic != nir_intrinsic_store_global ||
          nir_src_num_components(in->src[0]) != 1 ||
          nir_intrinsic_write_mask(in) != 1)
         continue;
      unsigned elem_bits = nir_src_bit_size(in->src[0]);
      if ((elem_bits != 8 && elem_bits != 16 && elem_bits != 32) ||
          (nir_intrinsic_access(in) &
           (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_CAN_SPECULATE)) ||
          (checked_offsets && !(nir_intrinsic_access(in) & ACCESS_IN_BOUNDS)) ||
          nir_intrinsic_align(in) < elem_bits / 8)
         continue;

      struct word_store s = {
         .store = in,
         .elem_bits = elem_bits,
         .order = order,
      };
      int32_t const64 = 0;
      if (!split_address(in->src[1].ssa, &s.base, &s.offset_scalar,
                         &s.is_binding_base, &s.is_64bit_const, &const64))
         continue;
      s.offset = (struct lin){.valid = true};
      if (s.is_64bit_const) {
         s.offset.constant = (uint32_t)const64;
         util_dynarray_append(stores, s);
      } else {
         lin_parse(&s.offset, s.offset_scalar, 1, 12);
         if (s.offset.valid && s.offset.n) {
            lin_normalize(&s.offset);
            util_dynarray_append(stores, s);
         }
      }
   }

   unsigned n = util_dynarray_num_elements(stores, struct word_store);
   if (n < 2)
      return false;

   struct word_store *s = stores->data;
   qsort(s, n, sizeof(*s), store_cmp);

   bool progress = false;
   for (unsigned i = 0; i < n;) {
      /* Skip duplicate stores to the same address so WAW order is untouched. */
      if (i + 1 < n && same_store_record(&s[i], &s[i + 1]) &&
          s[i + 1].offset.constant == s[i].offset.constant) {
         uint32_t dup_c = s[i].offset.constant;
         unsigned end = i + 1;
         while (end < n && same_store_record(&s[i], &s[end]) &&
                s[end].offset.constant == dup_c)
            end++;
         i = end;
         continue;
      }

      const unsigned elem_bytes = s[i].elem_bits / 8;
      unsigned count = 1;
      while (i + count < n && count < 4 &&
             same_store_record(&s[i], &s[i + count]) &&
             (s[i].is_64bit_const
                 ? (int64_t)(int32_t)s[i + count - 1].offset.constant +
                         elem_bytes ==
                      (int64_t)(int32_t)s[i + count].offset.constant
                 : s[i + count].offset.constant ==
                      s[i + count - 1].offset.constant + elem_bytes)) {
         /* Do not pull in an offset that has a duplicate later store. */
         if (i + count + 1 < n &&
             same_store_record(&s[i], &s[i + count + 1]) &&
             s[i + count + 1].offset.constant == s[i + count].offset.constant)
            break;
         count++;
      }

      if (!s[i].is_binding_base && !s[i].is_64bit_const) {
         while (count >= 2) {
            const uint64_t span = (uint64_t)(count - 1) * elem_bytes;
            if (bda_run_cannot_wrap(shader, ranges, s[i].store,
                                    s[i].offset_scalar,
                                    s[i + count - 1].offset_scalar, span))
               break;
            count--;
         }
      }

      unsigned first = i, last = i;
      while (count >= 2) {
         first = i;
         last = i;
         for (unsigned j = i + 1; j < i + count; j++) {
            if (s[j].order < s[first].order)
               first = j;
            if (s[j].order > s[last].order)
               last = j;
         }
         if (stores_can_merge(&s[first].store->instr, &s[last].store->instr,
                              &s[i], count))
            break;
         count--;
      }

      if (count < 2) {
         i++;
         continue;
      }

      nir_builder b = nir_builder_at(nir_before_instr(&s[last].store->instr));
      nir_def *vals[4];
      for (unsigned j = 0; j < count; j++)
         vals[j] = s[i + j].store->src[0].ssa;
      nir_def *vec = nir_vec(&b, vals, count);
      nir_intrinsic_instr *proto = s[i].store;
      nir_store_global(&b, vec, proto->src[1].ssa,
                       .write_mask = nir_component_mask(count),
                       .align_mul = nir_intrinsic_align_mul(proto),
                       .align_offset = nir_intrinsic_align_offset(proto),
                       .access = nir_intrinsic_access(proto));
      for (unsigned j = 0; j < count; j++)
         nir_instr_remove(&s[i + j].store->instr);

      progress = true;
      i += count;
   }
   return progress;
}

static void
impl_find_merge_candidates(nir_function_impl *impl, bool checked_offsets,
                           bool *has_reads_out, bool *has_stores_out)
{
   bool has_reads = false;
   bool has_stores = false;

   nir_foreach_block(block, impl) {
      unsigned block_reads = 0;
      unsigned block_stores = 0;

      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (!has_reads &&
             (in->intrinsic == nir_intrinsic_load_global ||
              in->intrinsic == nir_intrinsic_load_global_constant) &&
             in->num_components == 1 &&
             (in->def.bit_size == 8 || in->def.bit_size == 16 ||
              in->def.bit_size == 32) &&
             !(nir_intrinsic_access(in) &
               (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_CAN_SPECULATE)) &&
             (!checked_offsets ||
              (nir_intrinsic_access(in) & ACCESS_IN_BOUNDS)) &&
             nir_intrinsic_align(in) >= in->def.bit_size / 8) {
            if (++block_reads >= 2)
               has_reads = true;
         } else if (!has_stores &&
                    in->intrinsic == nir_intrinsic_store_global &&
                    nir_src_num_components(in->src[0]) == 1 &&
                    nir_intrinsic_write_mask(in) == 1) {
            unsigned elem_bits = nir_src_bit_size(in->src[0]);
            if ((elem_bits == 8 || elem_bits == 16 || elem_bits == 32) &&
                !(nir_intrinsic_access(in) &
                  (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_CAN_SPECULATE)) &&
                (!checked_offsets ||
                 (nir_intrinsic_access(in) & ACCESS_IN_BOUNDS)) &&
                nir_intrinsic_align(in) >= elem_bits / 8) {
               if (++block_stores >= 2)
                  has_stores = true;
            }
         }
         if (has_reads && has_stores)
            break;
      }
      if (has_reads && has_stores)
         break;
   }

   *has_reads_out = has_reads;
   *has_stores_out = has_stores;
}

bool
agx_nir_merge_global_words_ex(nir_shader *shader, bool checked_offsets)
{
   bool any = false;
   struct util_dynarray reads = UTIL_DYNARRAY_INIT;
   struct util_dynarray stores = UTIL_DYNARRAY_INIT;

   nir_foreach_function_impl(impl, shader) {
      bool has_reads = false;
      bool has_stores = false;
      impl_find_merge_candidates(impl, checked_offsets, &has_reads,
                                 &has_stores);
      if (!has_reads && !has_stores) {
         nir_no_progress(impl);
         continue;
      }

      nir_index_ssa_defs(impl);
      nir_index_instrs(impl);
      struct hash_table *ranges = NULL;
      bool progress = false;
      if (has_reads) {
         nir_foreach_block(block, impl)
            progress |=
               merge_block(shader, &ranges, block, &reads, checked_offsets);
      }
      if (has_stores) {
         if (progress) {
            nir_index_ssa_defs(impl);
            if (ranges)
               _mesa_hash_table_clear(ranges, NULL);
         }
         nir_foreach_block(block, impl)
            progress |=
               merge_block_stores(shader, &ranges, block, &stores,
                                  checked_offsets);
      }
      if (ranges)
         _mesa_hash_table_destroy(ranges, NULL);
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   util_dynarray_fini(&stores);
   util_dynarray_fini(&reads);
   return any;
}

bool
agx_nir_merge_global_words(nir_shader *shader)
{
   return agx_nir_merge_global_words_ex(shader, false);
}
