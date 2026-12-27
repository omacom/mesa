/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>

#include "util/format/u_format.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_nir.h"
#include "nir_builder.h"

enum u8x4_src_kind {
   U8X4_SRC_PACKED_LOAD, /* load_agx (R8_UINT 8x4) or load_shared (8x4) */
   U8X4_SRC_RAW_WORD,    /* already-packed 32-bit scalar or vector channel */
};

struct u8x4_hsum_src {
   enum u8x4_src_kind kind;
   nir_scalar src;
   unsigned order;
   unsigned seq;
   bool in_block_non_phi;
   uint8_t chan_mask;
   unsigned count;
};

static bool
is_single_use_iadd_in_block(nir_def *def, nir_block *block, unsigned bit_size)
{
   if (def->num_components != 1 || def->bit_size != bit_size)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->block != block || instr->type != nir_instr_type_alu)
      return false;
   if (nir_instr_as_alu(instr)->op != nir_op_iadd)
      return false;
   return list_is_singular(&def->uses);
}

static bool
is_iadd_root_in_block(nir_alu_instr *alu, nir_block *block)
{
   const unsigned bits = alu->def.bit_size;
   if (alu->op != nir_op_iadd || alu->def.num_components != 1 ||
       (bits != 16 && bits != 32))
      return false;

   if (!list_is_singular(&alu->def.uses))
      return true;

   nir_src *use = list_first_entry(&alu->def.uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return true;
   nir_instr *parent = nir_src_use_instr(use);
   if (parent->block != block || parent->type != nir_instr_type_alu)
      return true;
   nir_alu_instr *palu = nir_instr_as_alu(parent);
   return !(palu->op == nir_op_iadd && palu->def.num_components == 1 &&
            palu->def.bit_size == bits);
}

static bool
match_u8x4_packed_load_elem(nir_scalar leaf, nir_block *block,
                            unsigned bit_size, nir_scalar *out_src,
                            uint8_t *out_comp)
{
   if (leaf.def->num_components != 1 || leaf.def->bit_size != bit_size)
      return false;
   nir_instr *instr = nir_def_instr(leaf.def);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   const nir_op expected_cast =
      bit_size == 32 ? nir_op_u2u32 : nir_op_u2u16;
   if (alu->op != expected_cast || !list_is_singular(&alu->def.uses))
      return false;

   nir_scalar sc = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   nir_def *src = sc.def;
   if (src->bit_size != 8 || src->num_components != 4)
      return false;
   nir_instr *src_instr = nir_def_instr(src);
   if (src_instr->block != block || src_instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(src_instr);
   if (intr->intrinsic == nir_intrinsic_load_agx) {
      if (nir_intrinsic_format(intr) != PIPE_FORMAT_R8_UINT ||
          nir_intrinsic_sign_extend(intr) ||
          (nir_intrinsic_base(intr) & (AGX_NIR_MEMORY_PACKED_COUNT_MASK |
                                       AGX_NIR_MEMORY_UNPACK_W8_WORD)))
         return false;
   } else if (intr->intrinsic != nir_intrinsic_load_shared) {
      return false;
   }

   *out_src = nir_get_scalar(&intr->def, 0);
   *out_comp = sc.comp;
   return true;
}

/* Match an expression whose low 8 bits equal unsigned byte `out_byte` of a
 * 32-bit word `out_word` (valid when masked with 0xff or truncated via u2u8). */
static bool
match_low8_of_word(nir_scalar x, nir_scalar *out_word, uint8_t *out_byte)
{
   x = nir_scalar_chase_movs(x);
   if (x.def->bit_size == 32) {
      if (nir_scalar_is_alu(x)) {
         nir_op xop = nir_scalar_alu_op(x);
         if (xop == nir_op_ushr || xop == nir_op_ishr) {
            nir_scalar w =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(x, 0));
            nir_scalar sh = nir_scalar_chase_alu_src(x, 1);
            if (w.def->bit_size == 32 && !nir_scalar_is_const(w) &&
                nir_scalar_is_const(sh)) {
               unsigned o = nir_scalar_as_uint(sh) & 31u;
               if (o == 0 || o == 8 || o == 16 || o == 24) {
                  *out_word = w;
                  *out_byte = (uint8_t)(o >> 3);
                  return true;
               }
            }
         }
      }
      if (!nir_scalar_is_const(x)) {
         *out_word = x;
         *out_byte = 0;
         return true;
      }
      return false;
   }

   if (x.def->bit_size == 16 && nir_scalar_is_alu(x)) {
      nir_op xop = nir_scalar_alu_op(x);
      if (xop == nir_op_u2u16) {
         nir_scalar src = nir_scalar_chase_movs(nir_scalar_chase_alu_src(x, 0));
         if (src.def->bit_size == 32)
            return match_low8_of_word(src, out_word, out_byte);
         return false;
      }
      if (xop == nir_op_ushr || xop == nir_op_ishr) {
         nir_scalar half =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(x, 0));
         nir_scalar sh = nir_scalar_chase_alu_src(x, 1);
         if (nir_scalar_is_const(sh) && (nir_scalar_as_uint(sh) & 15u) == 8u &&
             nir_scalar_is_alu(half)) {
            nir_op hop = nir_scalar_alu_op(half);
            if (hop == nir_op_unpack_32_2x16_split_x ||
                hop == nir_op_unpack_32_2x16_split_y) {
               nir_scalar w =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(half, 0));
               if (w.def->bit_size == 32 && !nir_scalar_is_const(w)) {
                  *out_word = w;
                  *out_byte = (hop == nir_op_unpack_32_2x16_split_x) ? 1u : 3u;
                  return true;
               }
            }
         }
         return false;
      }
      if (xop == nir_op_unpack_32_2x16_split_x ||
          xop == nir_op_unpack_32_2x16_split_y) {
         nir_scalar w = nir_scalar_chase_movs(nir_scalar_chase_alu_src(x, 0));
         uint8_t base_byte = (xop == nir_op_unpack_32_2x16_split_x) ? 0u : 2u;
         if (nir_scalar_is_alu(w) &&
             (nir_scalar_alu_op(w) == nir_op_ushr ||
              nir_scalar_alu_op(w) == nir_op_ishr)) {
            nir_scalar sh = nir_scalar_chase_alu_src(w, 1);
            if (nir_scalar_is_const(sh) &&
                (nir_scalar_as_uint(sh) & 31u) == 8u) {
               nir_scalar w0 =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(w, 0));
               if (w0.def->bit_size == 32 && !nir_scalar_is_const(w0)) {
                  *out_word = w0;
                  *out_byte = base_byte + 1u;
                  return true;
               }
            }
         }
         if (w.def->bit_size == 32 && !nir_scalar_is_const(w)) {
            *out_word = w;
            *out_byte = base_byte;
            return true;
         }
      }
   }

   return false;
}

/* Match an unsigned byte extraction from an already-packed 32-bit word `w`. */
static bool
match_raw_word_byte(nir_scalar s, unsigned depth, nir_scalar *out_word,
                    uint8_t *out_byte)
{
   s = nir_scalar_chase_movs(s);
   if (!depth || !nir_scalar_is_alu(s))
      return false;

   const unsigned bits = s.def->bit_size;
   const nir_op op = nir_scalar_alu_op(s);

   if (op == nir_op_extract_u8) {
      nir_scalar w = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar idx = nir_scalar_chase_alu_src(s, 1);
      if (w.def->bit_size == 32 && !nir_scalar_is_const(w) &&
          nir_scalar_is_const(idx)) {
         uint64_t b = nir_scalar_as_uint(idx);
         if (b < 4) {
            *out_word = w;
            *out_byte = (uint8_t)b;
            return true;
         }
      }
      return false;
   }

   if (op == nir_op_ubitfield_extract || op == nir_op_ubfe) {
      nir_scalar w = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar off = nir_scalar_chase_alu_src(s, 1);
      nir_scalar width = nir_scalar_chase_alu_src(s, 2);
      if (w.def->bit_size == 32 && !nir_scalar_is_const(w) &&
          nir_scalar_is_const(off) && nir_scalar_is_const(width) &&
          nir_scalar_as_uint(width) == 8) {
         uint64_t o = nir_scalar_as_uint(off);
         if (o == 0 || o == 8 || o == 16 || o == 24) {
            *out_word = w;
            *out_byte = (uint8_t)(o >> 3);
            return true;
         }
      }
      return false;
   }

   if (op == nir_op_iand) {
      const uint64_t mask = BITFIELD64_MASK(bits);
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(s, i);
         if (!nir_scalar_is_const(c) || (nir_scalar_as_uint(c) & mask) != 0xff)
            continue;
         nir_scalar x = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
         if (depth > 1 && match_raw_word_byte(x, depth - 1, out_word, out_byte))
            return true;
         if (match_low8_of_word(x, out_word, out_byte))
            return true;
      }
      return false;
   }

   if (op == nir_op_ushr) {
      nir_scalar x = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return false;
      unsigned o = nir_scalar_as_uint(sh) & (bits - 1u);
      if (bits == 32 && o == 24u && !nir_scalar_is_const(x)) {
         *out_word = x;
         *out_byte = 3;
         return true;
      }
      if (bits == 16 && o == 8u && nir_scalar_is_alu(x)) {
         nir_op xop = nir_scalar_alu_op(x);
         if (xop == nir_op_unpack_32_2x16_split_x ||
             xop == nir_op_unpack_32_2x16_split_y) {
            nir_scalar w =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(x, 0));
            if (w.def->bit_size == 32 && !nir_scalar_is_const(w)) {
               *out_word = w;
               *out_byte = (xop == nir_op_unpack_32_2x16_split_x) ? 1u : 3u;
               return true;
            }
         }
      }
      return false;
   }

   if (op == nir_op_unpack_32_2x16_split_y) {
      nir_scalar q = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (nir_scalar_is_alu(q) && nir_scalar_alu_op(q) == nir_op_ushr) {
         nir_scalar sh = nir_scalar_chase_alu_src(q, 1);
         if (nir_scalar_is_const(sh) && (nir_scalar_as_uint(sh) & 31u) == 8u) {
            nir_scalar w =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(q, 0));
            if (w.def->bit_size == 32 && !nir_scalar_is_const(w)) {
               *out_word = w;
               *out_byte = 3;
               return true;
            }
         }
      }
      return false;
   }

   if (op == nir_op_u2u32 || op == nir_op_u2u16) {
      nir_scalar src = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      if (nir_scalar_is_alu(src) && nir_scalar_alu_op(src) == nir_op_u2u8) {
         nir_scalar inner =
            nir_scalar_chase_movs(nir_scalar_chase_alu_src(src, 0));
         if (depth > 1 &&
             match_raw_word_byte(inner, depth - 1, out_word, out_byte))
            return true;
         if (match_low8_of_word(inner, out_word, out_byte))
            return true;
         return false;
      }
      if (op == nir_op_u2u32 && src.def->bit_size == 16)
         return match_raw_word_byte(src, depth - 1, out_word, out_byte);
      if (op == nir_op_u2u16 && src.def->bit_size == 32 &&
          list_is_singular(&src.def->uses))
         return match_raw_word_byte(src, depth - 1, out_word, out_byte);
   }

   return false;
}

static bool
match_u8x4_elem(nir_scalar leaf, nir_block *block, unsigned bit_size,
                enum u8x4_src_kind *out_kind, nir_scalar *out_src,
                uint8_t *out_comp)
{
   if (match_u8x4_packed_load_elem(leaf, block, bit_size, out_src, out_comp)) {
      *out_kind = U8X4_SRC_PACKED_LOAD;
      return true;
   }

   if (leaf.def->num_components != 1 || leaf.def->bit_size != bit_size ||
       !list_is_singular(&leaf.def->uses))
      return false;

   if (match_raw_word_byte(leaf, 2, out_src, out_comp)) {
      *out_kind = U8X4_SRC_RAW_WORD;
      return true;
   }

   return false;
}

/* Leaves are scalars: an iadd source may read any component of a vector def,
 * so the component is kept alongside the def. */
static void
collect_iadd_leaves(nir_scalar leaf, nir_block *block, unsigned bit_size,
                    struct util_dynarray *leaves, unsigned depth)
{
   if (depth > 0 && is_single_use_iadd_in_block(leaf.def, block, bit_size)) {
      nir_alu_instr *alu = nir_def_as_alu(leaf.def);
      for (unsigned i = 0; i < 2; ++i) {
         collect_iadd_leaves(nir_get_scalar(alu->src[i].src.ssa,
                                            alu->src[i].swizzle[0]),
                             block, bit_size, leaves, depth - 1);
      }
      return;
   }
   util_dynarray_append(leaves, leaf);
}

static nir_cf_node *
outermost_enclosing_loop(nir_block *block)
{
   nir_cf_node *outer = NULL;
   for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         outer = n;
   }
   return outer;
}

static int
cmp_u8x4_hsum_src(const void *a, const void *b)
{
   const struct u8x4_hsum_src *la = a;
   const struct u8x4_hsum_src *lb = b;
   if (la->in_block_non_phi != lb->in_block_non_phi)
      return (int)la->in_block_non_phi - (int)lb->in_block_non_phi;
   if (la->order != lb->order)
      return (la->order > lb->order) - (la->order < lb->order);
   if (la->src.comp != lb->src.comp)
      return (int)la->src.comp - (int)lb->src.comp;
   return (la->seq > lb->seq) - (la->seq < lb->seq);
}

static nir_def *
flush_pair_sum_to_acc(nir_builder *b, nir_def *acc, nir_def *pair_sum,
                      unsigned bit_size)
{
   nir_def *lo = nir_unpack_32_2x16_split_x(b, pair_sum);
   nir_def *hi = nir_unpack_32_2x16_split_y(b, pair_sum);
   if (bit_size == 32) {
      lo = nir_u2u32(b, lo);
      hi = nir_u2u32(b, hi);
   }
   acc = acc ? nir_iadd(b, acc, lo) : lo;
   return nir_iadd(b, acc, hi);
}

/*
 * Lower associative 16- and 32-bit sums of all 4 unsigned bytes from:
 *   - packed R8_UINT 4-byte load_agx or 4-byte load_shared intrinsics
 *     (zero-copy via pack_32_4x8 on AGX3B/AGX3C), or
 *   - already-packed 32-bit words whose 4 bytes are extracted and summed
 *     (`extract_u8`, `ubitfield_extract`, `(w >> 8*k) & 0xff`, `unpack_32_2x16`)
 *
 * using SWAR 16x2 horizontal byte-pair sums:
 *
 *   pair = (w & 0x00ff00ff) + ((w >> 8) & 0x00ff00ff)
 *
 * Each 16-bit lane of `pair` is <= 510, so up to 128 pairs (<= 65280 < 2^16)
 * can be summed directly in 32-bit before unpacking the two 16-bit lanes once
 * and adding to the 16/32-bit accumulator. Exact modulo 2^B for all inputs.
 */
bool
agx_nir_opt_u8x4_hsum(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);
      struct util_dynarray leaves = UTIL_DYNARRAY_INIT;
      struct util_dynarray srcs = UTIL_DYNARRAY_INIT;
      struct util_dynarray valid_srcs = UTIL_DYNARRAY_INIT;

      nir_foreach_block(block, impl) {
         bool block_indexed = false;
         nir_def *block_mask = NULL;

         nir_foreach_instr_reverse_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *root = nir_instr_as_alu(instr);
            if (!is_iadd_root_in_block(root, block))
               continue;

            const unsigned bit_size = root->def.bit_size;
            /* A 2-leaf iadd with no single-use in-block iadd child can never
             * reach the 4 leaves needed for a complete 4-byte word. */
            if (!is_single_use_iadd_in_block(root->src[0].src.ssa, block,
                                             bit_size) &&
                !is_single_use_iadd_in_block(root->src[1].src.ssa, block,
                                             bit_size))
               continue;

            if (!block_indexed) {
               unsigned idx = 0;
               nir_foreach_instr(bi, block)
                  bi->index = idx++;
               block_indexed = true;
            }

            util_dynarray_clear(&leaves);
            for (unsigned i = 0; i < 2; ++i) {
               collect_iadd_leaves(nir_get_scalar(root->src[i].src.ssa,
                                                  root->src[i].swizzle[0]),
                                   block, bit_size, &leaves, 128);
            }

            if (util_dynarray_num_elements(&leaves, nir_scalar) < 4)
               continue;

            util_dynarray_clear(&srcs);
            unsigned next_seq = 0;

            util_dynarray_foreach(&leaves, nir_scalar, lp) {
               enum u8x4_src_kind kind;
               nir_scalar src = {0};
               uint8_t comp = 0;
               if (!match_u8x4_elem(*lp, block, bit_size, &kind, &src, &comp))
                  continue;
               bool found = false;
               util_dynarray_foreach(&srcs, struct u8x4_hsum_src, e) {
                  if (e->kind == kind && nir_scalar_equal(e->src, src)) {
                     e->chan_mask |= (1u << comp);
                     e->count++;
                     found = true;
                     break;
                  }
               }
               if (!found) {
                  nir_instr *def_instr = nir_def_instr(src.def);
                  bool in_blk = def_instr->block == block &&
                                def_instr->type != nir_instr_type_phi;
                  struct u8x4_hsum_src e = {
                     .kind = kind,
                     .src = src,
                     .order = in_blk ? def_instr->index : 0u,
                     .seq = next_seq++,
                     .in_block_non_phi = in_blk,
                     .chan_mask = (uint8_t)(1u << comp),
                     .count = 1,
                  };
                  util_dynarray_append(&srcs, e);
               }
            }

            /* Keep only complete 4-byte sources. For packed 8x4 loads, also
             * require that these 4 leaves are the load's sole uses in the
             * shader so zero-copy pack_32_4x8 eliminates unpacking. */
            util_dynarray_clear(&valid_srcs);
            util_dynarray_foreach(&srcs, struct u8x4_hsum_src, e) {
               if (e->chan_mask != 0xf || e->count != 4)
                  continue;
               if (e->kind == U8X4_SRC_PACKED_LOAD) {
                  unsigned total_uses = 0;
                  nir_foreach_use(u, e->src.def)
                     total_uses++;
                  if (total_uses != 4)
                     continue;
               }
               util_dynarray_append(&valid_srcs, *e);
            }

            unsigned n_valid =
               util_dynarray_num_elements(&valid_srcs, struct u8x4_hsum_src);
            if (n_valid == 0)
               continue;

            qsort(valid_srcs.data, n_valid, sizeof(struct u8x4_hsum_src),
                  cmp_u8x4_hsum_src);

            /* Emit mask once before the outermost enclosing loop when its
             * predecessor block can accept trailing instructions, or after the
             * phis that start the block: phis must stay first in a block and
             * instructions cannot be inserted after a jump. */
            if (!block_mask) {
               nir_cf_node *outer_loop = outermost_enclosing_loop(block);
               nir_block *pre =
                  outer_loop
                     ? nir_loop_predecessor_block(nir_cf_node_as_loop(outer_loop))
                     : NULL;
               b.cursor = (pre && !nir_block_ends_in_jump(pre))
                             ? nir_before_cf_node(outer_loop)
                             : nir_after_phis(block);
               block_mask = nir_imm_int(&b, 0x00ff00ff);
            }

            /* Accumulate non-consumed leaves at root. */
            nir_def *acc = NULL;
            util_dynarray_foreach(&leaves, nir_scalar, lp) {
               enum u8x4_src_kind kind;
               nir_scalar src = {0};
               uint8_t comp = 0;
               bool consumed = false;
               if (match_u8x4_elem(*lp, block, bit_size, &kind, &src, &comp)) {
                  util_dynarray_foreach(&valid_srcs, struct u8x4_hsum_src, e) {
                     if (e->kind == kind && nir_scalar_equal(e->src, src)) {
                        consumed = true;
                        break;
                     }
                  }
               }
               if (!consumed) {
                  b.cursor = nir_before_instr(&root->instr);
                  nir_def *leaf = nir_channel(&b, lp->def, lp->comp);
                  acc = acc ? nir_iadd(&b, acc, leaf) : leaf;
               }
            }

            /* Accumulate SWAR pairs in chunks of at most 128 words (128 * 510
             * = 65280 <= 65535), emitting phi/cross-block sources first after
             * block_mask/phis and in-block sources right after their defining
             * instruction (chained sequentially when multiple channels come
             * from the same vector def) to preserve strict dominance. */
            nir_def *pair_sum = NULL;
            unsigned chunk_cnt = 0;
            nir_instr *last_emit = NULL;
            nir_def *prev_def = NULL;

            util_dynarray_foreach(&valid_srcs, struct u8x4_hsum_src, e) {
               if (!e->in_block_non_phi) {
                  if (last_emit) {
                     b.cursor = nir_after_instr(last_emit);
                  } else if (nir_def_instr(block_mask)->block == block) {
                     b.cursor = nir_after_instr(nir_def_instr(block_mask));
                  } else {
                     b.cursor = nir_after_phis(block);
                  }
               } else if (last_emit && e->src.def == prev_def) {
                  b.cursor = nir_after_instr(last_emit);
               } else {
                  b.cursor = nir_after_instr(nir_def_instr(e->src.def));
               }

               nir_def *w =
                  e->kind == U8X4_SRC_PACKED_LOAD
                     ? nir_pack_32_4x8(&b, e->src.def)
                     : nir_channel(&b, e->src.def, e->src.comp);
               nir_def *even = nir_iand(&b, w, block_mask);
               nir_def *odd = nir_iand(&b, nir_ushr_imm(&b, w, 8), block_mask);
               nir_def *pair = nir_iadd(&b, even, odd);

               if (chunk_cnt == 128) {
                  b.cursor = nir_before_instr(&root->instr);
                  acc = flush_pair_sum_to_acc(&b, acc, pair_sum, bit_size);
                  pair_sum = NULL;
                  chunk_cnt = 0;
               }

               b.cursor = nir_after_instr(nir_def_instr(pair));
               pair_sum = pair_sum ? nir_iadd(&b, pair_sum, pair) : pair;
               last_emit = nir_def_instr(pair_sum);
               prev_def = e->src.def;
               chunk_cnt++;
            }

            b.cursor = nir_before_instr(&root->instr);
            acc = flush_pair_sum_to_acc(&b, acc, pair_sum, bit_size);

            nir_def_rewrite_uses(&root->def, acc);
            impl_progress = true;
         }
      }

      util_dynarray_fini(&valid_srcs);
      util_dynarray_fini(&srcs);
      util_dynarray_fini(&leaves);

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}
