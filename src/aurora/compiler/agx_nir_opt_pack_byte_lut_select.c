/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Pack loop-invariant byte lookup select trees into 32-bit words.
 *
 * Indexing a small local byte array (4..16 elements) by a dynamic index inside
 * a loop lowers to a binary decision tree of N - 1 compare-selects that keeps
 * all N elements live across the loop. When every leaf is a loop-invariant
 * unsigned byte (or zero-extended unsigned byte) and the index is bounded to
 * [0, N - 1], pack the N bytes into ceil(N / 4) 32-bit words in the loop
 * preheader and replace the tree inside the loop with 0..3 word selects plus a
 * dynamic byte extract:
 *
 *    w   = select_word(idx, w0 .. w_{W-1})
 *    val = ubitfield_extract(w, (idx & 3) << 3, 8)
 *
 * This cuts both live register pressure across the loop (up to 4x) and dynamic
 * select count inside the loop body.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/set.h"
#include "util/u_math.h"

#define MAX_LUT_BYTES 16u
#define MIN_LUT_BYTES 4u
#define MAX_TREE_DEPTH 16u

static bool
block_in_loop(const nir_block *block, const nir_loop *loop)
{
   for (const nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n == &loop->cf_node)
         return true;
   }
   return false;
}

static bool
def_is_loop_inv(const nir_def *def, const nir_loop *loop, const nir_block *pre)
{
   nir_block *blk = nir_def_block((nir_def *)def);
   return !block_in_loop(blk, loop) &&
          nir_block_dominates(blk, (nir_block *)pre);
}

static bool
scalar_is_nonneg_int(nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   const unsigned bits = s.def->bit_size;
   if (bits != 8 && bits != 16 && bits != 32)
      return false;

   const uint64_t sign_bit = UINT64_C(1) << (bits - 1);
   if (nir_scalar_is_const(s))
      return (nir_scalar_as_uint(s) & sign_bit) == 0;

   if (!depth || !nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_u2u32 || op == nir_op_u2u16) {
      nir_scalar src = nir_scalar_chase_alu_src(s, 0);
      return src.def->bit_size < bits;
   }

   if (op == nir_op_iand) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(s, i);
         if (nir_scalar_is_const(c) && (nir_scalar_as_uint(c) & sign_bit) == 0)
            return true;
      }
      return false;
   }

   if (op == nir_op_ushr) {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      return nir_scalar_is_const(sh) &&
             (nir_scalar_as_uint(sh) & (bits - 1)) >= 1;
   }

   if (op == nir_op_imax) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(s, i);
         if (nir_scalar_is_const(c) && (nir_scalar_as_uint(c) & sign_bit) == 0)
            return true;
      }
      return false;
   }

   if (op == nir_op_imin) {
      return scalar_is_nonneg_int(nir_scalar_chase_alu_src(s, 0), depth - 1) &&
             scalar_is_nonneg_int(nir_scalar_chase_alu_src(s, 1), depth - 1);
   }

   return false;
}

/* Return an upper bound `max_idx` (in [MIN_LUT_BYTES - 1, MAX_LUT_BYTES - 1])
 * if `idx` is provably in [0, max_idx] for every input. */
static bool
proven_index_max(nir_scalar idx, unsigned *max_out, unsigned depth)
{
   idx = nir_scalar_chase_movs(idx);
   const unsigned bits = idx.def->bit_size;
   if ((bits != 8 && bits != 16 && bits != 32) || !nir_scalar_is_alu(idx))
      return false;

   const uint64_t mask = BITFIELD64_MASK(bits);
   const uint64_t sign_bit = UINT64_C(1) << (bits - 1);
   const nir_op op = nir_scalar_alu_op(idx);

   if (op == nir_op_u2u32 || op == nir_op_i2i32 || op == nir_op_u2u16 ||
       op == nir_op_i2i16) {
      if (!depth)
         return false;
      /* Inner proven_index_max guarantees [0, max_idx] <= 15 < 128, so both
       * zero- and sign-extension from 8/16-bit preserve the exact range. */
      return proven_index_max(nir_scalar_chase_alu_src(idx, 0), max_out,
                              depth - 1);
   }

   if (op == nir_op_iand || op == nir_op_umin) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(idx, i);
         if (!nir_scalar_is_const(c))
            continue;
         const uint64_t val = nir_scalar_as_uint(c) & mask;
         if (val >= MIN_LUT_BYTES - 1 && val <= MAX_LUT_BYTES - 1) {
            *max_out = (unsigned)val;
            return true;
         }
      }
      return false;
   }

   if (op == nir_op_umod) {
      nir_scalar c = nir_scalar_chase_alu_src(idx, 1);
      if (nir_scalar_is_const(c)) {
         const uint64_t mod = nir_scalar_as_uint(c) & mask;
         if (mod >= MIN_LUT_BYTES && mod <= MAX_LUT_BYTES) {
            *max_out = (unsigned)(mod - 1);
            return true;
         }
      }
      return false;
   }

   if (op == nir_op_imin) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(idx, i);
         nir_scalar other = nir_scalar_chase_alu_src(idx, 1 - i);
         if (!nir_scalar_is_const(c))
            continue;
         const uint64_t val = nir_scalar_as_uint(c) & mask;
         if ((val & sign_bit) == 0 && val >= MIN_LUT_BYTES - 1 &&
             val <= MAX_LUT_BYTES - 1 && scalar_is_nonneg_int(other, 2)) {
            *max_out = (unsigned)val;
            return true;
         }
      }
      return false;
   }

   if (op == nir_op_imax) {
      /* Match clamp written as imax(imin(x, c_hi), c_lo) with 0 <= c_lo <= c_hi. */
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c_lo_s = nir_scalar_chase_alu_src(idx, i);
         nir_scalar other = nir_scalar_chase_movs(nir_scalar_chase_alu_src(idx, 1 - i));
         if (!nir_scalar_is_const(c_lo_s))
            continue;
         const uint64_t c_lo = nir_scalar_as_uint(c_lo_s) & mask;
         if ((c_lo & sign_bit) != 0)
            continue;
         if (nir_scalar_is_alu(other) && nir_scalar_alu_op(other) == nir_op_imin) {
            for (unsigned j = 0; j < 2; ++j) {
               nir_scalar c_hi_s = nir_scalar_chase_alu_src(other, j);
               if (!nir_scalar_is_const(c_hi_s))
                  continue;
               const uint64_t c_hi = nir_scalar_as_uint(c_hi_s) & mask;
               if ((c_hi & sign_bit) == 0 && c_lo <= c_hi &&
                   c_hi >= MIN_LUT_BYTES - 1 && c_hi <= MAX_LUT_BYTES - 1) {
                  *max_out = (unsigned)c_hi;
                  return true;
               }
            }
         }
      }
      return false;
   }

   if (op == nir_op_ubitfield_extract || op == nir_op_ubfe) {
      nir_scalar bits_s = nir_scalar_chase_alu_src(idx, 2);
      if (nir_scalar_is_const(bits_s)) {
         const uint64_t w = nir_scalar_as_uint(bits_s);
         if (w >= 2 && w <= 4) {
            *max_out = (1u << w) - 1u;
            return true;
         }
      }
      return false;
   }

   if (op == nir_op_ushr) {
      nir_scalar sh = nir_scalar_chase_alu_src(idx, 1);
      if (nir_scalar_is_const(sh)) {
         const unsigned s = nir_scalar_as_uint(sh) & (bits - 1u);
         if (s + 4u >= bits && s + 2u <= bits) {
            *max_out = (1u << (bits - s)) - 1u;
            return true;
         }
      }
   }

   return false;
}

struct cmp_info {
   nir_op op;
   nir_scalar idx;
   int64_t imm;
   uint8_t bit_size;
   bool swapped;  /* true when form is op(imm, idx) instead of op(idx, imm) */
   bool inverted; /* true when wrapped in an odd number of nir_op_inot */
};

static bool
parse_index_cmp(nir_scalar cond, struct cmp_info *out)
{
   cond = nir_scalar_chase_movs(cond);
   if (cond.def->bit_size != 1 || !nir_scalar_is_alu(cond))
      return false;

   bool inverted = false;
   while (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_inot) {
      inverted = !inverted;
      cond = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   }
   if (cond.def->bit_size != 1 || !nir_scalar_is_alu(cond))
      return false;

   const nir_op op = nir_scalar_alu_op(cond);
   switch (op) {
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ieq:
   case nir_op_ine:
      break;
   default:
      return false;
   }

   nir_scalar s0 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar s1 = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   const unsigned bits = s0.def->bit_size;
   if (bits != s1.def->bit_size || (bits != 16 && bits != 32))
      return false;

   const bool is_unsigned = (op == nir_op_ult || op == nir_op_uge);
   nir_scalar imm_s;
   if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
      out->idx = s0;
      imm_s = s1;
      out->swapped = false;
   } else if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1)) {
      out->idx = s1;
      imm_s = s0;
      out->swapped = true;
   } else {
      return false;
   }

   out->op = op;
   out->bit_size = (uint8_t)bits;
   out->inverted = inverted;
   if (bits == 16) {
      out->imm = is_unsigned ? (int64_t)(uint16_t)nir_scalar_as_uint(imm_s)
                             : (int64_t)(int16_t)nir_scalar_as_uint(imm_s);
   } else {
      out->imm = is_unsigned ? (int64_t)(uint32_t)nir_scalar_as_uint(imm_s)
                             : (int64_t)(int32_t)nir_scalar_as_uint(imm_s);
   }
   return true;
}

static bool
eval_cmp(const struct cmp_info *ci, uint32_t k)
{
   bool res;
   if (ci->bit_size == 16) {
      const uint16_t u_lhs = ci->swapped ? (uint16_t)ci->imm : (uint16_t)k;
      const uint16_t u_rhs = ci->swapped ? (uint16_t)k : (uint16_t)ci->imm;
      const int16_t s_lhs = (int16_t)u_lhs;
      const int16_t s_rhs = (int16_t)u_rhs;

      switch (ci->op) {
      case nir_op_ilt: res = s_lhs < s_rhs; break;
      case nir_op_ige: res = s_lhs >= s_rhs; break;
      case nir_op_ult: res = u_lhs < u_rhs; break;
      case nir_op_uge: res = u_lhs >= u_rhs; break;
      case nir_op_ieq: res = u_lhs == u_rhs; break;
      case nir_op_ine: res = u_lhs != u_rhs; break;
      default:         UNREACHABLE("invalid cmp");
      }
   } else {
      const uint32_t u_lhs = ci->swapped ? (uint32_t)ci->imm : k;
      const uint32_t u_rhs = ci->swapped ? k : (uint32_t)ci->imm;
      const int32_t s_lhs = (int32_t)u_lhs;
      const int32_t s_rhs = (int32_t)u_rhs;

      switch (ci->op) {
      case nir_op_ilt: res = s_lhs < s_rhs; break;
      case nir_op_ige: res = s_lhs >= s_rhs; break;
      case nir_op_ult: res = u_lhs < u_rhs; break;
      case nir_op_uge: res = u_lhs >= u_rhs; break;
      case nir_op_ieq: res = u_lhs == u_rhs; break;
      case nir_op_ine: res = u_lhs != u_rhs; break;
      default:         UNREACHABLE("invalid cmp");
      }
   }
   return ci->inverted ? !res : res;
}

/* Extract an unsigned 8-bit leaf (or a constant/masked/extracted/clamped value
 * in [0, 255]) defined outside `loop` and dominating `pre`. */
static bool
extract_u8_invariant_leaf(nir_scalar s, nir_loop *loop, nir_block *pre,
                          nir_scalar *byte_out)
{
   s = nir_scalar_chase_movs(s);
   const unsigned bits = s.def->bit_size;
   if (nir_scalar_is_const(s)) {
      const uint64_t v = nir_scalar_as_uint(s) & BITFIELD64_MASK(bits);
      if (v > 0xff)
         return false;
      *byte_out = s;
      return true;
   }

   if (bits == 8) {
      if (!def_is_loop_inv(s.def, loop, pre))
         return false;
      *byte_out = s;
      return true;
   }

   if (nir_scalar_is_alu(s)) {
      const nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_u2u32 || op == nir_op_u2u16) {
         nir_scalar src = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         if (src.def->bit_size == 8 && def_is_loop_inv(src.def, loop, pre)) {
            *byte_out = src;
            return true;
         }
      } else if (op == nir_op_iand || op == nir_op_umin) {
         const uint64_t mask = BITFIELD64_MASK(bits);
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar c = nir_scalar_chase_alu_src(s, i);
            if (nir_scalar_is_const(c) &&
                ((nir_scalar_as_uint(c) & mask) <= 0xffull) &&
                def_is_loop_inv(s.def, loop, pre)) {
               *byte_out = s;
               return true;
            }
         }
      } else if (op == nir_op_extract_u8 || op == nir_op_b2i8 ||
                 op == nir_op_b2i16 || op == nir_op_b2i32) {
         if (def_is_loop_inv(s.def, loop, pre)) {
            *byte_out = s;
            return true;
         }
      } else if (op == nir_op_ubitfield_extract || op == nir_op_ubfe) {
         nir_scalar w = nir_scalar_chase_alu_src(s, 2);
         if (nir_scalar_is_const(w) && nir_scalar_as_uint(w) <= 8 &&
             def_is_loop_inv(s.def, loop, pre)) {
            *byte_out = s;
            return true;
         }
      } else if (op == nir_op_ushr && (bits == 16 || bits == 32)) {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(sh) &&
             (nir_scalar_as_uint(sh) & (bits - 1u)) >= bits - 8u &&
             def_is_loop_inv(s.def, loop, pre)) {
            *byte_out = s;
            return true;
         }
      }
   }

   return false;
}

static bool
is_matching_bcsel(nir_scalar s, nir_block *block, nir_scalar idx,
                  struct cmp_info *ci_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_bcsel)
      return false;
   if (nir_def_block(s.def) != block || s.def->num_components != 1)
      return false;
   if (!parse_index_cmp(nir_scalar_chase_alu_src(s, 0), ci_out))
      return false;
   return nir_scalar_equal(ci_out->idx, idx);
}

static bool
collect_tree(nir_scalar node, nir_block *block, nir_loop *loop, nir_block *pre,
             nir_scalar idx, struct set *internal_sels, unsigned depth)
{
   if (depth > MAX_TREE_DEPTH)
      return false;

   node = nir_scalar_chase_movs(node);
   struct cmp_info ci;
   if (is_matching_bcsel(node, block, idx, &ci)) {
      if (_mesa_set_search(internal_sels, node.def))
         return true;
      _mesa_set_add(internal_sels, node.def);
      return collect_tree(nir_scalar_chase_alu_src(node, 1), block, loop, pre,
                          idx, internal_sels, depth + 1) &&
             collect_tree(nir_scalar_chase_alu_src(node, 2), block, loop, pre,
                          idx, internal_sels, depth + 1);
   }

   nir_scalar byte;
   return extract_u8_invariant_leaf(node, loop, pre, &byte);
}

static bool
eval_tree(nir_scalar node, nir_block *block, nir_loop *loop, nir_block *pre,
          nir_scalar idx, uint32_t k, nir_scalar *leaf_out, unsigned depth)
{
   if (depth > MAX_TREE_DEPTH)
      return false;

   node = nir_scalar_chase_movs(node);
   struct cmp_info ci;
   if (is_matching_bcsel(node, block, idx, &ci)) {
      const unsigned arm = eval_cmp(&ci, k) ? 1u : 2u;
      return eval_tree(nir_scalar_chase_alu_src(node, arm), block, loop, pre,
                       idx, k, leaf_out, depth + 1);
   }

   return extract_u8_invariant_leaf(node, loop, pre, leaf_out);
}

static nir_def *
emit_byte_as_u16(nir_builder *b, nir_scalar leaf)
{
   if (nir_scalar_is_const(leaf))
      return nir_imm_intN_t(b, (uint16_t)(nir_scalar_as_uint(leaf) & 0xffu), 16);

   nir_def *v = nir_channel(b, leaf.def, leaf.comp);
   if (v->bit_size == 8)
      return nir_u2u16(b, v);
   if (v->bit_size == 16)
      return v;
   return nir_u2u16(b, v);
}

/* idx & 3 as a 32-bit scalar, the byte of the selected word. When the index is
 * already in [0, 3] (single-word LUT), no mask is needed. When the index is
 * itself a constant mask of a wider value (the usual idx = i & 15), mask that
 * value directly: (x & c) & 3 == x & (c & 3). */
static nir_def *
byte_lane_of_index(nir_builder *b, nir_scalar idx, bool single_word)
{
   nir_scalar s = nir_scalar_chase_movs(idx);
   nir_def *lane = NULL;

   if (single_word) {
      lane = nir_channel(b, s.def, s.comp);
   } else {
      if (nir_scalar_is_alu(s) &&
          (nir_scalar_alu_op(s) == nir_op_u2u32 ||
           nir_scalar_alu_op(s) == nir_op_i2i32)) {
         nir_scalar inner = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
         if (nir_scalar_is_alu(inner) && nir_scalar_alu_op(inner) == nir_op_iand)
            s = inner;
      }
      if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iand) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar c = nir_scalar_chase_alu_src(s, i);
            if (nir_scalar_is_const(c)) {
               nir_scalar x = nir_scalar_chase_alu_src(s, 1 - i);
               lane = nir_iand_imm(b, nir_channel(b, x.def, x.comp),
                                   nir_scalar_as_uint(c) & 3);
               break;
            }
         }
      }
      if (!lane)
         lane = nir_iand_imm(b, nir_channel(b, idx.def, idx.comp), 3);
   }

   return lane->bit_size == 32 ? lane : nir_u2u32(b, lane);
}

static bool
fold_invariant_polarity(nir_def *byte, nir_def **words, unsigned num_words,
                        nir_block *pre)
{
   if (!list_is_singular(&byte->uses))
      return false;

   nir_src *use = list_first_entry(&byte->uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return false;
   nir_instr *instr = nir_src_use_instr(use);
   nir_block *block = nir_def_block(byte);
   if (instr->type != nir_instr_type_alu || instr->block != block)
      return false;
   nir_alu_instr *sub = nir_instr_as_alu(instr);
   if (sub->op != nir_op_isub || sub->def.bit_size != 32 ||
       sub->def.num_components != 1 || sub->src[0].swizzle[0] ||
       sub->src[1].swizzle[0])
      return false;

   const bool byte_is_rhs = sub->src[1].src.ssa == byte;
   nir_def *centre = sub->src[byte_is_rhs ? 0 : 1].src.ssa;
   if (centre->num_components != 1)
      return false;

   nir_scalar value = nir_scalar_chase_movs(nir_get_scalar(centre, 0));
   bool byte_range = nir_scalar_is_const(value)
      ? nir_scalar_as_uint(value) <= 255
      : nir_scalar_is_alu(value) && nir_scalar_alu_op(value) == nir_op_u2u32 &&
        nir_scalar_chase_alu_src(value, 0).def->bit_size == 8;
   if (!byte_range || !nir_block_dominates(nir_def_block(centre), pre))
      return false;

   nir_alu_instr *neg = NULL, *select = NULL;
   nir_foreach_use_including_if(s, &sub->def) {
      if (nir_src_is_if(s))
         return false;
      nir_instr *consumer = nir_src_use_instr(s);
      if (consumer->block != block || consumer->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(consumer);
      if (alu->op == nir_op_ineg && !neg && alu->def.num_components == 1 &&
          !alu->src[0].swizzle[0])
         neg = alu;
      else if (alu->op == nir_op_bcsel && !select && alu->def.num_components == 1)
         select = alu;
      else
         return false;
   }
   if (!neg || !select || !list_is_singular(&neg->def.uses) ||
       select->src[0].swizzle[0] || select->src[1].swizzle[0] ||
       select->src[2].swizzle[0])
      return false;

   const bool neg_when_true = select->src[1].src.ssa == &neg->def;
   if (select->src[neg_when_true ? 2 : 1].src.ssa != &sub->def ||
       select->src[neg_when_true ? 1 : 2].src.ssa != &neg->def)
      return false;
   nir_def *condition = select->src[0].src.ssa;
   if (condition->num_components != 1 ||
       !nir_block_dominates(nir_def_block(condition), pre))
      return false;

   /* Complement every byte and the centre before the loop to exchange the
    * subtraction operands. This retains the current packed LUT and extract. */
   nir_builder b = nir_builder_at(nir_after_block_before_jump(pre));
   const bool flip_when_true = byte_is_rhs != neg_when_true;
   nir_def *mask = nir_bcsel(&b, condition,
                            nir_imm_int(&b, flip_when_true ? -1 : 0),
                            nir_imm_int(&b, flip_when_true ? 0 : -1));
   for (unsigned i = 0; i < num_words; ++i) {
      bool dup = false;
      for (unsigned j = 0; j < i; ++j) {
         if (words[j] == words[i]) {
            dup = true;
            break;
         }
      }
      if (dup)
         continue;
      nir_def *adjusted = nir_ixor(&b, words[i], mask);
      nir_foreach_use_safe(word_use, words[i]) {
         if (!nir_src_is_if(word_use) && nir_src_use_instr(word_use)->block == block)
            nir_src_rewrite(word_use, adjusted);
      }
   }
   nir_def *adjusted_centre =
      nir_ixor(&b, centre, nir_iand_imm(&b, mask, 255));
   b.cursor = nir_before_instr(&select->instr);
   nir_def_replace(&select->def, nir_isub(&b, byte, adjusted_centre));
   nir_instr_remove(&neg->instr);
   nir_instr_remove(&sub->instr);
   return true;
}

static bool
leaf_byte_equal(const nir_scalar *leaves, unsigned n, unsigned a_idx,
                unsigned b_idx)
{
   const bool a_oob = a_idx >= n;
   const bool b_oob = b_idx >= n;
   if (a_oob && b_oob)
      return true;
   if (a_oob)
      return nir_scalar_is_const(leaves[b_idx]) &&
             (nir_scalar_as_uint(leaves[b_idx]) & 0xffu) == 0;
   if (b_oob)
      return nir_scalar_is_const(leaves[a_idx]) &&
             (nir_scalar_as_uint(leaves[a_idx]) & 0xffu) == 0;
   if (nir_scalar_is_const(leaves[a_idx]) && nir_scalar_is_const(leaves[b_idx]))
      return (nir_scalar_as_uint(leaves[a_idx]) & 0xffu) ==
             (nir_scalar_as_uint(leaves[b_idx]) & 0xffu);
   return nir_scalar_equal(leaves[a_idx], leaves[b_idx]);
}

static unsigned
min_tree_sels_for_words(unsigned num_words)
{
   switch (num_words) {
   case 1:  return 3u;
   case 2:  return 4u;
   case 3:  return 5u;
   default: return 7u;
   }
}

static bool
try_pack_lut_select(nir_alu_instr *root, nir_loop *loop, nir_block *pre,
                    struct set **visited)
{
   if ((*visited && _mesa_set_search(*visited, &root->def)) ||
       list_is_empty(&root->def.uses))
      return false;
   if (root->op != nir_op_bcsel || root->def.num_components != 1)
      return false;
   const unsigned bits = root->def.bit_size;
   if (bits != 8 && bits != 16 && bits != 32)
      return false;

   struct cmp_info root_ci;
   if (!parse_index_cmp(nir_get_scalar(root->src[0].src.ssa,
                                       root->src[0].swizzle[0]),
                        &root_ci))
      return false;

   nir_scalar idx = root_ci.idx;
   unsigned max_idx = 0;
   if (!proven_index_max(idx, &max_idx, 2))
      return false;

   const unsigned n = max_idx + 1u;
   assert(n >= MIN_LUT_BYTES && n <= MAX_LUT_BYTES);
   const unsigned num_words = DIV_ROUND_UP(n, 4u);

   /* Skip non-root internal nodes of a larger matching select tree. */
   nir_block *block = root->instr.block;
   nir_foreach_use(use, &root->def) {
      nir_instr *parent = nir_src_use_instr(use);
      if (parent->block == block && parent->type == nir_instr_type_alu) {
         nir_alu_instr *palu = nir_instr_as_alu(parent);
         struct cmp_info pci;
         if (palu->op == nir_op_bcsel && palu->def.num_components == 1 &&
             parse_index_cmp(nir_get_scalar(palu->src[0].src.ssa,
                                            palu->src[0].swizzle[0]),
                             &pci) &&
             nir_scalar_equal(pci.idx, idx))
            return false;
      }
   }

   struct set *internal_sels = _mesa_pointer_set_create(NULL);
   nir_scalar root_s = nir_get_scalar(&root->def, 0);
   bool ok = collect_tree(root_s, block, loop, pre, idx, internal_sels, 0);
   const unsigned sel_count = internal_sels->entries;

   /* Require every internal select (other than `root`) to be consumed only by
    * the tree so replacing `root` actually eliminates the tree. */
   if (ok && sel_count >= min_tree_sels_for_words(num_words)) {
      set_foreach(internal_sels, entry) {
         nir_def *def = (nir_def *)entry->key;
         if (def == &root->def)
            continue;
         nir_foreach_use_including_if(use, def) {
            if (nir_src_is_if(use)) {
               ok = false;
               break;
            }
            nir_def *udef = nir_instr_def(nir_src_use_instr(use));
            if (!udef || !_mesa_set_search(internal_sels, udef)) {
               ok = false;
               break;
            }
         }
         if (!ok)
            break;
      }
   } else {
      ok = false;
   }

   if (!ok) {
      _mesa_set_destroy(internal_sels, NULL);
      return false;
   }

   nir_scalar leaves[MAX_LUT_BYTES];
   unsigned distinct = 0;
   for (unsigned k = 0; k < n; ++k) {
      if (!eval_tree(root_s, block, loop, pre, idx, k, &leaves[k], 0)) {
         _mesa_set_destroy(internal_sels, NULL);
         return false;
      }
      bool seen = false;
      for (unsigned j = 0; j < k; ++j) {
         if (leaf_byte_equal(leaves, n, j, k)) {
            seen = true;
            break;
         }
      }
      if (!seen)
         distinct++;
   }

   /* Require at least 4 distinct leaves so trivial trees stay untouched. */
   if (distinct < 4) {
      _mesa_set_destroy(internal_sels, NULL);
      return false;
   }

   /* Mark all internal selects so dead subtrees are not revisited in this pass. */
   if (!*visited)
      *visited = _mesa_pointer_set_create(NULL);
   set_foreach(internal_sels, entry)
      _mesa_set_add(*visited, entry->key);
   _mesa_set_destroy(internal_sels, NULL);

   /* Pack 4 bytes per 32-bit word via 16-bit half pairs in the loop preheader
    * so the backend coalesces pack_32_2x16_split without << 16 / << 24 shifts,
    * reusing identical 4-byte groups when present. */
   nir_def *words[4] = {NULL};
   nir_builder b_pre = nir_builder_at(nir_after_block_before_jump(pre));
   for (unsigned g = 0; g < num_words; ++g) {
      for (unsigned h = 0; h < g; ++h) {
         if (leaf_byte_equal(leaves, n, 4u * h + 0u, 4u * g + 0u) &&
             leaf_byte_equal(leaves, n, 4u * h + 1u, 4u * g + 1u) &&
             leaf_byte_equal(leaves, n, 4u * h + 2u, 4u * g + 2u) &&
             leaf_byte_equal(leaves, n, 4u * h + 3u, 4u * g + 3u)) {
            words[g] = words[h];
            break;
         }
      }
      if (words[g])
         continue;

      const unsigned base = 4u * g;
      nir_def *lo = emit_byte_as_u16(&b_pre, leaves[base]);
      if (base + 1u < n) {
         nir_def *b1 = emit_byte_as_u16(&b_pre, leaves[base + 1u]);
         lo = nir_ior(&b_pre, lo, nir_ishl_imm(&b_pre, b1, 8));
      }
      nir_def *hi = base + 2u < n
                       ? emit_byte_as_u16(&b_pre, leaves[base + 2u])
                       : nir_imm_intN_t(&b_pre, 0, 16);
      if (base + 3u < n) {
         nir_def *b3 = emit_byte_as_u16(&b_pre, leaves[base + 3u]);
         hi = nir_ior(&b_pre, hi, nir_ishl_imm(&b_pre, b3, 8));
      }
      words[g] = nir_pack_32_2x16_split(&b_pre, lo, hi);
   }

   /* Select the word and extract byte (idx & 3) inside the loop. */
   nir_builder b = nir_builder_at(nir_before_instr(&root->instr));
   nir_def *idx_val = nir_channel(&b, idx.def, idx.comp);
   nir_def *word;
   if (num_words == 1) {
      word = words[0];
   } else if (num_words == 2) {
      word = (words[0] == words[1])
                ? words[0]
                : nir_bcsel(&b, nir_ult_imm(&b, idx_val, 4), words[0], words[1]);
   } else if (num_words == 3) {
      nir_def *w01 = (words[0] == words[1])
                        ? words[0]
                        : nir_bcsel(&b, nir_ult_imm(&b, idx_val, 4), words[0],
                                    words[1]);
      word = (w01 == words[2])
                ? w01
                : nir_bcsel(&b, nir_ult_imm(&b, idx_val, 8), w01, words[2]);
   } else {
      assert(num_words == 4);
      nir_def *w01 = (words[0] == words[1])
                        ? words[0]
                        : nir_bcsel(&b, nir_ult_imm(&b, idx_val, 4), words[0],
                                    words[1]);
      nir_def *w23 = (words[2] == words[3])
                        ? words[2]
                        : nir_bcsel(&b, nir_ult_imm(&b, idx_val, 12), words[2],
                                    words[3]);
      word = (w01 == w23)
                ? w01
                : nir_bcsel(&b, nir_ult_imm(&b, idx_val, 8), w01, w23);
   }

   /* The byte offset is 0, 8, 16 or 24: always inside the word, so the
    * extract needs no modulo-32 count and is one masked bitfield extract,
    * where a shift and a separate 0xff mask would be two operations plus the
    * count wrap a variable shift needs. */
   nir_def *offset =
      nir_ishl_imm(&b, byte_lane_of_index(&b, idx, num_words == 1), 3);
   nir_def *val32 = nir_ubitfield_extract(&b, word, offset, nir_imm_int(&b, 8));

   /* When a narrowed select tree feeds u2u32 directly, bypass the narrow->wide
    * round-trip since `val32` is already zero-extended in [0, 255]. */
   if (bits < 32) {
      nir_foreach_use_safe(use, &root->def) {
         if (nir_src_is_if(use))
            continue;
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *ualu = nir_instr_as_alu(ui);
         if (ualu->op == nir_op_u2u32 && ualu->def.num_components == 1 &&
             ualu->src[0].swizzle[0] == 0) {
            nir_def_replace(&ualu->def, val32);
         }
      }
   }

   if (!list_is_empty(&root->def.uses)) {
      nir_def *res = bits == 32 ? val32
                                : (bits == 16 ? nir_u2u16(&b, val32)
                                              : nir_u2u8(&b, val32));
      nir_def_replace(&root->def, res);
   }
   fold_invariant_polarity(val32, words, num_words, pre);
   return true;
}

static bool
process_cf_list(struct exec_list *list, nir_loop *innermost_loop,
                struct set **visited)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         if (!innermost_loop)
            break;
         nir_block *block = nir_cf_node_as_block(node);
         nir_block *pre = nir_loop_predecessor_block(innermost_loop);
         nir_foreach_instr_reverse_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            progress |= try_pack_lut_select(nir_instr_as_alu(instr),
                                            innermost_loop, pre, visited);
         }
         if (*visited && (*visited)->entries)
            _mesa_set_clear(*visited, NULL);
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= process_cf_list(&nif->then_list, innermost_loop, visited);
         progress |= process_cf_list(&nif->else_list, innermost_loop, visited);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         nir_block *pre = nir_loop_predecessor_block(loop);
         const bool can_hoist =
            nir_loop_has_back_edge(loop) && !nir_block_ends_in_jump(pre) &&
            !nir_block_is_unreachable(pre);
         progress |=
            process_cf_list(&loop->body, can_hoist ? loop : NULL, visited);
         break;
      }
      default:
         break;
      }
   }

   return progress;
}

static bool
cf_list_has_loop_bcsel_candidate(struct exec_list *list, bool in_hoistable_loop)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         if (!in_hoistable_loop)
            break;
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            const nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bcsel && alu->def.num_components == 1 &&
                (alu->def.bit_size == 8 || alu->def.bit_size == 16 ||
                 alu->def.bit_size == 32) &&
                !list_is_empty(&alu->def.uses))
               return true;
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_loop_bcsel_candidate(&nif->then_list,
                                              in_hoistable_loop) ||
             cf_list_has_loop_bcsel_candidate(&nif->else_list,
                                              in_hoistable_loop))
            return true;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         nir_block *pre = nir_loop_predecessor_block(loop);
         const bool can_hoist =
            nir_loop_has_back_edge(loop) && !nir_block_ends_in_jump(pre);
         if (cf_list_has_loop_bcsel_candidate(&loop->body, can_hoist))
            return true;
         break;
      }
      default:
         break;
      }
   }
   return false;
}

bool
agx_nir_opt_pack_byte_lut_select(nir_shader *shader)
{
   bool any = false;

   nir_foreach_function_impl(impl, shader) {
      if (!cf_list_has_loop_bcsel_candidate(&impl->body, false)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance);
      struct set *visited = NULL;
      bool progress = process_cf_list(&impl->body, NULL, &visited);
      if (visited)
         _mesa_set_destroy(visited, NULL);
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   return any;
}
