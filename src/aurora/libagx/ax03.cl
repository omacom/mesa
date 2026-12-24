/*
 * Copyright 2026 Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl.h"

/*
 * Apple Interchange YUV (DRM_FORMAT_MOD_APPLE_INTERCHANGE) to linear decode:
 *   - AX03 (10-bit 4:2:0) -> linear P010 (R16 / R16G16, samples = code << 6)
 *   - AX12 (8-bit 4:2:0)  -> linear NV12 (R8  / R8G8)
 *
 * One work-item decodes one 8x4 sub-block.
 *   Y:  32 sub-blocks per 32x32 tile (1280 B AX03 / 1024 B AX12, 32 B meta)
 *   UV:  8 sub-blocks per 16x16 tile ( 640 B AX03 /  512 B AX12,  8 B meta)
 *
 * Caller geometry contract (matches libva interchange_layout() / hk_ax03):
 *   out_w/out_h: luma WxH, or chroma DIV_ROUND_UP(W, 2) x DIV_ROUND_UP(H, 2)
 *   cols = DIV_ROUND_UP(out_w, tile_px), rows = DIV_ROUND_UP(out_h, tile_px)
 *   meta_cols = next_pow2(cols), meta_rows = next_pow2(rows)
 *   data_size_B = align128(cols * rows * slot_B)
 *   meta_size_B = align128(meta_cols * meta_rows * (uv ? 8 : 32))
 *
 * Bounds: metadata is read only inside meta_words; payload is read only inside
 * the sub-block's declared length, the tile slot, and data_words (bytes past
 * end_B read as zero); writes go only to pixels inside out_w x out_h.
 * Sub-blocks with metadata byte m == 0 explicitly write zero so reused shadow
 * BOs never retain stale pixels.
 */

struct ax_reader {
   global const uint *data;
   uint w, last_w, last_mask, rb, w0, w1;
};

/* Branchless bounded word load; requires end_B > 0 (last_w < data_words). */
static inline uint
ax_word_fast(global const uint *data, uint i, uint last_w, uint last_mask)
{
   uint v = data[min(i, last_w)];
   return i < last_w ? v : (i == last_w ? (v & last_mask) : 0u);
}

static inline void
ax_rinit(struct ax_reader *r, global const uint *data, uint byte_addr,
         uint end_B)
{
   uint tail = end_B & 3u;
   r->data = data;
   r->last_w = (end_B - 1u) >> 2;
   r->last_mask = tail ? ((1u << (tail * 8u)) - 1u) : 0xffffffffu;
   r->w = byte_addr >> 2;
   r->rb = (byte_addr & 3u) * 8u;
   r->w0 = ax_word_fast(data, r->w, r->last_w, r->last_mask);
   r->w1 = ax_word_fast(data, r->w + 1u, r->last_w, r->last_mask);
}

/* Single-byte bounded read for 1-byte/2-byte constant blocks. */
static inline uint
ax_read_u8(global const uint *data, uint byte_addr, uint end_B)
{
   if (byte_addr >= end_B)
      return 0u;
   return (data[byte_addr >> 2] >> ((byte_addr & 3u) * 8u)) & 0xffu;
}

/* LSB-first, n <= 16, with precomputed bitmask. */
static inline uint
ax_rget_m(struct ax_reader *r, uint n, uint mask)
{
   uint v = ((r->w0 >> r->rb) | ((r->w1 << 1) << (31u - r->rb))) & mask;
   r->rb += n;
   if (r->rb >= 32u) {
      r->rb -= 32u;
      r->w += 1u;
      r->w0 = r->w1;
      r->w1 = ax_word_fast(r->data, r->w + 1u, r->last_w, r->last_mask);
   }
   return v;
}

static inline uint
ax_rget(struct ax_reader *r, uint n)
{
   return ax_rget_m(r, n, (1u << n) - 1u);
}

static inline int
ax_sget(struct ax_reader *r, uint n)
{
   uint raw = ax_rget(r, n);
   uint sg = (1u << n) >> 1;
   return (int)(raw ^ sg) - (int)sg;
}

/* Precomputed per-8-sample residual group parameters (W >= 1). */
struct ax_group {
   uint w, mask, sg;
   int sg_plus_b;
};

static inline struct ax_group
ax_group_init(uint g, uint M, uint W, int B, bool zero)
{
   uint red = (M >> (2u * g)) & 3u;
   uint w = zero ? 0u : (W > red ? W - red : 0u);
   uint mask = (1u << w) - 1u;
   uint sg = (1u << w) >> 1;
   int b = w == W ? B : 0;
   struct ax_group gr = {w, mask, sg, (int)sg + b};
   return gr;
}

static inline int
ax_sget_g(struct ax_reader *r, struct ax_group gr)
{
   uint raw = ax_rget_m(r, gr.w, gr.mask);
   return (int)(raw ^ gr.sg) - gr.sg_plus_b;
}

/* Element index inside the 8x4 Morton pair for pixel (x, r). */
static inline uint
ax_elem(uint x, uint r)
{
   return (x & 1u) | ((r & 1u) << 1) | ((x & 2u) << 1) | ((r & 2u) << 2) |
          ((x & 4u) << 2);
}

/* Residuals are stored at s[j + 1]. Mode 1 rebuilds the predictor tree in an
 * order that resolves parents first.
 */
static void
ax_tree(short *s, short anchor)
{
   s[0] = s[7];
   s[7] = anchor;
   s[4] += s[7];
   s[5] += s[7];
   s[6] += s[7];
   s[1] += s[4];
   s[3] += s[6];
   s[2] += s[3];
   s[0] += s[1];
   s[12] += s[7];
   s[13] += s[7];
   s[9] += s[12];
   s[8] += s[9];
   s[11] += s[12];
   s[10] += s[11];
   s[14] += s[12];
   s[15] += s[13];
   s[16] += s[7];
   s[17] += s[16];
   s[18] += s[7];
   s[19] += s[18];
   s[20] += s[17];
   s[21] += s[20];
   s[22] += s[19];
   s[23] += s[22];
   s[24] += s[7];
   s[25] += s[24];
   s[26] += s[24];
   s[27] += s[24];
   s[28] += s[25];
   s[29] += s[28];
   s[30] += s[27];
   s[31] += s[30];
}

static inline void
ax_mode0(short *s, short anchor)
{
   s[0] = 0;
   for (uint e = 0; e < 32; e++)
      s[e] += anchor;
}

/* 8-bit modular predictor tree/mode0 for AX12 luma. */
static void
ax_tree_u8(uchar *s, uchar anchor)
{
   s[0] = s[7];
   s[7] = anchor;
   s[4] += s[7];
   s[5] += s[7];
   s[6] += s[7];
   s[1] += s[4];
   s[3] += s[6];
   s[2] += s[3];
   s[0] += s[1];
   s[12] += s[7];
   s[13] += s[7];
   s[9] += s[12];
   s[8] += s[9];
   s[11] += s[12];
   s[10] += s[11];
   s[14] += s[12];
   s[15] += s[13];
   s[16] += s[7];
   s[17] += s[16];
   s[18] += s[7];
   s[19] += s[18];
   s[20] += s[17];
   s[21] += s[20];
   s[22] += s[19];
   s[23] += s[22];
   s[24] += s[7];
   s[25] += s[24];
   s[26] += s[24];
   s[27] += s[24];
   s[28] += s[25];
   s[29] += s[28];
   s[30] += s[27];
   s[31] += s[30];
}

static inline void
ax_mode0_u8(uchar *s, uchar anchor)
{
   s[0] = 0;
   for (uint e = 0; e < 32; e++)
      s[e] += anchor;
}

/* Packed Cb (low byte) / Cr (high byte) predictor helpers for AX12 chroma. */
static inline ushort
ax_add_lo(ushort a, ushort b)
{
   return (ushort)((a & 0xff00u) | ((a + b) & 0x00ffu));
}

static inline ushort
ax_add_hi(ushort a, ushort b)
{
   return (ushort)(a + (b & 0xff00u));
}

static void
ax_tree_uv_lo(ushort *uv, uint anchor)
{
   uv[0] = (ushort)((uv[0] & 0xff00u) | (uv[7] & 0x00ffu));
   uv[7] = (ushort)((uv[7] & 0xff00u) | (anchor & 0x00ffu));
   uv[4] = ax_add_lo(uv[4], uv[7]);
   uv[5] = ax_add_lo(uv[5], uv[7]);
   uv[6] = ax_add_lo(uv[6], uv[7]);
   uv[1] = ax_add_lo(uv[1], uv[4]);
   uv[3] = ax_add_lo(uv[3], uv[6]);
   uv[2] = ax_add_lo(uv[2], uv[3]);
   uv[0] = ax_add_lo(uv[0], uv[1]);
   uv[12] = ax_add_lo(uv[12], uv[7]);
   uv[13] = ax_add_lo(uv[13], uv[7]);
   uv[9] = ax_add_lo(uv[9], uv[12]);
   uv[8] = ax_add_lo(uv[8], uv[9]);
   uv[11] = ax_add_lo(uv[11], uv[12]);
   uv[10] = ax_add_lo(uv[10], uv[11]);
   uv[14] = ax_add_lo(uv[14], uv[12]);
   uv[15] = ax_add_lo(uv[15], uv[13]);
   uv[16] = ax_add_lo(uv[16], uv[7]);
   uv[17] = ax_add_lo(uv[17], uv[16]);
   uv[18] = ax_add_lo(uv[18], uv[7]);
   uv[19] = ax_add_lo(uv[19], uv[18]);
   uv[20] = ax_add_lo(uv[20], uv[17]);
   uv[21] = ax_add_lo(uv[21], uv[20]);
   uv[22] = ax_add_lo(uv[22], uv[19]);
   uv[23] = ax_add_lo(uv[23], uv[22]);
   uv[24] = ax_add_lo(uv[24], uv[7]);
   uv[25] = ax_add_lo(uv[25], uv[24]);
   uv[26] = ax_add_lo(uv[26], uv[24]);
   uv[27] = ax_add_lo(uv[27], uv[24]);
   uv[28] = ax_add_lo(uv[28], uv[25]);
   uv[29] = ax_add_lo(uv[29], uv[28]);
   uv[30] = ax_add_lo(uv[30], uv[27]);
   uv[31] = ax_add_lo(uv[31], uv[30]);
}

static void
ax_tree_uv_hi(ushort *uv, uint anchor)
{
   uint a_hi = (anchor & 0xffu) << 8;
   uv[0] = (ushort)((uv[0] & 0x00ffu) | (uv[7] & 0xff00u));
   uv[7] = (ushort)((uv[7] & 0x00ffu) | a_hi);
   uv[4] = ax_add_hi(uv[4], uv[7]);
   uv[5] = ax_add_hi(uv[5], uv[7]);
   uv[6] = ax_add_hi(uv[6], uv[7]);
   uv[1] = ax_add_hi(uv[1], uv[4]);
   uv[3] = ax_add_hi(uv[3], uv[6]);
   uv[2] = ax_add_hi(uv[2], uv[3]);
   uv[0] = ax_add_hi(uv[0], uv[1]);
   uv[12] = ax_add_hi(uv[12], uv[7]);
   uv[13] = ax_add_hi(uv[13], uv[7]);
   uv[9] = ax_add_hi(uv[9], uv[12]);
   uv[8] = ax_add_hi(uv[8], uv[9]);
   uv[11] = ax_add_hi(uv[11], uv[12]);
   uv[10] = ax_add_hi(uv[10], uv[11]);
   uv[14] = ax_add_hi(uv[14], uv[12]);
   uv[15] = ax_add_hi(uv[15], uv[13]);
   uv[16] = ax_add_hi(uv[16], uv[7]);
   uv[17] = ax_add_hi(uv[17], uv[16]);
   uv[18] = ax_add_hi(uv[18], uv[7]);
   uv[19] = ax_add_hi(uv[19], uv[18]);
   uv[20] = ax_add_hi(uv[20], uv[17]);
   uv[21] = ax_add_hi(uv[21], uv[20]);
   uv[22] = ax_add_hi(uv[22], uv[19]);
   uv[23] = ax_add_hi(uv[23], uv[22]);
   uv[24] = ax_add_hi(uv[24], uv[7]);
   uv[25] = ax_add_hi(uv[25], uv[24]);
   uv[26] = ax_add_hi(uv[26], uv[24]);
   uv[27] = ax_add_hi(uv[27], uv[24]);
   uv[28] = ax_add_hi(uv[28], uv[25]);
   uv[29] = ax_add_hi(uv[29], uv[28]);
   uv[30] = ax_add_hi(uv[30], uv[27]);
   uv[31] = ax_add_hi(uv[31], uv[30]);
}

static inline void
ax_mode0_uv_lo(ushort *uv, uint anchor)
{
   ushort a = (ushort)(anchor & 0xffu);
   uv[0] = (ushort)(uv[0] & 0xff00u);
   for (uint e = 0; e < 32; e++)
      uv[e] = ax_add_lo(uv[e], a);
}

static inline void
ax_mode0_uv_hi(ushort *uv, uint anchor)
{
   ushort a_hi = (ushort)((anchor & 0xffu) << 8);
   uv[0] = (ushort)(uv[0] & 0x00ffu);
   for (uint e = 0; e < 32; e++)
      uv[e] = (ushort)(uv[e] + a_hi);
}

static inline uint
ax_add_u16_lo(uint a, uint b)
{
   return ((a + b) & 0xffffu) | (a & 0xffff0000u);
}

static inline uint
ax_add_u16_hi(uint a, uint b)
{
   return a + (b & 0xffff0000u);
}

static void
ax_tree_u16_lo(uint *uv, uint anchor)
{
   uint a = anchor & 0xffffu;
   uv[0] = (uv[0] & 0xffff0000u) | (uv[7] & 0xffffu);
   uv[7] = (uv[7] & 0xffff0000u) | a;
   uv[4] = ax_add_u16_lo(uv[4], uv[7]);
   uv[5] = ax_add_u16_lo(uv[5], uv[7]);
   uv[6] = ax_add_u16_lo(uv[6], uv[7]);
   uv[1] = ax_add_u16_lo(uv[1], uv[4]);
   uv[3] = ax_add_u16_lo(uv[3], uv[6]);
   uv[2] = ax_add_u16_lo(uv[2], uv[3]);
   uv[0] = ax_add_u16_lo(uv[0], uv[1]);
   uv[12] = ax_add_u16_lo(uv[12], uv[7]);
   uv[13] = ax_add_u16_lo(uv[13], uv[7]);
   uv[9] = ax_add_u16_lo(uv[9], uv[12]);
   uv[8] = ax_add_u16_lo(uv[8], uv[9]);
   uv[11] = ax_add_u16_lo(uv[11], uv[12]);
   uv[10] = ax_add_u16_lo(uv[10], uv[11]);
   uv[14] = ax_add_u16_lo(uv[14], uv[12]);
   uv[15] = ax_add_u16_lo(uv[15], uv[13]);
   uv[16] = ax_add_u16_lo(uv[16], uv[7]);
   uv[17] = ax_add_u16_lo(uv[17], uv[16]);
   uv[18] = ax_add_u16_lo(uv[18], uv[7]);
   uv[19] = ax_add_u16_lo(uv[19], uv[18]);
   uv[20] = ax_add_u16_lo(uv[20], uv[17]);
   uv[21] = ax_add_u16_lo(uv[21], uv[20]);
   uv[22] = ax_add_u16_lo(uv[22], uv[19]);
   uv[23] = ax_add_u16_lo(uv[23], uv[22]);
   uv[24] = ax_add_u16_lo(uv[24], uv[7]);
   uv[25] = ax_add_u16_lo(uv[25], uv[24]);
   uv[26] = ax_add_u16_lo(uv[26], uv[24]);
   uv[27] = ax_add_u16_lo(uv[27], uv[24]);
   uv[28] = ax_add_u16_lo(uv[28], uv[25]);
   uv[29] = ax_add_u16_lo(uv[29], uv[28]);
   uv[30] = ax_add_u16_lo(uv[30], uv[27]);
   uv[31] = ax_add_u16_lo(uv[31], uv[30]);
}

static void
ax_tree_u16_hi(uint *uv, uint anchor)
{
   uint a_hi = (anchor & 0xffffu) << 16;
   uv[0] = (uv[0] & 0xffffu) | (uv[7] & 0xffff0000u);
   uv[7] = (uv[7] & 0xffffu) | a_hi;
   uv[4] = ax_add_u16_hi(uv[4], uv[7]);
   uv[5] = ax_add_u16_hi(uv[5], uv[7]);
   uv[6] = ax_add_u16_hi(uv[6], uv[7]);
   uv[1] = ax_add_u16_hi(uv[1], uv[4]);
   uv[3] = ax_add_u16_hi(uv[3], uv[6]);
   uv[2] = ax_add_u16_hi(uv[2], uv[3]);
   uv[0] = ax_add_u16_hi(uv[0], uv[1]);
   uv[12] = ax_add_u16_hi(uv[12], uv[7]);
   uv[13] = ax_add_u16_hi(uv[13], uv[7]);
   uv[9] = ax_add_u16_hi(uv[9], uv[12]);
   uv[8] = ax_add_u16_hi(uv[8], uv[9]);
   uv[11] = ax_add_u16_hi(uv[11], uv[12]);
   uv[10] = ax_add_u16_hi(uv[10], uv[11]);
   uv[14] = ax_add_u16_hi(uv[14], uv[12]);
   uv[15] = ax_add_u16_hi(uv[15], uv[13]);
   uv[16] = ax_add_u16_hi(uv[16], uv[7]);
   uv[17] = ax_add_u16_hi(uv[17], uv[16]);
   uv[18] = ax_add_u16_hi(uv[18], uv[7]);
   uv[19] = ax_add_u16_hi(uv[19], uv[18]);
   uv[20] = ax_add_u16_hi(uv[20], uv[17]);
   uv[21] = ax_add_u16_hi(uv[21], uv[20]);
   uv[22] = ax_add_u16_hi(uv[22], uv[19]);
   uv[23] = ax_add_u16_hi(uv[23], uv[22]);
   uv[24] = ax_add_u16_hi(uv[24], uv[7]);
   uv[25] = ax_add_u16_hi(uv[25], uv[24]);
   uv[26] = ax_add_u16_hi(uv[26], uv[24]);
   uv[27] = ax_add_u16_hi(uv[27], uv[24]);
   uv[28] = ax_add_u16_hi(uv[28], uv[25]);
   uv[29] = ax_add_u16_hi(uv[29], uv[28]);
   uv[30] = ax_add_u16_hi(uv[30], uv[27]);
   uv[31] = ax_add_u16_hi(uv[31], uv[30]);
}

static inline void
ax_mode0_u16_lo(uint *uv, uint anchor)
{
   uint a = anchor & 0xffffu;
   uv[0] &= 0xffff0000u;
   for (uint e = 0; e < 32; e++)
      uv[e] = ax_add_u16_lo(uv[e], a);
}

static inline void
ax_mode0_u16_hi(uint *uv, uint anchor)
{
   uint a_hi = (anchor & 0xffffu) << 16;
   uv[0] &= 0xffffu;
   for (uint e = 0; e < 32; e++)
      uv[e] += a_hi;
}

static inline uint
ax03_px(short v)
{
   return ((uint)(ushort)v & 1023u) << 6;
}

static inline uint
ax03_px_uv(uint v)
{
   return ((v & 1023u) << 6) | (((v >> 16) & 1023u) << 22);
}

/* Compact Morton index in the power-of-two metadata grid: x then y bits.
 * 11 bits covers up to 2048 tiles per axis (32768 px UV / 65536 px Y).
 */
static inline uint
ax_meta_index(uint tx, uint ty, uint meta_cols, uint meta_rows)
{
   uint mi = 0, sh = 0;
   for (uint b = 0; b < 11u; b++) {
      if ((1u << b) < meta_cols) {
         mi |= ((tx >> b) & 1u) << sh;
         sh++;
      }
      if ((1u << b) < meta_rows) {
         mi |= ((ty >> b) & 1u) << sh;
         sh++;
      }
   }
   return mi;
}

static inline uint
ax_meta_byte(global const uint *meta, uint first_word, uint j)
{
   return (meta[first_word + (j >> 2)] >> ((j & 3u) * 8u)) & 0xffu;
}

/*
 * Subgroup-convergent front end. Must be called by all 32 lanes in the
 * workgroup before any divergent return.
 *
 * Uses O(1) sub_group_scan_exclusive_add across the 32 lanes of a Y tile (or
 * segmented across the four 8-lane UV tiles in a 32-lane subgroup) to compute
 * each sub-block's payload byte range [start_B, end_B) with zero loops and
 * zero shared memory.
 */
static inline bool
ax_setup_range(uint *meta_out, uint *x0_out, uint *y0_out, uint *start_B_out,
               uint *end_B_out, uint gid, bool uv, uint slot_B, uint mask,
               uint data_words, global const uint *meta, uint meta_words,
               uint cols, uint rows, uint meta_cols, uint meta_rows,
               uint out_w, uint out_h)
{
   const uint count = uv ? 8u : 32u;
   const uint tile_px = uv ? 16u : 32u;
   const uint per_row = tile_px / 8u;
   const uint lid = get_sub_group_local_id();

   uint tile = uv ? (gid >> 3) : get_group_id(0);
   uint k = uv ? (lid & 7u) : lid;
   bool valid_tile = cols != 0 && tile < cols * rows;

   uint tx = valid_tile ? (tile % cols) : 0u;
   uint ty = valid_tile ? (tile / cols) : 0u;
   uint x0 = tx * tile_px + (k % per_row) * 8u;
   uint y0 = ty * tile_px + (k / per_row) * 4u;

   uint mi = valid_tile ? ax_meta_index(tx, ty, meta_cols, meta_rows) : 0u;
   uint words_per_tile = count >> 2;
   uint first_word = mi * words_per_tile;
   bool valid_meta = valid_tile && mi < (meta_words / words_per_tile) &&
                     first_word + words_per_tile <= meta_words;

   uint m = valid_meta ? ax_meta_byte(meta, first_word, k) : 0u;
   uint len_B = m == 0u ? 0u : (m & mask) + 1u;

   /* Convergent subgroup scan across all 32 lanes. Clipped edge sub-blocks
    * inside a valid tile still contribute len_B to later sub-blocks in the
    * same tile before returning false below.
    */
   uint offset_B = sub_group_scan_exclusive_add(len_B);
   /* Inactive tail lanes in a partial UV workgroup still run with len_B = 0. */
   if (uv) {
      uint b1 = sub_group_broadcast(offset_B, 8u);
      uint b2 = sub_group_broadcast(offset_B, 16u);
      uint b3 = sub_group_broadcast(offset_B, 24u);
      uint seg = lid >> 3;
      uint base = (seg == 0u) ? 0u : (seg == 1u) ? b1 : (seg == 2u) ? b2 : b3;
      offset_B -= base;
   }

   if (!valid_meta || x0 >= out_w || y0 >= out_h)
      return false;

   uint slot_word = tile * (slot_B >> 2);
   uint start_B = (slot_word << 2) + min(offset_B, slot_B);
   uint end_B = min(min(slot_word + (slot_B >> 2), data_words) << 2,
                    start_B + len_B);

   *meta_out = m;
   *x0_out = x0;
   *y0_out = y0;
   *start_B_out = start_B;
   *end_B_out = end_B;
   return true;
}

/* Vectorized row store helpers.
 * Shadow BOs are page-aligned and ail_initialize_linear() aligns linear row
 * strides to at least 16 bytes; x0 is always a multiple of 8 elements, so
 * interior stores are naturally aligned for 8B/16B/32B vector writes.
 */

static inline void
ax_store_8B(global uchar *row, uint x0, uint out_w, uint2 v)
{
   if (x0 + 8u <= out_w) {
      *(global uint2 *)(row + x0) = v;
   } else {
      uint p[2] = {v.x, v.y};
      for (uint i = 0; i < 8u; i++) {
         if (x0 + i < out_w)
            row[x0 + i] = (uchar)((p[i >> 2] >> ((i & 3u) * 8u)) & 0xffu);
      }
   }
}

static inline void
ax_store_16B(global uchar *row, uint x0, uint out_w, uint4 v)
{
   if (x0 + 8u <= out_w) {
      *(global uint4 *)(row + x0 * 2u) = v;
   } else {
      uint p[4] = {v.x, v.y, v.z, v.w};
      global ushort *h = (global ushort *)row;
      for (uint i = 0; i < 8u; i++) {
         if (x0 + i < out_w)
            h[x0 + i] = (ushort)((p[i >> 1] >> ((i & 1u) * 16u)) & 0xffffu);
      }
   }
}

static inline void
ax_store_32B(global uchar *row, uint x0, uint out_w, uint4 lo, uint4 hi)
{
   if (x0 + 8u <= out_w) {
      global uint4 *w = (global uint4 *)(row + x0 * 4u);
      w[0] = lo;
      w[1] = hi;
   } else {
      uint p[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
      global ushort *h = (global ushort *)row;
      for (uint i = 0; i < 8u; i++) {
         if (x0 + i < out_w) {
            h[2u * (x0 + i) + 0u] = (ushort)(p[i] & 0xffffu);
            h[2u * (x0 + i) + 1u] = (ushort)(p[i] >> 16);
         }
      }
   }
}

static inline void
ax_fill_8B(global uchar *dst, uint dst_stride_B, uint x0, uint y0, uint out_w,
           uint out_h, uint2 v)
{
   for (uint r = 0; r < 4u && y0 + r < out_h; r++)
      ax_store_8B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w, v);
}

static inline void
ax_fill_16B(global uchar *dst, uint dst_stride_B, uint x0, uint y0, uint out_w,
            uint out_h, uint4 v)
{
   for (uint r = 0; r < 4u && y0 + r < out_h; r++)
      ax_store_16B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w, v);
}

static inline void
ax_fill_32B(global uchar *dst, uint dst_stride_B, uint x0, uint y0, uint out_w,
            uint out_h, uint4 v)
{
   for (uint r = 0; r < 4u && y0 + r < out_h; r++)
      ax_store_32B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w, v, v);
}

/* ---------------- AX03 (10-bit -> linear P010) ---------------- */

static void
ax03_decode_y(uint gid, global const uint *data, uint data_words,
              global const uint *meta, uint meta_words, global uchar *dst,
              uint dst_stride_B, uint cols, uint rows, uint meta_cols,
              uint meta_rows, uint out_w, uint out_h)
{
   uint m, x0, y0, start_B, end_B;
   if (!ax_setup_range(&m, &x0, &y0, &start_B, &end_B, gid, false, 1280u, 0x3fu,
                       data_words, meta, meta_words, cols, rows, meta_cols,
                       meta_rows, out_w, out_h))
      return;


   /* Fast path: zero (m == 0) or constant (m == 1) block without s[32]. */
   if (m <= 1u || end_B == 0u) {
      uint fill = 0u;
      if (m == 1u && end_B != 0u) {
         struct ax_reader rd;
         ax_rinit(&rd, data, start_B, end_B);
         uint v = ax03_px((short)ax_rget(&rd, 10u));
         fill = v | (v << 16);
      }
      ax_fill_16B(dst, dst_stride_B, x0, y0, out_w, out_h, (uint4)(fill));
      return;
   }

   struct ax_reader rd;
   ax_rinit(&rd, data, start_B, end_B);

   short s[32];
   if (m == 39u) {
      for (uint e = 0; e < 32u; e++)
         s[e] = (short)ax_rget(&rd, 10u);
   } else {
      uint mapped = ax_rget(&rd, 1u);
      uint biased = ax_rget(&rd, 1u);
      uint W = ax_rget(&rd, 4u) + 1u;
      short anchor = (short)ax_rget(&rd, 10u);
      uint M = mapped ? ax_rget(&rd, 8u) : 0u;
      int B = biased ? ax_sget(&rd, W) : 0;
      struct ax_group gr = ax_group_init(0u, M, W, B, false);
      s[0] = 0;
      for (uint j = 0; j < 31u; j++) {
         uint idx = j + 1u;
         if ((idx & 7u) == 0u)
            gr = ax_group_init(idx >> 3, M, W, B, false);
         s[idx] = (short)ax_sget_g(&rd, gr);
      }
      if (m & 64u)
         ax_tree(s, anchor);
      else
         ax_mode0(s, anchor);
   }

   for (uint r = 0; r < 4u && y0 + r < out_h; r++) {
      uint4 v4 = (uint4)(
         ax03_px(s[ax_elem(0u, r)]) | (ax03_px(s[ax_elem(1u, r)]) << 16),
         ax03_px(s[ax_elem(2u, r)]) | (ax03_px(s[ax_elem(3u, r)]) << 16),
         ax03_px(s[ax_elem(4u, r)]) | (ax03_px(s[ax_elem(5u, r)]) << 16),
         ax03_px(s[ax_elem(6u, r)]) | (ax03_px(s[ax_elem(7u, r)]) << 16));
      ax_store_16B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w, v4);
   }
}

static void
ax03_decode_uv(uint gid, global const uint *data, uint data_words,
               global const uint *meta, uint meta_words, global uchar *dst,
               uint dst_stride_B, uint cols, uint rows, uint meta_cols,
               uint meta_rows, uint out_w, uint out_h)
{
   uint m, x0, y0, start_B, end_B;
   if (!ax_setup_range(&m, &x0, &y0, &start_B, &end_B, gid, true, 640u, 0x7fu,
                       data_words, meta, meta_words, cols, rows, meta_cols,
                       meta_rows, out_w, out_h))
      return;


   /* Fast path: zero (m == 0) or constant (m == 2) block without cb/cr[32]. */
   if (m == 0u || m == 2u || end_B == 0u) {
      uint fill = 0u;
      if (m == 2u && end_B != 0u) {
         struct ax_reader rd;
         ax_rinit(&rd, data, start_B, end_B);
         short a = (short)ax_rget(&rd, 10u);
         short c = (short)ax_rget(&rd, 10u);
         fill = ax03_px(a) | (ax03_px(c) << 16);
      }
      ax_fill_32B(dst, dst_stride_B, x0, y0, out_w, out_h, (uint4)(fill));
      return;
   }

   struct ax_reader rd;
   ax_rinit(&rd, data, start_B, end_B);

   uint uv[32];
   if (m == 79u) {
      for (uint e = 0; e < 32u; e++) {
         uint b = ax_rget(&rd, 10u);
         uint r = ax_rget(&rd, 10u);
         uv[e] = b | (r << 16);
      }
   } else {
      uint fb = ax_rget(&rd, 5u), fr = ax_rget(&rd, 5u);
      uint Wb = ax_rget(&rd, 4u) + 1u, Wr = ax_rget(&rd, 4u) + 1u;
      uint ab = ax_rget(&rd, 10u), ar = ax_rget(&rd, 10u);
      uint Mb = (fb & 4u) ? ax_rget(&rd, 8u) : 0u;
      uint Mr = (fr & 4u) ? ax_rget(&rd, 8u) : 0u;
      int Bb = (fb & 8u) ? ax_sget(&rd, Wb) : 0;
      int Br = (fr & 8u) ? ax_sget(&rd, Wr) : 0;
      bool zb = (fb & 2u) != 0u;
      bool zr = (fr & 2u) != 0u;
      struct ax_group gb = ax_group_init(0u, Mb, Wb, Bb, zb);
      struct ax_group gr = ax_group_init(0u, Mr, Wr, Br, zr);
      uv[0] = 0u;
      for (uint j = 0; j < 31u; j++) {
         uint idx = j + 1u;
         if ((idx & 7u) == 0u) {
            uint g = idx >> 3;
            gb = ax_group_init(g, Mb, Wb, Bb, zb);
            gr = ax_group_init(g, Mr, Wr, Br, zr);
         }
         uint b = (uint)ax_sget_g(&rd, gb) & 0xffffu;
         uint r = (uint)ax_sget_g(&rd, gr) & 0xffffu;
         uv[idx] = b | (r << 16);
      }
      if (fb & 1u)
         ax_tree_u16_lo(uv, ab);
      else
         ax_mode0_u16_lo(uv, ab);
      if (fr & 1u)
         ax_tree_u16_hi(uv, ar);
      else
         ax_mode0_u16_hi(uv, ar);
   }

   for (uint r = 0; r < 4u && y0 + r < out_h; r++) {
      uint4 lo = (uint4)(
         ax03_px_uv(uv[ax_elem(0u, r)]),
         ax03_px_uv(uv[ax_elem(1u, r)]),
         ax03_px_uv(uv[ax_elem(2u, r)]),
         ax03_px_uv(uv[ax_elem(3u, r)]));
      uint4 hi = (uint4)(
         ax03_px_uv(uv[ax_elem(4u, r)]),
         ax03_px_uv(uv[ax_elem(5u, r)]),
         ax03_px_uv(uv[ax_elem(6u, r)]),
         ax03_px_uv(uv[ax_elem(7u, r)]));
      ax_store_32B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w, lo, hi);
   }
}

/* ---------------- AX12 (8-bit -> linear NV12) ---------------- */

static void
ax12_decode_y(uint gid, global const uint *data, uint data_words,
              global const uint *meta, uint meta_words, global uchar *dst,
              uint dst_stride_B, uint cols, uint rows, uint meta_cols,
              uint meta_rows, uint out_w, uint out_h)
{
   uint m, x0, y0, start_B, end_B;
   if (!ax_setup_range(&m, &x0, &y0, &start_B, &end_B, gid, false, 1024u, 0x1fu,
                       data_words, meta, meta_words, cols, rows, meta_cols,
                       meta_rows, out_w, out_h))
      return;

   uint len_m1 = m & 0x1fu;

   /* Fast path: zero (m == 0) or constant (L == 1, i.e. (m & 0x1f) == 0). */
   if (len_m1 == 0u || end_B == 0u) {
      uint a = (m != 0u && end_B != 0u) ? ax_read_u8(data, start_B, end_B) : 0u;
      ax_fill_8B(dst, dst_stride_B, x0, y0, out_w, out_h,
                 (uint2)(a * 0x01010101u));
      return;
   }

   /* Fast path: raw uncompressed block (32 byte-aligned 8-bit samples). */
   if (len_m1 == 31u) {
      uint tail = end_B & 3u;
      uint last_w = (end_B - 1u) >> 2;
      uint last_mask = tail ? ((1u << (tail * 8u)) - 1u) : 0xffffffffu;
      uint base_w = start_B >> 2;
      uint sh = (start_B & 3u) * 8u;
      uint prev = ax_word_fast(data, base_w, last_w, last_mask);
      uint w[8];
      for (uint i = 0; i < 8u; i++) {
         uint next = ax_word_fast(data, base_w + i + 1u, last_w, last_mask);
         w[i] = sh ? ((prev >> sh) | (next << (32u - sh))) : prev;
         prev = next;
      }
      uint2 rows[4] = {
         (uint2)((w[0] & 0xffffu) | (w[1] << 16),
                 (w[4] & 0xffffu) | (w[5] << 16)),
         (uint2)((w[0] >> 16) | (w[1] & 0xffff0000u),
                 (w[4] >> 16) | (w[5] & 0xffff0000u)),
         (uint2)((w[2] & 0xffffu) | (w[3] << 16),
                 (w[6] & 0xffffu) | (w[7] << 16)),
         (uint2)((w[2] >> 16) | (w[3] & 0xffff0000u),
                 (w[6] >> 16) | (w[7] & 0xffff0000u)),
      };
      for (uint r = 0; r < 4u && y0 + r < out_h; r++)
         ax_store_8B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w, rows[r]);
      return;
   }

   struct ax_reader rd;
   ax_rinit(&rd, data, start_B, end_B);

   uchar s[32];
   uint biased = ax_rget(&rd, 1u);
   uint W = ax_rget(&rd, 3u) + 1u;
   uchar anchor = (uchar)ax_rget(&rd, 8u);
   uint M = (m & 0x80u) ? ax_rget(&rd, 8u) : 0u;
   int B = biased ? ax_sget(&rd, W) : 0;
   struct ax_group gr = ax_group_init(0u, M, W, B, false);
   s[0] = 0;
   for (uint j = 0; j < 31u; j++) {
      uint idx = j + 1u;
      if ((idx & 7u) == 0u)
         gr = ax_group_init(idx >> 3, M, W, B, false);
      s[idx] = (uchar)ax_sget_g(&rd, gr);
   }
   if (m & 0x20u)
      ax_tree_u8(s, anchor);
   else
      ax_mode0_u8(s, anchor);

   for (uint r = 0; r < 4u && y0 + r < out_h; r++) {
      uint p0 = (uint)s[ax_elem(0u, r)] |
                ((uint)s[ax_elem(1u, r)] << 8) |
                ((uint)s[ax_elem(2u, r)] << 16) |
                ((uint)s[ax_elem(3u, r)] << 24);
      uint p1 = (uint)s[ax_elem(4u, r)] |
                ((uint)s[ax_elem(5u, r)] << 8) |
                ((uint)s[ax_elem(6u, r)] << 16) |
                ((uint)s[ax_elem(7u, r)] << 24);
      ax_store_8B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w,
                  (uint2)(p0, p1));
   }
}

static void
ax12_decode_uv(uint gid, global const uint *data, uint data_words,
               global const uint *meta, uint meta_words, global uchar *dst,
               uint dst_stride_B, uint cols, uint rows, uint meta_cols,
               uint meta_rows, uint out_w, uint out_h)
{
   uint m, x0, y0, start_B, end_B;
   if (!ax_setup_range(&m, &x0, &y0, &start_B, &end_B, gid, true, 512u, 0x3fu,
                       data_words, meta, meta_words, cols, rows, meta_cols,
                       meta_rows, out_w, out_h))
      return;

   uint len_m1 = m & 0x3fu;

   /* Fast path: zero (m == 0) or constant (L == 2, i.e. (m & 0x3f) == 1). */
   if (m == 0u || len_m1 == 1u || end_B == 0u) {
      uint fill = 0u;
      if (m != 0u && end_B != 0u) {
         uint a = ax_read_u8(data, start_B, end_B);
         uint c = ax_read_u8(data, start_B + 1u, end_B);
         uint pair = a | (c << 8);
         fill = pair | (pair << 16);
      }
      ax_fill_16B(dst, dst_stride_B, x0, y0, out_w, out_h, (uint4)(fill));
      return;
   }

   /* Fast path: raw uncompressed block (32 byte-aligned Cb/Cr pairs). */
   if (len_m1 == 63u) {
      uint tail = end_B & 3u;
      uint last_w = (end_B - 1u) >> 2;
      uint last_mask = tail ? ((1u << (tail * 8u)) - 1u) : 0xffffffffu;
      uint base_w = start_B >> 2;
      uint sh = (start_B & 3u) * 8u;
      uint prev = ax_word_fast(data, base_w, last_w, last_mask);
      uint w[16];
      for (uint i = 0; i < 16u; i++) {
         uint next = ax_word_fast(data, base_w + i + 1u, last_w, last_mask);
         w[i] = sh ? ((prev >> sh) | (next << (32u - sh))) : prev;
         prev = next;
      }
      uint4 rows[4] = {
         (uint4)(w[0], w[2], w[8], w[10]),
         (uint4)(w[1], w[3], w[9], w[11]),
         (uint4)(w[4], w[6], w[12], w[14]),
         (uint4)(w[5], w[7], w[13], w[15]),
      };
      for (uint r = 0; r < 4u && y0 + r < out_h; r++)
         ax_store_16B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w, rows[r]);
      return;
   }

   struct ax_reader rd;
   ax_rinit(&rd, data, start_B, end_B);

   ushort uv[32];
   uint h = ax_rget(&rd, 8u);
   uint Wb = ax_rget(&rd, 3u) + 1u;
   uint Wr = ax_rget(&rd, 3u) + 1u;
   uint ab = ax_rget(&rd, 8u);
   uint ar = ax_rget(&rd, 8u);
   uint Mb = (h & 0x01u) ? ax_rget(&rd, 8u) : 0u;
   uint Mr = (h & 0x20u) ? ax_rget(&rd, 8u) : 0u;
   int Bb = (h & 0x02u) ? ax_sget(&rd, Wb) : 0;
   int Br = (h & 0x40u) ? ax_sget(&rd, Wr) : 0;
   bool zb = (h & 0x04u) || (m & 0x80u);
   bool zr = (h & 0x10u) != 0u;
   struct ax_group gb = ax_group_init(0u, Mb, Wb, Bb, zb);
   struct ax_group gr = ax_group_init(0u, Mr, Wr, Br, zr);
   uv[0] = 0;
   for (uint j = 0; j < 31u; j++) {
      uint idx = j + 1u;
      if ((idx & 7u) == 0u) {
         uint g = idx >> 3;
         gb = ax_group_init(g, Mb, Wb, Bb, zb);
         gr = ax_group_init(g, Mr, Wr, Br, zr);
      }
      uint b = (uint)ax_sget_g(&rd, gb) & 0xffu;
      uint r = (uint)ax_sget_g(&rd, gr) & 0xffu;
      uv[idx] = (ushort)(b | (r << 8));
   }
   if (m & 0x40u)
      ax_tree_uv_lo(uv, ab);
   else
      ax_mode0_uv_lo(uv, ab);
   if (h & 0x08u)
      ax_tree_uv_hi(uv, ar);
   else
      ax_mode0_uv_hi(uv, ar);

   for (uint r = 0; r < 4u && y0 + r < out_h; r++) {
      uint4 v4 = (uint4)(
         (uint)uv[ax_elem(0u, r)] | ((uint)uv[ax_elem(1u, r)] << 16),
         (uint)uv[ax_elem(2u, r)] | ((uint)uv[ax_elem(3u, r)] << 16),
         (uint)uv[ax_elem(4u, r)] | ((uint)uv[ax_elem(5u, r)] << 16),
         (uint)uv[ax_elem(6u, r)] | ((uint)uv[ax_elem(7u, r)] << 16));
      ax_store_16B(dst + (size_t)(y0 + r) * dst_stride_B, x0, out_w, v4);
   }
}

/*
 * Grid: cols * rows * 32 work-items for Y, cols * rows * 8 for UV.
 * data/data_words: plane payload region (cols * rows slots), meta/meta_words:
 * plane metadata region, both clamped by the caller to the bound memory.
 */
KERNEL(32)
libagx_ax03_decode_y(global const uint *data, global const uint *meta,
                     global uchar *dst, uint data_words, uint meta_words,
                     uint dst_stride_B, uint cols, uint rows, uint meta_cols,
                     uint meta_rows, uint out_w, uint out_h)
{
   ax03_decode_y(cl_global_id.x, data, data_words, meta, meta_words, dst,
                 dst_stride_B, cols, rows, meta_cols, meta_rows, out_w, out_h);
}

KERNEL(32)
libagx_ax03_decode_uv(global const uint *data, global const uint *meta,
                      global uchar *dst, uint data_words, uint meta_words,
                      uint dst_stride_B, uint cols, uint rows, uint meta_cols,
                      uint meta_rows, uint out_w, uint out_h)
{
   ax03_decode_uv(cl_global_id.x, data, data_words, meta, meta_words, dst,
                  dst_stride_B, cols, rows, meta_cols, meta_rows, out_w, out_h);
}

KERNEL(32)
libagx_ax12_decode_y(global const uint *data, global const uint *meta,
                     global uchar *dst, uint data_words, uint meta_words,
                     uint dst_stride_B, uint cols, uint rows, uint meta_cols,
                     uint meta_rows, uint out_w, uint out_h)
{
   ax12_decode_y(cl_global_id.x, data, data_words, meta, meta_words, dst,
                 dst_stride_B, cols, rows, meta_cols, meta_rows, out_w, out_h);
}

KERNEL(32)
libagx_ax12_decode_uv(global const uint *data, global const uint *meta,
                      global uchar *dst, uint data_words, uint meta_words,
                      uint dst_stride_B, uint cols, uint rows, uint meta_cols,
                      uint meta_rows, uint out_w, uint out_h)
{
   ax12_decode_uv(cl_global_id.x, data, data_words, meta, meta_words, dst,
                  dst_stride_B, cols, rows, meta_cols, meta_rows, out_w, out_h);
}
