/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Decoders for AGX import records. They read untrusted bytes, field by
 * field (never by struct copy), and return false for anything they do not
 * fully understand. Nothing here touches a device, so host tests run them
 * directly.
 */
#include "hk_agx_import.h"

#include <string.h>

#include "aurora/lib/agx_chip.h"
#include "util/bitscan.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "vulkan/util/vk_format.h"

struct reader {
   const uint8_t *p;
   size_t left;
};

static const uint8_t *
take(struct reader *r, size_t n)
{
   if (n > r->left)
      return NULL;
   const uint8_t *p = r->p;
   r->p += n;
   r->left -= n;
   return p;
}

static uint16_t
u16(const uint8_t *p)
{
   return p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t
u32(const uint8_t *p)
{
   return u16(p) | ((uint32_t)u16(p + 2) << 16);
}

static uint64_t
u64(const uint8_t *p)
{
   return u32(p) | ((uint64_t)u32(p + 4) << 32);
}

static const char section_tags[HK_AGX_IMPORT_SECTIONS][4] = {
   [HK_AGX_IMPORT_CODE] = {'C', 'O', 'D', 'E'},
   [HK_AGX_IMPORT_BLOB] = {'B', 'L', 'O', 'B'},
};

/* "AGXIMPRT", u32 version, u32 stage (vertex or fragment), u32 count, then
 * count sections of {char tag[4], u32 size, size bytes, zero padding to 4
 * bytes}: each section exactly once. */
bool
hk_agx_import_parse_record(const void *data, size_t size,
                           struct hk_agx_import_record *out)
{
   struct reader r = {data, data ? size : 0};
   const uint8_t *h = take(&r, 20);
   memset(out, 0, sizeof(*out));
   if (!h || memcmp(h, HK_AGX_IMPORT_MAGIC, 8) ||
       u32(h + 8) != HK_AGX_IMPORT_RECORD_VERSION)
      return false;
   out->stage = u32(h + 12);
   const uint32_t count = u32(h + 16);
   if ((out->stage != VK_SHADER_STAGE_VERTEX_BIT &&
        out->stage != VK_SHADER_STAGE_FRAGMENT_BIT) ||
       count != HK_AGX_IMPORT_SECTIONS)
      return false;

   for (uint32_t i = 0; i < count; i++) {
      const uint8_t *s = take(&r, 8);
      if (!s)
         return false;
      const uint32_t n = u32(s + 4);
      unsigned id = 0;
      while (id < HK_AGX_IMPORT_SECTIONS && memcmp(s, section_tags[id], 4))
         id++;
      const uint8_t *body = take(&r, n);
      const uint8_t *pad = take(&r, (4 - (n & 3)) & 3);
      static const uint8_t zero[3];
      if (id == HK_AGX_IMPORT_SECTIONS || out->sections[id].data || !body ||
          !pad || memcmp(pad, zero, r.p - pad))
         return false;
      out->sections[id] = (struct hk_agx_import_bytes){body, n};
   }
   return !r.left;
}

bool
hk_agx_import_parse_blob(const struct hk_agx_import_bytes *blob,
                         struct hk_agx_import_blob *out)
{
   struct reader r = {blob->data, blob->size};
   const uint8_t *h = take(&r, 8);
   const uint8_t *recipe = h ? take(&r, u32(h + 4)) : NULL;
   if (!recipe || !r.left)
      return false;
   memcpy(out->chip, h, 4);
   out->recipe = (struct hk_agx_import_bytes){recipe, u32(h + 4)};
   out->link = (struct hk_agx_import_bytes){r.p, r.left};
   return true;
}

/* Uniform ranges are dword aligned and never overlap. */
static bool
reserve(bool used[HK_AGX_IMPORT_UNIFORMS], unsigned limit, unsigned start,
        unsigned count)
{
   if (!count || ((start | count) & 1) || start + count > limit)
      return false;
   for (unsigned i = start; i < start + count; i++) {
      if (used[i])
         return false;
      used[i] = true;
   }
   return true;
}

/* A pointer-table word's source. validate_recipe() checks pushed buffers
 * against the recipe's count. */
static bool
pointer_ok(unsigned b, unsigned buffers, bool vertex, unsigned textures,
           unsigned samplers)
{
   return b == HK_AGX_IMPORT_SRC_UNUSED ||
          (b >= HK_AGX_IMPORT_SRC_BUFFER && b < HK_AGX_IMPORT_SRC_BUFFER + buffers) ||
          (b >= HK_AGX_IMPORT_SRC_PUSHED && b < HK_AGX_IMPORT_SRC_END) ||
          (vertex && b == HK_AGX_IMPORT_SRC_DRAW_PARAMS) ||
          (textures && b == HK_AGX_IMPORT_SRC_TEXTURES) ||
          (samplers && b == HK_AGX_IMPORT_SRC_SAMPLERS);
}

/* One literal byte per 32-bit word: binding byte - 1, or 0 for zero. */
static bool
word_bytes(struct reader *r, struct hk_agx_import_load *op, unsigned buffers)
{
   const unsigned n = op->count / 2;
   if (op->offset || !(op->data = take(r, n)))
      return false;
   for (unsigned k = 0; k < n; k++) {
      if (op->data[k] > buffers)
         return false;
   }
   return true;
}

static bool
decode_load(struct reader *r, struct hk_agx_import_load *op, unsigned buffers,
            bool vertex)
{
   switch (op->source) {
   case HK_AGX_IMPORT_SRC_LITERAL:
      return !op->offset && (op->data = take(r, 2 * op->count));
   case HK_AGX_IMPORT_SRC_ATTRIBUTE_STRIDE:
      return vertex && word_bytes(r, op, buffers);
   case HK_AGX_IMPORT_SRC_VERTEX_COUNT:
      /* One word per VERTEX attribute (validate_vertex()). */
      return vertex && !op->offset;
   case HK_AGX_IMPORT_SRC_DRAW_PARAMS:
      return vertex && !op->offset && op->count == 2;
   case HK_AGX_IMPORT_SRC_BLEND_CONSTANT:
      return !vertex && !op->offset && op->count == 8;
   default:
      return op->source >= HK_AGX_IMPORT_SRC_BUFFER &&
             op->source < HK_AGX_IMPORT_SRC_BUFFER + buffers && !(op->offset & 3);
   }
}

/* Stage header: digest[32], u32 size, entry, pre_size, scratch,
 * pre_scratch, u16 gprs, staging, pre_gprs, pre_staging, uniforms, u64
 * live, u32 textures, samplers, u16 ptr_base, u8 ptr_count, load_count;
 * then the pointer sources and the loads {u16 start, u16 count, u8 source,
 * u32 offset, inline data}. Scratch sizes are bounded where they are
 * allocated: agx_scratch_alloc() refuses one past its limit, which fails
 * the draw. */
static bool
decode_stage(struct reader *r, struct hk_agx_import_stage *s, unsigned buffers,
             unsigned first, bool vertex)
{
   const uint8_t *p = take(r, 82);
   if (!p)
      return false;
   memcpy(s->digest, p, 32);
   s->size = u32(p + 32);
   s->entry = u32(p + 36);
   s->pre_size = u32(p + 40);
   s->scratch = u32(p + 44);
   s->pre_scratch = u32(p + 48);
   s->gprs = u16(p + 52);
   s->staging = u16(p + 54);
   s->pre_gprs = u16(p + 56);
   s->pre_staging = u16(p + 58);
   s->uniforms = u16(p + 60);
   s->live[0] = u64(p + 62);
   s->textures = u32(p + 70);
   s->samplers = u32(p + 74);
   s->first = first;
   s->ptr_base = u16(p + 78);
   s->ptr_count = p[80];
   s->load_count = p[81];

   const unsigned nt = util_bitcount(s->textures);
   const unsigned ns = util_bitcount(s->samplers);
   if (s->entry >= s->size || s->pre_size > s->entry ||
       ((s->size | s->entry | s->pre_size | s->uniforms) & 1) ||
       !!s->entry != !!s->pre_size || (s->live[0] && !s->pre_size) ||
       !s->gprs || s->gprs > HK_AGX_IMPORT_MAX_GPRS ||
       s->pre_gprs > HK_AGX_IMPORT_MAX_GPRS || (s->pre_size && !s->pre_gprs) ||
       s->uniforms > HK_AGX_IMPORT_UNIFORMS ||
       first + nt + ns > HK_AGX_IMPORT_MAX_RESOURCES ||
       s->ptr_count > HK_AGX_IMPORT_MAX_POINTERS ||
       s->load_count > HK_AGX_IMPORT_MAX_LOADS || (!s->ptr_count && s->ptr_base))
      return false;

   bool used[HK_AGX_IMPORT_UNIFORMS] = {0};
   if (s->ptr_count) {
      p = take(r, s->ptr_count);
      if (!p || !reserve(used, s->uniforms, s->ptr_base, 4 * s->ptr_count))
         return false;
      for (unsigned i = 0; i < s->ptr_count; i++) {
         s->pointers[i] = p[i];
         if (!pointer_ok(p[i], buffers, vertex, nt, ns))
            return false;
      }
   }
   for (unsigned i = 0; i < s->load_count; i++) {
      struct hk_agx_import_load *op = &s->loads[i];
      if (!(p = take(r, 9)))
         return false;
      *op = (struct hk_agx_import_load){u16(p), u16(p + 2), p[4], u32(p + 5)};
      if (!reserve(used, s->uniforms, op->start, op->count) ||
          !decode_load(r, op, buffers, vertex))
         return false;
   }
   for (unsigned i = 0; i < 64; i++) {
      if (((s->live[0] >> i) & 1) && !used[i])
         return false;
   }
   return true;
}

/* Whether a uniform half lies in a range the stage binds. */
static bool
stage_binds(const struct hk_agx_import_stage *s, unsigned half)
{
   if (s->ptr_count && half >= s->ptr_base && half < s->ptr_base + 4u * s->ptr_count)
      return true;
   for (unsigned i = 0; i < s->load_count; i++) {
      if (half >= s->loads[i].start && half < s->loads[i].start + s->loads[i].count)
         return true;
   }
   return false;
}

/* CORE: u8 buffers, 1 when a fragment stage follows, then the stages. */
static bool
decode_core(struct hk_agx_import_recipe *out, const uint8_t *p, size_t n)
{
   if (n < 2 || p[0] > HK_AGX_IMPORT_MAX_BUFFERS || p[1] > 1)
      return false;
   out->buffers = p[0];
   out->fragment = p[1];
   struct reader r = {p + 2, n - 2};
   const struct hk_agx_import_stage *vs = &out->stages[0];
   if (!decode_stage(&r, &out->stages[0], out->buffers, 0, true))
      return false;
   const unsigned first = util_bitcount(vs->textures) + util_bitcount(vs->samplers);
   return (!out->fragment ||
           decode_stage(&r, &out->stages[1], out->buffers, first, false)) &&
          !r.left;
}

/* PREAMBLE: per stage, seven u64 words of constant program inputs from half
 * 64 on. Each input is bound and its stage has a constant program. */
static bool
decode_preamble(struct hk_agx_import_recipe *out, const uint8_t *p, size_t n)
{
   if (n != 2 * 8 * (HK_AGX_IMPORT_LIVE_WORDS - 1))
      return false;
   bool any = false;
   for (unsigned s = 0; s < 2; s++) {
      struct hk_agx_import_stage *st = &out->stages[s];
      for (unsigned w = 1; w < HK_AGX_IMPORT_LIVE_WORDS; w++) {
         const uint64_t bits = st->live[w] = u64(p);
         p += 8;
         any |= bits != 0;
         u_foreach_bit64(i, bits) {
            const unsigned half = 64 * w + i;
            if (!st->pre_size || half >= st->uniforms || !stage_binds(st, half))
               return false;
         }
      }
   }
   return any;
}

/* BUFFERS: u8 count of buffers past the vertex bindings. */
static bool
decode_buffers(struct hk_agx_import_recipe *out, const uint8_t *p, size_t n)
{
   if (n != 1 || !p[0] || p[0] > HK_AGX_IMPORT_MAX_PUSHED)
      return false;
   out->pushed = p[0];
   return true;
}

/* A format a pass can render colour to: not depth or stencil, compressed,
 * subsampled, YUV, multi-planar or scaled. */
static bool
colour_format(enum pipe_format f)
{
   return f != PIPE_FORMAT_NONE && !util_format_is_depth_or_stencil(f) &&
          !util_format_is_compressed(f) && !util_format_is_subsampled_422(f) &&
          !util_format_is_yuv(f) && util_format_get_num_planes(f) == 1 &&
          !util_format_is_scaled(f);
}

/* TARGETS, which a fragment stage needs to write colour: u8 count, then per
 * slot u32 VkFormat (0: none, with no mask or tile slot), u8 mask, u16 tile
 * offset, u8 tile size (0: no tile slot, at offset 0). */
static bool
decode_targets(struct hk_agx_import_recipe *out, const uint8_t *p, size_t n)
{
   if (!n || !p[0] || p[0] > HK_AGX_IMPORT_MAX_RTS || n != 1 + 8u * p[0])
      return false;
   out->rt_count = p[0];
   for (unsigned i = 0; i < out->rt_count; i++) {
      const uint8_t *e = p + 1 + 8 * i;
      const VkFormat vk = u32(e);
      const enum pipe_format f = vk_format_to_pipe_format(vk);
      if (e[4] > 15 || (vk ? !colour_format(f) || (!e[7] && u16(e + 5))
                           : e[4] || u16(e + 5) || e[7]))
         return false;
      out->formats[i] = f;
      out->masks[i] = e[4];
      out->tile_offsets[i] = u16(e + 5);
      out->tile_sizes[i] = e[7];
   }
   return true;
}

/* PIXEL, which a fragment stage needs: u8 samples, written colour slots,
 * kept pixel classes, u32 flags. */
static bool
decode_pixel(struct hk_agx_import_recipe *out, const uint8_t *p, size_t n)
{
   if (n != 7)
      return false;
   out->samples = p[0];
   out->written = p[1];
   out->keeps = p[2];
   out->flags = u32(p + 3);
   return true;
}

/* SAMPLING: per stage u32 masks of the textures the code reads as 1D, 1D
 * array and 2D array views; a texture is in at most one. */
static bool
decode_sampling(struct hk_agx_import_recipe *out, const uint8_t *p, size_t n)
{
   if (n != 24)
      return false;
   for (unsigned i = 0; i < 2; i++) {
      struct hk_agx_import_stage *s = &out->stages[i];
      s->one_d = u32(p + 12 * i);
      s->one_d_array = u32(p + 12 * i + 4);
      s->array = u32(p + 12 * i + 8);
      if (((uint64_t)(s->one_d | s->one_d_array | s->array) >>
           util_bitcount(s->textures)) ||
          (s->one_d & s->one_d_array) || (s->array & (s->one_d | s->one_d_array)))
         return false;
   }
   return true;
}

/* VERTEX: u8 robustness (enum agx_robustness_level), u8 count, then per
 * layout u8 binding, u32 stride (not 0), u8 VkVertexInputRate, u32 divisor
 * (1 per vertex), u8 attribute count (not 0) and a u16 extent (not 0) per
 * attribute; at most one layout per binding. */
static bool
decode_vertex(struct hk_agx_import_recipe *out, const uint8_t *p, size_t n)
{
   struct hk_agx_import_vertex *v = &out->vertex;
   struct reader r = {p, n};
   const uint8_t *h = take(&r, 2);
   uint32_t seen = 0;
   if (!h || h[0] > HK_AGX_IMPORT_MAX_ROBUSTNESS || h[1] > out->buffers)
      return false;
   v->robustness = h[0];
   v->count = h[1];
   for (unsigned k = 0; k < v->count; k++) {
      const uint8_t *l = take(&r, 11);
      if (!l)
         return false;
      v->bindings[k] = l[0];
      v->strides[k] = u32(l + 1);
      v->rates[k] = l[5];
      v->divisors[k] = u32(l + 6);
      v->first[k] = v->attribs;
      const uint8_t *e = l[10] <= HK_AGX_IMPORT_MAX_ATTRIBS - v->attribs
                            ? take(&r, 2 * l[10]) : NULL;
      if (!e || !l[10] || v->bindings[k] >= out->buffers || !v->strides[k] ||
          v->rates[k] > VK_VERTEX_INPUT_RATE_INSTANCE ||
          (v->rates[k] == VK_VERTEX_INPUT_RATE_VERTEX && v->divisors[k] != 1) ||
          (seen & BITFIELD_BIT(v->bindings[k])))
         return false;
      seen |= BITFIELD_BIT(v->bindings[k]);
      for (unsigned a = 0; a < l[10]; a++) {
         if (!(v->extents[v->attribs++] = u16(e + 2 * a)))
            return false;
      }
      v->ends[k] = v->attribs;
   }
   return !r.left;
}

/* The vertex binding a pointer or load source names, as a mask. */
static uint32_t
binding_bit(const struct hk_agx_import_recipe *r, unsigned source)
{
   const unsigned b = source - HK_AGX_IMPORT_SRC_BUFFER;
   return b < r->buffers ? BITFIELD_BIT(b) : 0;
}

/* A vertex count load holds one word per VERTEX attribute. Above
 * AGX_ROBUSTNESS_DISABLED, every binding the vertex stage's pointer table
 * names has a layout and a vertex count load bounds them, a layout at the
 * bound stride has that stride loaded, as the counts are computed with it,
 * and the fragment stage neither names nor loads a vertex binding: it has
 * no count to bound its reads by. The draw bounds the vertex stage's loads
 * from a binding to its range. */
static bool
validate_vertex(const struct hk_agx_import_recipe *r)
{
   bool count = false;
   uint32_t named[2] = {0}, loaded = 0, laid = 0, bound = 0, strided = 0;
   for (unsigned s = 0; s < 2; s++) {
      const struct hk_agx_import_stage *st = &r->stages[s];
      for (unsigned i = 0; i < st->ptr_count; i++)
         named[s] |= binding_bit(r, st->pointers[i]);
      for (unsigned i = 0; i < st->load_count; i++) {
         const struct hk_agx_import_load *op = &st->loads[i];
         if (op->source == HK_AGX_IMPORT_SRC_VERTEX_COUNT) {
            if (op->count != 2u * r->vertex.attribs)
               return false;
            count = true;
         }
         for (unsigned b = 0; op->source == HK_AGX_IMPORT_SRC_ATTRIBUTE_STRIDE &&
                              b < op->count / 2u; b++)
            strided |= op->data[b] ? BITFIELD_BIT(op->data[b] - 1) : 0;
         loaded |= s ? binding_bit(r, op->source) : 0;
      }
   }
   for (unsigned k = 0; k < r->vertex.count; k++) {
      laid |= BITFIELD_BIT(r->vertex.bindings[k]);
      if (r->vertex.strides[k] == HK_AGX_IMPORT_BOUND_STRIDE)
         bound |= BITFIELD_BIT(r->vertex.bindings[k]);
   }
   return !r->vertex.robustness ||
          (!named[1] && !loaded && !(named[0] & ~laid) && (!named[0] || count) &&
           !(bound & ~strided));
}

static bool
validate_recipe(const struct hk_agx_import_recipe *r)
{
   const uint32_t flags = r->flags;
   unsigned masked = 0, end = 0;
   for (unsigned i = 0; i < r->rt_count; i++) {
      masked |= (r->masks[i] ? 1u : 0u) << i;
      /* Tile slots in attachment order inside one sample. */
      if (r->tile_sizes[i]) {
         if (r->tile_offsets[i] < end ||
             r->tile_offsets[i] + r->tile_sizes[i] > AGX_G17P_MAX_BYTES_PER_SAMPLE)
            return false;
         end = r->tile_offsets[i] + r->tile_sizes[i];
      }
   }
   for (unsigned s = 0; s < 2; s++) {
      for (unsigned i = 0; i < r->stages[s].ptr_count; i++) {
         const unsigned b = r->stages[s].pointers[i];
         if (b >= HK_AGX_IMPORT_SRC_PUSHED + r->pushed && b < HK_AGX_IMPORT_SRC_END)
            return false;
      }
   }
   if ((r->written & ~masked) || r->fragment != !!r->stages[1].size ||
       hk_agx_import_pushed_offset(r, r->pushed) > HK_AGX_IMPORT_PUSH_SIZE ||
       (r->keeps & ~(HK_AGX_IMPORT_KEEP_PARTITIONS | HK_AGX_IMPORT_KEEP_COVERAGE)) ||
       !validate_vertex(r) || (flags & ~HK_AGX_IMPORT_FLAGS) ||
       (r->fragment && (!util_is_power_of_two_nonzero(r->samples) || r->samples > 8)) ||
       (!r->fragment && (r->tiles || r->rt_count)) ||
       ((flags & HK_AGX_IMPORT_SAMPLES) && !r->stages[1].textures) ||
       /* Early tests belong to a fragment that stores and keeps its depth. */
       ((flags & HK_AGX_IMPORT_EARLY_TESTS) &&
        (flags & (HK_AGX_IMPORT_WRITES_MEMORY | HK_AGX_IMPORT_WRITES_DEPTH)) !=
           HK_AGX_IMPORT_WRITES_MEMORY) ||
       ((flags & HK_AGX_IMPORT_COVERAGE_UPDATES) &&
        !(r->keeps & HK_AGX_IMPORT_KEEP_COVERAGE)))
      return false;
   /* A fragment that writes colour keeps partitions; one without, none. */
   return !(r->keeps & HK_AGX_IMPORT_KEEP_PARTITIONS) == !r->written;
}

/* u8 count, then {u8 tag, u16 size, payload} records. CORE comes first,
 * every other tag at most once, an unknown tag refuses, and PIXEL is there
 * exactly when a fragment stage is. */
bool
hk_agx_import_decode_recipe(const struct hk_agx_import_bytes *in,
                            struct hk_agx_import_recipe *out)
{
   struct reader r = {in->data, in->size};
   const uint8_t *h = take(&r, 1);
   memset(out, 0, sizeof(*out));
   if (!h || !h[0])
      return false;
   uint32_t seen = 0;
   for (unsigned i = 0; i < h[0]; i++) {
      const uint8_t *t = take(&r, 3);
      const uint8_t *p = t ? take(&r, u16(t + 1)) : NULL;
      if (!p || !t[0] || t[0] >= HK_AGX_IMPORT_TAGS ||
          (t[0] == HK_AGX_IMPORT_TAG_CORE) != !i || (seen & BITFIELD_BIT(t[0])))
         return false;
      seen |= BITFIELD_BIT(t[0]);
      const size_t n = u16(t + 1);
      bool ok = false;
      switch ((enum hk_agx_import_tag)t[0]) {
      case HK_AGX_IMPORT_TAG_CORE: ok = decode_core(out, p, n); break;
      case HK_AGX_IMPORT_TAG_BUFFERS: ok = decode_buffers(out, p, n); break;
      case HK_AGX_IMPORT_TAG_VERTEX: ok = decode_vertex(out, p, n); break;
      case HK_AGX_IMPORT_TAG_PREAMBLE: ok = decode_preamble(out, p, n); break;
      case HK_AGX_IMPORT_TAG_SAMPLING: ok = decode_sampling(out, p, n); break;
      case HK_AGX_IMPORT_TAG_PIXEL: ok = decode_pixel(out, p, n); break;
      case HK_AGX_IMPORT_TAG_TARGETS: ok = decode_targets(out, p, n); break;
      case HK_AGX_IMPORT_TAG_TILES: ok = !n; out->tiles = true; break;
      case HK_AGX_IMPORT_TAGS: break;
      }
      if (!ok)
         return false;
   }
   return !r.left && !(seen & BITFIELD_BIT(HK_AGX_IMPORT_TAG_PIXEL)) == !out->fragment &&
          validate_recipe(out);
}

/* Link: u8 version, flags, UVS words, coefficient registers, user
 * varyings, clip distances, binding count, then {code, spec} per binding.
 * 1/W may only come first and Z right after it. */
bool
hk_agx_import_decode_link(const struct hk_agx_import_bytes *in,
                          struct hk_agx_import_link *out)
{
   const uint8_t *b = in->data;
   if (in->size < 7 || b[0] != HK_AGX_IMPORT_LINK_VERSION ||
       (b[1] & ~(HK_AGX_IMPORT_LINK_POINT_SIZE | HK_AGX_IMPORT_LINK_LAYER |
                 HK_AGX_IMPORT_LINK_VIEWPORT)))
      return false;
   *out = (struct hk_agx_import_link){
      .flags = b[1], .words = b[2], .nr_cf = b[3], .count = b[4],
      .clip = b[5], .nr_bindings = b[6],
   };
   /* The device bounds the words (agx_chip_max_uvs_words()). */
   if (out->count > HK_AGX_IMPORT_MAX_LINK || out->clip > 8 ||
       out->nr_bindings > out->count + 4 ||
       in->size != 7 + 2 * (size_t)out->nr_bindings)
      return false;

   uint32_t seen = 0, specials = 0;
   unsigned cf = 0;
   for (unsigned i = 0; i < out->nr_bindings; ++i) {
      const unsigned code = out->codes[i] = b[7 + 2 * i];
      const unsigned spec = out->specs[i] = b[8 + 2 * i];
      cf += (spec & 3) + 1;
      if (code < HK_AGX_IMPORT_LINK_USER) {
         const bool ok =
            (code == HK_AGX_IMPORT_LINK_W && spec == 0 && i == 0) ||
            (code == HK_AGX_IMPORT_LINK_Z && spec == 0 && i == (specials & 1)) ||
            (code == HK_AGX_IMPORT_LINK_COORD && spec == 1) ||
            (code == HK_AGX_IMPORT_LINK_PRIMITIVE && spec == 4);
         if (!ok || (specials & BITFIELD_BIT(code - HK_AGX_IMPORT_LINK_W)))
            return false;
         specials |= BITFIELD_BIT(code - HK_AGX_IMPORT_LINK_W);
         continue;
      }
      const unsigned slot = code - HK_AGX_IMPORT_LINK_USER;
      if (slot >= out->count || (seen & BITFIELD_BIT(slot)) || spec >= 12 ||
          (!(spec >> 2) && !(specials & 1)))
         return false;
      seen |= BITFIELD_BIT(slot);
      out->user += (spec & 3) + 1;
   }
   const bool point = out->flags & HK_AGX_IMPORT_LINK_POINT_SIZE;
   const bool layer = out->flags & (HK_AGX_IMPORT_LINK_LAYER | HK_AGX_IMPORT_LINK_VIEWPORT);
   return seen == BITFIELD_MASK(out->count) && out->nr_cf == cf &&
          out->words == 4 + out->user + point + layer + out->clip;
}
