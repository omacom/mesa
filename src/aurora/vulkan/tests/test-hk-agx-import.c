/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * AGX import decoders against synthetic records: valid records decode to
 * the expected recipes, and truncated or mutated records are refused
 * without reading outside their bytes (run under AddressSanitizer in CI).
 */
#include <stdlib.h>

#include "util/format/u_formats.h"
#include "util/macros.h"
#include "hk_agx_import_records.h"

/* The whole decode chain the driver runs before touching a device. */
static bool
decode(const uint8_t *p, size_t n, struct hk_agx_import_recipe *r,
       struct hk_agx_import_link *l)
{
   struct hk_agx_import_record rec;
   struct hk_agx_import_blob blob;
   return hk_agx_import_parse_record(p, n, &rec) &&
          hk_agx_import_parse_blob(&rec.sections[HK_AGX_IMPORT_BLOB], &blob) &&
          hk_agx_import_decode_recipe(&blob.recipe, r) &&
          hk_agx_import_decode_link(&blob.link, l);
}

/* Decode from an exact-size heap copy, so ASan sees any read past it. */
static bool
decode_copy(const uint8_t *p, size_t n)
{
   uint8_t *copy = malloc(n ? n : 1);
   memcpy(copy, p, n);
   struct hk_agx_import_recipe r;
   struct hk_agx_import_link l;
   const bool ok = decode(copy, n, &r, &l);
   free(copy);
   return ok;
}

/* Every truncation is refused (sizes are exact), and single-byte and random
 * multi-byte mutations never read out of bounds. */
static int
sweep(const struct buf *good, unsigned *accepted)
{
   for (size_t n = 0; n < good->n; n++)
      CHECK(!decode_copy(good->b, n));

   static const uint8_t values[] = {0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff};
   struct buf m = *good;
   for (size_t i = 0; i < good->n; i++) {
      for (unsigned v = 0; v < sizeof(values); v++) {
         m.b[i] = values[v];
         *accepted += decode_copy(m.b, m.n);
         m.b[i] ^= 0x55;
         *accepted += decode_copy(m.b, m.n);
         m.b[i] = good->b[i];
      }
   }
   uint32_t seed = 0x1234567;
   for (unsigned iter = 0; iter < 20000; iter++) {
      m = *good;
      for (unsigned k = 0; k < 1 + iter % 8; k++) {
         seed = seed * 1103515245 + 12345;
         m.b[(seed >> 8) % m.n] = seed >> 24;
      }
      seed = seed * 1103515245 + 12345;
      *accepted += decode_copy(m.b, (seed >> 8) % 4 ? m.n : (seed >> 12) % m.n);
   }
   return 0;
}

/* The vertex count is the number of elements i whose bytes
 * [i * stride, i * stride + extent) lie in the range: with extents past
 * the stride, none for an unbound binding or a range short of one extent
 * (also at stride 0, where any other range admits every index), and no
 * wrap at 32 bits. */
static int
check_vertex_count(void)
{
   for (uint32_t range = 0; range <= 64; range++) {
      for (uint32_t stride = 1; stride <= 16; stride++) {
         for (uint16_t extent = 1; extent <= 24; extent++) {
            uint32_t want = 0;
            while ((uint64_t)want * stride + extent <= range)
               want++;
            CHECK(hk_agx_import_vertex_count(range, stride, extent) == want);
         }
      }
      CHECK(hk_agx_import_vertex_count(range, 0, 4) == (range < 4 ? 0 : UINT32_MAX));
   }
   CHECK(hk_agx_import_vertex_count(1ull << 40, 1, 1) == UINT32_MAX);
   CHECK(hk_agx_import_vertex_count(UINT64_MAX, UINT32_MAX, UINT16_MAX) == UINT32_MAX);
   CHECK(hk_agx_import_vertex_count(UINT32_MAX, 4, 4) == UINT32_MAX / 4);
   return 0;
}

static bool
decodes(const struct buf *recipe, struct hk_agx_import_recipe *r)
{
   return hk_agx_import_decode_recipe(&(struct hk_agx_import_bytes){recipe->b, recipe->n}, r);
}

/* A recipe with its tag entry replaced by n bytes at p, or added. */
static struct buf
with_entry(const struct buf *in, uint8_t tag, const void *p, uint16_t n)
{
   struct buf o = {0};
   bool found = false;
   u8(&o, in->b[0]);
   for (size_t i = 1; i < in->n; i += 3 + (in->b[i + 1] | in->b[i + 2] << 8)) {
      if (in->b[i] == tag) {
         record_entry(&o, tag, p, n);
         found = true;
      } else {
         put(&o, in->b + i, 3 + (in->b[i + 1] | in->b[i + 2] << 8));
      }
   }
   if (!found) {
      o.b[0]++;
      record_entry(&o, tag, p, n);
   }
   return o;
}

/* A VERTEX layout, with attributes extent, extent + 4, ... bytes long. */
struct layout {
   uint8_t binding;
   uint32_t stride;
   uint8_t rate;
   uint32_t divisor;
   uint8_t attribs;
   uint16_t extent;
};

#define BOUND HK_AGX_IMPORT_BOUND_STRIDE
#define VTX VK_VERTEX_INPUT_RATE_VERTEX
#define INST VK_VERTEX_INPUT_RATE_INSTANCE

/* VERTEX layouts over SEED_INPUTS with two vertex buffers: each layout
 * keeps its rate, divisor and attribute extents, and the vertex count load
 * holds one word per attribute. Above level 0 every binding the vertex
 * pointer table names has a layout and a count, a layout at the bound
 * stride has it loaded (SEED_INPUTS loads binding 0's), and the fragment
 * reads no vertex binding. */
static int
check_layouts(void)
{
   static const struct {
      uint8_t level, count;
      struct layout l[2];
      uint16_t halves;
      enum fs_reads fs;
      bool trailing, ok, unstrided;
   } cases[] = {
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 6, FS_NONE, false, true},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 4, FS_NONE, false, false},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 8, FS_NONE, false, false},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 0, FS_NONE, false, false},
      {0, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 0, FS_NONE, false, true},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 0}}, 6, FS_NONE, false, false},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 0, 4}}, 4, FS_NONE, false, false},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, 2, 3, 1, 4}}, 6, FS_NONE, false, false},
      {3, 2, {{0, BOUND, VTX, 2, 2, 12}, {1, 16, INST, 3, 1, 4}}, 6, FS_NONE, false, false},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 0, 1, 4}}, 6, FS_NONE, false, true},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 0, INST, 3, 1, 4}}, 6, FS_NONE, false, false},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {2, 16, INST, 3, 1, 4}}, 6, FS_NONE, false, false},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {0, 16, INST, 3, 1, 4}}, 6, FS_NONE, false, false},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 6, FS_NONE, true, false},
      {3, 3, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 6, FS_NONE, false, false},
      {4, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 6, FS_NONE, false, false},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 6, FS_LOAD, false, false},
      {0, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 6, FS_LOAD, false, true},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 6, FS_POINTER, false, false},
      {0, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 6, FS_POINTER, false, true},
      {3, 1, {{1, 16, INST, 3, 1, 4}}, 2, FS_NONE, false, false},
      {0, 1, {{1, 16, INST, 3, 1, 4}}, 2, FS_NONE, false, true},
      {3, 1, {{0, BOUND, VTX, 1, 32, 4}}, 64, FS_NONE, false, true},
      {3, 2, {{0, BOUND, VTX, 1, 32, 4}, {1, 16, INST, 3, 1, 4}}, 66, FS_NONE, false, false},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 6, FS_NONE, false, false, true},
      {0, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 6, FS_NONE, false, true, true},
      {3, 2, {{0, 16, VTX, 1, 2, 12}, {1, 16, INST, 3, 1, 4}}, 6, FS_NONE, false, true, true},
      {3, 2, {{0, BOUND, VTX, 1, 2, 12}, {1, BOUND, INST, 3, 1, 4}}, 6, FS_NONE, false, false},
   };
   struct hk_agx_import_recipe r;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct buf v = {0}, b = {0};
      u8(&v, cases[i].level);
      u8(&v, cases[i].count);
      for (unsigned k = 0; k < MIN2(cases[i].count, 2); k++) {
         const struct layout *l = &cases[i].l[k];
         u8(&v, l->binding);
         u32(&v, l->stride);
         u8(&v, l->rate);
         u32(&v, l->divisor);
         u8(&v, l->attribs);
         for (unsigned a = 0; a < l->attribs; a++)
            u16(&v, l->extent + 4 * a);
      }
      if (cases[i].trailing)
         u8(&v, 0);
      recipe_inputs(&b, &(struct inputs){v.b, v.n, cases[i].halves, 2, cases[i].fs,
                                         .unstrided = cases[i].unstrided});
      if (decodes(&b, &r) != cases[i].ok) {
         fprintf(stderr, "VERTEX case %u\n", i);
         return 1;
      }
      if (i)
         continue;
      const struct hk_agx_import_vertex *x = &r.vertex;
      CHECK(x->robustness == 3 && x->count == 2 && x->attribs == 3);
      CHECK(x->bindings[1] == 1 && x->strides[0] == BOUND && x->strides[1] == 16);
      CHECK(x->rates[0] == VTX && x->rates[1] == INST && x->divisors[1] == 3);
      CHECK(x->first[0] == 0 && x->ends[0] == 2 && x->first[1] == 2 && x->ends[1] == 3);
      CHECK(x->extents[0] == 12 && x->extents[1] == 16 && x->extents[2] == 4);
   }
   return 0;
}

/* TARGETS slots render colour: depth, compressed, subsampled, multi-planar,
 * scaled and unknown formats are refused, a slot with no tile slot has no
 * tile offset, an unused slot (format 0) has no mask or tile slot, and only
 * a fragment stage has targets or tile slots. */
static int
check_targets(void)
{
   static const struct {
      uint32_t format;
      uint8_t mask;
      uint16_t offset;
      uint8_t size;
      bool ok;
   } slots[] = {
      {VK_FORMAT_R8G8B8A8_SRGB, 0xf, 4, 4, true},
      {VK_FORMAT_D32_SFLOAT, 0xf, 4, 4, false},
      {VK_FORMAT_BC1_RGB_UNORM_BLOCK, 0xf, 4, 4, false},
      {VK_FORMAT_G8B8G8R8_422_UNORM, 0xf, 4, 4, false},
      {VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM, 0xf, 4, 4, false},
      {VK_FORMAT_R8G8B8A8_USCALED, 0xf, 4, 4, false},
      {0x7fffffff, 0xf, 4, 4, false},
      {VK_FORMAT_R8G8B8A8_UNORM, 0x1f, 4, 4, false},
      {VK_FORMAT_R8G8B8A8_UNORM, 0xf, 0, 0, true},
      {VK_FORMAT_R8G8B8A8_UNORM, 0xf, 4, 0, false},
      {VK_FORMAT_UNDEFINED, 0, 0, 0, true},
      {VK_FORMAT_UNDEFINED, 1, 0, 0, false},
      {VK_FORMAT_UNDEFINED, 0, 4, 0, false},
      {VK_FORMAT_UNDEFINED, 0, 0, 4, false},
   };
   struct hk_agx_import_recipe r;
   struct buf render = {0};
   recipe_render(&render, false);
   /* Slot 0 as SEED_RENDER has it, then the slot under test. */
   for (unsigned i = 0; i < ARRAY_SIZE(slots); i++) {
      struct buf t = {0};
      put(&t, (uint8_t[]){2, 37, 0, 0, 0, 0xf, 0, 0, 4}, 9);
      u32(&t, slots[i].format);
      u8(&t, slots[i].mask);
      u16(&t, slots[i].offset);
      u8(&t, slots[i].size);
      const struct buf b = with_entry(&render, HK_AGX_IMPORT_TAG_TARGETS, t.b, t.n);
      if (decodes(&b, &r) != slots[i].ok) {
         fprintf(stderr, "TARGETS case %u\n", i);
         return 1;
      }
   }

   /* A vertex-only recipe decodes, but not with targets or tile slots. */
   struct buf vertex_only = {0};
   recipe_inputs(&vertex_only, &(struct inputs){inputs_vertex, sizeof(inputs_vertex), 2, 1,
                                                .vertex_only = true});
   CHECK(decodes(&vertex_only, &r) && !r.fragment);
   const struct buf targets = with_entry(&vertex_only, HK_AGX_IMPORT_TAG_TARGETS,
                                         (uint8_t[]){1, 37, 0, 0, 0, 0, 0, 0, 0}, 9);
   const struct buf tiles = with_entry(&vertex_only, HK_AGX_IMPORT_TAG_TILES, NULL, 0);
   CHECK(!decodes(&targets, &r) && !decodes(&tiles, &r));
   return 0;
}

int
main(void)
{
   struct hk_agx_import_recipe r;
   struct hk_agx_import_link l;

   const struct buf render = record(SEED_RENDER, "g17p", HK_AGX_IMPORT_RECORD_VERSION, 0x10);
   CHECK(decode(render.b, render.n, &r, &l));
   CHECK(r.rt_count == 1 && r.formats[0] == PIPE_FORMAT_R8G8B8A8_UNORM &&
         r.masks[0] == 0xf && r.tile_sizes[0] == 4 && r.written == 1);
   CHECK(r.fragment && r.tiles && r.keeps == 9 && r.stages[1].array == 1);
   CHECK(r.samples == 1 && r.flags == HK_AGX_IMPORT_SAMPLES && !r.vertex.robustness);
   CHECK(r.stages[0].ptr_count == 1 &&
         r.stages[0].pointers[0] == HK_AGX_IMPORT_SRC_BUFFER);
   CHECK(r.stages[1].first == 0 && r.stages[1].pointers[0] == HK_AGX_IMPORT_SRC_TEXTURES);
   CHECK(r.stages[1].load_count == 1 && r.stages[1].loads[0].count == 4 &&
         r.stages[1].loads[0].data[3] == 0x3f);
   CHECK(l.nr_bindings == 2 && l.user == 4 && l.words == 8);
   CHECK(hk_agx_import_pushed_offset(&r, 0) == 8);

   const struct buf inputs = record(SEED_INPUTS, "g17p", HK_AGX_IMPORT_RECORD_VERSION, 0x1);
   CHECK(decode(inputs.b, inputs.n, &r, &l));
   CHECK(r.buffers == 1 && r.pushed == 1);
   CHECK(r.vertex.robustness == 3 && r.vertex.count == 1 && r.vertex.attribs == 1 &&
         r.vertex.bindings[0] == 0 && r.vertex.strides[0] == HK_AGX_IMPORT_BOUND_STRIDE &&
         r.vertex.rates[0] == VTX && r.vertex.divisors[0] == 1 &&
         r.vertex.ends[0] == 1 && r.vertex.extents[0] == 12);
   CHECK(r.stages[0].pre_size == 16 && r.stages[0].live[1] == 1);
   CHECK(r.stages[0].pointers[1] == HK_AGX_IMPORT_SRC_PUSHED &&
         r.stages[0].loads[1].source == HK_AGX_IMPORT_SRC_VERTEX_COUNT);
   CHECK(r.flags == HK_AGX_IMPORT_WRITES_DEPTH && r.keeps == 8 && !r.written);
   CHECK(hk_agx_import_pushed_offset(&r, 0) == 0);

   /* Stale versions, stages other than vertex and fragment, and robust fetch
    * from a binding with no layout or count are refused. */
   const struct buf stale = record(SEED_RENDER, "g17p", HK_AGX_IMPORT_RECORD_VERSION + 1, 0x10);
   const struct buf compute = record(SEED_RENDER, "g17p", HK_AGX_IMPORT_RECORD_VERSION, 0x20);
   const struct buf unbounded = record(SEED_UNBOUNDED, "g17p", HK_AGX_IMPORT_RECORD_VERSION, 0x1);
   CHECK(!decode_copy(stale.b, stale.n) && !decode_copy(compute.b, compute.n));
   CHECK(!decode_copy(unbounded.b, unbounded.n));
   /* Its recipe decodes once it claims no robust fetch: the VERTEX record
    * ends it with {level, no layouts}. */
   struct buf plain = {0};
   recipe_render(&plain, true);
   plain.b[plain.n - 2] = 0;
   CHECK(hk_agx_import_decode_recipe(&(struct hk_agx_import_bytes){plain.b, plain.n}, &r));

   if (check_vertex_count() || check_layouts() || check_targets())
      return 1;

   unsigned accepted = 0;
   if (sweep(&render, &accepted) || sweep(&inputs, &accepted))
      return 1;
   printf("agx import: %zu- and %zu-byte records, %u mutations decoded\n",
          render.n, inputs.n, accepted);
   return 0;
}
