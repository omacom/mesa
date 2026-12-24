/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Synthetic AGX import records for the host tests, built field by field as
 * hk_agx_import_decode.c reads them. SEED_RENDER has colour, tile offsets
 * and sampling; SEED_INPUTS has a robust vertex layout, a constant program,
 * a pushed buffer and a depth write; SEED_UNBOUNDED is SEED_RENDER claiming
 * robust fetch without the layout and count it takes; SEED_INPUTS_GL is
 * SEED_INPUTS bounding its fetch at GL level.
 */
#pragma once

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_agx_import.h"
#include "util/mesa-blake3.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,      \
                 #cond);                                                       \
         return 1;                                                             \
      }                                                                        \
   } while (0)

enum seed { SEED_RENDER, SEED_INPUTS, SEED_UNBOUNDED, SEED_INPUTS_GL };

struct buf {
   uint8_t b[2048];
   size_t n;
};

static void
put(struct buf *o, const void *p, size_t n)
{
   if (o->n + n > sizeof(o->b))
      abort();
   if (n)
      memcpy(o->b + o->n, p, n);
   o->n += n;
}

static void
u8(struct buf *o, uint8_t v)
{
   put(o, &v, 1);
}

static void
u16(struct buf *o, uint16_t v)
{
   put(o, (uint8_t[]){v, v >> 8}, 2);
}

static void
u32(struct buf *o, uint32_t v)
{
   put(o, (uint8_t[]){v, v >> 8, v >> 16, v >> 24}, 4);
}

/* Each stage's code: arbitrary bytes, which the recipe digests. */
static const uint8_t vs_code[64] = {1, 2, 3}, fs_code[32] = {4, 5, 6};

/* A stage header: the code's digest and size, a constant program of
 * pre_size bytes in front of main, 8 registers, the uniform halves,
 * textures, and pointer/load counts with the pointer table at half 0. */
static void
stage(struct buf *o, const uint8_t *code, uint32_t size, uint32_t pre_size,
      uint16_t uniforms, uint32_t textures, uint8_t ptrs, uint8_t loads)
{
   static const uint8_t zero[8];
   blake3_hash digest;
   _mesa_blake3_compute(code, size, digest);
   put(o, digest, 32);
   u32(o, size);
   u32(o, pre_size); /* entry */
   u32(o, pre_size);
   put(o, zero, 8); /* scratch, pre_scratch */
   u16(o, 8);       /* gprs */
   u16(o, 0);       /* staging */
   u16(o, pre_size ? 4 : 0);
   u16(o, 0); /* pre_staging */
   u16(o, uniforms);
   put(o, zero, 8); /* live */
   u32(o, textures);
   u32(o, 0); /* samplers */
   u16(o, 0); /* ptr_base */
   u8(o, ptrs);
   u8(o, loads);
}

static void
load(struct buf *o, uint16_t start, uint16_t count, uint8_t source)
{
   u16(o, start);
   u16(o, count);
   u8(o, source);
   u32(o, 0);
}

static void
record_entry(struct buf *o, uint8_t tag, const void *p, uint16_t n)
{
   u8(o, tag);
   u16(o, n);
   put(o, p, n);
}

/* SEED_RENDER: a vertex stage reading buffer 0 through its pointer table; a
 * fragment with a 4-half literal and a texture it samples as a 2D array,
 * writing one RGBA8 target that it reaches at tile byte 0. */
static void
recipe_render(struct buf *o, bool unbounded)
{
   struct buf core = {0};
   put(&core, (uint8_t[]){1, 1}, 2); /* 1 buffer, a fragment */
   stage(&core, vs_code, sizeof(vs_code), 0, 8, 0, 1, 0);
   u8(&core, HK_AGX_IMPORT_SRC_BUFFER); /* pointer 0: buffer 0 */
   stage(&core, fs_code, sizeof(fs_code), 0, 8, 1, 1, 1);
   u8(&core, HK_AGX_IMPORT_SRC_TEXTURES);
   load(&core, 4, 4, HK_AGX_IMPORT_SRC_LITERAL);
   u32(&core, 0x3f800000);
   u32(&core, 0x40000000);

   u8(o, unbounded ? 6 : 5);
   record_entry(o, HK_AGX_IMPORT_TAG_CORE, core.b, core.n);
   /* TARGETS: VK_FORMAT_R8G8B8A8_UNORM (37), mask 0xf, tile bytes 0..3. */
   record_entry(o, HK_AGX_IMPORT_TAG_TARGETS, (uint8_t[]){1, 37, 0, 0, 0, 0xf, 0, 0, 4}, 9);
   /* PIXEL: 1 sample, slot 0 written, keeping colour partition 0 and the
    * coverage class; the code samples. */
   record_entry(o, HK_AGX_IMPORT_TAG_PIXEL,
                (uint8_t[]){1, 1, 0x9, 0, HK_AGX_IMPORT_SAMPLES >> 8, 0, 0}, 7);
   record_entry(o, HK_AGX_IMPORT_TAG_TILES, NULL, 0);
   uint8_t sampling[24] = {0};
   sampling[20] = 1; /* fragment texture 0: a 2D array view */
   record_entry(o, HK_AGX_IMPORT_TAG_SAMPLING, sampling, sizeof(sampling));
   /* VERTEX: GL-level robust fetch, no layouts, no count. */
   if (unbounded)
      record_entry(o, HK_AGX_IMPORT_TAG_VERTEX, (uint8_t[]){2, 0}, 2);
}

/* SEED_INPUTS's VERTEX: D3D level (3); binding 0 at its bound stride, per
 * vertex, with one attribute 12 bytes long. */
static const uint8_t inputs_vertex[] = {
   3, 1, 0, 0xff, 0xff, 0xff, 0xff, VK_VERTEX_INPUT_RATE_VERTEX, 1, 0, 0, 0,
   1, 12, 0,
};

/* What the fragment of a SEED_INPUTS variation reads of vertex binding 0:
 * nothing, two halves loaded from it, or its pointer. */
enum fs_reads { FS_NONE, FS_LOAD, FS_POINTER };

/* A SEED_INPUTS variation: its VERTEX bytes, vertex buffer count, vertex
 * count load (count_halves, or none), fragment reads, no fragment, and no
 * attribute stride load. */
struct inputs {
   const uint8_t *vertex;
   uint16_t vertex_size, count_halves;
   uint8_t buffers;
   enum fs_reads fs;
   bool vertex_only, unstrided;
};

/* SEED_INPUTS: vertex buffers and one pushed buffer. The vertex stage has a
 * constant program reading half 64, which a literal binds; it reads binding
 * 0 and pushed buffer 0 through its pointer table, and loads binding 0's
 * stride at half 66 and the vertex counts of the VERTEX record at half 68,
 * so its fetch is robust. The fragment writes depth only. */
static void
recipe_inputs(struct buf *o, const struct inputs *in)
{
   struct buf core = {0};
   put(&core, (uint8_t[]){in->buffers, !in->vertex_only}, 2);
   /* 136 uniform halves: up to 68 + 64 of vertex counts, and even. */
   stage(&core, vs_code, sizeof(vs_code), 16, 136, 0, 2,
         1 + !!in->count_halves + !in->unstrided);
   u8(&core, HK_AGX_IMPORT_SRC_BUFFER);
   u8(&core, HK_AGX_IMPORT_SRC_PUSHED);
   load(&core, 64, 2, HK_AGX_IMPORT_SRC_LITERAL);
   u32(&core, 7);
   if (in->count_halves)
      load(&core, 68, in->count_halves, HK_AGX_IMPORT_SRC_VERTEX_COUNT);
   if (!in->unstrided) {
      load(&core, 66, 2, HK_AGX_IMPORT_SRC_ATTRIBUTE_STRIDE);
      u8(&core, 1); /* binding 0 */
   }
   if (!in->vertex_only) {
      stage(&core, fs_code, sizeof(fs_code), 0, 4 * (in->fs != FS_NONE), 0,
            in->fs == FS_POINTER, in->fs == FS_LOAD);
      if (in->fs == FS_POINTER)
         u8(&core, HK_AGX_IMPORT_SRC_BUFFER);
      else if (in->fs == FS_LOAD)
         load(&core, 0, 2, HK_AGX_IMPORT_SRC_BUFFER);
   }

   u8(o, in->vertex_only ? 4 : 5);
   record_entry(o, HK_AGX_IMPORT_TAG_CORE, core.b, core.n);
   record_entry(o, HK_AGX_IMPORT_TAG_BUFFERS, (uint8_t[]){1}, 1); /* one pushed */
   /* PIXEL: 1 sample, no colour, keeping the coverage class, writing depth. */
   if (!in->vertex_only)
      record_entry(o, HK_AGX_IMPORT_TAG_PIXEL,
                   (uint8_t[]){1, 0, 0x8, HK_AGX_IMPORT_WRITES_DEPTH, 0, 0, 0}, 7);
   record_entry(o, HK_AGX_IMPORT_TAG_VERTEX, in->vertex, in->vertex_size);
   /* PREAMBLE: vertex half 64 (word 1, bit 0) is a constant program input. */
   uint8_t preamble[2 * 8 * (HK_AGX_IMPORT_LIVE_WORDS - 1)] = {0};
   preamble[0] = 1;
   record_entry(o, HK_AGX_IMPORT_TAG_PREAMBLE, preamble, sizeof(preamble));
}

static void
section(struct buf *o, const char *tag, const struct buf *body)
{
   put(o, tag, 4);
   u32(o, body->n);
   put(o, body->b, body->n);
   while (o->n & 3)
      u8(o, 0);
}

/* Link: 1/W, then one perspective vec4 at user slot 0. */
static const uint8_t link_vec4[] = {
   HK_AGX_IMPORT_LINK_VERSION, 0, 8, 5, 1, 0, 2,
   HK_AGX_IMPORT_LINK_W, 0, HK_AGX_IMPORT_LINK_USER, 3,
};

/* One stage's record of a seed for chip, with its own link data (n bytes)
 * or link_vec4. */
static struct buf
record_with_link(enum seed seed, const char *chip, uint32_t version,
                 uint32_t stage_bit, const uint8_t *link, size_t n)
{
   struct buf code = {0}, blob = {0}, rec = {0}, r = {0};
   const bool fs = stage_bit == 0x10;
   put(&code, fs ? fs_code : vs_code, fs ? sizeof(fs_code) : sizeof(vs_code));
   if (seed == SEED_INPUTS || seed == SEED_INPUTS_GL) {
      uint8_t vertex[sizeof(inputs_vertex)];
      memcpy(vertex, inputs_vertex, sizeof(vertex));
      vertex[0] = seed == SEED_INPUTS ? 3 : 2;
      recipe_inputs(&r, &(struct inputs){vertex, sizeof(vertex), 2, 1});
   } else
      recipe_render(&r, seed == SEED_UNBOUNDED);
   put(&blob, chip, 4);
   u32(&blob, r.n);
   put(&blob, r.b, r.n);
   put(&blob, link, n);
   put(&rec, HK_AGX_IMPORT_MAGIC, 8);
   u32(&rec, version);
   u32(&rec, stage_bit);
   u32(&rec, 2);
   section(&rec, "CODE", &code);
   section(&rec, "BLOB", &blob);
   return rec;
}

static struct buf
record(enum seed seed, const char *chip, uint32_t version, uint32_t stage_bit)
{
   return record_with_link(seed, chip, version, stage_bit, link_vec4,
                           sizeof(link_vec4));
}
