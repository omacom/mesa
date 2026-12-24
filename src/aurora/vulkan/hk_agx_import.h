/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * AGX import: programs compiled outside Mesa, with the data needed to run
 * them, enter the driver as import records through the standard binary
 * paths (VK_KHR_pipeline_binary, VK_EXT_shader_object). The decoders in
 * hk_agx_import_decode.c describe the record format field by field.
 *
 * Everything here decodes untrusted bytes: every length and index is
 * checked, and anything short, unknown or inconsistent refuses the record.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HK_AGX_IMPORT_MAGIC "AGXIMPRT"
#define HK_AGX_IMPORT_RECORD_VERSION 1

/* Record sections. A vertex or fragment record has each exactly once. */
enum hk_agx_import_section {
   HK_AGX_IMPORT_CODE, /* the stage's AGX code */
   HK_AGX_IMPORT_BLOB, /* chip, recipe and link data shared by the stages */
   HK_AGX_IMPORT_SECTIONS,
};

struct hk_agx_import_bytes {
   const uint8_t *data;
   uint32_t size;
};

struct hk_agx_import_record {
   uint32_t stage; /* VK_SHADER_STAGE_VERTEX_BIT or _FRAGMENT_BIT */
   struct hk_agx_import_bytes sections[HK_AGX_IMPORT_SECTIONS];
};

/* BLOB: 4-byte chip name, u32 recipe size, the recipe, then the link data. */
struct hk_agx_import_blob {
   char chip[4];
   struct hk_agx_import_bytes recipe, link;
};

/* The recipe's records (hk_agx_import_decode_recipe()). */
enum hk_agx_import_tag {
   HK_AGX_IMPORT_TAG_CORE = 1,
   HK_AGX_IMPORT_TAG_BUFFERS,
   HK_AGX_IMPORT_TAG_VERTEX,
   HK_AGX_IMPORT_TAG_PREAMBLE,
   HK_AGX_IMPORT_TAG_SAMPLING,
   HK_AGX_IMPORT_TAG_PIXEL,
   HK_AGX_IMPORT_TAG_TARGETS,
   HK_AGX_IMPORT_TAG_TILES,
   HK_AGX_IMPORT_TAGS,
};

/* A draw's push constants (HK_MAX_PUSH_SIZE): the u32 array index of each
 * bound texture and sampler, in dense order (vertex textures, vertex
 * samplers, fragment textures, fragment samplers) at 4 * index, then the
 * u64 address of each pushed buffer (hk_agx_import_pushed_offset()). */
#define HK_AGX_IMPORT_PUSH_SIZE 256
#define HK_AGX_IMPORT_MAX_RESOURCES (HK_AGX_IMPORT_PUSH_SIZE / 4)

/* The recipe's buffers, bound in order as Vulkan vertex bindings
 * (AGX_MAX_VBUFS), and the buffers past them (record BUFFERS), whose
 * addresses the draw pushes. */
#define HK_AGX_IMPORT_MAX_BUFFERS 32
#define HK_AGX_IMPORT_MAX_PUSHED (HK_AGX_IMPORT_PUSH_SIZE / 8)

/* Sources of a stage's pointer-table words and uniform loads. */
enum hk_agx_import_source {
   /* Pointer table: a word the stage never reads. */
   HK_AGX_IMPORT_SRC_UNUSED = 1,
   /* Vertex: the draw's base parameters. */
   HK_AGX_IMPORT_SRC_DRAW_PARAMS,
   /* Pointer table: the stage's texture and sampler descriptors. */
   HK_AGX_IMPORT_SRC_TEXTURES,
   HK_AGX_IMPORT_SRC_SAMPLERS,
   /* Loads. A literal carries its bytes in the record. The vertex count is
    * one word per VERTEX attribute, in record order: the elements of its
    * binding's bound range it can read (hk_agx_import_vertex_count()).
    * Attribute strides fill one word per literal byte with the bound stride
    * of binding byte - 1 (byte 0: zero). Blend constants are the four
    * floats. */
   HK_AGX_IMPORT_SRC_LITERAL,
   HK_AGX_IMPORT_SRC_VERTEX_COUNT,
   HK_AGX_IMPORT_SRC_ATTRIBUTE_STRIDE,
   HK_AGX_IMPORT_SRC_BLEND_CONSTANT,
   /* + b: vertex binding b (pointer table, or a load from it). */
   HK_AGX_IMPORT_SRC_BUFFER,
   /* + k: pushed buffer k (pointer table). */
   HK_AGX_IMPORT_SRC_PUSHED = HK_AGX_IMPORT_SRC_BUFFER + HK_AGX_IMPORT_MAX_BUFFERS,
   HK_AGX_IMPORT_SRC_END = HK_AGX_IMPORT_SRC_PUSHED + HK_AGX_IMPORT_MAX_PUSHED,
};

/* Colour attachments (HK_MAX_RTS). */
#define HK_AGX_IMPORT_MAX_RTS 8
/* Uniform halves of a stage (AGX_NUM_UNIFORMS), and the halves the 64-bit
 * live mask covers. */
#define HK_AGX_IMPORT_UNIFORMS 512
#define HK_AGX_IMPORT_LIVE_WORDS 8
/* A pointer-table word is four uniform halves: a table fills at most the
 * stage's uniforms. */
#define HK_AGX_IMPORT_MAX_POINTERS (HK_AGX_IMPORT_UNIFORMS / 4)
/* One uniform range per load, and one for the pointer table: within the
 * HK_AGX3_G17P_GRAPHICS_MAX_RANGES ranges a graphics stage's loader takes. */
#define HK_AGX_IMPORT_MAX_LOADS 18
/* Registers of a stage (AGX_NUM_REGS). */
#define HK_AGX_IMPORT_MAX_GPRS 256
/* Highest enum agx_robustness_level (AGX_ROBUSTNESS_D3D). */
#define HK_AGX_IMPORT_MAX_ROBUSTNESS 3

/* Recipe flags (record PIXEL). */
#define HK_AGX_IMPORT_WRITES_DEPTH       (1u << 0)
#define HK_AGX_IMPORT_WRITES_STENCIL     (1u << 1)
#define HK_AGX_IMPORT_WRITES_SAMPLE_MASK (1u << 2)
#define HK_AGX_IMPORT_ALPHA_TO_COVERAGE  (1u << 3)
#define HK_AGX_IMPORT_ALPHA_TO_ONE       (1u << 4)
#define HK_AGX_IMPORT_PER_SAMPLE         (1u << 5)
#define HK_AGX_IMPORT_DISCARD            (1u << 6)
/* The fragment stores to memory; its tests run late unless EARLY_TESTS. */
#define HK_AGX_IMPORT_WRITES_MEMORY      (1u << 7)
#define HK_AGX_IMPORT_EARLY_TESTS        (1u << 8)
/* The fragment's code issues texture sample instructions, not only texel
 * fetches. */
#define HK_AGX_IMPORT_SAMPLES            (1u << 9)
#define HK_AGX_IMPORT_FLAGS              0x3ffu
/* Updates to coverage: the fragment keeps the coverage class. */
#define HK_AGX_IMPORT_COVERAGE_UPDATES                                        \
   (HK_AGX_IMPORT_WRITES_DEPTH | HK_AGX_IMPORT_WRITES_STENCIL |               \
    HK_AGX_IMPORT_WRITES_SAMPLE_MASK | HK_AGX_IMPORT_DISCARD |                \
    HK_AGX_IMPORT_ALPHA_TO_COVERAGE)

/* Pixel classes the fragment's own code waits on and releases (record
 * PIXEL); its loader releases the others. The colour partitions are
 * agx3_colour_link.colour_classes (AGX3_G17P_MAX_COLOUR_PARTITIONS); a
 * fragment that keeps the coverage class writes the sample mask, so it gets
 * the coverage loader. */
#define HK_AGX_IMPORT_KEEP_PARTITIONS 0x7u
#define HK_AGX_IMPORT_KEEP_COVERAGE (1u << 3)

struct hk_agx_import_load {
   uint16_t start, count; /* uniform halves */
   uint8_t source;
   uint32_t offset;
   /* Literal bytes, pointing into the recipe. */
   const uint8_t *data;
};

struct hk_agx_import_stage {
   uint8_t digest[32]; /* BLAKE3 of the stage's code */
   uint32_t size, entry, pre_size, scratch, pre_scratch;
   uint16_t gprs, staging, pre_gprs, pre_staging, uniforms;
   /* Constant program inputs: bit i of word w is uniform half 64 w + i. */
   uint64_t live[HK_AGX_IMPORT_LIVE_WORDS];
   /* Bound textures and samplers; their dense tables follow slot order. */
   uint32_t textures, samplers;
   /* First resource word of this stage: the vertex stage's resources come
    * first. */
   uint8_t first;
   uint8_t ptr_count, load_count;
   uint16_t ptr_base;
   uint8_t pointers[HK_AGX_IMPORT_MAX_POINTERS];
   struct hk_agx_import_load loads[HK_AGX_IMPORT_MAX_LOADS];
   /* Record SAMPLING: the textures the code reads as 1D, 1D array and 2D
    * array views, as positions in the stage's dense texture table. */
   uint32_t one_d, one_d_array, array;
};

/* Record VERTEX: the robustness the code's vertex fetch provides, an enum
 * agx_robustness_level, and the layouts of the buffers it fetches from, one
 * per binding: the stride, VkVertexInputRate and divisor (1 for per-vertex
 * data) it is bound with, and the extent of each attribute it reads, the
 * attribute's offset plus size, which may pass the stride. A vertex count
 * load holds one word per attribute (hk_agx_import_vertex_count()). A stride
 * of HK_AGX_IMPORT_BOUND_STRIDE takes the binding's bound stride, which the
 * vertex stage then loads to address the binding by when its fetch is
 * bounded (HK_AGX_IMPORT_SRC_ATTRIBUTE_STRIDE). */
#define HK_AGX_IMPORT_BOUND_STRIDE 0xffffffffu
/* Vertex attributes (AGX_MAX_ATTRIBS). */
#define HK_AGX_IMPORT_MAX_ATTRIBS 32
struct hk_agx_import_vertex {
   uint8_t robustness, count, attribs;
   uint8_t bindings[HK_AGX_IMPORT_MAX_BUFFERS], rates[HK_AGX_IMPORT_MAX_BUFFERS];
   uint32_t strides[HK_AGX_IMPORT_MAX_BUFFERS], divisors[HK_AGX_IMPORT_MAX_BUFFERS];
   /* Layout k's attributes are extents[first[k]] onwards, ends[k] - first[k]
    * of them, in record order. */
   uint8_t first[HK_AGX_IMPORT_MAX_BUFFERS], ends[HK_AGX_IMPORT_MAX_BUFFERS];
   uint16_t extents[HK_AGX_IMPORT_MAX_ATTRIBS];
};

/* An attribute's vertex count: the elements i of a bound range of range
 * bytes whose bytes [i * stride, i * stride + extent) lie inside it, as hk
 * clamps its own vertex attributes (agx_calculate_vbo_clamp() + 1), at most
 * UINT32_MAX. None for an unbound or null binding (range 0), or a range
 * shorter than the extent at any stride; UINT32_MAX at stride 0, where
 * every element is element 0. The code fetches an attribute's element only
 * when its 32-bit index, compared unsigned, is below the count, and reads
 * zero otherwise, so index 0xffffffff always reads zero; it addresses the
 * element in 64 bits. The index is the vertex index for per-vertex data.
 * For per-instance data it is firstInstance + n / divisor, where n is the
 * instance's number within the draw (Vulkan's InstanceIndex minus
 * firstInstance), and firstInstance at divisor 0. */
static inline uint32_t
hk_agx_import_vertex_count(uint64_t range, uint32_t stride, uint16_t extent)
{
   if (range < extent)
      return 0;
   if (!stride)
      return UINT32_MAX;
   const uint64_t count = (range - extent) / stride + 1;
   return count < UINT32_MAX ? (uint32_t)count : UINT32_MAX;
}

struct hk_agx_import_recipe {
   struct hk_agx_import_stage stages[2]; /* vertex, fragment */
   /* Colour attachments (record TARGETS): enum pipe_format, PIPE_FORMAT_NONE
    * for an unused slot; physical channel masks R=1 G=2 B=4 A=8. */
   unsigned formats[HK_AGX_IMPORT_MAX_RTS];
   uint8_t masks[HK_AGX_IMPORT_MAX_RTS];
   /* The tile byte offset and per-sample size the code reaches each colour
    * attachment at (0 size: the code reaches it where the pass puts it). */
   uint16_t tile_offsets[HK_AGX_IMPORT_MAX_RTS];
   uint8_t tile_sizes[HK_AGX_IMPORT_MAX_RTS];
   uint8_t rt_count, samples, buffers, pushed, written, keeps;
   /* A fragment stage follows the vertex stage (record CORE). */
   bool fragment;
   /* Record TILES: the fragment reaches each colour attachment at its tile
    * offset above, which has to be where the pass puts it. */
   bool tiles;
   uint32_t flags;
   struct hk_agx_import_vertex vertex;
};

/* Link data: varyings between the stages, in coefficient order. Codes are
 * values the rasterizer generates, then user varyings by physical slot.
 * spec is width - 1 | mode << 2 with mode 0 perspective, 1 flat, 2 linear. */
#define HK_AGX_IMPORT_LINK_VERSION 1
#define HK_AGX_IMPORT_LINK_POINT_SIZE 1u
#define HK_AGX_IMPORT_LINK_LAYER 2u
#define HK_AGX_IMPORT_LINK_VIEWPORT 4u
enum hk_agx_import_link_code {
   HK_AGX_IMPORT_LINK_W = 1,
   HK_AGX_IMPORT_LINK_Z,
   HK_AGX_IMPORT_LINK_COORD,
   HK_AGX_IMPORT_LINK_PRIMITIVE,
   HK_AGX_IMPORT_LINK_USER, /* + slot, below HK_AGX_IMPORT_MAX_LINK */
};
#define HK_AGX_IMPORT_MAX_LINK 32

struct hk_agx_import_link {
   uint8_t flags, words, nr_cf, count, clip, nr_bindings, user;
   uint8_t codes[HK_AGX_IMPORT_MAX_LINK + 4], specs[HK_AGX_IMPORT_MAX_LINK + 4];
};

/* Pure decoders (hk_agx_import_decode.c). */
bool hk_agx_import_parse_record(const void *data, size_t size,
                                struct hk_agx_import_record *out);
bool hk_agx_import_parse_blob(const struct hk_agx_import_bytes *blob,
                              struct hk_agx_import_blob *out);
bool hk_agx_import_decode_recipe(const struct hk_agx_import_bytes *in,
                                 struct hk_agx_import_recipe *out);
bool hk_agx_import_decode_link(const struct hk_agx_import_bytes *in,
                               struct hk_agx_import_link *out);

/* Where a draw pushes the address of pushed buffer k: after the resource
 * indices, 8-byte aligned. */
static inline unsigned
hk_agx_import_pushed_offset(const struct hk_agx_import_recipe *r, unsigned k)
{
   unsigned n = 0;
   for (unsigned s = 0; s < 2; s++)
      n += __builtin_popcount(r->stages[s].textures) +
           __builtin_popcount(r->stages[s].samplers);
   return ((4 * n + 7) & ~7u) + 8 * k;
}

/* A shader's import: its decoded recipe and link, and a copy of its record,
 * which the recipe's literals point into and which the shader serializes as.
 * Owned by the shader (hk_shader). */
struct hk_agx_import_data {
   struct hk_agx_import_recipe recipe;
   struct hk_agx_import_link link;
   uint32_t size;
   uint8_t record[];
};

/* Whether bytes begin with an import record rather than a driver binary. */
static inline bool
hk_agx_import_is_record(const void *data, size_t size)
{
   return size >= 8 && __builtin_memcmp(data, HK_AGX_IMPORT_MAGIC, 8) == 0;
}

/* Device side (hk_agx_import.c): the deserialize path for import records. */
struct vk_device;
struct vk_shader;
VkResult hk_agx_import_deserialize(struct vk_device *vk_dev, const void *data,
                                   size_t size, uint32_t binary_version,
                                   const VkAllocationCallbacks *alloc,
                                   struct vk_shader **out);

#ifdef __cplusplus
}
#endif
