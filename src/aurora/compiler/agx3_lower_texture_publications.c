/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx3_resource_ir.h"
#include "agx3_staging.h"
#include <string.h>

struct publication {
   agx_index coordinates, reference;
   uint32_t value;
   unsigned cost;
};

static bool
same_register_value(agx_index a, agx_index b)
{
   /* Cache/discard annotations describe individual reads, not values. */
   return a.type == b.type && a.value == b.value && a.size == b.size &&
          a.channels_m1 == b.channels_m1 && a.memory == b.memory &&
          a.abs == b.abs && a.neg == b.neg;
}

/* A plain 2D sample reads the first four halves of either XY or XY+ref.
 * Keep the full reservation until the last user. The resource lowerer
 * tracks each read's own width through completion. A comparison (or a 3D
 * sample) still needs an exact match on the third component.
 */
static bool
publication_covers(agx_index available, agx_index required)
{
   return agx_is_null(required) || same_register_value(available, required);
}

static bool
overlaps_register(agx_index a, agx_index b)
{
   return a.type == AGX_INDEX_REGISTER && b.type == AGX_INDEX_REGISTER &&
          a.memory == b.memory &&
          a.value < b.value + agx_index_size_16(b) &&
          b.value < a.value + agx_index_size_16(a);
}

static bool
dest_overlaps_register(const agx_instr *I, unsigned d, agx_index b)
{
   const agx_index a = I->dest[d];
   if (a.type != AGX_INDEX_REGISTER || b.type != AGX_INDEX_REGISTER ||
       a.memory != b.memory)
      return false;

   unsigned a_size = agx_index_size_16(a);
   if (I->op == AGX_OPCODE_DEVICE_LOAD && d == 0) {
      unsigned load_halfs;
      if (I->memory_is_packed) {
         const unsigned bytes = I->format == AGX_FORMAT_I8 ? 1 :
                                I->format == AGX_FORMAT_I16 ? 2 : 4;
         load_halfs = DIV_ROUND_UP(util_bitcount(I->mask) * bytes, 4) * 2;
      } else {
         load_halfs = agx_size_align_16(a.size) * util_bitcount(I->mask);
      }
      a_size = MAX2(a_size, load_halfs);
   }
   return a.value < b.value + agx_index_size_16(b) &&
          b.value < a.value + a_size;
}

/* Native register-only instructions preserve the sampler-private file;
 * keep compound memory/texture operations, control flow, coverage changes
 * and arithmetic publications as region boundaries until their native
 * resource effects are represented. This classifies effects; it does not
 * reorder them.
 */
static bool
preserves_publications(const agx_instr *I)
{
   if (agx_texture_resource(I))
      return true;
   const struct agx_opcode_info *info = &agx_opcodes_info[I->op];
   if (I->agx3_tex_coord_stage || I->nr_dests != 1 ||
       I->dest[0].type != AGX_INDEX_REGISTER || I->dest[0].memory ||
       !info->can_eliminate || !info->can_reorder ||
       info->schedule_class != AGX_SCHEDULE_CLASS_NONE)
      return false;
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_INTERP_AGX3:
   case AGX_OPCODE_ITRCOORDS_AGX3:
   case AGX_OPCODE_RHW_INTERP_AGX3:
   case AGX_OPCODE_LDCF:
      return false;
   default:
      return true;
   }
}

/* M5 staging-copy lookahead also crosses DEVICE_LOAD (which writes only GPRs;
 * destination-overlap checks invalidate any cached register it aliases) while
 * leaving general AGX3B publication reuse unchanged. */
static bool
m5_preserves_staging(const agx_instr *I)
{
   if (preserves_publications(I))
      return true;
   return I->op == AGX_OPCODE_DEVICE_LOAD && I->nr_dests == 1 &&
          I->dest[0].type == AGX_INDEX_REGISTER && !I->dest[0].memory;
}

/* The M5 packer can retain an ordinary XY publication without allocating a
 * separate publication slot or extending any GPR live range. Only match
 * samples that stage just XY, or XY and the same packed explicit level.
 * A comparison also publishes XY at the same base, with its reference
 * at base + 4. It can supply XY but must always stage its own reference.
 * Immediate LOD and offsets are encoded in SMP itself. */
static bool
m5_xy_sample(const agx_instr *I, bool producer, bool allow_packed_level)
{
   const bool split = I->agx3_split_coords;
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->dim == AGX_DIM_2D &&
          I->nr_srcs == (split ? 8 : 6) && !agx_texture_resource(I) &&
          !I->agx3_tex_coords_staged && !I->sparse &&
          (!I->shadow || (producer && I->lod_mode == AGX_LOD_MODE_AUTO_LOD &&
                          !I->offset && I->gather == AGX_GATHER_NONE)) &&
          !I->query_lod && (!I->offset || I->offset_xyz) &&
          I->src[0].type == AGX_INDEX_REGISTER &&
          I->src[0].size == AGX_SIZE_32 &&
          agx_channels(I->src[0]) == (split ? 1 : 2) &&
          (!split || (I->src[6].type == AGX_INDEX_REGISTER &&
                      I->src[6].size == AGX_SIZE_32 &&
                      agx_channels(I->src[6]) == 1)) &&
          (I->lod_mode == AGX_LOD_MODE_AUTO_LOD ||
           (I->lod_mode == AGX_LOD_MODE_LOD_MIN &&
            (I->src[1].type == AGX_INDEX_IMMEDIATE ||
             (allow_packed_level && I->memory_is_packed &&
              I->src[1].type == AGX_INDEX_REGISTER))));
}

/* Plain 2D and 2D-array coordinate publications. Split X/Y can use the
 * wide COPY. A register layer still needs a low PACK_SMPIR source.
 */
static bool
m5_staging_coords(const agx_instr *I)
{
   const bool array = I->dim == AGX_DIM_2D_ARRAY;
   const unsigned count = array ? 3 : 2;
   if (I->agx3_split_coords) {
      if (!array && !agx_is_null(I->src[7]))
         return false;
      for (unsigned c = 0; c < count; ++c) {
         const agx_index coord = agx3_tex_coord(I, c);
         if (c == 2 && agx3_tex_zero_layer(I))
            continue;
         if (coord.type != AGX_INDEX_REGISTER || coord.memory || coord.abs ||
             coord.neg || coord.size != AGX_SIZE_32 ||
             agx_channels(coord) != 1 || (coord.value & 1) ||
             coord.value + 2 > (c < 2 ? 256 : 128))
            return false;
      }
      return true;
   }

   const agx_index coord = I->src[0];
   return coord.type == AGX_INDEX_REGISTER && !coord.memory && !coord.abs &&
          !coord.neg && coord.size == AGX_SIZE_32 &&
          agx_channels(coord) == count && !(coord.value & 1) &&
          coord.value + 2 * count <= 128;
}

static bool
same_staging_coords(const agx_instr *a, const agx_instr *b)
{
   if (a->dim != b->dim)
      return false;

   const unsigned count = a->dim == AGX_DIM_2D_ARRAY ? 3 : 2;
   for (unsigned c = 0; c < count; ++c) {
      if (!same_register_value(agx3_tex_coord(a, c), agx3_tex_coord(b, c)))
         return false;
   }
   return true;
}

static bool
dest_overlaps_coords(const agx_instr *I, unsigned d, const agx_instr *producer)
{
   const unsigned count = producer->dim == AGX_DIM_2D_ARRAY ? 3 : 2;
   for (unsigned c = 0; c < count; ++c) {
      if (dest_overlaps_register(I, d, agx3_tex_coord(producer, c)))
         return true;
   }
   return false;
}

static bool
m5_plain_fetch(const agx_instr *I, bool allow_array)
{
   const bool split = I->agx3_split_coords;
   if ((I->op != AGX_OPCODE_TEXTURE_LOAD &&
        I->op != AGX_OPCODE_IMAGE_LOAD) ||
       (I->dim != AGX_DIM_2D && !(allow_array && I->dim == AGX_DIM_2D_ARRAY)) ||
       I->nr_srcs != (split ? 8 : 6) || I->nr_dests != 1 ||
       I->agx3_tex_coords_staged || I->offset || I->shadow || I->sparse ||
       I->query_lod || I->gather != AGX_GATHER_NONE ||
       I->src[1].type != AGX_INDEX_IMMEDIATE || I->src[1].memory ||
       I->src[1].abs || I->src[1].neg ||
       !((I->lod_mode == AGX_LOD_MODE_AUTO_LOD && I->src[1].value == 0) ||
         (I->lod_mode == AGX_LOD_MODE_LOD_MIN && I->src[1].value <= 31)))
      return false;

   return m5_staging_coords(I);
}

static bool m5_plain_array_sample(const agx_instr *I);

const agx_instr *
agx3_m5_next_fetch(const agx_block *block, const agx_instr *fetch,
                   bool allow_samples, bool same_op_only, bool allow_array)
{
   if (!m5_plain_fetch(fetch, allow_array))
      return NULL;

   /* Immediate levels live in each fetch, outside the shared bank. */
   unsigned intervening_tex = 0;
   const agx_instr *I = fetch;
   for (;;) {
      agx_foreach_dest(I, d) {
         if (dest_overlaps_coords(I, d, fetch))
            return NULL;
      }

      if (I->link.next == &block->instructions)
         return NULL;

      I = list_entry(I->link.next, agx_instr, link);
      if (I->op == AGX_OPCODE_TEXTURE_LOAD ||
          I->op == AGX_OPCODE_IMAGE_LOAD) {
         if (!m5_plain_fetch(I, allow_array))
            return NULL;
         if ((!same_op_only || I->op == fetch->op) &&
             same_staging_coords(fetch, I))
            return I;
         /* Bound live bank hold distance so cached banks never starve the
          * 8-bank fetch file and trigger extra retirement wait carriers. */
         if (++intervening_tex >= 4)
            return NULL;
         continue;
      }
      if (allow_samples && I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         if ((m5_xy_sample(I, false, true) ||
              (allow_array && m5_plain_array_sample(I))) &&
             ++intervening_tex < 4)
            continue;
         return NULL;
      }
      if (!m5_preserves_staging(I))
         return NULL;
   }
}

/* These array samples stage XY and a layer at +6. Gather components,
 * immediate offsets and immediate levels are encoded in SMP. A register
 * level shares the layer's PACK_SMPIR and must remain live as well.
 * SMP reads both descriptors independently of the staged operands.
 */
static bool
m5_plain_array_sample(const agx_instr *I)
{
   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || I->dim != AGX_DIM_2D_ARRAY ||
       I->nr_srcs != (I->agx3_split_coords ? 8 : 6) || I->nr_dests != 1 ||
       I->shadow || (I->offset && !I->offset_xyz) || I->sparse || I->query_lod ||
       I->agx3_tex_coords_staged || agx_texture_resource(I) ||
       !m5_staging_coords(I))
      return false;

   if (I->lod_mode == AGX_LOD_MODE_AUTO_LOD)
      return true;
   if (I->lod_mode != AGX_LOD_MODE_LOD_MIN || I->gather != AGX_GATHER_NONE)
      return false;

   const agx_index level = I->src[1];
   return level.type == AGX_INDEX_IMMEDIATE ||
          (level.type == AGX_INDEX_REGISTER && !level.memory && !level.abs &&
           !level.neg && agx_channels(level) == 1 && level.value < 128 &&
           (level.size == AGX_SIZE_16 ||
            (I->memory_is_packed && level.size == AGX_SIZE_32 &&
             !(level.value & 1))));
}

const agx_instr *
agx3_m5_next_array_sample(const agx_block *block, const agx_instr *sample,
                          bool allow_interleaved)
{
   if (!m5_plain_array_sample(sample))
      return NULL;

   /* Include the producer's own result and partial writes to any input. */
   unsigned intervening_tex = 0;
   const agx_index level = sample->src[1];
   const agx_instr *I = sample;
   while (I->link.next != &block->instructions) {
      agx_foreach_dest(I, d) {
         if (dest_overlaps_coords(I, d, sample) ||
             dest_overlaps_register(I, d, level))
            return NULL;
      }

      I = list_entry(I->link.next, agx_instr, link);
      const bool array = m5_plain_array_sample(I);
      if (array && same_staging_coords(sample, I) &&
          sample->lod_mode == I->lod_mode && level.type == I->src[1].type &&
          (level.type != AGX_INDEX_REGISTER ||
           same_register_value(level, I->src[1])))
         return I;

      /* Only cross relocatable reads that honor the reserved bank mask.
       * Bound the lookahead as for plain fetches and XY samples. */
      if (allow_interleaved &&
          (array || m5_xy_sample(I, false, true) || m5_plain_fetch(I, true)) &&
          ++intervening_tex < 4)
         continue;

      if (!m5_preserves_staging(I))
         return NULL;
   }
   return NULL;
}

const agx_instr *
agx3_m5_next_sample_xy(const agx_block *block, const agx_instr *sample,
                       bool allow_interleaved, bool allow_packed_level)
{
   if (!m5_xy_sample(sample, true, allow_packed_level))
      return NULL;

   const agx_index x = agx3_tex_coord(sample, 0);
   const agx_index y = agx3_tex_coord(sample, 1);
   const bool packed_level = sample->lod_mode == AGX_LOD_MODE_LOD_MIN &&
                             sample->src[1].type == AGX_INDEX_REGISTER;
   unsigned intervening_tex = 0;
   const agx_instr *I = sample;
   for (;;) {
      /* Include the sample's own result and partial register writes. The
       * physical sources can have identical addresses after a redefinition. */
      agx_foreach_dest(I, d) {
         if (dest_overlaps_register(I, d, x) ||
             dest_overlaps_register(I, d, y) ||
             (packed_level && dest_overlaps_register(I, d, sample->src[1])))
            return NULL;
      }

      if (I->link.next == &block->instructions)
         return NULL;

      I = list_entry(I->link.next, agx_instr, link);
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         if (!m5_xy_sample(I, false, allow_packed_level))
            return NULL;
         if (I->lod_mode == sample->lod_mode && I->offset == sample->offset &&
             I->offset_xyz == sample->offset_xyz &&
             same_register_value(agx3_tex_coord(I, 0), x) &&
             same_register_value(agx3_tex_coord(I, 1), y) &&
             (I->lod_mode != AGX_LOD_MODE_LOD_MIN ||
              (packed_level
                  ? same_register_value(I->src[1], sample->src[1])
                  : I->src[1].type == AGX_INDEX_IMMEDIATE)))
            return I;
         if (allow_interleaved && ++intervening_tex < 4)
            continue;
         return NULL;
      }
      if (allow_interleaved &&
          (I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD)) {
         if (m5_plain_fetch(I, false) && ++intervening_tex < 4)
            continue;
         return NULL;
      }
      /* Skip register-only instructions and M5 device loads within the block.
       * Any other publication, memory access, or coverage change ends the group. */
      if (!m5_preserves_staging(I))
         return NULL;
   }
}

/* The XY pair, optional layer at +6 and derivatives at +8..15 all move
 * together. Keep planning, the fixed-bank reservation and emission in
 * agreement.
 */
bool
agx3_m5_banked_2d_grad(const agx_instr *I)
{
   return I->lod_mode == AGX_LOD_MODE_LOD_GRAD && !I->shadow && !I->offset &&
          !I->query_lod &&
          (I->dim == AGX_DIM_2D ||
           (I->dim == AGX_DIM_2D_ARRAY && !I->sparse));
}

/* A plain explicit-level 3D sample stages X, Y and Z at bank + 0/2/4, as
 * the implicit 3D form does, and a register level in the bank + 6 word, as
 * the relocated 2D level sample does. An immediate level is encoded in SMP.
 * The four halves therefore move together as one eight-aligned group.
 * Comparisons, offsets, gradients, minimum clamps, LOD queries, sparse
 * residency and published resources keep their fixed operand layouts. Keep
 * planning and emission in agreement; callers gate the stage and encoding.
 */
bool
agx3_m5_banked_explicit_3d(const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->dim == AGX_DIM_3D &&
          I->lod_mode == AGX_LOD_MODE_LOD_MIN && !I->shadow && !I->offset &&
          !I->query_lod && !I->sparse && I->gather == AGX_GATHER_NONE &&
          !agx_texture_resource(I) && !I->agx3_tex_coords_staged;
}

static bool
m5_grad_sample(const agx_instr *I)
{
   const bool split = I->agx3_split_coords;
   const bool array = I->dim == AGX_DIM_2D_ARRAY;
   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE ||
       (array ? !agx3_m5_banked_2d_grad(I) : I->dim != AGX_DIM_2D) ||
       I->nr_srcs != (split ? 8 : 6) || I->nr_dests != 1 ||
       agx_texture_resource(I) || I->agx3_tex_coords_staged || I->shadow ||
       I->sparse || I->query_lod || I->gather != AGX_GATHER_NONE ||
       (I->offset && !I->offset_xyz) ||
       I->lod_mode != AGX_LOD_MODE_LOD_GRAD)
      return false;

   if (I->src[1].type != AGX_INDEX_REGISTER || I->src[1].memory ||
       I->src[1].abs || I->src[1].neg || I->src[1].size != AGX_SIZE_32 ||
       agx_channels(I->src[1]) != 4 || (I->src[1].value & 1) ||
       I->src[1].value + 6 >= 128)
      return false;

   return (split || !(I->src[0].value & 3)) && m5_staging_coords(I);
}

const agx_instr *
agx3_m5_next_grad_sample(const agx_block *block, const agx_instr *sample,
                         bool allow_interleaved, bool *reuse_grad_out)
{
   if (reuse_grad_out)
      *reuse_grad_out = false;
   if (!m5_grad_sample(sample))
      return NULL;

   const agx_index grad = sample->src[1];
   bool grad_alive = true;
   unsigned intervening_tex = 0;
   const agx_instr *I = sample;
   for (;;) {
      agx_foreach_dest(I, d) {
         if (dest_overlaps_coords(I, d, sample))
            return NULL;
         if (dest_overlaps_register(I, d, grad))
            grad_alive = false;
      }

      if (I->link.next == &block->instructions)
         return NULL;

      I = list_entry(I->link.next, agx_instr, link);
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         if (m5_grad_sample(I)) {
            if (I->offset != sample->offset ||
                I->offset_xyz != sample->offset_xyz ||
                !same_staging_coords(sample, I))
               return NULL;
            if (reuse_grad_out)
               *reuse_grad_out =
                  grad_alive && same_register_value(I->src[1], grad);
            return I;
         }
         if (allow_interleaved && m5_xy_sample(I, false, true) && ++intervening_tex < 4)
            continue;
         return NULL;
      }
      if (allow_interleaved &&
          (I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD)) {
         if (m5_plain_fetch(I, false) && ++intervening_tex < 4)
            continue;
         return NULL;
      }
      if (!m5_preserves_staging(I))
         return NULL;
   }
}
/* This is the relocatable coordinate ABI, independent of shader identity or
 * instruction neighbourhood. Other native operand ABIs still have compound
 * lowering. Arithmetic-to-staging retains its helper-lane provenance.
 */
static bool
has_coordinate_publication(const agx_instr *I)
{
   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || agx_texture_resource(I) ||
       I->agx3_tex_coords_staged || I->dim != AGX_DIM_2D || I->query_lod ||
       (I->offset && !I->offset_xyz) || I->nr_srcs != 6 ||
       I->src[0].type != AGX_INDEX_REGISTER || I->src[0].memory ||
       I->src[0].abs || I->src[0].neg || I->src[0].size != AGX_SIZE_32 ||
       agx_channels(I->src[0]) != 2)
      return false;

   if (I->shadow && (I->src[5].type != AGX_INDEX_REGISTER ||
                    I->src[5].memory || I->src[5].abs || I->src[5].neg ||
                    I->src[5].size != AGX_SIZE_32))
      return false;

   return I->lod_mode == AGX_LOD_MODE_AUTO_LOD ||
          ((I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS ||
            I->lod_mode == AGX_LOD_MODE_LOD_MIN) &&
           I->src[1].type == AGX_INDEX_IMMEDIATE);
}

bool
agx3_lower_texture_publications(agx_context *ctx)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B)
      return false;

   uint32_t next = 0;
   agx_foreach_instr_global(ctx, I)
      next = MAX3(next, agx_texture_resource(I), agx_publication_resource(I));

   bool progress = false;
   agx_foreach_block(ctx, block) {
      /* At most one four-half pair fits per entry. Reserving each available
       * value's aligned footprint bounds future-use overlap by the actual
       * register-file capacity, independently of the number of samples.
       * Eviction ends reuse eligibility; it never removes a required copy.
       */
      struct publication available[AGX3_STAGING_HALFS / 4];
      unsigned count = 0, reserved = 0;
      agx_foreach_instr_in_block_safe(block, I) {
         if (has_coordinate_publication(I)) {
            agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
            agx_index reference = agx_null();
            if (I->shadow) {
               reference = I->src[5];
               reference.channels_m1 = 0;
            }
            unsigned match = count;
            for (unsigned j = 0; j < count; ++j) {
               if (same_register_value(available[j].coordinates, I->src[0]) &&
                   publication_covers(available[j].reference, reference)) {
                  match = j;
                  break;
               }
            }
            uint32_t value;
            if (match < count) {
               const struct publication hit = available[match];
               value = hit.value;
               memmove(&available[match], &available[match + 1],
                        (count - match - 1) * sizeof(*available));
               available[count - 1] = hit;
            } else {
               const unsigned cost = I->shadow ? 8 : 4;
               while (reserved + cost > AGX3_STAGING_HALFS) {
                  reserved -= available[0].cost;
                  memmove(available, available + 1, --count * sizeof(*available));
               }
               agx_publish_texture_agx3(&b, I->src[0], reference, ++next);
               value = next;
               available[count++] = (struct publication){
                  I->src[0], reference, value, cost,
               };
               reserved += cost;
            }
            /* The resource, not its original GPRs, feeds later samples. */
            I->src[0] = agx_get_vec_index(value, AGX_SIZE_32, I->shadow ? 3 : 2);
            I->src[0].type = AGX_INDEX_RESOURCE;
            if (I->shadow)
               I->src[5] = agx_null();
            progress = true;
         }

         if (!preserves_publications(I)) {
            count = reserved = 0;
            continue;
         }
         /* Any overlapping physical definition changes the input value,
          * including an asynchronous sample result or a half-register write.
          */
         for (unsigned j = 0; j < count;) {
            bool overwritten = false;
            agx_foreach_dest(I, d) {
               overwritten |= dest_overlaps_register(I, d, available[j].coordinates) ||
                              dest_overlaps_register(I, d, available[j].reference);
            }
            if (!overwritten) {
               ++j;
               continue;
            }
            reserved -= available[j].cost;
            memmove(&available[j], &available[j + 1],
                     (--count - j) * sizeof(*available));
         }
      }
   }
   return progress;
}

static bool
scalar_publication_source(agx_index src)
{
   return (src.type == AGX_INDEX_NORMAL || src.type == AGX_INDEX_REGISTER) &&
          !src.memory && !src.abs && !src.neg && src.size == AGX_SIZE_32 &&
          agx_channels(src) == 1;
}

static bool
agx3b_scalar_pub_uniform(agx_index src)
{
   return src.type == AGX_INDEX_UNIFORM && !src.memory && !src.abs &&
          !src.neg && src.size == AGX_SIZE_32 && agx_channels(src) == 1 &&
          !(src.value & 1) && src.value < 512;
}

static bool
agx3b_scalar_pub_imm(agx_index src)
{
   return src.type == AGX_INDEX_IMMEDIATE && !src.memory && !src.abs &&
          !src.neg && src.size == AGX_SIZE_32 && agx_channels(src) == 1;
}

static bool
agx3b_scalar_publication_source(agx_index src, bool immutable_uniforms)
{
   return scalar_publication_source(src) || agx3b_scalar_pub_imm(src) ||
          (immutable_uniforms && agx3b_scalar_pub_uniform(src));
}

static agx_index
agx3b_resolve_scalar_pub_source(agx_index src, agx_instr *const *defs,
                                bool immutable_uniforms)
{
   if (src.type != AGX_INDEX_NORMAL || src.memory || src.abs || src.neg ||
       src.size != AGX_SIZE_32 || agx_channels(src) != 1)
      return src;

   agx_instr *def = defs[src.value];
   if (!def || def->nr_dests != 1 || def->dest[0].size != AGX_SIZE_32 ||
       agx_channels(def->dest[0]) != 1)
      return src;

   if (def->op == AGX_OPCODE_MOV_IMM)
      return agx_immediate32((uint32_t)def->imm);

   if (immutable_uniforms && def->op == AGX_OPCODE_MOV && def->nr_srcs == 1 &&
       agx3b_scalar_pub_uniform(def->src[0]))
      return def->src[0];

   return src;
}

static bool
scalar_cube_sample(const agx_instr *I)
{
   if (I->op != AGX_OPCODE_TEXTURE_SAMPLE || I->nr_srcs != 6 ||
       I->nr_dests != 1 || I->dim != AGX_DIM_CUBE || I->shadow || I->offset ||
       I->query_lod || I->sparse || I->gather != AGX_GATHER_NONE ||
       I->lod_mode != AGX_LOD_MODE_AUTO_LOD || I->agx3_tex_coords_staged ||
       I->src[0].type != AGX_INDEX_NORMAL || I->src[0].memory ||
       I->src[0].size != AGX_SIZE_32 || agx_channels(I->src[0]) != 3 ||
       I->src[0].abs || I->src[0].neg ||
       I->src[1].type != AGX_INDEX_IMMEDIATE || I->src[1].value != 0 ||
       !agx_is_null(I->src[5]))
      return false;
   for (unsigned q = 3; q <= 4; ++q) {
      if (I->src[q].type != AGX_INDEX_UNIFORM &&
          I->src[q].type != AGX_INDEX_IMMEDIATE)
         return false;
   }
   return true;
}

bool
agx3_lower_scalar_cube_coordinates(agx_context *ctx)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B ||
       ctx->stage != MESA_SHADER_FRAGMENT || ctx->is_preamble || !ctx->alloc)
      return false;

   bool has_candidate = false;
   agx_foreach_instr_global(ctx, I) {
      if (scalar_cube_sample(I)) {
         has_candidate = true;
         break;
      }
   }
   if (!has_candidate)
      return false;

   agx_instr *stack_defs[1024];
   BITSET_DECLARE(stack_vector_uses, 1024);
   agx_instr **defs = ctx->alloc <= ARRAY_SIZE(stack_defs)
                         ? stack_defs
                         : calloc(ctx->alloc, sizeof(*defs));
   BITSET_WORD *vector_uses =
      ctx->alloc <= 1024 ? stack_vector_uses : BITSET_CALLOC(ctx->alloc);
   if (!defs || !vector_uses) {
      if (vector_uses != stack_vector_uses)
         free(vector_uses);
      if (defs != stack_defs)
         free(defs);
      return false;
   }
   if (defs == stack_defs)
      memset(stack_defs, 0, ctx->alloc * sizeof(*defs));
   if (vector_uses == stack_vector_uses)
      memset(stack_vector_uses, 0, BITSET_BYTES(ctx->alloc));
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         defs[I->dest[d].value] = I;
      bool scalar_sample = scalar_cube_sample(I);
      agx_foreach_ssa_src(I, q) {
         if (q != 0 || !scalar_sample)
            BITSET_SET(vector_uses, I->src[q].value);
      }
   }

   bool progress = false;
   agx_foreach_instr_global_safe(ctx, I) {
      if (!scalar_cube_sample(I))
         continue;
      if (BITSET_TEST(vector_uses, I->src[0].value))
         continue;
      agx_instr *collect = defs[I->src[0].value];
      if (!collect || collect->op != AGX_OPCODE_COLLECT ||
          collect->nr_srcs != 3)
         continue;
      bool eligible = true;
      for (unsigned c = 0; c < 3; ++c) {
         agx_index src = collect->src[c];
         eligible &= scalar_publication_source(src) &&
                     (src.type != AGX_INDEX_REGISTER || src.value <= 126);
      }
      if (!eligible)
         continue;
      agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
      agx_instr *sample = agx_alloc_instr(&b, I->op, 1, 8);
      memcpy(&sample->op, &I->op, sizeof(*I) - offsetof(agx_instr, op));
      sample->nr_srcs = 8;
      sample->dest[0] = I->dest[0];
      memcpy(sample->src, I->src, 6 * sizeof(agx_index));
      sample->src[0] = collect->src[0];
      sample->src[6] = collect->src[1];
      sample->src[7] = collect->src[2];
      sample->agx3_cube_scalar_coords = true;
      if (!ctx->collect_split_hints.data)
         util_dynarray_init(&ctx->collect_split_hints, ctx);
      agx_instr *hint = agx_alloc_instr(&b, AGX_OPCODE_COLLECT, 1, 3);
      hint->dest[0] = collect->dest[0];
      for (unsigned c = 0; c < 3; ++c)
         hint->src[c] = collect->src[c];
      util_dynarray_append(&ctx->collect_split_hints, hint);
      agx_builder_insert(&b.cursor, sample);
      agx_remove_instruction(I);
      progress = true;
   }
   if (vector_uses != stack_vector_uses)
      free(vector_uses);
   if (defs != stack_defs)
      free(defs);
   return progress;
}

/* An M5 texel fetch stages its coordinates with one COPY per component, and a
 * multisampled or array read publishes its sample index or layer with
 * PACK_SMPIR, so the read never needs its coordinates as a contiguous vector.
 * A filtered 2D sample stages x and y with one COPY each as well; its level,
 * bias, gradient, offset and comparison operands stage on their own. A
 * collected vector per read costs a GPR move for every component that already
 * lives elsewhere: a depth pyramid that reads four samples at each of four
 * texels moves three words before each of its sixteen reads, and a filtered
 * shadow lookup moves both coordinates of every tap. Hand the read the
 * components themselves. */
static bool
split_coords_candidate(const agx_instr *I)
{
   if (I->nr_srcs != 6 || I->nr_dests != 1 || I->agx3_tex_coords_staged ||
       I->agx3_split_coords || I->agx3_cube_scalar_coords || I->query_lod ||
       I->sparse || I->src[0].type != AGX_INDEX_NORMAL || I->src[0].memory ||
       I->src[0].abs || I->src[0].neg || I->src[0].size != AGX_SIZE_32)
      return false;

   if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
      return (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_ARRAY ||
              I->dim == AGX_DIM_3D) &&
             agx_channels(I->src[0]) == (I->dim == AGX_DIM_2D ? 2 : 3);
   }

   return (I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD) &&
          !I->offset && !I->shadow && I->gather == AGX_GATHER_NONE &&
          (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_MS ||
           I->dim == AGX_DIM_2D_ARRAY || I->dim == AGX_DIM_3D) &&
          agx_channels(I->src[0]) == (I->dim == AGX_DIM_2D ? 2 : 3) &&
          agx_is_null(I->src[5]);
}

static bool
split_texture_coordinates(agx_context *ctx, bool zero_only)
{
   if ((ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B &&
        ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C) ||
       ctx->is_preamble)
      return false;

   /* G18G re-encodes the vector-coordinate fetch/sample forms. Its emitter
    * publishes components from consecutive registers and does not consume
    * the eight-source split-coordinate representation used by M5. Keep the
    * collect so register allocation preserves that input layout.
    */
   if (agx_is_g18g(&ctx->key->dev))
      return false;

   /* Every M5 stage and every non-task AGX3B stage stages its fetch and sample
    * coordinates (agx3_pack_binary.c). */
   switch (ctx->stage) {
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_FRAGMENT:
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_TESS_CTRL:
   case MESA_SHADER_GEOMETRY:
   case MESA_SHADER_MESH:
      break;
   case MESA_SHADER_TASK:
      if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C)
         return false;
      break;
   default:
      return false;
   }

   if (!ctx->alloc)
      return false;

   bool has_candidate = false;
   agx_foreach_instr_global(ctx, I) {
      if (split_coords_candidate(I) &&
          (!zero_only || agx3_standalone_layer(I))) {
         has_candidate = true;
         break;
      }
   }
   if (!has_candidate)
      return false;

   agx_instr *stack_defs[1024];
   unsigned stack_fetches[1024];
   agx_instr **defs = ctx->alloc <= ARRAY_SIZE(stack_defs)
                         ? stack_defs
                         : calloc(ctx->alloc, sizeof(*defs));
   if (!defs)
      return false;

   /* In a fragment shader a group of framebuffer reads often shares one
    * coordinate vector. Keep it grouped for the sample scheduler, then
    * split it normally. Splitting these early increased fragment spills.
    */
   const bool group_fetches = zero_only && ctx->stage == MESA_SHADER_FRAGMENT;
   unsigned *fetches =
      !group_fetches ? NULL
                     : (ctx->alloc <= ARRAY_SIZE(stack_fetches)
                           ? stack_fetches
                           : calloc(ctx->alloc, sizeof(*fetches)));
   if (group_fetches && !fetches) {
      if (defs != stack_defs)
         free(defs);
      return false;
   }
   if (defs == stack_defs)
      memset(stack_defs, 0, ctx->alloc * sizeof(*defs));
   if (fetches == stack_fetches)
      memset(stack_fetches, 0, ctx->alloc * sizeof(*fetches));

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         defs[I->dest[d].value] = I;
      if (fetches && (I->op == AGX_OPCODE_TEXTURE_LOAD ||
                      I->op == AGX_OPCODE_IMAGE_LOAD) &&
          I->src[0].type == AGX_INDEX_NORMAL)
         fetches[I->src[0].value]++;
   }

   bool progress = false;
   agx_foreach_instr_global_safe(ctx, I) {
      if (!split_coords_candidate(I))
         continue;
      if (zero_only && (!agx3_standalone_layer(I) ||
                        (fetches && I->op != AGX_OPCODE_TEXTURE_SAMPLE &&
                         fetches[I->src[0].value] > 1)))
         continue;

      const unsigned n = agx_channels(I->src[0]);
      agx_instr *collect = defs[I->src[0].value];
      if (!collect || collect->op != AGX_OPCODE_COLLECT ||
          collect->nr_srcs != n)
         continue;
      if (zero_only) {
         if (collect->src[2].type != AGX_INDEX_NORMAL)
            continue;
         const agx_instr *layer = defs[collect->src[2].value];
         if (!layer || layer->op != AGX_OPCODE_MOV_IMM || layer->imm)
            continue;
      }

      bool eligible = true;
      for (unsigned c = 0; c < n; ++c) {
         eligible &= collect->src[c].type == AGX_INDEX_NORMAL &&
                     scalar_publication_source(collect->src[c]);
         /* A component that is also another operand (a level, a reference
          * or an offset word) would name that operand's register: its own
          * staging may then discard the register before or after the
          * coordinate COPY reads it. Keep the vector. */
         for (unsigned s = 1; s < 6; ++s) {
            eligible &= I->src[s].type != AGX_INDEX_NORMAL ||
                        I->src[s].value != collect->src[c].value;
         }
      }
      if (!eligible)
         continue;

      agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
      agx_instr *split = agx_alloc_instr(&b, I->op, 1, 8);
      memcpy(&split->op, &I->op, sizeof(*I) - offsetof(agx_instr, op));
      split->nr_srcs = 8;
      split->dest[0] = I->dest[0];
      memcpy(split->src, I->src, 6 * sizeof(agx_index));
      for (unsigned c = 0; c < 3; ++c) {
         agx_index component = c < n ? collect->src[c] : agx_null();
         /* Liveness is recomputed by RA; drop the collect's annotations. */
         component.kill = component.cache = component.discard = false;
         split->src[c ? c + 5 : 0] = component;
      }
      split->agx3_split_coords = true;
      if (zero_only)
         split->src[7] = agx_zero();

      /* A fetch keeps the vector's placement as an RA affinity hint: where
       * the components can sit together, allocation matches the vector's. A
       * sample does not: filter taps pair each coordinate with several
       * others (a PCF footprint reads x0 with y0 and y1, x1 with both), so a
       * pair hint per tap only constrains where the coordinates may live. */
      if (I->op == AGX_OPCODE_TEXTURE_LOAD ||
          I->op == AGX_OPCODE_IMAGE_LOAD) {
         if (!ctx->collect_split_hints.data)
            util_dynarray_init(&ctx->collect_split_hints, ctx);
         /* Only XY needs a placement hint if the layer becomes a literal. */
         const unsigned words = zero_only ? 2 : n;
         agx_instr *hint = agx_alloc_instr(&b, AGX_OPCODE_COLLECT, 1, words);
         hint->dest[0] = collect->dest[0];
         hint->dest[0].channels_m1 = words - 1;
         for (unsigned c = 0; c < words; ++c)
            hint->src[c] = collect->src[c];
         util_dynarray_append(&ctx->collect_split_hints, hint);
      }

      agx_builder_insert(&b.cursor, split);
      agx_remove_instruction(I);
      progress = true;
   }
   if (fetches != stack_fetches)
      free(fetches);
   if (defs != stack_defs)
      free(defs);
   return progress;
}

bool
agx3_split_texture_coordinates(agx_context *ctx)
{
   return split_texture_coordinates(ctx, false);
}

bool
agx3_fold_m5_zero_layers(agx_context *ctx)
{
   return ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
          split_texture_coordinates(ctx, true);
}

/* The packer computed every cube sample's CEM in one shared scratch above
 * the allocation, eight halves the file had to leave free. A cube array
 * stages CEM's face in a seven-bit PACK_SMPIR field
 * (agx3_tex_stage_cube_array_layer), so for cube arrays that scratch had to
 * sit below half 128 and capped the whole register file at 112 halves.
 *
 * Give each cube sample its own scratch instead: an undefined four-word
 * vector the sample reads, which RA places clear of every value live at the
 * sample, below half 128 for a cube array (texture_gpr). Its definition
 * emits no code. Run right before RA, so the scratch lives for this one
 * instruction. A bias with minimum also packs a word above the allocation
 * and keeps the shared scratch, as do scalar-coordinate cube samples. */
bool
agx3_reserve_cube_scratch(agx_context *ctx)
{
   if (!agx_isa_is_agx3(ctx->key->dev.encoding) || ctx->key->dev.emit_agx3d)
      return false;

   bool progress = false;
   agx_foreach_instr_global_safe(ctx, I) {
      if (I->op != AGX_OPCODE_TEXTURE_SAMPLE ||
          (I->dim != AGX_DIM_CUBE && I->dim != AGX_DIM_CUBE_ARRAY) ||
          I->nr_srcs != 6 || I->nr_dests != 1 ||
          I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN)
         continue;

      agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
      agx_index scratch = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_instr *collect = agx_collect_to(&b, scratch, 4);
      agx_foreach_src(collect, c)
         collect->src[c] = agx_undef(AGX_SIZE_32);

      agx_instr *sample = agx_alloc_instr(&b, I->op, 1, 7);
      memcpy(&sample->op, &I->op, sizeof(*I) - offsetof(agx_instr, op));
      sample->nr_srcs = 7;
      sample->dest[0] = I->dest[0];
      memcpy(sample->src, I->src, 6 * sizeof(agx_index));
      sample->src[6] = scratch;
      agx_builder_insert(&b.cursor, sample);
      agx_remove_instruction(I);
      progress = true;
   }
   return progress;
}

static bool
ssa_preserves_publications(const agx_instr *I)
{
   if (agx_texture_resource(I))
      return true;
   const struct agx_opcode_info *info = &agx_opcodes_info[I->op];
   if (I->agx3_tex_coord_stage || !I->nr_dests ||
       !info->can_eliminate || !info->can_reorder ||
       info->schedule_class != AGX_SCHEDULE_CLASS_NONE)
      return false;
   /* SPLIT/collect are SSA wiring, not native resource effects. In particular,
    * splitting a texture result must not discard its still-live coordinates.
    */
   agx_foreach_dest(I, d) {
      if ((I->dest[d].type != AGX_INDEX_NORMAL &&
           I->dest[d].type != AGX_INDEX_NULL) || I->dest[d].memory)
         return false;
   }
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_INTERP_AGX3:
   case AGX_OPCODE_ITRCOORDS_AGX3:
   case AGX_OPCODE_RHW_INTERP_AGX3:
   case AGX_OPCODE_LDCF:
      return false;
   default:
      return true;
   }
}

/* The level operand a scalar publication can keep: an implicit level, or an
 * immediate bias or level, in a fragment shader; an immediate level 0 in a
 * compute shader. lod_mode shares a union with imm, and src[1] is the level
 * operand only of a sample, so call this only for a TEXTURE_SAMPLE with its
 * six sources. */
static bool
scalar_publication_lod_ok(const agx_instr *I, bool compute)
{
   assert(I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->nr_srcs == 6);
   if (compute)
      return I->lod_mode == AGX_LOD_MODE_LOD_MIN &&
             I->src[1].type == AGX_INDEX_IMMEDIATE && I->src[1].value == 0;

   return I->lod_mode == AGX_LOD_MODE_AUTO_LOD ||
          ((I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS ||
            I->lod_mode == AGX_LOD_MODE_LOD_MIN) &&
           I->src[1].type == AGX_INDEX_IMMEDIATE);
}

static bool
scalar_texture_publication_candidate(const agx_instr *I, bool m5, bool compute)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE && !agx_texture_resource(I) &&
          !I->agx3_tex_coords_staged &&
          I->dim == (m5 ? AGX_DIM_3D : AGX_DIM_2D) && !I->query_lod &&
          (!I->offset || I->offset_xyz) && I->nr_dests == 1 && I->nr_srcs == 6 &&
          I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].memory &&
          !I->src[0].abs && !I->src[0].neg && I->src[0].size == AGX_SIZE_32 &&
          agx_channels(I->src[0]) == (m5 ? 3 : 2) &&
          (!compute ||
           (!I->shadow && !I->sparse && I->gather == AGX_GATHER_NONE &&
            (!I->offset ||
             (I->src[5].type == AGX_INDEX_IMMEDIATE &&
              I->src[5].value == I->offset_xyz)))) &&
          (!m5 || (I->dest[0].size == AGX_SIZE_32 &&
                   !I->shadow && !I->offset && !I->sparse &&
                   I->gather == AGX_GATHER_NONE &&
                   I->lod_mode == AGX_LOD_MODE_AUTO_LOD)) &&
          scalar_publication_lod_ok(I, compute);
}

bool
agx3_lower_scalar_texture_publications(agx_context *ctx)
{
   const bool m5 = ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C;
   const bool compute = ctx->stage == MESA_SHADER_COMPUTE;
   if ((!m5 && ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B) ||
       agx_is_g18g(&ctx->key->dev) ||
       (ctx->stage != MESA_SHADER_FRAGMENT && (m5 || !compute)) ||
       ctx->is_preamble || !ctx->alloc)
      return false;

   bool has_candidate = false;
   agx_foreach_instr_global(ctx, I) {
      if (scalar_texture_publication_candidate(I, m5, compute)) {
         has_candidate = true;
         break;
      }
   }
   if (!has_candidate)
      return false;

   agx_instr *stack_defs[1024];
   agx_instr **defs = ctx->alloc <= ARRAY_SIZE(stack_defs)
                         ? stack_defs
                         : calloc(ctx->alloc, sizeof(*defs));
   if (!defs)
      return false;
   if (defs == stack_defs)
      memset(stack_defs, 0, ctx->alloc * sizeof(*defs));
   bool immutable_uniforms = true;
   uint32_t next = 0;
   agx_foreach_instr_global(ctx, I) {
      immutable_uniforms &= I->op != AGX_OPCODE_UNIFORM_STORE &&
                            I->op != AGX_OPCODE_UNIFORM_FADD_AGX3 &&
                            I->op != AGX_OPCODE_UNIFORM_FMUL_AGX3 &&
                            I->op != AGX_OPCODE_UNIFORM_FFMA_AGX3;
      next = MAX3(next, agx_texture_resource(I), agx_publication_resource(I));
      agx_foreach_ssa_dest(I, d)
         defs[I->dest[d].value] = I;
   }

   struct scalar_publication {
      agx_index x, y, reference;
      uint32_t value;
      unsigned cost;
   };
   bool progress = false;
   agx_foreach_block(ctx, block) {
      struct scalar_publication available[AGX3_STAGING_HALFS / 4];
      unsigned count = 0, reserved = 0;
      agx_foreach_instr_in_block_safe(block, I) {
         bool eligible = scalar_texture_publication_candidate(I, m5, compute);
         agx_instr *collect = eligible ? defs[I->src[0].value] : NULL;
         eligible &= collect && collect->op == AGX_OPCODE_COLLECT &&
                     collect->nr_srcs == (m5 ? 3 : 2) &&
                     (!m5 || scalar_publication_source(collect->src[2])) &&
                     (m5 ? (scalar_publication_source(collect->src[0]) &&
                            scalar_publication_source(collect->src[1]) &&
                            (!I->shadow || scalar_publication_source(I->src[5])))
                         : (agx3b_scalar_publication_source(collect->src[0],
                                                            immutable_uniforms) &&
                            agx3b_scalar_publication_source(collect->src[1],
                                                            immutable_uniforms) &&
                            (!I->shadow ||
                             agx3b_scalar_publication_source(
                                I->src[5], immutable_uniforms))));
         if (eligible) {
            agx_index x = m5 ? collect->src[0]
                             : agx3b_resolve_scalar_pub_source(
                                  collect->src[0], defs, immutable_uniforms);
            agx_index y = m5 ? collect->src[1]
                             : agx3b_resolve_scalar_pub_source(
                                  collect->src[1], defs, immutable_uniforms);
            agx_index reference =
               m5 ? collect->src[2]
                  : I->shadow ? agx3b_resolve_scalar_pub_source(
                                   I->src[5], defs, immutable_uniforms)
                              : agx_null();
            unsigned match = count;
            for (unsigned j = 0; j < count; ++j) {
               if (same_register_value(available[j].x, x) &&
                   same_register_value(available[j].y, y) &&
                   publication_covers(available[j].reference, reference)) {
                  match = j;
                  break;
               }
            }
            uint32_t value;
            if (match < count) {
               const struct scalar_publication hit = available[match];
               value = hit.value;
               memmove(&available[match], &available[match + 1],
                       (count - match - 1) * sizeof(*available));
               available[count - 1] = hit;
            } else {
               const unsigned cost = (m5 || I->shadow) ? 8 : 4;
               while (reserved + cost > AGX3_STAGING_HALFS) {
                  reserved -= available[0].cost;
                  memmove(available, available + 1, --count * sizeof(*available));
               }
               agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
               /* The M5 publication stages x, y and z with the wide scalar
                * COPY, which reads the whole register file, so it reads
                * them where they live. */
               agx_publish_texture_scalar_agx3(&b, x, y, reference, ++next);
               value = next;
               available[count++] = (struct scalar_publication){
                  x, y, reference, value, cost,
               };
               reserved += cost;
            }
            I->src[0] = agx_get_vec_index(value, AGX_SIZE_32, (m5 || I->shadow) ? 3 : 2);
            I->src[0].type = AGX_INDEX_RESOURCE;
            if (I->shadow)
               I->src[5] = agx_null();
            progress = true;
         }
         if (!ssa_preserves_publications(I))
            count = reserved = 0;
      }
   }
   if (defs != stack_defs)
      free(defs);
   return progress;
}

static bool
texture_publications_fit(agx_context *ctx)
{
   unsigned count = 0, capacity = 0, use_capacity = 0, max_id = 0;
   agx_foreach_instr_global(ctx, I) {
      count++;
      capacity += I->agx3_tex_coord_start || agx_is_texture_publication(I);
      use_capacity += I->agx3_tex_coords_staged || agx_texture_resource(I);
      max_id = MAX3(max_id, agx_publication_resource(I), agx_texture_resource(I));
   }
   void *mem = ralloc_context(NULL);
   struct agx3_resource_value *values =
      rzalloc_array(mem, struct agx3_resource_value, capacity);
   struct agx3_resource_use *uses =
      rzalloc_array(mem, struct agx3_resource_use, use_capacity);
   struct agx3_slot_instr *base =
      rzalloc_array(mem, struct agx3_slot_instr, count);
   uint32_t *ids = rzalloc_array(mem, uint32_t, max_id + 1);
   uint16_t *placements = rzalloc_array(mem, uint16_t, capacity);
   bool ok = false;
   if (!mem || !values || !uses || !base || !ids || !placements)
      goto done;
   unsigned value_count = 0, use_count = 0, k = 0, active = UINT32_MAX;
   unsigned active_halves = 4;
   agx_foreach_instr_global(ctx, I) {
      base[k].is_async = I->agx3_tex_coord_start ||
         (agx_is_texture_publication(I) && !I->agx3_tex_coords_staged) ||
         I->op == AGX_OPCODE_TEXTURE_SAMPLE;
      if (I->agx3_tex_coord_start) {
         if (active != UINT32_MAX)
            goto done;
         active = value_count++;
         active_halves = 4;
         values[active] = (struct agx3_resource_value){
            .producer = k, .halves = 4, .alignment = 4,
            .fixed_base = I->op == AGX_OPCODE_FFMA ? UINT16_MAX : 0,
         };
      }
      if (I->agx3_tex_coord_stage && I->agx3_tex_coord_component == 2)
         active_halves = 6;
      if (agx_is_texture_publication(I)) {
         const bool scalar = I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3;
         if (!I->imm || ids[I->imm])
            goto done;
         if (I->agx3_tex_coords_staged) {
            if (active == UINT32_MAX)
               goto done;
            if (scalar && !agx_is_null(I->src[2]))
               active_halves = 6;
            values[active].halves = active_halves;
            values[active].fixed_base = UINT16_MAX;
            ids[I->imm] = active + 1;
            active = UINT32_MAX;
         } else {
            ids[I->imm] = ++value_count;
            values[value_count - 1] = (struct agx3_resource_value){
               .producer = k,
               .halves = agx_is_null(I->src[scalar ? 2 : 1]) ? 4 : 6,
               .alignment = 4, .fixed_base = UINT16_MAX,
            };
         }
      } else if (I->agx3_tex_coords_staged) {
         if (active == UINT32_MAX)
            goto done;
         uses[use_count++] = (struct agx3_resource_use){
            .instruction = k, .value = active, .count = 4,
            .through_completion = true,
         };
         active = UINT32_MAX;
      }
      unsigned id = agx_texture_resource(I);
      if (id) {
         if (!ids[id])
            goto done;
         uses[use_count++] = (struct agx3_resource_use){
            .instruction = k, .value = ids[id] - 1,
            .count = agx_index_size_16(I->src[0]), .through_completion = true,
         };
      }
      k++;
   }
   ok = active == UINT32_MAX &&
      agx3_resource_lower(values, value_count, uses, use_count, base, count,
                           AGX3_STAGING_HALFS, placements, base);
done:
   ralloc_free(mem);
   return ok;
}

/* Non-published texture and image operations stage their operands at a fixed
 * sampler-private bank that the resource allocator does not reserve. */
static bool
staging_without_resource(const agx_instr *I)
{
   return (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
           I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_WRITE ||
           I->op == AGX_OPCODE_BLOCK_IMAGE_STORE) &&
          !agx_texture_resource(I) && !I->agx3_tex_coords_staged;
}

static bool
fma_staging_producer(const agx_instr *I, bool immutable_uniforms)
{
   if (!I || I->nr_dests != 1 ||
       I->dest[0].type != AGX_INDEX_NORMAL || I->dest[0].size != AGX_SIZE_32 ||
       agx_channels(I->dest[0]) != 1 || I->agx3_tex_coord_stage)
      return false;

   if (I->op == AGX_OPCODE_PERSP_MUL_AGX3) {
      if (I->saturate || I->nr_srcs != 2 || I->imm > 0x7f)
         return false;
      for (unsigned i = 0; i < 2; ++i) {
         const agx_index src = I->src[i];
         if (src.type != AGX_INDEX_NORMAL || src.size != AGX_SIZE_32 ||
             agx_channels(src) != 1 || src.memory || src.abs || src.neg)
            return false;
      }
      return true;
   }

   const bool fma = I->op == AGX_OPCODE_FFMA;
   if (I->op != AGX_OPCODE_FADD && I->op != AGX_OPCODE_FMUL && !fma)
      return false;
   const unsigned count = fma ? 3 : 2;
   if (I->nr_srcs != count)
      return false;

   unsigned regs = 0, imms = 0;
   for (unsigned i = 0; i < count; ++i) {
      const agx_index src = I->src[i];
      if (agx_channels(src) != 1 || src.memory)
         return false;
      if (src.type == AGX_INDEX_IMMEDIATE) {
         if (src.size != AGX_SIZE_16 || src.abs || src.neg ||
             src.value >= 256)
            return false;
         imms++;
      } else if (src.type == AGX_INDEX_UNIFORM) {
         /* AGX3B supports 9-bit aligned 32-bit uniforms (0..510) with native
          * .abs/.neg source modifiers across staged FADD/FMUL/FFMA. */
         if (!immutable_uniforms || src.size != AGX_SIZE_32 ||
             src.value >= 512 || (src.value & 1))
            return false;
      } else if (src.type == AGX_INDEX_NORMAL) {
         if (src.size != AGX_SIZE_32)
            return false;
         regs++;
      } else {
         return false;
      }
   }
   /* Require at least one GPR operand, at most one immediate, and at least
    * one GPR multiplicand on FFMA (refusing U*U+R and multi-immediate forms
    * while admitting R*U+U, R*U+imm, R*imm+U, R*R+U, R*R+imm, R*U+R, etc.). */
   if (regs == 0 || imms > (fma ? 2u : 1u))
      return false;
   if (fma && I->src[0].type != AGX_INDEX_NORMAL &&
       I->src[1].type != AGX_INDEX_NORMAL)
      return false;
   return true;
}

bool
agx3_fuse_fma_texture_publications(agx_context *ctx)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B ||
       (ctx->stage != MESA_SHADER_FRAGMENT &&
        ctx->stage != MESA_SHADER_COMPUTE) ||
       ctx->is_preamble || !ctx->alloc ||
       (ctx->stage == MESA_SHADER_FRAGMENT &&
        ctx->key->fs.ignore_tib_dependencies))
      return false;
   bool has_pub = false;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3 &&
          !I->agx3_tex_coords_staged && I->nr_srcs == 3) {
         has_pub = true;
         break;
      }
   }
   if (!has_pub)
      return false;
   agx_instr *stack_defs[1024];
   agx_block *stack_def_block[1024];
   unsigned stack_uses[1024];
   agx_instr **defs = ctx->alloc <= ARRAY_SIZE(stack_defs)
                         ? stack_defs
                         : calloc(ctx->alloc, sizeof(*defs));
   agx_block **def_block = ctx->alloc <= ARRAY_SIZE(stack_def_block)
                              ? stack_def_block
                              : calloc(ctx->alloc, sizeof(*def_block));
   unsigned *uses = ctx->alloc <= ARRAY_SIZE(stack_uses)
                       ? stack_uses
                       : calloc(ctx->alloc, sizeof(*uses));
   if (!defs || !def_block || !uses) {
      if (uses != stack_uses)
         free(uses);
      if (def_block != stack_def_block)
         free(def_block);
      if (defs != stack_defs)
         free(defs);
      return false;
   }
   if (defs == stack_defs)
      memset(stack_defs, 0, ctx->alloc * sizeof(*defs));
   if (def_block == stack_def_block)
      memset(stack_def_block, 0, ctx->alloc * sizeof(*def_block));
   if (uses == stack_uses)
      memset(stack_uses, 0, ctx->alloc * sizeof(*uses));
   bool immutable = true;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         immutable &= I->op != AGX_OPCODE_UNIFORM_STORE &&
                      I->op != AGX_OPCODE_UNIFORM_FADD_AGX3 &&
                      I->op != AGX_OPCODE_UNIFORM_FMUL_AGX3 &&
                      I->op != AGX_OPCODE_UNIFORM_FFMA_AGX3;
         agx_foreach_ssa_src(I, i)
            uses[I->src[i].value]++;
         agx_foreach_ssa_dest(I, i) {
            defs[I->dest[i].value] = I;
            def_block[I->dest[i].value] = block;
         }
      }
   }
   bool measured = false;
   bool progress = false;
   unsigned demand = 0;
   agx_foreach_block(ctx, pub_block) {
      agx_foreach_instr_in_block_safe(pub_block, publication) {
      if (publication->op != AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3 ||
          publication->agx3_tex_coords_staged ||
          publication->nr_srcs != 3)
         continue;
      const unsigned ncomps = agx_is_null(publication->src[2]) ? 2 : 3;
      agx_instr *producer[3] = {NULL, NULL, NULL};
      unsigned eligible_mask = 0;
      for (unsigned c = 0; c < ncomps; ++c) {
         const agx_index src = publication->src[c];
         if (src.type != AGX_INDEX_NORMAL || src.size != AGX_SIZE_32 ||
             agx_channels(src) != 1 || src.abs || src.neg || src.memory ||
             uses[src.value] != 1 || def_block[src.value] != pub_block ||
             !fma_staging_producer(defs[src.value], immutable))
            continue;
         agx_instr *P = defs[src.value];
         bool dup = false;
         for (unsigned p = 0; p < c; ++p)
            dup |= producer[p] == P;
         if (dup)
            continue;
         producer[c] = P;
         eligible_mask |= BITFIELD_BIT(c);
      }
      if (!eligible_mask)
         continue;

      /* Walk pub_block up to publication. Any producer before a barrier or
       * control-flow/coverage boundary cannot move past it; clear those bits
       * while keeping later producers in the same block eligible. */
      unsigned seen_mask = 0;
      bool crosses_staging = false;
      agx_foreach_instr_in_block(pub_block, I) {
         if (I == publication)
            break;
         bool matched = false;
         for (unsigned c = 0; c < ncomps; ++c) {
            if ((eligible_mask & BITFIELD_BIT(c)) && I == producer[c]) {
               seen_mask |= BITFIELD_BIT(c);
               matched = true;
               break;
            }
         }
         if (matched)
            continue;
         if (seen_mask &&
             (I->op == AGX_OPCODE_BEGIN_CF ||
              agx_opcodes_info[I->op].schedule_class ==
                 AGX_SCHEDULE_CLASS_INVALID ||
              agx_opcodes_info[I->op].schedule_class ==
                 AGX_SCHEDULE_CLASS_BARRIER ||
              (agx_opcodes_info[I->op].schedule_class ==
                  AGX_SCHEDULE_CLASS_COVERAGE &&
               (!I->nr_dests || !agx_opcodes_info[I->op].can_reorder)))) {
            eligible_mask &= ~seen_mask;
            seen_mask = 0;
         } else if (seen_mask == eligible_mask && staging_without_resource(I)) {
            crosses_staging = true;
         }
      }
      eligible_mask &= seen_mask;
      if (!eligible_mask)
         continue;

      /* Record original block positions of the remaining eligible producers
       * so rollback restores exact instruction order even for adjacent ops. */
      agx_instr *orig_order[3] = {NULL, NULL, NULL};
      struct list_head *orig_prev[3] = {NULL, NULL, NULL};
      unsigned nfused = 0;
      agx_foreach_instr_in_block(pub_block, I) {
         if (I == publication)
            break;
         for (unsigned c = 0; c < ncomps; ++c) {
            if ((eligible_mask & BITFIELD_BIT(c)) && I == producer[c]) {
               orig_order[nfused] = I;
               orig_prev[nfused] = I->link.prev;
               nfused++;
               break;
            }
         }
      }
      if (!nfused)
         continue;

      if (!measured) {
         agx_compute_liveness(ctx);
         demand = agx_calc_register_demand(ctx, false);
         measured = true;
      }

      const bool all_fused = eligible_mask == BITFIELD_MASK(ncomps);
      const bool can_hoist = all_fused && ncomps == 2 && !crosses_staging;
      struct list_head *publication_prev = publication->link.prev;
      struct list_head *publication_next = publication->link.next;
      struct list_head *hoist_anchor =
         can_hoist ? orig_order[1]->link.next : publication_next;
      if (hoist_anchor == &publication->link)
         hoist_anchor = publication_next;

      agx_index dest[3];
      agx_index src[3];
      for (unsigned c = 0; c < ncomps; ++c) {
         src[c] = publication->src[c];
         if (eligible_mask & BITFIELD_BIT(c))
            dest[c] = producer[c]->dest[0];
      }

      /* Hoisting the publication to its producers is only valid when all
       * components are fused (no unfused register defined in between) and no
       * unstaged texture/image op intervenes. Otherwise sink fused producers
       * directly before publication. */
      for (unsigned late = can_hoist ? 0 : 1; late < 2; ++late) {
         struct list_head *anchor = late ? publication_next : hoist_anchor;
         list_del(&publication->link);
         bool started = false;
         for (unsigned c = 0; c < ncomps; ++c) {
            if (!(eligible_mask & BITFIELD_BIT(c)))
               continue;
            list_del(&producer[c]->link);
            list_addtail(&producer[c]->link, anchor);
            producer[c]->dest[0] = agx_null();
            producer[c]->dest[0].size = AGX_SIZE_32;
            publication->src[c] = agx_null();
            producer[c]->agx3_tex_coord_stage = true;
            producer[c]->agx3_tex_coord_component = c;
            if (!started) {
               producer[c]->agx3_tex_coord_start = true;
               started = true;
            }
         }
         list_addtail(&publication->link, anchor);
         publication->agx3_tex_coords_staged = true;
         agx_compute_liveness(ctx);
         if (agx_calc_register_demand(ctx, false) <= demand &&
             texture_publications_fit(ctx)) {
            progress = true;
            break;
         }
         publication->agx3_tex_coords_staged = false;
         for (unsigned c = 0; c < ncomps; ++c) {
            if (!(eligible_mask & BITFIELD_BIT(c)))
               continue;
            producer[c]->dest[0] = dest[c];
            publication->src[c] = src[c];
            producer[c]->agx3_tex_coord_stage = false;
            producer[c]->agx3_tex_coord_start = false;
            producer[c]->agx3_tex_coord_component = 0;
         }
         list_del(&publication->link);
         for (unsigned i = 0; i < nfused; ++i)
            list_del(&orig_order[i]->link);
         for (unsigned i = 0; i < nfused; ++i)
            list_add(&orig_order[i]->link, orig_prev[i]);
         list_add(&publication->link, publication_prev);
         agx_compute_liveness(ctx);
      }
      }
   }
   if (uses != stack_uses)
      free(uses);
   if (def_block != stack_def_block)
      free(def_block);
   if (defs != stack_defs)
      free(defs);
   return progress;
}
