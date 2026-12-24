/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Imports a decoded record as a shader: its code is complete, so no prolog
 * or epilog is spliced in, and its recipe describes the inputs the draw
 * binds (hk_agx_import.h).
 */
#include "hk_agx_import.h"

#include "aurora/compiler/agx3_cprog_input.h"
#include "aurora/compiler/agx3_pixel_core.h"
#include "util/mesa-blake3.h"
#include "vulkan/runtime/vk_shader.h"

#include "agx_compiler.h"
#include "hk_agx3_ioto_program_core.h"
#include "hk_agx3_vdm_decode.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_shader.h"

/* The record's limits are the driver's. */
static_assert(HK_AGX_IMPORT_LIVE_WORDS == AGX3_CPROG_INPUT_WORDS,
              "constant program input words");
static_assert(HK_AGX_IMPORT_MAX_BUFFERS == AGX_MAX_VBUFS, "vertex bindings");
static_assert(HK_AGX_IMPORT_MAX_ATTRIBS == AGX_MAX_ATTRIBS, "vertex attributes");
static_assert(HK_AGX_IMPORT_MAX_GPRS == AGX_NUM_REGS, "registers");
static_assert(HK_AGX_IMPORT_UNIFORMS == AGX_NUM_UNIFORMS, "uniform halves");
static_assert(HK_AGX_IMPORT_MAX_RTS == HK_MAX_RTS, "colour attachments");
static_assert(HK_AGX_IMPORT_PUSH_SIZE == HK_MAX_PUSH_SIZE, "push constants");
static_assert(HK_AGX_IMPORT_MAX_LOADS + 1 <= HK_AGX3_G17P_GRAPHICS_MAX_RANGES,
              "a range per load and one for the pointer table");
static_assert(HK_AGX_IMPORT_KEEP_PARTITIONS ==
                 BITFIELD_MASK(AGX3_G17P_MAX_COLOUR_PARTITIONS),
              "colour partitions");
static_assert(VARYING_SLOT_VAR0 + HK_AGX_IMPORT_MAX_LINK <= 64,
              "user varyings in 64-bit slot masks");
static_assert(AGX_ROBUSTNESS_DISABLED == 0 &&
                 HK_AGX_IMPORT_MAX_ROBUSTNESS == AGX_ROBUSTNESS_D3D,
              "robustness levels");

static const char *
chip_name(enum agx_chip chip)
{
   switch (chip) {
   case AGX_CHIP_G15S: return "g15s";
   case AGX_CHIP_G16G: return "g16g";
   case AGX_CHIP_G17P: return "g17p";
   case AGX_CHIP_G17S: return "g17s";
   default: return NULL;
   }
}

static void
apply_fragment_link(struct hk_shader *s, const struct hk_agx_import_link *l)
{
   struct agx_varyings_fs *cf = &s->b.info.varyings.fs;
   uint64_t flat = 0, linear = 0;
   unsigned base = 0;
   *cf = (struct agx_varyings_fs){.nr_cf = l->nr_cf, .nr_bindings = l->nr_bindings};
   for (unsigned i = 0; i < l->nr_bindings; ++i) {
      const unsigned code = l->codes[i], mode = l->specs[i] >> 2;
      const unsigned width = (l->specs[i] & 3) + 1;
      struct agx_cf_binding b = {.cf_base = base, .count = width};
      if (code == HK_AGX_IMPORT_LINK_W || code == HK_AGX_IMPORT_LINK_Z) {
         b.slot = VARYING_SLOT_POS;
         b.offset = code == HK_AGX_IMPORT_LINK_W ? 3 : 2;
         b.smooth = true;
         cf->reads_z |= code == HK_AGX_IMPORT_LINK_Z;
      } else if (code == HK_AGX_IMPORT_LINK_COORD) {
         b.slot = VARYING_SLOT_PNTC;
         b.smooth = true;
      } else if (code == HK_AGX_IMPORT_LINK_PRIMITIVE) {
         b.slot = VARYING_SLOT_PRIMITIVE_ID; /* flat, from the rasterizer */
      } else {
         b.slot = VARYING_SLOT_VAR0 + code - HK_AGX_IMPORT_LINK_USER;
         b.smooth = mode != 1;
         b.perspective = mode == 0;
         flat |= mode == 1 ? BITFIELD64_BIT(b.slot) : 0;
         linear |= mode == 2 ? BITFIELD64_BIT(b.slot) : 0;
      }
      cf->bindings[i] = b;
      base += width;
   }
   s->info.fs.interp.flat = flat;
   s->info.fs.interp.linear = linear;
}

/* UVS words: position, the user varyings in coefficient order, point size,
 * the layer/viewport word (both or neither, as the hardware takes them),
 * clip distances. */
static void
apply_vertex_link(struct hk_shader *s, const struct hk_agx_import_link *l)
{
   struct agx_unlinked_uvs_layout *uvs = &s->info.uvs;
   const bool point = l->flags & HK_AGX_IMPORT_LINK_POINT_SIZE;
   const bool layer = l->flags & HK_AGX_IMPORT_LINK_LAYER;
   const bool viewport = l->flags & HK_AGX_IMPORT_LINK_VIEWPORT;
   *uvs = (struct agx_unlinked_uvs_layout){.size = l->words, .user_size = l->user};
   uvs->components[VARYING_SLOT_POS] = 4;
   uvs->components[VARYING_SLOT_PSIZ] = point;
   for (unsigned i = 0; i < l->nr_bindings; ++i) {
      if (l->codes[i] < HK_AGX_IMPORT_LINK_USER)
         continue;
      const unsigned slot = VARYING_SLOT_VAR0 + l->codes[i] - HK_AGX_IMPORT_LINK_USER;
      uvs->components[slot] = (l->specs[i] & 3) + 1;
      uvs->written |= BITFIELD64_BIT(slot);
   }
   s->b.info.outputs = VARYING_BIT_POS | uvs->written |
                       (point ? VARYING_BIT_PSIZ : 0) |
                       (layer ? VARYING_BIT_LAYER : 0) |
                       (viewport ? VARYING_BIT_VIEWPORT : 0) |
                       (l->clip ? VARYING_BIT_CLIP_DIST0 : 0) |
                       (l->clip > 4 ? VARYING_BIT_CLIP_DIST1 : 0);
   s->info.clip_distance_array_size = l->clip;
   uvs->group_offs[UVS_VARYINGS] = 4;
   uvs->group_offs[UVS_PSIZ] = 4 + l->user;
   uvs->group_offs[UVS_LAYER_VIEWPORT] = 4 + l->user + point;
   uvs->group_offs[UVS_CLIP_DIST] = 4 + l->user + point + (layer || viewport);
   agx_pack(&uvs->osel, OUTPUT_SELECT, cfg) {
      cfg.point_size = point;
      cfg.viewport_target = cfg.render_target = layer || viewport;
      cfg.clip_distance_plane_0 = l->clip > 0;
      cfg.clip_distance_plane_1 = l->clip > 1;
      cfg.clip_distance_plane_2 = l->clip > 2;
      cfg.clip_distance_plane_3 = l->clip > 3;
      cfg.clip_distance_plane_4 = l->clip > 4;
      cfg.clip_distance_plane_5 = l->clip > 5;
      cfg.clip_distance_plane_6 = l->clip > 6;
      cfg.clip_distance_plane_7 = l->clip > 7;
   }
   agx_pack(&uvs->vdm, VDM_STATE_VERTEX_OUTPUTS, cfg) {
      cfg.output_count_1 = cfg.output_count_2 = l->words;
   }
}

static VkResult
import_stage(struct hk_device *dev, struct hk_shader *s,
             const struct hk_agx_import_data *d, bool fs, const uint8_t *code)
{
   const struct hk_agx_import_recipe *r = &d->recipe;
   const struct hk_agx_import_stage *p = &r->stages[fs];
   const mesa_shader_stage stage = fs ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX;
   const size_t size = p->size;
   VkResult result = hk_init_link_ht(s, stage);
   if (result != VK_SUCCESS)
      return result;

   /* The code runs as it is: the driver never edits it. */
   s->b.binary = malloc(size);
   if (!s->b.binary)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   memcpy(s->b.binary, code, size);
   s->code_ptr = s->b.binary;
   s->code_size = size;

   s->info.stage = stage;
   s->info.agx_import = true;
   s->root_descriptor_size = sizeof(struct hk_root_descriptor_table);
   s->info.agx3_root_reads = HK_ROOT_READS_VERTEX_INPUT | HK_ROOT_READS_PUSH |
                             HK_ROOT_READS_ADDRESS;
   s->info.agx3_push_read_dwords = UINT64_MAX;
   s->info.reads_external_memory = true;
   s->info.reads_images = p->textures != 0;
   struct agx_shader_info *i = &s->b.info;
   *i = (struct agx_shader_info){
      .stage = stage, .nr_gprs = p->gprs, .scratch_size = p->scratch,
      .binary_size = size, .main_size = size - p->entry, .main_offset = p->entry,
      .agx3_staging_known = true, .agx3_staging_halfs = p->staging,
      .agx3_root_uniform_usage_valid = true, .push_count = p->uniforms,
   };
   if (p->pre_size) {
      bool live = false;
      for (unsigned w = 0; w < HK_AGX_IMPORT_LIVE_WORDS; w++)
         live |= p->live[w] != 0;
      agx3_cprog_inputs_init(p->live, &i->agx3_preamble_inputs);
      i->has_preamble = true;
      i->preamble_size = p->pre_size;
      i->nr_preamble_gprs = p->pre_gprs;
      i->agx3_preamble_staging_known = true;
      i->agx3_preamble_staging_halfs = p->pre_staging;
      i->agx3_preamble_uniform_inputs = i->agx3_preamble_tps_inputs = live;
      i->preamble_scratch_size =
         MAX2(p->pre_scratch, i->agx3_preamble_inputs.storage_bytes);
      if (!hk_g17p_native_cprog_qualified(i))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }

   if (fs) {
      const uint32_t f = r->flags;
      apply_fragment_link(s, &d->link);
      s->info.fs.g17p_samples = r->samples;
      /* The code writes depth and stencil, and its own coverage. */
      s->info.fs.epilog_key.write_z = !!(f & HK_AGX_IMPORT_WRITES_DEPTH);
      s->info.fs.epilog_key.write_s = !!(f & HK_AGX_IMPORT_WRITES_STENCIL);
      s->info.fs.a2c_in_main = !!(f & HK_AGX_IMPORT_ALPHA_TO_COVERAGE);
      i->depth_layout = (f & HK_AGX_IMPORT_WRITES_DEPTH) ? FRAG_DEPTH_LAYOUT_ANY
                                                         : FRAG_DEPTH_LAYOUT_UNCHANGED;
      /* The code waits on and releases the classes it keeps; the loader
       * releases the others. */
      i->agx3_colour_link.colour_classes = r->keeps & HK_AGX_IMPORT_KEEP_PARTITIONS;
      i->color_rts_written = r->written;
      s->info.fs.epilog_key.loc_written = r->written;
      i->outputs = (uint64_t)r->written << FRAG_RESULT_DATA0;
      i->reads_tib = true;
      i->writes_sample_mask = !!(r->keeps & HK_AGX_IMPORT_KEEP_COVERAGE);
      const bool late_stores = (f & HK_AGX_IMPORT_WRITES_MEMORY) &&
                               !(f & HK_AGX_IMPORT_EARLY_TESTS);
      if (f & HK_AGX_IMPORT_WRITES_MEMORY) {
         s->info.fs.writes_memory = late_stores;
         s->info.writes_external_memory = true;
      }
      i->early_fragment_tests = !i->writes_sample_mask && !late_stores;
      i->needs_quad_derivatives = i->disable_tri_merging = p->textures != 0;
      /* As the compiler marks its own AGX3B fragments that sample. */
      i->g17p_sampled_fragment =
         (f & HK_AGX_IMPORT_SAMPLES) &&
         agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX3B;
   } else {
      apply_vertex_link(s, &d->link);
      s->info.default_layer_zero = !(i->outputs & VARYING_BIT_LAYER);
      for (unsigned j = 0; j < p->ptr_count; j++)
         i->uses_base_param |= p->pointers[j] == HK_AGX_IMPORT_SRC_DRAW_PARAMS;
      for (unsigned j = 0; j < p->load_count; j++)
         i->uses_base_param |= p->loads[j].source == HK_AGX_IMPORT_SRC_DRAW_PARAMS;
      struct hk_agx3_g17p_vertex_compile_info info;
      hk_g17p_vertex_compile_info_init(s, i->has_preamble, &info);
      if (!hk_agx3_g17p_vertex_program_info(dev->dev.chip, &info,
                                            &s->agx3_vdm_state_update))
         return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   }
   result = hk_upload_shader(dev, s);
   s->compiled = result == VK_SUCCESS;
   return result;
}

VkResult
hk_agx_import_deserialize(struct vk_device *vk_dev, const void *data,
                          size_t size, uint32_t binary_version,
                          const VkAllocationCallbacks *alloc,
                          struct vk_shader **out)
{
   struct hk_device *dev = container_of(vk_dev, struct hk_device, vk);
   const char *chip = chip_name(dev->dev.chip);
   if (!chip || binary_version != hk_shader_binary_version(dev->dev.chip) ||
       size > UINT32_MAX)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   /* Decode the shader's own copy, which the recipe's literals point into. */
   struct hk_agx_import_data *d = malloc(sizeof(*d) + size);
   if (!d)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   memcpy(d->record, data, size);
   d->size = size;

   struct hk_agx_import_record rec;
   struct hk_agx_import_blob blob;
   blake3_hash digest;
   const struct hk_agx_import_bytes *code = &rec.sections[HK_AGX_IMPORT_CODE];
   const bool parsed = hk_agx_import_parse_record(d->record, size, &rec);
   const bool fs = rec.stage == VK_SHADER_STAGE_FRAGMENT_BIT;
   /* The code bounds its vertex fetch at the level it declares, which has to
    * cover the device's. Drawing with an import is refused for now, so
    * per-pipeline levels are left to the change that adds it. */
   const enum agx_robustness_level robustness = hk_vertex_robustness_level(
      dev, NULL, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT);
   if (!parsed ||
       !hk_agx_import_parse_blob(&rec.sections[HK_AGX_IMPORT_BLOB], &blob) ||
       memcmp(blob.chip, chip, 4) ||
       !hk_agx_import_decode_recipe(&blob.recipe, &d->recipe) ||
       !hk_agx_import_decode_link(&blob.link, &d->link) ||
       d->recipe.vertex.robustness < robustness ||
       d->link.words > agx_chip_max_uvs_words(dev->dev.chip) ||
       d->link.user > agx_chip_max_uvs_user_words(dev->dev.chip) ||
       d->link.nr_cf > HK_AGX3_G17P_MAX_COEFFICIENTS ||
       (fs && !d->recipe.fragment) ||
       code->size != d->recipe.stages[fs].size) {
      free(d);
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   }
   _mesa_blake3_compute(code->data, code->size, digest);
   if (memcmp(digest, d->recipe.stages[fs].digest, sizeof(digest))) {
      free(d);
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   }

   const mesa_shader_stage stage = fs ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX;
   struct hk_api_shader *obj = vk_shader_zalloc(
      &dev->vk, &hk_shader_ops, stage, alloc, hk_api_shader_size(stage, 0));
   if (!obj) {
      free(d);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   obj->variants[0].agx_import = d;
   VkResult result = import_stage(dev, &obj->variants[0], d, fs, code->data);
   if (result != VK_SUCCESS) {
      hk_api_shader_destroy(&dev->vk, &obj->vk, alloc);
      return vk_error(dev, result);
   }
   *out = &obj->vk;
   return VK_SUCCESS;
}
