/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Exercise first-draw coverage and background-program selection with real
 * compiled shaders and host-backed GPU allocations.
 */
#include "../hk_cmd_draw.c"
#include "hk_buffer_view.h"
#include "hk_instance.h"
#include "vk_alloc.h"
#include "vk_pipeline_layout.h"
#include "util/blob.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
};

static struct fake_bo bos[32];
static unsigned bo_count;
static enum agx_bg_eot_op background_op;
static enum agx_bg_eot_op background_ops[HK_MAX_RTS];

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   CHECK(bo_count < ARRAY_SIZE(bos) && size < 0x100000);
   struct fake_bo *fake = &bos[bo_count++];
   fake->va = (struct agx_va){
      .addr = dev->shader_base + (uint64_t)bo_count * 0x100000,
      .size_B = size,
   };
   fake->bo = (struct agx_bo){
      .dev = dev,
      .va = &fake->va,
      .size = size,
      ._map = calloc(1, size),
      /* Keep a fixture reference so release never reaches the DRM backend. */
      .refcnt = 2,
   };
   CHECK(fake->bo._map);
   return &fake->bo;
}

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return __wrap_agx_bo_create(&dev->dev, size, 0, 0, NULL);
}

struct agx_bg_eot_shader *__real_agx_get_bg_eot_shader_checked(
   struct agx_bg_eot_cache *cache, struct agx_bg_eot_key *key,
   enum agx_bg_eot_error *error);
struct agx_bg_eot_shader *__wrap_agx_get_bg_eot_shader_checked(
   struct agx_bg_eot_cache *cache, struct agx_bg_eot_key *key,
   enum agx_bg_eot_error *error);

struct agx_bg_eot_shader *
__wrap_agx_get_bg_eot_shader_checked(struct agx_bg_eot_cache *cache,
                                    struct agx_bg_eot_key *key,
                                    enum agx_bg_eot_error *error)
{
   background_op = key->op[0];
   memcpy(background_ops, key->op, sizeof(background_ops));
   return __real_agx_get_bg_eot_shader_checked(cache, key, error);
}

static struct hk_api_shader *
compile(struct hk_device *dev, nir_builder *b)
{
   nir_shader_gather_info(b->shader, b->impl);
   struct vk_shader_compile_info info = {
      .stage = b->shader->info.stage,
      .nir = b->shader,
      .next_stage_mask = b->shader->info.stage == MESA_SHADER_VERTEX
                         ? VK_SHADER_STAGE_FRAGMENT_BIT : 0,
      .robustness = &vk_robustness_disabled,
   };
   const struct vk_features features = {0};
   struct hk_api_shader *shader = NULL;
   CHECK(hk_compile_shader(dev, &info, NULL, &features, &dev->vk.alloc,
                           &shader) == VK_SUCCESS);
   CHECK(shader);
   return shader;
}

static struct hk_api_shader *
fullscreen_vs(struct hk_device *dev)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fullscreen triangle");
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "position");
   pos->data.location = VARYING_SLOT_POS;
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *lo = nir_imm_float(&b, -1.0f), *hi = nir_imm_float(&b, 3.0f);
   nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo);
   nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
   nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                   nir_imm_float(&b, 1.0f)), 0xf);
   return compile(dev, &b);
}

enum kill_mode { OPAQUE, TERMINATE, DEMOTE };

static struct hk_api_shader *
color_fs(struct hk_device *dev, enum kill_mode mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "color output");
   if (mode != OPAQUE) {
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_def *discard = nir_flt_imm(&b, x, 16.0f);
      if (mode == TERMINATE) {
         nir_push_if(&b, discard);
         nir_terminate(&b);
         nir_pop_if(&b, NULL);
      } else {
         nir_demote_if(&b, discard);
      }
   }
   nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                    .src_type = nir_type_float32);
   b.shader->info.io_lowered = true;
   b.shader->info.internal = false;
   hk_preprocess_nir_internal(dev->vk.physical, b.shader);
   return compile(dev, &b);
}

static void
check_abs_product(void)
{
   /* 3 * (1/3) rounds to 1, but a fused cancellation leaves a residual.
    * The non-cancelling cases also check the sign of the fused product. */
   enum { mul = HK_POS_FIRST_OP, abs_reg, result };
   struct hk_cover_draw d = {
      .program = {
         .count = 3,
         .ops = {{HK_POS_MUL, 0, 1}, {HK_POS_ABS, mul}},
         .output = {result, 1, 3, 3},
      },
   };
   float reg[HK_POS_FIRST_OP + HK_POS_OPS] = {-3, 1.0f / 3, -1, 1};
   float dst[4];
   unsigned instruction;
   d.program.ops[2] = (struct hk_position_instr){HK_POS_ADD, abs_reg, 2};
   const char *miss = hk_cover_transform(dst, reg, &d, &instruction);
   CHECK(miss && !strcmp(miss, "contraction") && instruction == 2);
   reg[2] = 1;
   CHECK(!hk_cover_transform(dst, reg, &d, &instruction) && dst[0] == 2);

   d.program.ops[2] = (struct hk_position_instr){HK_POS_SUB, 2, abs_reg};
   reg[0] = 3;
   reg[1] = -1.0f / 3;
   miss = hk_cover_transform(dst, reg, &d, &instruction);
   CHECK(miss && !strcmp(miss, "contraction") && instruction == 2);
   reg[2] = -1;
   CHECK(!hk_cover_transform(dst, reg, &d, &instruction) && dst[0] == -2);
}

static void
check_later_stream_draw(struct hk_cmd_buffer *cmd)
{
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_cs first = {.type = HK_CS_VDM}, stream = {.type = HK_CS_VDM};
   const struct agx_draw draw = {.b = agx_3d(3, 1, 1)};
   /* Resumed pass, closed first stream, and continued stream respectively. */
   const struct hk_cs *starts[] = {NULL, &first, &stream};
   for (unsigned i = 0; i < ARRAY_SIZE(starts); ++i) {
      render->zls_first_cs = starts[i];
      stream.m5_continued_pass = starts[i] == &stream;
      render->first_draw_seen = false;
      hk_g17p_note_stream_draw(cmd, &stream, draw);
      CHECK(render->first_draw_seen);
      CHECK(!render->cover_stream && !stream.cover_draw.mask);
      CHECK(!render->color_covered && !render->depth_covered);
   }

   /* A later draw must also leave a prior stream's proof intact. */
   render->cover_stream = &first;
   render->color_covered = 1;
   render->depth_covered = true;
   render->zls_first_cs = &first;
   stream.m5_continued_pass = false;
   hk_g17p_note_stream_draw(cmd, &stream, draw);
   CHECK(render->cover_stream == &first && render->color_covered == 1 &&
         render->depth_covered);
   *render = (struct hk_rendering_state){0};
}

static void
check_draw(struct hk_cmd_buffer *cmd, enum kill_mode mode)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_rendering_state *render = &gfx->render;
   struct hk_cs stream = {.type = HK_CS_VDM};
   render->zls_first_cs = &stream;
   render->first_draw_seen = false;
   render->color_written = 0;
   struct hk_api_shader *fs = color_fs(dev, mode);
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs;
   CHECK(hk_bound_fs(cmd)->info.fs.may_kill == (mode != OPAQUE));

   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(render->color_att[0].iview),
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = render->area,
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };
   stream.cr.bg.main = hk_build_bg_eot(cmd, &info, false, false, false, NULL);
   CHECK(stream.cr.bg.main.usc);
   CHECK(background_op == AGX_BG_LOAD);
   const uint64_t load_program = stream.cr.bg.main.usc;

   const struct agx_draw draw = {.b = agx_3d(3, 1, 1)};
   hk_g17p_note_first_draw(cmd, &stream, draw);
   CHECK(render->first_draw_seen);
   CHECK(render->color_covered == (mode == OPAQUE ? BITFIELD_BIT(0) : 0));
   render->color_written = BITFIELD_BIT(0);
   hk_g17p_elide_untouched_color(cmd, &stream);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(stream.cr.bg.main.usc);
   CHECK(background_op == (mode == OPAQUE ? AGX_BG_CLEAR : AGX_BG_LOAD));
   CHECK((stream.cr.bg.main.usc != load_program) == (mode == OPAQUE));
   hk_api_shader_destroy(&dev->vk, &fs->vk, &dev->vk.alloc);
}

static void
compile_vs_prolog(struct hk_device *dev, const struct agx_vs_prolog_key *key,
                  struct agx_shader_part *part)
{
   nir_builder b = nir_builder_init_simple_shader(0, &agx_nir_options, NULL);
   if (hk_chip_raw_vbo_fetch(dev->dev.chip))
      agx_nir_vs_prolog_raw(&b, key);
   else
      agx_nir_vs_prolog(&b, key);
   struct agx_shader_key backend = {
      .dev = agx_gather_device_key(&dev->dev),
      .secondary = true,
      .no_stop = true,
   };
   CHECK(agx_compile_shader_nir(b.shader, &backend, part));
   ralloc_free(b.shader);
}

/* Compare the ID-only program to the former key with an input mask. */
static void
check_vs_prolog_binary(struct hk_device *dev, struct agx_vs_prolog_key key)
{
   struct agx_shader_part parts[2] = {0};
   for (unsigned i = 0; i < 2; ++i) {
      if (i) {
         key.uniform_base = AGX_ABI_G17P_TEXTURE_POINTER_HALFS;
         BITSET_SET_RANGE(key.component_mask, 0, 31);
      }
      compile_vs_prolog(dev, &key, &parts[i]);
   }
   CHECK(parts[0].info.binary_size == parts[1].info.binary_size);
   CHECK(memcmp(parts[0].binary, parts[1].binary, parts[0].info.binary_size) == 0);
   free(parts[0].binary);
   free(parts[1].binary);
}

/* Exercise the draw and prelink key builder on the same fake devices. */
static void
check_vs_prolog_mask(struct hk_device *dev)
{
   struct hk_shader vs = {0};
   vs.info.agx3_indexed_sampler_valid = true;
   vs.info.vs.attribs_read = BITFIELD_BIT(0);
   BITSET_SET(vs.info.vs.attrib_components_read, 1);
   const struct vk_vertex_input_state vi = {
      .bindings_valid = 1,
      .attributes_valid = 1,
      .attributes[0].format = VK_FORMAT_R32G32_SFLOAT,
   };
   const uint16_t strides[MESA_VK_MAX_VERTEX_BINDINGS] = {8};

   const struct {
      bool hw, fetch, expect_mask;
      enum mesa_prim prim;
   } cases[] = {
      {true, false, false, MESA_PRIM_TRIANGLES},
      {false, false, true, MESA_PRIM_TRIANGLES},
      {true, true, true, MESA_PRIM_TRIANGLES},
      {true, false, hk_vs_link_key_uses_topology(dev), MESA_PRIM_LINES_ADJACENCY},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      vs.info.vs.use_prolog = cases[i].fetch;
      struct hk_fast_link_key_vs key;
      hk_vs_link_key_build(
         dev, &vs, cases[i].hw, cases[i].prim, true, false, AGX_INDEX_SIZE_U32,
         false, &vi, strides, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      CHECK(!key.prolog.flatshade_first);
      if (cases[i].expect_mask) {
         CHECK(key.prolog.uniform_base == AGX_ABI_G17P_TEXTURE_POINTER_HALFS);
         CHECK(BITSET_EQUAL(key.prolog.component_mask,
                            vs.info.vs.attrib_components_read));
      } else {
         CHECK(key.prolog.uniform_base == 0);
         CHECK(BITSET_IS_EMPTY(key.prolog.component_mask));
         check_vs_prolog_binary(dev, key.prolog);
      }
   }

   /* Non-robust Vulkan vertex inputs populate binding/offset metadata for raw
    * VBO coalescing only when the binding base is guaranteed 4-byte aligned. */
   {
      struct vk_vertex_input_state vi3 = {
         .bindings_valid = 1,
         .attributes_valid = 0x7,
         .bindings[0] = {.stride = 20, .divisor = 1},
         .attributes[0] = {.binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 0},
         .attributes[1] = {.binding = 0, .format = VK_FORMAT_R8G8B8A8_UNORM, .offset = 12},
         .attributes[2] = {.binding = 0, .format = VK_FORMAT_R16G16_UINT, .offset = 16},
      };
      const uint16_t s20[MESA_VK_MAX_VERTEX_BINDINGS] = {20};
      struct hk_shader vs3 = vs;
      vs3.info.vs.use_prolog = true;
      vs3.info.vs.attribs_read = 0x7;

      struct hk_fast_link_key_vs key;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi3, s20, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      for (unsigned slot = 0; slot < 3; ++slot) {
         CHECK(key.prolog.attribs[slot].has_binding);
         CHECK(key.prolog.attribs[slot].binding == 0);
         CHECK(key.prolog.attribs[slot].has_offset);
      }
      CHECK(key.prolog.attribs[0].offset == 0);
      CHECK(key.prolog.attribs[1].offset == 12);
      CHECK(key.prolog.attribs[2].offset == 16);

      /* Robust vertex inputs must disable coalescing. */
      dev->vk.enabled_features.robustBufferAccess = true;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi3, s20, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      dev->vk.enabled_features.robustBufferAccess = false;
      for (unsigned slot = 0; slot < 3; ++slot)
         CHECK(!key.prolog.attribs[slot].has_offset);

      /* legacyVertexAttributes must disable coalescing even on 32-bit bindings. */
      dev->vk.enabled_features.legacyVertexAttributes = true;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi3, s20, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      dev->vk.enabled_features.legacyVertexAttributes = false;
      for (unsigned slot = 0; slot < 3; ++slot)
         CHECK(!key.prolog.attribs[slot].has_offset);

      /* 16-bit-only binding cannot assume 4-byte base alignment under Vulkan spec. */
      struct vk_vertex_input_state vi16 = {
         .bindings_valid = 1,
         .attributes_valid = 0x3,
         .bindings[0] = {.stride = 8, .divisor = 1},
         .attributes[0] = {.binding = 0, .format = VK_FORMAT_R16G16_SFLOAT, .offset = 0},
         .attributes[1] = {.binding = 0, .format = VK_FORMAT_R16G16_SFLOAT, .offset = 4},
      };
      const uint16_t s8[MESA_VK_MAX_VERTEX_BINDINGS] = {8};
      vs3.info.vs.attribs_read = 0x3;
      hk_vs_link_key_build(
         dev, &vs3, true, MESA_PRIM_TRIANGLES, true, false, AGX_INDEX_SIZE_U32,
         false, &vi16, s8, NULL,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
      CHECK(!key.prolog.attribs[0].has_offset);
      CHECK(!key.prolog.attribs[1].has_offset);
   }

   /* A prolog remapping a triangle strip with adjacency orders odd triangles
    * by the provoking mode (poly_map_adj_vertex()), so its key and program
    * follow the mode; other topologies keep one key for both modes (above).
    */
   if (hk_vs_link_key_uses_topology(dev)) {
      vs.info.vs.use_prolog = false;
      struct agx_shader_part parts[2] = {0};
      for (unsigned first = 0; first < 2; ++first) {
         struct hk_fast_link_key_vs key;
         hk_vs_link_key_build(
            dev, &vs, true, MESA_PRIM_TRIANGLE_STRIP_ADJACENCY, first, false,
            AGX_INDEX_SIZE_U32, false, &vi, strides, NULL,
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT, &key);
         CHECK(key.prolog.adjacency == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY);
         CHECK(key.prolog.flatshade_first == first);
         compile_vs_prolog(dev, &key.prolog, &parts[first]);
      }
      CHECK(parts[0].info.binary_size != parts[1].info.binary_size ||
            memcmp(parts[0].binary, parts[1].binary,
                   parts[0].info.binary_size) != 0);
      free(parts[0].binary);
      free(parts[1].binary);
   }
}

/* A fixed raster sample count has a different key field on HAL300. Dynamic
 * depth writes should still allow the single-sample discard specialization,
 * including on cache hits. */
enum depth_case {
   FIXED_1X,
   DYNAMIC_A2C,
   DYNAMIC_SAMPLES,
   FIXED_4X,
   FEEDBACK,
   EARLY,
   FORCE_SAMPLE,
};

static void
check_depth_only_variant(struct hk_device *dev, struct hk_cmd_buffer *cmd,
                         enum depth_case mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "depth only");
   b.shader->info.internal = false;
   b.shader->info.fs.early_fragment_tests = mode == EARLY;
   nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_demote_if(&b, nir_flt_imm(&b, x, 16.0f));
   b.shader->info.io_lowered = true;
   hk_preprocess_nir_internal(dev->vk.physical, b.shader);
   nir_shader_gather_info(b.shader, b.impl);

   const struct vk_multisample_state ms = {
      .rasterization_samples = mode == FIXED_4X ? 4 : 1,
      .sample_mask = mode == FIXED_4X ? 15 : 1,
      .sample_shading_enable = mode == FORCE_SAMPLE,
   };
   const struct vk_depth_stencil_state ds = {
      .depth = {.test_enable = true, .compare_op = VK_COMPARE_OP_LESS},
   };
   struct vk_graphics_pipeline_state state = {.ms = &ms, .ds = &ds};
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE);
   if (mode == DYNAMIC_A2C)
      BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE);
   if (mode == DYNAMIC_SAMPLES)
      BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
   if (mode == FEEDBACK)
      state.pipeline_flags |=
         VK_PIPELINE_CREATE_2_DEPTH_STENCIL_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
   };
   struct hk_api_shader *fs = NULL;
   CHECK(hk_compile_shader(dev, &info, &state, &dev->vk.enabled_features,
                           &dev->vk.alloc, &fs) == VK_SUCCESS);

   struct blob blob;
   blob_init(&blob);
   CHECK(fs->vk.ops->serialize(&dev->vk, &fs->vk, &blob));
   CHECK(!blob.out_of_memory);
   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *cached = NULL;
   CHECK(hk_device_shader_ops.deserialize(
            &dev->vk, &reader, hk_shader_binary_version(dev->dev.chip),
            &dev->vk.alloc, &cached) == VK_SUCCESS);
   blob_finish(&blob);

   struct hk_api_shader *shaders[] = {
      fs,
      container_of(cached, struct hk_api_shader, vk),
   };
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   dyn->ms.rasterization_samples = ms.rasterization_samples;
   dyn->ds = ds;
   for (unsigned i = 0; i < ARRAY_SIZE(shaders); ++i) {
      struct hk_shader *main =
         hk_fs_variant(shaders[i], ms.rasterization_samples);
      CHECK(!!shaders[i]->g17p_sample_variants == (mode == DYNAMIC_SAMPLES));
      if (mode == FIXED_4X || mode == EARLY || mode == FEEDBACK ||
          mode == FORCE_SAMPLE) {
         CHECK(!main->static_tests_variant);
         hk_api_shader_destroy(&dev->vk, &shaders[i]->vk, &dev->vk.alloc);
         continue;
      }

      CHECK(!main->info.fs.static_tests);
      CHECK(main->static_tests_variant &&
            main->static_tests_variant->info.fs.static_tests);
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = shaders[i];
      dyn->ds.depth.write_enable = true;
      CHECK(hk_bound_fs(cmd) == main->static_tests_variant);
      CHECK(!hk_g17p_fs_may_read_only_early_reject(dev, hk_bound_fs(cmd)));
      dyn->ds.depth.write_enable = false;
      CHECK(hk_bound_fs(cmd) == main);
      CHECK(hk_g17p_fs_may_read_only_early_reject(dev, hk_bound_fs(cmd)));
      dyn->ds.depth.write_enable = true;
      CHECK(hk_bound_fs(cmd) == main->static_tests_variant);

      if (mode == DYNAMIC_A2C) {
         dyn->ms.alpha_to_coverage_enable = true;
         CHECK(hk_bound_fs(cmd) == main);
         dyn->ms.alpha_to_coverage_enable = false;
         CHECK(hk_bound_fs(cmd) == main->static_tests_variant);
      }

      if (mode == DYNAMIC_SAMPLES) {
         CHECK(hk_fs_build_sample_variant(dev, shaders[i], 4) == VK_SUCCESS);
         dyn->ms.rasterization_samples = 4;
         CHECK(hk_bound_fs(cmd) == hk_fs_variant(shaders[i], 4));
         CHECK(!hk_bound_fs(cmd)->static_tests_variant);
         dyn->ms.rasterization_samples = 1;
         CHECK(hk_bound_fs(cmd) == main->static_tests_variant);
      }

      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = NULL;
      hk_api_shader_destroy(&dev->vk, &shaders[i]->vk, &dev->vk.alloc);
   }
}

static struct hk_vs_position
matrix_position(bool bad_column)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "instance matrix");
   nir_def *v = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                               .io_semantics = {.location = VERT_ATTRIB_GENERIC0,
                                                .num_slots = 1},
                               .dest_type = nir_type_float32);
   nir_def *idx = nir_vulkan_resource_index(
      &b, 4, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 4, 32, idx, .desc_type = nir_descriptor_type_uniform_buffer);
   const struct glsl_type *columns = glsl_array_type(glsl_vec4_type(), 4, 16);
   nir_deref_instr *array = nir_build_deref_cast(
      &b, addr, nir_var_mem_ubo, glsl_array_type(columns, 8, 64), 0);
   nir_deref_instr *mat = nir_build_deref_array(&b, array, nir_load_instance_id(&b));
   nir_def *pos = nir_load_deref(&b, nir_build_deref_array_imm(&b, mat, 3));
   for (unsigned c = 0; c < 3; ++c) {
      nir_def *col = nir_load_deref(
         &b, nir_build_deref_array_imm(&b, mat, bad_column && c == 1 ? 0 : c));
      pos = nir_ffma(&b, col, nir_channel(&b, v, c), pos);
   }
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .src_type = nir_type_float32);
   struct hk_vs_position p = hk_vs_match_position(b.shader);
   ralloc_free(b.shader);
   return p;
}

enum hk_vs_z_clamp {
   HK_VS_Z_NONE, HK_VS_Z_ZERO, HK_VS_Z_ZERO_W, HK_VS_Z_SAT,
};

enum index_form {
   INDEX_MUL, INDEX_SHIFTS, INDEX_CLAMP, INDEX_SELECT, INDEX_OPT, INDEX_BASE, INDEX_DYNAMIC,
};

/* Four consecutive vectors in a flat constant buffer, with a twelve-vector
 * record per instance. Exercise both pre- and post-deref byte addressing. */
static struct hk_vs_position
flat_matrix_position_ex(bool rows, bool bytes, enum hk_vs_z_clamp clamp,
                        int bias, bool flip, bool var_root, bool use_w,
                        enum index_form form, struct hk_vs_position_note *note)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "flat instance matrix");
   nir_def *v = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                               .io_semantics = {.location = VERT_ATTRIB_GENERIC0,
                                                .num_slots = 1},
                               .dest_type = nir_type_float32);
   nir_def *idx = nir_vulkan_resource_index(
      &b, 4, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 4, 32, idx, .desc_type = nir_descriptor_type_uniform_buffer);
   struct glsl_struct_field field = {
      .type = glsl_array_type(glsl_vec4_type(), 4096, 16),
      .name = "data", .offset = 0,
   };
   const struct glsl_type *block = glsl_struct_type(&field, 1, "cb0", false);
   nir_deref_instr *root = var_root
      ? nir_build_deref_var(&b, nir_variable_create(b.shader, nir_var_mem_ubo,
                                                   block, "cb0"))
      : nir_build_deref_cast(&b, addr, nir_var_mem_ubo, block, 0);
   nir_deref_instr *array = nir_build_deref_struct(&b, root, 0);
   nir_def *instance = nir_load_instance_id(&b);
   nir_def *base = nir_load_base_instance(&b);
   nir_def *relative = bytes ? nir_iadd(&b, instance, nir_ineg(&b, base))
                             : nir_isub(&b, instance, base);
   if (form == INDEX_BASE)
      relative = nir_iadd(&b, instance, base);
   nir_def *first = nir_imul_imm(&b, relative, 12);
   if (form == INDEX_SHIFTS)
      first = nir_iadd(&b, nir_ishl_imm(&b, relative, bytes ? 7 : 3),
                      nir_ishl_imm(&b, relative, bytes ? 6 : 2));
   if (bias)
      first = nir_iadd_imm(&b, first, bias);
   nir_def *m[4];
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *index = nir_iadd_imm(&b, first, i);
      if (form == INDEX_CLAMP)
         index = nir_umin_imm(&b, nir_imax_imm(&b, index, 0), 4095);
      if (form == INDEX_SELECT) {
         nir_def *valid = nir_ult_imm(&b, index, 4096);
         nir_def *shift = nir_ishl_imm(&b, nir_iand_imm(&b, index, 4095), 8);
         index = nir_bcsel(&b, valid, nir_ushr_imm(&b, nir_ishr_imm(&b, shift, 4), 4),
                           nir_imm_int(&b, 4095));
      }
      if (form == INDEX_DYNAMIC)
         index = nir_load_vertex_id(&b);
      if (bytes) {
         nir_def *off = form == INDEX_SHIFTS ? nir_iadd_imm(&b, first, 16 * i) :
                        form == INDEX_DYNAMIC ? index :
                        nir_ishl_imm(&b, nir_u2u64(&b, index), 4);
         m[i] = nir_load_ubo(&b, 4, 32, addr, nir_u2u32(&b, off),
                             .align_mul = 16, .range = 65536);
      } else {
         m[i] = nir_load_deref(&b, nir_build_deref_array(&b, array, index));
      }
   }

   nir_def *pos;
   if (rows) {
      nir_def *xyzw = nir_vec4(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1),
                                nir_channel(&b, v, 2), nir_imm_float(&b, 1));
      pos = nir_vec4(&b, nir_fdot4(&b, xyzw, m[0]), nir_fdot4(&b, xyzw, m[1]),
                     nir_fdot4(&b, xyzw, m[2]), nir_fdot4(&b, xyzw, m[3]));
   } else if (flip) {
      pos = use_w ? nir_fmul(&b, nir_channel(&b, v, 3), m[3]) : m[3];
      for (int c = 2; c >= 0; --c)
         pos = nir_ffma(&b, nir_channel(&b, v, c), m[c], pos);
      pos = nir_vector_insert_imm(&b, pos, nir_fneg(&b, nir_channel(&b, pos, 1)), 1);
   } else {
      pos = nir_fmul(&b, nir_channel(&b, v, 0), m[0]);
      for (unsigned i = 1; i < 3; ++i)
         pos = nir_fadd(&b, pos, nir_fmul(&b, nir_channel(&b, v, i), m[i]));
      pos = nir_fadd(&b, pos, m[3]);
   }
   if (clamp) {
      nir_def *z = nir_channel(&b, pos, 2);
      z = clamp == HK_VS_Z_SAT ? nir_fsat(&b, z)
                                : nir_fmax(&b, z, nir_imm_float(&b, 0));
      if (clamp == HK_VS_Z_ZERO_W)
         z = nir_fmin(&b, z, nir_channel(&b, pos, 3));
      pos = nir_vector_insert_imm(&b, pos, z, 2);
   }
   for (unsigned c = 0; c < (flip ? 4 : 1); ++c) {
      nir_def *value = flip ? nir_channel(&b, pos, c) : pos;
      nir_store_output(&b, value, nir_imm_int(&b, 0), .component = c,
                       .write_mask = (flip ? 1 : 0xf),
                       .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                       .src_type = nir_type_float32);
   }
   if (form == INDEX_OPT) {
      NIR_PASS(_, b.shader, nir_opt_algebraic);
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
   }
   struct hk_vs_position p = hk_vs_match_position_ex(b.shader, note);
   ralloc_free(b.shader);
   return p;
}

static struct hk_vs_position
flat_matrix_position(bool rows, bool bytes, enum hk_vs_z_clamp clamp, int bias)
{
   return flat_matrix_position_ex(rows, bytes, clamp, bias, false, false, false,
                                  INDEX_MUL, NULL);
}

enum position_tree {
   PAIRS, CHAIN, XY_CONSTANT, XY_ATTRIBUTE, SPARSE, COEFF_PRODUCT, COEFF_SUM,
   SCALED_ROW, NEGATED, ABSOLUTE, INLINE, DIVIDE, DUP_COLUMN, BAD_COEFF,
};

static struct hk_vs_position
tree_position(enum position_tree tree, struct hk_vs_position_note *note)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "position trees");
   nir_def *v = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                               .io_semantics = {.location = VERT_ATTRIB_GENERIC0,
                                                .num_slots = 1},
                               .dest_type = nir_type_float32);
   nir_def *idx = nir_vulkan_resource_index(
      &b, 4, 32, nir_imm_int(&b, 0), .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 4, 32, idx, .desc_type = nir_descriptor_type_uniform_buffer);
   nir_def *x = nir_channel(&b, v, 0), *y = nir_channel(&b, v, 1);
   nir_def *z = nir_channel(&b, v, 2), *w = nir_channel(&b, v, 3);
   nir_def *zero = nir_imm_float(&b, 0), *one = nir_imm_float(&b, 1);
   nir_def *out[4];
   for (unsigned r = 0; r < 4; ++r) {
      nir_def *m[4];
      for (unsigned c = 0; c < 4; ++c) {
         m[c] = nir_load_ubo(&b, 1, 32, addr, nir_imm_int(&b, 16 * c + 4 * r),
                             .align_mul = 4, .range = 64);
      }
      nir_def *xy = nir_ffma(&b, m[0], x, nir_fmul(&b, m[1], y));
      nir_def *zw = nir_ffma(&b, m[2], z, nir_fmul(&b, m[3], w));
      switch (tree) {
      case PAIRS:
         out[r] = nir_fadd(&b, xy, zw);
         break;
      case CHAIN:
         out[r] = nir_ffma(&b, m[0], x, nir_ffma(&b, m[1], y, zw));
         break;
      case XY_CONSTANT:
      case XY_ATTRIBUTE:
         out[r] = r < 2 ? xy : tree == XY_CONSTANT ? (r == 2 ? zero : one)
                                                    : (r == 2 ? z : w);
         break;
      case SPARSE:
      case INLINE:
         /* Exactly the four reported component roots: mul, mul, fma, fma. */
         if (r < 2)
            out[r] = nir_fmul(&b, r ? y : x, tree == INLINE ? one : m[r]);
         else if (tree == INLINE)
            out[r] = nir_ffma(&b, one, r == 2 ? z : w, nir_fmul(&b, x, zero));
         else
            out[r] = nir_ffma(&b, m[2], z, nir_fmul(&b, m[3], r == 2 ? one : w));
         break;
      case COEFF_PRODUCT:
      case COEFF_SUM:
      case SCALED_ROW:
      case NEGATED:
      case ABSOLUTE:
      case BAD_COEFF:
         if (r >= 2) {
            out[r] = zw;
         } else if (tree == SCALED_ROW) {
            out[r] = nir_fmul(&b, xy, m[r]);
         } else {
            nir_def *scale = tree == COEFF_PRODUCT ? nir_fmul_imm(&b, m[r], 2.0f)
               : tree == COEFF_SUM ? nir_fadd_imm(&b, m[r], 0.5f)
               : tree == NEGATED ? nir_fneg(&b, m[r])
               : tree == ABSOLUTE ? nir_fabs(&b, m[r]) : nir_fsqrt(&b, m[r]);
            out[r] = nir_fmul(&b, r ? y : x, scale);
         }
         break;
      case DIVIDE:
         out[r] = r == 0 ? nir_fdiv(&b, x, m[0])
                  : r == 1 ? nir_fmul(&b, y, nir_frcp(&b, m[1]))
                  : r == 2 ? nir_fsub(&b, z, zero) : w;
         break;
      case DUP_COLUMN:
         out[r] = nir_ffma(&b, m[0], x, xy);
         break;
      }
   }
   nir_store_output(&b, nir_vec(&b, out, 4), nir_imm_int(&b, 0), .write_mask = 0xf,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .src_type = nir_type_float32);
   struct hk_vs_position p = hk_vs_match_position_ex(b.shader, note);
   ralloc_free(b.shader);
   return p;
}

/* Two dense transforms share the four model-space results. Exercise both
 * separate bindings and a single instance-indexed block spanning 128 B. */
static struct hk_vs_position
two_stage_position(bool separate, unsigned extra, struct hk_vs_position_note *note)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "two position transforms");
   nir_def *pos = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                 .io_semantics = {.location = VERT_ATTRIB_GENERIC0,
                                                  .num_slots = 1},
                                 .dest_type = nir_type_float32);
   nir_def *base = nir_imul_imm(&b, nir_load_instance_id(&b), 128);
   for (unsigned stage = 0; stage < 2; ++stage) {
      nir_def *idx = nir_vulkan_resource_index(
         &b, 4, 32, nir_imm_int(&b, 0), .desc_set = separate ? stage : 0,
         .binding = 0, .desc_type = nir_descriptor_type_uniform_buffer,
         .resource_type = nir_resource_type_uniform_buffer);
      nir_def *addr = nir_load_vulkan_descriptor(
         &b, 4, 32, idx, .desc_type = nir_descriptor_type_uniform_buffer);
      nir_def *sum = NULL;
      for (unsigned c = 0; c < 4; ++c) {
         unsigned offset = (separate ? 0 : stage * 64) + c * 16;
         nir_def *col = nir_load_ubo(&b, 4, 32, addr, nir_iadd_imm(&b, base, offset),
                                     .align_mul = 16, .range = 128);
         nir_def *x = nir_channel(&b, pos, c);
         sum = c ? nir_ffma(&b, col, x, sum) : nir_fmul(&b, col, x);
      }
      pos = sum;
   }
   /* The X and Y roots multiply two FFMA results. Z and W end in FFMA. */
   nir_def *w = nir_channel(&b, pos, 3);
   nir_def *x = nir_fmul(&b, nir_channel(&b, pos, 0), w);
   nir_def *y = nir_fmul(&b, nir_channel(&b, pos, 1), w);
   for (unsigned i = 0; i < extra; ++i)
      x = nir_fneg(&b, x);
   pos = nir_vec4(&b, x, y, nir_channel(&b, pos, 2), w);
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .src_type = nir_type_float32);
   struct hk_vs_position p = hk_vs_match_position_ex(b.shader, note);
   ralloc_free(b.shader);
   return p;
}

static void
check_rg16_depth_load(struct hk_cmd_buffer *cmd, struct agx_draw strip)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (dev->dev.chip != AGX_CHIP_G17P)
      return;
   struct hk_rendering_state *render = &cmd->state.gfx.render;
   struct hk_rendering_state saved = *render;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct vk_dynamic_graphics_state saved_dyn = *dyn;
   const VkFormat format = VK_FORMAT_R16G16_SFLOAT;
   struct hk_image_view color = *render->color_att[0].iview;
   struct hk_image_view depth = color;
   color.vk.format = format;
   depth.vk.format = VK_FORMAT_D32_SFLOAT;
   render->color_att[0].iview = &color;
   render->color_att[0].vk_format = format;
   render->depth_att = (struct hk_attachment){
      .iview = &depth, .vk_format = depth.vk.format,
      .load_op = VK_ATTACHMENT_LOAD_OP_LOAD, .store_op = VK_ATTACHMENT_STORE_OP_STORE,
   };
   render->tilebuffer = hk_tilebuffer_layout(dev, &format, sizeof(format), 1, 1,
                                             false, false, 1);
   render->area.extent = (VkExtent2D){1204, 753};
   render->cr.width = 1204;
   render->cr.height = 753;
   dyn->vp.viewports[0].width = 1204;
   dyn->vp.viewports[0].height = 753;
   dyn->vp.scissors[0] = render->area;
   dyn->cb.attachments[0].write_mask = 3;
   dyn->ds.depth.test_enable = true;
   dyn->ds.depth.compare_op = VK_COMPARE_OP_ALWAYS;

   struct hk_cs pass = {.type = HK_CS_VDM, .g17p_pass_begins = true};
   render->zls_first_cs = &pass;
   agx_pack(&pass.cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_format = AGX_ZLS_FORMAT_32F;
      cfg.z_load = cfg.z_store = true;
   }
   pass.cr.bg.main.usc = UINT64_C(0x100001000);
   pass.cr.bg.partial.usc = UINT64_C(0x100002000);
   pass.cr.eot.main.usc = UINT64_C(0x100003000);
   dev->frame_anatomy = (struct hk_frame_anatomy *)&pass; /* enable op capture */
   hk_g17p_note_stream_draw(cmd, &pass, strip);
   hk_g17p_finish_color(cmd, &pass);
   dev->frame_anatomy = NULL;
   const char *miss = NULL;
   const struct hk_bg_eot *selected = hk_cover_background(&pass, true, &miss);
   CHECK(selected == &pass.cover_draw.bg && selected->usc > UINT32_MAX);
   CHECK(HK_FA_OP_HW(selected->anatomy_ops[0]) == AGX_BG_CLEAR);
   CHECK(pass.cr.bg.main.usc == UINT64_C(0x100001000));
   CHECK(pass.cr.bg.partial.usc == UINT64_C(0x100002000));
   CHECK(pass.cr.eot.main.usc == UINT64_C(0x100003000));
   agx_unpack(NULL, &pass.cr.zls_control, ZLS_CONTROL, zls);
   CHECK(zls.z_load && zls.z_store && zls.z_format == AGX_ZLS_FORMAT_32F);
   struct hk_cs reject = {.type = HK_CS_VDM};
   render->zls_first_cs = &reject;
   dyn->ds.depth.compare_op = VK_COMPARE_OP_LESS;
   hk_g17p_note_stream_draw(cmd, &reject, strip);
   CHECK(!reject.cover_draw.mask);
   *render = saved;
   *dyn = saved_dyn;
}

static void
check_private_uploads(struct hk_cmd_buffer *cmd)
{
   enum {
      UPDATE, STAGING, EXACT, HOST_HOP, SEPARATE, POOL, POISON, SHORT, EMPTY, REVERSED,
      TOO_LARGE, NO_BUDGET, STORAGE_ONLY,
   };
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const unsigned pool_size = 128 * 1024;
   const float quad[4][3] = {
      {-1, -1, 0}, {1, -1, 0}, {-1, 1, 0}, {1, 1, 0},
   };
   for (unsigned mode = UPDATE; mode <= STORAGE_ONLY; ++mode) {
      const bool pool = mode == POOL || mode == POISON || mode >= TOO_LARGE;
      const unsigned size = mode == TOO_LARGE ? HK_COVER_COPY_MAX + 4 :
                            pool ? pool_size : 64;
      uint8_t *bytes = calloc(1, size + 64);
      CHECK(bytes && !dev->cover_shadow_bytes);
      struct hk_device_memory mem[3] = {
         {.copy_map = bytes}, {.cover_private = true}, {.cover_private = true},
      };
      const bool exact = mode == EXACT || mode == HOST_HOP;
      if (mode == HOST_HOP) {
         mem[1].cover_private = false;
         mem[1].cover_mapped = true;
         mem[1].copy_map = bytes; /* Must never read this stale mapping. */
      }
      struct hk_buffer buf[3] = {0};
      for (unsigned i = 0; i < 3; ++i) {
         simple_mtx_init(&mem[i].shader_reach.lock, mtx_plain);
         mem[i].vk.size = mem[i].cover_size = size + 64;
         mem[i].cover_notes = true;
         buf[i].vk.base.type = VK_OBJECT_TYPE_BUFFER;
         buf[i].vk.base.device = cmd->vk.base.device;
         buf[i].vk.device_address = 0x10000 * (i + 1);
         buf[i].vk.size = size + 32;
         buf[i].vk.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            (i == 2 ? VK_BUFFER_USAGE_VERTEX_BUFFER_BIT : VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
         buf[i].va_bind_mem = &mem[i];
         buf[i].va_bind_tracked = true;
         buf[i].va_bind_lo = 16;
      }
      const VkBufferCopy2 upload = {
         .srcOffset = 4, .dstOffset = (exact || mode == SEPARATE) ? 16 : 8,
         .size = (exact || mode == SEPARATE) ? sizeof(quad) : size,
      };
      VkBufferCopy2 copy = {
         .srcOffset = pool ? pool_size - 64 : 16, .dstOffset = 24, .size = sizeof(quad),
      };
      if (mode == NO_BUDGET)
         dev->cover_shadow_bytes = HK_COVER_DEVICE_BUDGET;
      if (mode == STORAGE_ONLY)
         buf[1].vk.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      struct hk_cover_shadow *pending = NULL;
      if (mode == UPDATE) {
         struct hk_cs cs = {.cmd = cmd, .type = HK_CS_CDM, .sync.kind = HK_SYNC_XFER};
         cmd->current_cs.cs = &cs;
         memcpy(bytes, quad, sizeof(quad));
         hk_CmdUpdateBuffer(hk_cmd_buffer_to_handle(cmd), hk_buffer_to_handle(&buf[2]),
                            copy.dstOffset, copy.size, bytes);
         CHECK(cs.imm_writes.size);
         util_dynarray_fini(&cs.imm_writes);
         cmd->current_cs.cs = NULL;
         memset(bytes, 0, size + 64);
      } else {
         if (mode == REVERSED)
            hk_cover_note_copy(cmd, &buf[1], &buf[2], &copy);
         if (mode != EMPTY)
            hk_cover_note_copy(cmd, &buf[0], &buf[1], &upload);
         memcpy(bytes + buf[0].va_bind_lo + upload.srcOffset +
                   (copy.srcOffset - upload.dstOffset), quad, sizeof(quad));
         if (mode >= TOO_LARGE) {
            CHECK(!mem[1].cover_shadows && !cmd->cover_copies.size);
            struct hk_cover_copy_note note = hk_cover_copy_detail(
               &mem[1], buf[1].va_bind_lo + upload.dstOffset, size);
            CHECK(note.reason && !strcmp(note.reason, mode == TOO_LARGE ? "size" :
               mode == NO_BUDGET ? "device_budget" : "dst_usage"));
            dev->cover_shadow_bytes = 0;
         }
         if (mode == SEPARATE || mode == POOL || mode == POISON) {
            hk_cover_prepare_copies(cmd, 0, true, &pending, NULL);
            CHECK(pending);
            hk_cover_finish_copies(pending, true);
            pending = NULL;
            util_dynarray_clear(&cmd->cover_copies);
            memset(bytes, 0, size + 64);
         }
         if (mode == SHORT)
            copy.srcOffset += 12;
         if (mode != REVERSED)
            hk_cover_note_copy(cmd, &buf[1], &buf[2], &copy);
         if (mode == POISON)
            hk_cover_buffer_write_range(&buf[1], copy.srcOffset + 4, 4, HK_COVER_WRITE_STORAGE);
      }
      struct hk_cover_input vb = {&mem[2], 16 + copy.dstOffset, sizeof(quad)};
      uint32_t n;
      CHECK(!hk_cover_map(vb, &n, (struct hk_cover_order){0}));
      hk_cover_prepare_copies(cmd, 0, true, &pending, NULL);
      struct hk_cover_order order = {.pending = pending, .copy_count = 2};
      const uint8_t *data = hk_cover_map(vb, &n, order);
      if (mode <= POOL) {
         CHECK(data && n == sizeof(quad) && !memcmp(data, quad, n));
         if (exact) {
            /* staging -> A -> B -> strip, all in one primary. Neither
             * upload has been committed. Check both sides of B's ordinal. */
            CHECK(sizeof(quad) == 48 && pending && pending->submit_next);
            CHECK(!pending->ready && !pending->submit_next->ready);
            struct hk_cover_draw d = {
               .vertex = vb, .stride = 12, .width = 12, .components = 3,
               .format = VK_FORMAT_R32G32B32_SFLOAT, .count = 4,
               .shape = HK_VS_COVER_QUAD4_STRIP, .copy_count = 1,
               .program.output = {0, 1, 2, 3},
            };
            CHECK(hk_cover_evaluate_ordered(&d, order));
            d.copy_count++;
            CHECK(!hk_cover_evaluate_ordered(&d, order));
         }
         order.copy_count = (mode == STAGING || exact) ? 1 : 0;
         CHECK(!hk_cover_map(vb, &n, order));
      } else {
         CHECK(!data && hk_cover_input_miss(vb));
         struct hk_cover_copy_note note = hk_cover_copy_detail(&mem[2], vb.offset, vb.size);
         const char *why = mode >= TOO_LARGE ? "gpu_written(copy)" :
                           mode == EMPTY ? "private src_has_snap=0" :
                           mode == POISON ? "gpu_written(storage)" :
                                            "private src_snap_miss=1";
         CHECK(note.reason && !strcmp(note.reason, why));
         if (mode >= TOO_LARGE)
            CHECK(note.src_copy_size == size && note.size == sizeof(quad) &&
                  note.src_reason && !strcmp(note.src_reason, mode == TOO_LARGE ?
                     "size" : mode == NO_BUDGET ? "device_budget" : "dst_usage"));
      }
      hk_cover_finish_copies(pending, true);
      data = hk_cover_map(vb, &n, (struct hk_cover_order){0});
      CHECK(!!data == (mode <= POOL));
      if (mode == HOST_HOP) {
         struct hk_cover_input a = {&mem[1], 32, 48};
         CHECK(!mem[1].cover_shadows->ready);
         CHECK(!hk_cover_map(a, &n, (struct hk_cover_order){0}));
      }
      if (data) {
         CHECK(!memcmp(data, quad, sizeof(quad)));
         hk_cover_note_update(cmd, &buf[2], copy.dstOffset + 4, 4, bytes);
         CHECK(hk_cover_input_miss(vb) && mem[2].cover_shadows->invalid);
      }
      util_dynarray_clear(&cmd->cover_copies);
      for (unsigned i = 0; i < 3; ++i) {
         if (mem[i].cover_shadows)
            hk_cover_shadow_unref(mem[i].cover_shadows);
         util_dynarray_fini(&mem[i].cover_writes);
         simple_mtx_destroy(&mem[i].shader_reach.lock);
      }
      CHECK(!dev->cover_shadow_bytes);
      free(bytes);
   }
}

/* A staging slot is reused after an earlier transfer. Record the consumer
 * first to make sure only queue order determines which bytes are visible. */
static void
check_staging_reuse(struct hk_cmd_buffer *upload)
{
   enum {
      PRIVATE, HOST, INLINE, UNKNOWN_COPY, FAILED_SOURCE,
      SHORT, FILL, STORAGE, ALIAS, IMAGE_ALIAS, REVERSE, OTHER_QUEUE, REPLAY,
   };
   const float quad[4][3] = {
      {-1, -1, 0}, {1, -1, 0}, {-1, 1, 0}, {1, 1, 0},
   };
   struct hk_cmd_buffer *consume = calloc(1, sizeof(*consume));
   struct hk_queue *queues = calloc(2, sizeof(*queues));
   CHECK(consume && queues && sizeof(quad) == 48);
   consume->vk.base.device = upload->vk.base.device;
   for (unsigned mode = PRIVATE; mode <= REPLAY; mode++) {
      float stale[4][3] = {0};
      struct hk_device_memory mem[3] = {
         {.copy_map = (void *)quad},
         {.cover_private = mode != HOST && mode != INLINE,
          .cover_mapped = true, .copy_map = stale},
         {.cover_private = true},
      };
      struct hk_buffer buf[3] = {0};
      for (unsigned i = 0; i < 3; i++) {
         simple_mtx_init(&mem[i].shader_reach.lock, mtx_plain);
         mem[i].vk.size = mem[i].cover_size = sizeof(quad);
         mem[i].cover_notes = mode & 1;
         buf[i].vk.size = sizeof(quad);
         buf[i].vk.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            (i == 2 ? VK_BUFFER_USAGE_VERTEX_BUFFER_BIT : VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
         buf[i].va_bind_mem = &mem[i];
         buf[i].va_bind_tracked = true;
      }
      if (mode == PRIVATE || mode == IMAGE_ALIAS) {
         mem[1].vk.size = mem[1].cover_size = 4096;
         mem[1].has_image_binding = mem[1].cover_image_ranges = true;
         hk_cover_note_range(&mem[1], mode == PRIVATE ? 48 : 47, 1024,
                             HK_COVER_WRITE_IMAGE);
      }
      const VkBufferCopy2 full = {.size = sizeof(quad)};
      struct hk_cover_shadow *pending = NULL;
      if (mode == UNKNOWN_COPY) {
         buf[0].va_bind_tracked = false;
         hk_cover_note_copy(upload, &buf[0], &buf[1], &full);
         buf[0].va_bind_tracked = true;
      } else if (mode == FAILED_SOURCE) {
         hk_cover_note_copy(upload, &buf[0], &buf[1], &full);
      } else {
         hk_cover_note_update(upload, &buf[1], 0, sizeof(stale), stale);
         hk_cover_note_fill(upload, &buf[1], 0, sizeof(stale));
      }
      hk_cover_prepare_copies(upload, 0, mode != FAILED_SOURCE, &pending, queues);
      hk_cover_finish_copies(pending, true);
      pending = NULL;
      util_dynarray_clear(&upload->cover_copies);
      struct hk_cover_input mid = {&mem[1], 0, sizeof(quad)};
      uint32_t available;
      CHECK(!hk_cover_map(mid, &available, (struct hk_cover_order){.queue = queues}));

      hk_cover_note_copy(consume, &buf[1], &buf[2], &full);
      if (mode == ALIAS)
         hk_cover_note_range(&mem[1], 8, 4, HK_COVER_WRITE_STORAGE);
      VkBufferCopy2 region = full;
      if (mode == SHORT)
         region.size -= 4;
      if (mode == INLINE)
         hk_cover_note_update(upload, &buf[1], 0, sizeof(quad), quad);
      else
         hk_cover_note_copy(upload, &buf[0], &buf[1], &region);
      if (mode == FILL)
         hk_cover_note_fill(upload, &buf[1], 12, 4);
      if (mode == REVERSE)
         hk_cover_prepare_copies(consume, 0, true, &pending, queues);
      hk_cover_prepare_copies(upload, mode == REVERSE, true, &pending, queues);
      if (mode == PRIVATE) {
         hk_cover_finish_copies(pending, true);
         pending = NULL;
      }
      if (mode == STORAGE)
         hk_cover_note_range(&mem[1], 4, 4, HK_COVER_WRITE_STORAGE);
      if (mode == REPLAY)
         hk_cover_prepare_copies(upload, 1, true, &pending, queues);
      if (mode != REVERSE)
         hk_cover_prepare_copies(consume, 2, true, &pending, queues + (mode == OTHER_QUEUE));
      struct hk_cover_draw draw = {
         .vertex = {&mem[2], 0, sizeof(quad)}, .stride = 12, .width = 12,
         .components = 3, .format = VK_FORMAT_R32G32B32_SFLOAT, .count = 4,
         .shape = HK_VS_COVER_QUAD4_STRIP, .program.output = {0, 1, 2, 3},
      };
      struct hk_cover_order order = {.queue = queues, .pending = pending, .cmd_index = 2};
      CHECK(hk_cover_evaluate_ordered(&draw, order));
      order.cmd_index++;
      const bool covered = mode <= FAILED_SOURCE;
      CHECK((hk_cover_evaluate_ordered(&draw, order) == NULL) == covered);
      hk_cover_finish_copies(pending, true);
      CHECK((hk_cover_evaluate(&draw) == NULL) == covered);
      if (mode == HOST || mode == INLINE)
         CHECK(!hk_cover_map(mid, &available, (struct hk_cover_order){.queue = queues}));
      util_dynarray_clear(&upload->cover_copies);
      util_dynarray_clear(&consume->cover_copies);
      for (unsigned i = 0; i < 3; i++) {
         while (mem[i].cover_shadows) {
            struct hk_cover_shadow *s = mem[i].cover_shadows;
            mem[i].cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         util_dynarray_fini(&mem[i].cover_writes);
         simple_mtx_destroy(&mem[i].shader_reach.lock);
      }
      CHECK(!hk_cmd_buffer_device(upload)->cover_shadow_bytes);
   }
   util_dynarray_fini(&consume->cover_copies);
   free(consume);
   free(queues);
}

static void
check_slab_copy(struct hk_cmd_buffer *cmd, const struct hk_cover_draw *draw,
                const float vertices[][4])
{
   uint8_t staging[4096 + 256] = {0};
   struct hk_device_memory src_mem = {
      .vk.size = sizeof(staging), .cover_size = sizeof(staging),
      .copy_map = staging,
   };
   struct hk_device_memory dst_mem = {
      .vk.size = 1 << 20, .cover_private = true, .cover_notes = true,
   };
   simple_mtx_init(&src_mem.shader_reach.lock, mtx_plain);
   simple_mtx_init(&dst_mem.shader_reach.lock, mtx_plain);
   struct hk_buffer src = {
      .vk.size = sizeof(staging), .va_bind_mem = &src_mem, .va_bind_tracked = true,
   };
   struct hk_buffer dst = {
      .vk.size = dst_mem.vk.size, .va_bind_mem = &dst_mem, .va_bind_tracked = true,
      .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBufferCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .srcOffset = 256,
      .dstOffset = 8192, .size = 4096,
   };
   hk_cover_note_copy(cmd, &src, &dst, &region);
   CHECK(dst_mem.cover_shadows && dst_mem.cover_shadows->size == 4096);
   struct hk_cover_draw d = *draw;
   d.vertex = (struct hk_cover_input){&dst_mem, 8192 + 3072, 64};
   d.copy_count = 1;
   memcpy(staging + 256 + 3072, vertices, 64);
   struct hk_cover_order order = {0};
   struct hk_cover_shadow *pending = NULL;
   hk_cover_prepare_copies(cmd, 0, true, &pending, NULL);
   CHECK(pending);
   order.pending = pending;
   CHECK(!hk_cover_evaluate_ordered(&d, order));
   CHECK(hk_cover_evaluate(&d));
   hk_cover_buffer_write_range(&dst, 8192, 4, HK_COVER_WRITE_FILL);
   CHECK(hk_cover_evaluate_ordered(&d, order));
   hk_cover_finish_copies(pending, false);
   CHECK(!pending->ready && hk_cover_evaluate(&d));
   region.dstOffset = 16384;
   region.size = HK_COVER_COPY_MAX + 1;
   hk_cover_note_copy(cmd, &src, &dst, &region);
   struct hk_cover_copy_note note = hk_cover_copy_detail(&dst_mem, 16384 + 32, 64);
   CHECK(note.size == region.size && note.owner == (uintptr_t)cmd);
   CHECK(!strcmp(note.reason, "size"));
   region.dstOffset = 524288;
   region.size = 512;
   hk_cover_note_range(&src_mem, 256, 4, HK_COVER_WRITE_STORAGE);
   hk_cover_note_copy(cmd, &src, &dst, &region);
   note = hk_cover_copy_detail(&dst_mem, region.dstOffset, 64);
   CHECK(note.size == 512 && !strcmp(note.reason, "gpu_written"));
   /* A saturated allocation still has room for a disjoint 48 B hop.
    * Never relax the byte-range exclusion or the device-wide cap. */
   region = (VkBufferCopy2){.dstOffset = 600000, .size = HK_COVER_SHADOW_BUDGET - 4096};
   uint8_t *pool = calloc(1, region.size);
   CHECK(pool);
   hk_cover_note_update(cmd, &dst, region.dstOffset, region.size, pool);
   free(pool);
   CHECK(dst_mem.cover_shadows->size == region.size);
   region = (VkBufferCopy2){.dstOffset = 409600, .size = 48};
   hk_cover_note_copy(cmd, &src, &dst, &region);
   CHECK(dst_mem.cover_shadows->size == 48);
   while (dst_mem.cover_shadows) {
      struct hk_cover_shadow *s = dst_mem.cover_shadows;
      dst_mem.cover_shadows = s->next;
      hk_cover_shadow_unref(s);
   }
   util_dynarray_clear(&cmd->cover_copies);
   util_dynarray_fini(&src_mem.cover_writes);
   util_dynarray_fini(&dst_mem.cover_writes);
   simple_mtx_destroy(&src_mem.shader_reach.lock);
   simple_mtx_destroy(&dst_mem.shader_reach.lock);
}

static void
check_static_copy(struct hk_cmd_buffer *cmd, struct hk_buffer *src,
                  float vertices[][4], struct agx_draw strip)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_addr_range saved_vb = gfx->vb[0];
   const void *saved_cs = gfx->render.zls_first_cs;
   struct agx_va va = {.addr = 0x20000};
   struct agx_bo bo = {
      .va = &va, .size = 1024, .flags = AGX_BO_GPU_CACHED, .handle = 2,
   };
   struct hk_device_memory mem = {
      .vk.size = bo.size, .vk.memory_type_index = 1,
      .vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY, .vk.base.device = &dev->vk,
      .bo = &bo,
   };
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);
   pdev->mem_type_count = 2;
   pdev->mem_types[1].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   struct hk_buffer dst = {
      .vk.base.type = VK_OBJECT_TYPE_BUFFER, .vk.base.device = &dev->vk,
      .vk.size = 512, .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBindBufferMemoryInfo bind = {
      .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
      .buffer = hk_buffer_to_handle(&dst), .memory = hk_device_memory_to_handle(&mem),
      .memoryOffset = 256,
   };
   CHECK(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bind) == VK_SUCCESS);
   CHECK(mem.cover_private && !hk_device_memory_copy_map(&mem));
   gfx->vb[0] = (struct hk_addr_range){dst.vk.device_address, dst.vk.size};
   struct hk_cs pass = {.type = HK_CS_VDM, .g17p_pass_begins = true};
   gfx->render.zls_first_cs = &pass;
   gfx->render.first_draw_seen = true; /* stale pass flag cannot skip this stream */
   dev->cover_notes = true;
   const VkBufferCopy2 region = {.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .size = 80};
   vertices[3][0] = 0.5f;
   if (agx_chip_agx3_path(dev->dev.chip)) {
      /* Exercise the real entry point, stopping before GPU dispatch. */
      const VkCopyBufferInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
         .srcBuffer = hk_buffer_to_handle(src), .dstBuffer = hk_buffer_to_handle(&dst),
         .regionCount = 1, .pRegions = &region,
      };
      dev->meta.buffer_access.optimal_wg_size[4] = 64;
      hk_CmdCopyBuffer2(hk_cmd_buffer_to_handle(cmd), &info);
      CHECK(cmd->copy_pending.batch.count == 1);
      cmd->copy_pending = (struct hk_copy_pending){0};
      free(cmd->copy_regions);
      cmd->copy_regions = NULL;
   } else {
      hk_cover_note_copy(cmd, src, &dst, &region);
   }
   hk_g17p_note_stream_draw(cmd, &pass, strip);
   CHECK(pass.cover_draw.mask == 1 && !pass.anatomy_cover_miss);
   pass.stats.cmds++;
   /* A barrier ends the first stream before EndRendering. */
   hk_g17p_finish_color(cmd, NULL);
   CHECK(pass.cover_draw.bg.usc && !pass.anatomy_cover_miss);
   const char *miss = NULL;
   CHECK(hk_cover_background(&pass, true, &miss) == &pass.cr.bg.main);
   CHECK(!strcmp(miss, "no_static_copy"));
   vertices[3][0] = 1; /* host change between recording and submission */
   struct hk_cover_shadow *pending = NULL;
   hk_cover_prepare_copies(cmd, 1, true, &pending, NULL);
   CHECK(pending && !pending->ready);
   CHECK(hk_cover_background(&pass, true, &miss) == &pass.cr.bg.main);
   struct hk_cover_order order = {.pending = pending, .cmd_index = 1};
   CHECK(hk_cover_background_ordered(&pass, true, order, &miss) == &pass.cover_draw.bg);
   CHECK(hk_cover_background_ordered(&pass, false, order, &miss) == &pass.cr.bg.main);
   pass.cover_draw.copy_count = 0; /* a draw recorded before the same-CB copy */
   CHECK(hk_cover_background_ordered(&pass, true, order, &miss) == &pass.cr.bg.main);
   order.cmd_index = 0;
   CHECK(hk_cover_background_ordered(&pass, true, order, &miss) == &pass.cr.bg.main);
   order.cmd_index = 2;
   CHECK(hk_cover_background_ordered(&pass, true, order, &miss) == &pass.cover_draw.bg);
   hk_cover_finish_copies(pending, true);
   vertices[3][0] = 0.5f; /* staging reuse must not change the shadow */
   CHECK(hk_cover_background(&pass, true, &miss) == &pass.cover_draw.bg);
   vertices[3][0] = 1;
   pass.cover_draw.first = 2;
   CHECK(!strcmp(hk_cover_evaluate(&pass.cover_draw), "bounds"));
   pass.cover_draw.first = 0;
   pass.cover_draw.vertex.size = 64;
   CHECK(!hk_cover_evaluate(&pass.cover_draw));
   hk_cover_buffer_write_range(&dst, 76, 4, HK_COVER_WRITE_FILL);
   CHECK(mem.cover_shadows->invalid && hk_cover_evaluate(&pass.cover_draw));
   hk_cover_buffer_write_range(&dst, 60, 4, HK_COVER_WRITE_FILL);
   CHECK(hk_cover_background(&pass, true, &miss) == &pass.cr.bg.main);
   CHECK(!strcmp(miss, "gpu_written"));
   pending = NULL;
   hk_cover_prepare_copies(cmd, 1, true, &pending, NULL);
   CHECK(!pending && hk_cover_range_miss(&mem, 256, 1));

   dev->cover_notes = false;
   gfx->render.cover_stream = NULL;
   gfx->render.zls_first_cs = saved_cs;
   gfx->vb[0] = saved_vb;
   pdev->mem_type_count = 1;
   hk_sync_note_buffer_destroy(dev, &dst);
   rb_tree_remove(&dev->cover_inputs, &mem.cover_node);
   hk_cover_shadow_unref(mem.cover_shadows);
   util_dynarray_fini(&cmd->cover_copies);
   util_dynarray_fini(&mem.cover_writes);
   simple_mtx_destroy(&mem.shader_reach.lock);
}

static void
check_cover_write_notes(void)
{
   struct hk_device_memory mem = {.vk.size = 256, .cover_notes = true};
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);
   hk_cover_note_range(&mem, 16, 16, HK_COVER_WRITE_STORAGE);
   hk_cover_note_range(&mem, 48, 16, HK_COVER_WRITE_XFB);
   hk_cover_note_range(&mem, 0, 80, HK_COVER_WRITE_COPY);
   hk_cover_note_range(&mem, 32, 64, HK_COVER_WRITE_FILL);
   CHECK(!strcmp(hk_cover_range_miss(&mem, 15, 1), "gpu_written(copy)"));
   CHECK(!strcmp(hk_cover_range_miss(&mem, 16, 1), "gpu_written(storage)"));
   CHECK(!strcmp(hk_cover_range_miss(&mem, 32, 1), "gpu_written(copy)"));
   CHECK(!strcmp(hk_cover_range_miss(&mem, 63, 1), "gpu_written(xfb)"));
   CHECK(!strcmp(hk_cover_range_miss(&mem, 64, 1), "gpu_written(copy)"));
   CHECK(!strcmp(hk_cover_range_miss(&mem, 80, 1), "gpu_written(fill)"));
   CHECK(!hk_cover_range_miss(&mem, 96, 160));
   util_dynarray_fini(&mem.cover_writes);
   simple_mtx_destroy(&mem.shader_reach.lock);
}

static void
check_buffered_draws(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct hk_api_shader *saved = gfx->shaders[MESA_SHADER_VERTEX];
   const void *saved_cs = gfx->render.zls_first_cs;
   struct vk_vertex_input_state vi = {
      .attributes_valid = 1, .bindings_valid = 1,
      .attributes[0].format = VK_FORMAT_R32G32B32A32_SFLOAT,
   };
   dyn->vi = &vi;
   dyn->vi_binding_strides[0] = 16;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "passthrough position");
   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                           glsl_vec4_type(), "vertex");
   in->data.location = VERT_ATTRIB_GENERIC0;
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                            glsl_vec4_type(), "position");
   pos->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, pos, nir_load_var(&b, in), 0xf);
   struct hk_api_shader *vs = compile(dev, &b);
   gfx->shaders[MESA_SHADER_VERTEX] = vs;
   struct hk_vs_position p = hk_bound_hw_vs(gfx)->info.vs.position;
   CHECK(p.components == 4 && p.attrib == 0 && !p.program.count);

   struct {
      uint8_t padding[256];
      float vertices[13][4];
      uint8_t vpad[48];
      uint32_t indices[64];
      float matrices[4][16];
   } slab = {.vertices = {
      {-1, -1, 0, 1}, {1, -1, 0, 1}, {-1, 1, 0, 1}, {1, 1, 0, 1},
      {-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1},
      {-1, -1, 0, 1}, {1, -1, 0, 1}, {-1, 1, 0, 1},
      {-1, 1, 0, 1}, {1, -1, 0, 1}, {1, 1, 0, 1},
   }, .matrices[0] = {[0] = 1, [5] = 1, [10] = 1, [15] = 1}};
   float (*vertices)[4] = slab.vertices;
   float clip_quad[4][4];
   memcpy(clip_quad, vertices, sizeof(clip_quad));
   float *mat = slab.matrices[0];
   uint16_t i16[] = {0, 1, 2, 3, 3, 2, 4};
   uint32_t i32[] = {0, 1, 2, 3, 3, 2, 4};
   struct agx_va va = {.addr = 0x10000};
   struct agx_bo bo = {.va = &va, .size = sizeof(slab), .handle = 1};
   struct hk_device_memory mem = {
      .vk.size = sizeof(slab), .vk.alloc_flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
      .vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY, .vk.base.device = &dev->vk,
      .bo = &bo, .map = &slab, .copy_map = &slab, .cover_mapped = true,
   };
   simple_mtx_init(&dev->image_va_binds_lock, mtx_plain);
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);
   const VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   CHECK(hk_cover_memory_reject(&mem, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
   CHECK(hk_cover_memory_reject(&mem, 0));
   bo.flags = AGX_BO_GPU_CACHED;
   CHECK(hk_cover_memory_reject(&mem, coherent));
   CHECK(!hk_device_memory_copy_map(&mem));
   bo.flags = AGX_BO_SHAREABLE;
   CHECK(hk_cover_memory_reject(&mem, coherent));
   bo.flags = AGX_BO_WRITEBACK;
   CHECK(!hk_cover_memory_reject(&mem, coherent));
   struct hk_physical_device *pdev = hk_device_physical(dev);
   pdev->mem_type_count = 1;
   pdev->mem_types[0].propertyFlags = coherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
   dev->dev.ops.bo_mmap_independent = true;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   dev->vk.enabled_features.descriptorBuffer = true;
   dev->vk.enabled_features.accelerationStructure = true;
   const VkBufferUsageFlags2 pooled =
      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT |
      VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
      VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT |
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

   /* Describe storage before any draw input exists on this allocation. */
   struct hk_buffer output = {
      .vk.base.type = VK_OBJECT_TYPE_BUFFER, .vk.base.device = &dev->vk,
      .vk.size = sizeof(slab.padding),
      .vk.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   VkDevice device = hk_device_to_handle(dev);
   VkBuffer out = hk_buffer_to_handle(&output);
   VkBindBufferMemoryInfo output_bind = {
      .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
      .buffer = out, .memory = hk_device_memory_to_handle(&mem),
   };
   CHECK(hk_BindBufferMemory2(device, 1, &output_bind) == VK_SUCCESS);
   VkDescriptorAddressInfoEXT ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
      .address = va.addr, .range = 16,
   };
   VkDescriptorGetInfoEXT get = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .data.pStorageBuffer = &ai,
   };
   uint8_t record[128] = {0};
   hk_GetDescriptorEXT(device, &get, sizeof(record), record);
   CHECK(hk_cover_range_miss(&mem, 15, 2));
   CHECK(!hk_cover_range_miss(&mem, 16, 240));
   ai.address += 64;
   ai.format = VK_FORMAT_R32_UINT;
   get.type = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
   get.data.pStorageTexelBuffer = &ai;
   hk_GetDescriptorEXT(device, &get, sizeof(record), record);
   CHECK(hk_cover_range_miss(&mem, 63, 2));
   CHECK(!hk_cover_range_miss(&mem, 16, 48));
   CHECK(!hk_cover_range_miss(&mem, 80, 176));
   CHECK(!dev->cover_physical_writes);

   struct hk_buffer buffers[3] = {0};
   const uint32_t sizes[] = {
      sizeof(slab.vertices), sizeof(slab.indices), sizeof(slab.matrices),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(buffers); ++i) {
      buffers[i].vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buffers[i].vk.base.device = &dev->vk;
      buffers[i].vk.size = sizes[i];
      buffers[i].vk.usage = pooled;
      VkBindBufferMemoryInfo bind = {
         .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
         .buffer = hk_buffer_to_handle(&buffers[i]),
         .memory = hk_device_memory_to_handle(&mem),
         .memoryOffset = 256 * (i + 1),
      };
      CHECK(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bind) == VK_SUCCESS);
      CHECK(buffers[i].vk.device_address == va.addr + bind.memoryOffset);
   }
   CHECK(mem.cover_bda && !mem.cover_gpu_written && !mem.dedicated_buffer);
   gfx->vb[0] = (struct hk_addr_range){buffers[0].vk.device_address, sizes[0]};
   const char *miss = NULL;
   struct hk_cs cs = {.type = HK_CS_VDM};
   gfx->render.zls_first_cs = &cs;
   gfx->render.color_written = 1;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
   struct agx_draw strip = {.b = agx_3d(4, 1, 1)};
   check_cover_write_notes();
   dyn->cb.attachments[0].blend_enable = true;
   hk_g17p_note_first_draw(cmd, &cs, strip);
   CHECK(!cs.anatomy_cover_miss && !cs.cover_draw.mask);
   dev->cover_notes = true;
   hk_g17p_note_first_draw(cmd, &cs, strip);
   CHECK(!strcmp(cs.anatomy_cover_miss, "draw_state(blend)"));
   dyn->cb.attachments[0].blend_enable = false;
   dyn->cb.attachments[0].write_mask = 7;
   hk_g17p_note_first_draw(cmd, &cs, strip);
   CHECK(!strcmp(cs.anatomy_cover_miss, "draw_state(write_mask)"));
   dyn->cb.attachments[0].write_mask = 0xf;
   cs.anatomy_cover_miss = NULL;
   dyn->vp.scissors[0].extent.width--;
   hk_g17p_note_first_draw(cmd, &cs, strip);
   hk_g17p_elide_untouched_color(cmd, &cs);
   CHECK(!strcmp(cs.anatomy_cover_miss, "draw_state(scissor)"));
   dyn->vp.scissors[0].extent.width++;
   cs.anatomy_cover_miss = NULL;
   dev->cover_notes = false;
   hk_g17p_note_first_draw(cmd, &cs, strip);
   CHECK(!gfx->render.color_covered && cs.cover_draw.mask == 1);
   hk_g17p_elide_untouched_color(cmd, &cs);
   CHECK(cs.cover_draw.bg.usc && background_op == AGX_BG_CLEAR);
   CHECK(hk_cover_background(&cs, false, &miss) == &cs.cr.bg.main);
   cs.m5_continued_pass = true;
   CHECK(hk_cover_background(&cs, true, &miss) == &cs.cr.bg.main);
   cs.m5_continued_pass = false;
   CHECK(hk_cover_background(&cs, true, &miss) == &cs.cover_draw.bg);
   /* The same recording must reload after a host edit or unmap. */
   vertices[3][0] = 0.5f;
   CHECK(hk_cover_background(&cs, true, &miss) == &cs.cr.bg.main);
   vertices[3][0] = 1;
   vertices[3][2] = 2;
   CHECK(hk_cover_evaluate(&cs.cover_draw) != NULL);
   vertices[3][2] = 0;
   vertices[3][3] = 0;
   struct hk_cover_detail detail = {0};
   struct hk_cover_order debug = {.detail = &detail};
   CHECK(!strcmp(hk_cover_evaluate_ordered(&cs.cover_draw, debug), "transform"));
   CHECK(strstr(detail.text, "w<=0 v=3"));
   vertices[3][3] = 1;
   vertices[3][2] = -0.5f;
   CHECK(!strcmp(hk_cover_evaluate_ordered(&cs.cover_draw, debug), "coverage"));
   CHECK(strstr(detail.text, "z_clip"));
   struct hk_cover_draw negative = cs.cover_draw;
   negative.negative_one_to_one = true;
   CHECK(!hk_cover_evaluate(&negative));
   vertices[3][2] = 0;
   for (unsigned i = 0; i < 4; ++i) {
      vertices[i][0] *= 3;
      vertices[i][1] *= 3;
      vertices[i][3] = 3;
   }
   CHECK(!hk_cover_evaluate(&cs.cover_draw));
   vertices[3][0] = nextafterf(3, 0);
   CHECK(!strcmp(hk_cover_evaluate_ordered(&cs.cover_draw, debug), "coverage"));
   CHECK(strstr(detail.text, "ndc_bbox="));
   memcpy(vertices, clip_quad, sizeof(clip_quad));
   mem.cover_mapped = false;
   CHECK(hk_cover_evaluate(&cs.cover_draw) != NULL);
   mem.cover_mapped = true;
   check_rg16_depth_load(cmd, strip);
   check_slab_copy(cmd, &cs.cover_draw, vertices);
   check_private_uploads(cmd);
   check_staging_reuse(cmd);
   check_static_copy(cmd, &buffers[0], vertices, strip);
   struct hk_cover_draw d = cs.cover_draw;
   d.required = HK_VS_COVER_WINDING_CCW;
   CHECK(hk_cover_evaluate(&d) != NULL);
   d.required = HK_VS_COVER_WINDING_CW;
   d.shape = HK_VS_COVER_QUAD4_FAN;
   CHECK(hk_cover_evaluate(&d) != NULL);
   vertices[2][0] = 1;
   vertices[3][0] = -1;
   CHECK(hk_cover_evaluate(&d) == NULL);
   vertices[2][0] = -1;
   vertices[3][0] = 1;
   d.shape = HK_VS_COVER_TRI3;
   d.first = 4;
   d.count = 3;
   CHECK(hk_cover_evaluate(&d) == NULL);
   d.shape = HK_VS_COVER_QUAD6_LIST;
   d.first = 7;
   d.count = 6;
   CHECK(hk_cover_evaluate(&d) == NULL);
   d.first++;
   CHECK(hk_cover_evaluate(&d) != NULL);

   for (unsigned i = 0; i < 2; ++i) {
      memcpy(slab.indices, i ? (void *)i32 : (void *)i16,
             i ? sizeof(i32) : sizeof(i16));
      struct agx_draw list = agx_draw_indexed(
         6, 1, 1, -1, 0, buffers[1].vk.device_address, i ? sizeof(i32) : sizeof(i16),
         i ? AGX_INDEX_SIZE_U32 : AGX_INDEX_SIZE_U16, false);
      CHECK(hk_cover_record(cmd, &d, &p, list, HK_VS_COVER_QUAD6_LIST, 0) == NULL);
      CHECK(hk_cover_evaluate(&d) == NULL);
      d.bias = -2;
      CHECK(hk_cover_evaluate(&d) != NULL);
      list.restart = true;
      CHECK(hk_cover_record(cmd, &d, &p, list, HK_VS_COVER_QUAD6_LIST, 0) != NULL);
      list.restart = false;
      list.start++;
      CHECK(hk_cover_record(cmd, &d, &p, list, HK_VS_COVER_QUAD6_LIST, 0) != NULL);
   }
   gfx->vb[0].range++;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) != NULL);
   gfx->vb[0].range--;
   const VkFormat formats[] = {VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
                               VK_FORMAT_R16G16B16A16_SNORM};
   for (unsigned k = 0; k < ARRAY_SIZE(formats); ++k) {
      vi.attributes[0].format = formats[k];
      dyn->vi_binding_strides[0] = k ? 8 : 4;
      for (unsigned i = 0; i < 4; ++i) {
         uint8_t *out = (uint8_t *)vertices + i * dyn->vi_binding_strides[0];
         uint16_t xy[] = {i & 1 ? 0x3c00 : 0xbc00, i & 2 ? 0x3c00 : 0xbc00};
         int16_t sn[] = {i & 1 ? 32767 : -32768, i & 2 ? 32767 : -32767, 0, 32767};
         if (!k)
            memcpy(out, xy, 4);
         else if (k == 1)
            memcpy(out, clip_quad[i], 8);
         else
            memcpy(out, sn, 8);
      }
      CHECK(!hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0));
      CHECK(!hk_cover_evaluate(&d));
      memset(vertices, 0, 2 * (k == 1 ? 2 : 1));
      CHECK(hk_cover_evaluate(&d));
   }
   memcpy(vertices, clip_quad, sizeof(clip_quad));
   dyn->vi_binding_strides[0] = 16;
   vi.attributes[0].format = VK_FORMAT_R32G32B32A32_UINT;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) != NULL);
   vi.attributes[0].format = VK_FORMAT_R32G32B32A32_SFLOAT;
   vi.attributes[0].offset = 4;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) != NULL);
   vi.attributes[0].offset = 0;
   dyn->vi_binding_strides[0] = 1024;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) == NULL);
   CHECK(hk_cover_evaluate(&d) != NULL);
   dyn->vi_binding_strides[0] = 16;

   p = matrix_position(false);
   CHECK(p.program.count == 12 && p.components == 3);
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .stride = 16, .array_size = 1,
   };
   struct hk_buffer_address addr = {.base_addr = buffers[2].vk.device_address, .size = 64};
   struct hk_descriptor_set set = {
      .layout = layout, .mapped_ptr = &addr, .size = sizeof(addr),
   };
   gfx->descriptors.sets[0] = &set;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) == NULL);
   CHECK(hk_cover_evaluate(&d) == NULL);

   /* A non-dyadic projection rounds to the exact edge. Contraction with
    * a nonzero translation can give a different result and must fail. */
   for (unsigned i = 0; i < 4; ++i)
      vertices[i][0] *= 3;
   mat[0] = 1.0f / 3;
   CHECK(!hk_cover_evaluate(&d));
   CHECK(!fesetround(FE_DOWNWARD));
   CHECK(!strcmp(hk_cover_evaluate_ordered(&d, debug), "transform"));
   CHECK(strstr(detail.text, "rounding_mode"));
   CHECK(!fesetround(FE_TONEAREST));
   mat[0] = nextafterf(mat[0], 0);
   CHECK(hk_cover_evaluate(&d));
   mat[0] = 1.0f / 3;
   mat[12] = 1;
   CHECK(!strcmp(hk_cover_evaluate_ordered(&d, debug), "transform"));
   CHECK(strstr(detail.text, "contraction"));
   mat[12] = 0;
   mat[0] = 1;
   memcpy(vertices, clip_quad, sizeof(clip_quad));

   for (unsigned bytes = 0; bytes < 2; ++bytes) {
      for (unsigned form = INDEX_MUL; form <= INDEX_DYNAMIC; ++form) {
         struct hk_vs_position_note note = {0};
         struct hk_vs_position test = flat_matrix_position_ex(
            false, bytes, HK_VS_Z_NONE, 0, false, !bytes && form == INDEX_CLAMP,
            false, form, &note);
         if (form == INDEX_DYNAMIC) {
            CHECK(!test.components && note.vs_miss_reason == HK_POS_COEFFICIENT);
            CHECK(note.coeff_op == 1 + nir_num_opcodes +
                  (bytes ? nir_intrinsic_load_ubo : nir_intrinsic_load_deref));
            CHECK((bytes ? note.ubo_off_op : note.deref_idx_op) ==
                  1 + nir_num_opcodes + nir_intrinsic_load_vertex_id);
         } else {
            CHECK(test.components == 3 && test.program.loads[0] == 0xffff);
            struct hk_cover_draw proof;
            CHECK(!hk_cover_record(cmd, &proof, &test, strip, HK_VS_COVER_QUAD4_STRIP, 0));
            CHECK(!hk_cover_evaluate(&proof));
            if (form == INDEX_BASE) {
               CHECK(test.ubos[0].instance_stride == 192);
               struct agx_draw inst = strip;
               inst.start_instance = 1;
               CHECK(hk_cover_record(cmd, &proof, &test, inst, HK_VS_COVER_QUAD4_STRIP, 0));
               addr.size = sizeof(slab.matrices);
               memcpy(slab.matrices[3], mat, 64);
               CHECK(!hk_cover_record(cmd, &proof, &test, inst, HK_VS_COVER_QUAD4_STRIP, 0));
               CHECK(proof.ubos[0].offset == 768 + 192 && !hk_cover_evaluate(&proof));
               slab.matrices[3][0] = 0;
               CHECK(hk_cover_evaluate(&proof));
               inst.start_instance = UINT32_MAX;
               CHECK(hk_cover_record(cmd, &proof, &test, inst, HK_VS_COVER_QUAD4_STRIP, 0));
               addr.size = 64;
            }
         }
      }
   }
   struct hk_vs_position_note rejected = {0};
   CHECK(!tree_position(BAD_COEFF, &rejected).components);
   CHECK(rejected.term_miss == HK_TERM_OP && rejected.term_row == 0 &&
         rejected.coeff_op == 1 + nir_op_fsqrt);
   struct hk_cover_draw proof;
   struct hk_vs_position duplicate = matrix_position(true);
   CHECK(!hk_cover_record(cmd, &proof, &duplicate, strip, HK_VS_COVER_QUAD4_STRIP, 0));
   CHECK(hk_cover_evaluate(&proof));
   duplicate = tree_position(DUP_COLUMN, NULL);
   CHECK(!hk_cover_record(cmd, &proof, &duplicate, strip, HK_VS_COVER_QUAD4_STRIP, 0));
   CHECK(hk_cover_evaluate(&proof));

   struct hk_vs_position divide = tree_position(DIVIDE, NULL);
   CHECK(!hk_cover_record(cmd, &proof, &divide, strip, HK_VS_COVER_QUAD4_STRIP, 0));
   CHECK(!hk_cover_evaluate(&proof));
   mat[0] = 2;
   CHECK(!strcmp(hk_cover_evaluate(&proof), "coverage"));
   mat[0] = 3;
   CHECK(!strcmp(hk_cover_evaluate_ordered(&proof, debug), "transform"));
   CHECK(strstr(detail.text, "divisor") && strstr(detail.text, "b=3"));
   mat[0] = 1;
   mat[5] = 0;
   CHECK(!strcmp(hk_cover_evaluate(&proof), "transform"));
   mat[5] = 1;
   divide.program.ops[0].a = HK_POS_FIRST_OP;
   CHECK(hk_cover_record(cmd, &proof, &divide, strip, HK_VS_COVER_QUAD4_STRIP, 0));

   for (unsigned separate = 0; separate < 2; ++separate) {
      struct hk_vs_position stages = two_stage_position(separate, 0, NULL);
      CHECK(stages.components == 4 && stages.program.count == 34);
      CHECK(stages.program.words == 32 && !!stages.program.loads[1] == separate);
      const struct hk_position_program *prog = &stages.program;
      for (unsigned c = 0; c < 4; ++c) {
         CHECK(prog->output[c] >= HK_POS_FIRST_OP);
         struct hk_position_instr root = prog->ops[prog->output[c] - HK_POS_FIRST_OP];
         CHECK(root.op == (c < 2 ? HK_POS_MUL : HK_POS_FMA));
         if (c < 2) {
            CHECK(root.a >= HK_POS_FIRST_OP && root.b >= HK_POS_FIRST_OP);
            CHECK(prog->ops[root.a - HK_POS_FIRST_OP].op == HK_POS_FMA);
            CHECK(prog->ops[root.b - HK_POS_FIRST_OP].op == HK_POS_FMA);
         }
      }
      struct hk_buffer_address second = addr;
      second.base_addr += 64;
      struct hk_descriptor_set vp = set;
      vp.mapped_ptr = &second;
      if (separate)
         gfx->descriptors.sets[1] = &vp;
      else
         addr.size = 128;
      memcpy(slab.matrices[1], mat, 64);
      float *project = slab.matrices[1];
      mat[0] = 1024;
      mat[12] = 512;
      project[0] = 1.0f / 1024;
      project[12] = -0.5f;
      CHECK(!hk_cover_record(cmd, &proof, &stages, strip, HK_VS_COVER_QUAD4_STRIP, 0));
      CHECK(!hk_cover_evaluate(&proof));
      /* Op 33 adds 1 * -5.00017881 to a rounded 5.01017952.
       * Fusing the product carried by C changes Z, but neither result
       * clips a vertex. Exercise the full two-stage position program. */
      CHECK(prog->output[2] == HK_POS_FIRST_OP + 33);
      struct hk_position_instr *z = &proof.program.ops[33];
      SWAP(z->a, z->b);
      mat[14] = 3;
      project[10] = 1.6700598f;
      project[14] = -5.00017881f;
      const float c = 5.01017952f;
      CHECK((float)(3.0 * project[10]) == c);
      CHECK(fmaf(3, project[10], project[14]) != c + project[14]);
      CHECK(!hk_cover_evaluate(&proof));
      /* At the near plane the unfused result is zero and the other
       * contraction is negative. Only the [-W,W] convention admits it. */
      project[14] = -c;
      CHECK(fmaf(3, project[10], -c) < 0);
      CHECK(!strcmp(hk_cover_evaluate_ordered(&proof, debug), "coverage"));
      CHECK(strstr(detail.text, "z_clip"));
      proof.negative_one_to_one = true;
      CHECK(!hk_cover_evaluate(&proof));
      proof.negative_one_to_one = false;
      proof.depth_clip_disabled = true;
      CHECK(!hk_cover_evaluate(&proof));
      proof.depth_clip_disabled = false;
      mat[14] = 0;
      project[10] = 1;
      project[14] = 0;
      project[0] *= 0.5f;
      CHECK(!strcmp(hk_cover_evaluate(&proof), "coverage"));
      project[0] *= 2;
      project[15] = -1;
      CHECK(!strcmp(hk_cover_evaluate(&proof), "transform"));
      project[15] = 1;
      /* This addend would disappear even in a double, before projection. */
      mat[12] = 0x1p-70f;
      CHECK(!strcmp(hk_cover_evaluate(&proof), "transform"));
      mat[0] = NAN;
      CHECK(!strcmp(hk_cover_evaluate_ordered(&proof, debug), "transform"));
      CHECK(strstr(detail.text, "non_finite") && strstr(detail.text, "off=768") &&
            strstr(detail.text, stages.ubos[0].set ? "ubo=1" : "ubo=0"));
      mat[0] = 1;
      mat[12] = 0;
      project[1] = INFINITY;
      CHECK(!strcmp(hk_cover_evaluate(&proof), "transform"));
      if (separate)
         second.size--;
      else
         addr.size--;
      CHECK(hk_cover_record(cmd, &proof, &stages, strip, HK_VS_COVER_QUAD4_STRIP, 0));
      addr.size = 64;
      gfx->descriptors.sets[1] = NULL;
   }
   CHECK(two_stage_position(false, 30, NULL).program.count == HK_POS_OPS);
   CHECK(!two_stage_position(false, 31, &rejected).components);
   CHECK(rejected.term_miss == HK_TERM_LIMIT);
   for (unsigned form = PAIRS; form <= INLINE; ++form) {
      struct hk_vs_position tree = tree_position(form, NULL);
      CHECK(tree.program.count && tree.components == (form == XY_CONSTANT ? 2 : 4));
      CHECK(!hk_cover_record(cmd, &proof, &tree, strip, HK_VS_COVER_QUAD4_STRIP, 0));
      if (form == COEFF_PRODUCT || form == COEFF_SUM)
         mat[0] = mat[5] = 0.5f;
      CHECK(!hk_cover_evaluate(&proof));
      mat[0] = (form == COEFF_PRODUCT || form == COEFF_SUM) ? 0.25f : 0.5f;
      CHECK((hk_cover_evaluate(&proof) == NULL) == (form == INLINE));
      if (form == COEFF_SUM || form == SCALED_ROW) {
         mat[0] = 0.1f;
         CHECK(!strcmp(hk_cover_evaluate(&proof),
                       form == COEFF_SUM ? "transform" : "coverage"));
      }
      mat[0] = mat[5] = 1;
   }
   for (unsigned form = 0; form < 3; ++form) {
      struct hk_vs_position flip = flat_matrix_position_ex(
         false, form == 1, HK_VS_Z_ZERO_W, 0, true, form == 2, form == 1,
         INDEX_MUL, NULL);
      CHECK(flip.components == (form == 1 ? 4 : 3) && flip.ubos[0].offset == 0);
      struct hk_cover_draw flipped;
      CHECK(!hk_cover_record(cmd, &flipped, &flip, strip, HK_VS_COVER_QUAD4_STRIP,
                             HK_VS_COVER_WINDING_CCW));
      CHECK(!hk_cover_evaluate(&flipped));
      flipped.required = HK_VS_COVER_WINDING_CW;
      CHECK(!strcmp(hk_cover_evaluate(&flipped), "winding"));
   }
   CHECK(!flat_matrix_position(false, false, HK_VS_Z_NONE, -1).components);
   CHECK(!flat_matrix_position(false, false, HK_VS_Z_NONE, 1 << 28).components);
   CHECK(!flat_matrix_position(false, true, HK_VS_Z_NONE, 1 << 28).components);
   CHECK(flat_matrix_position(true, true, HK_VS_Z_NONE, 4).ubos[0].offset == 64);
   struct hk_shader *hw_vs = hk_bound_hw_vs(gfx);
   const struct hk_vs_position saved_pos = hw_vs->info.vs.position;
   for (unsigned mode = HK_VS_Z_NONE; mode <= HK_VS_Z_SAT; ++mode) {
      const bool rows = mode == HK_VS_Z_ZERO_W;
      struct hk_vs_position flat = flat_matrix_position(
         rows, mode == HK_VS_Z_SAT, mode, 0);
      CHECK(flat.components == 3 && flat.ubos[0].offset == 0);
      hw_vs->info.vs.position = flat;
      struct hk_cs pass = {.type = HK_CS_VDM};
      gfx->render.zls_first_cs = &pass;
      struct agx_draw invalid = strip;
      invalid.b.count[1] = 2;
      hk_g17p_note_first_draw(cmd, &pass, invalid);
      CHECK(!pass.cover_draw.mask);
      invalid = strip;
      invalid.start_instance = 1;
      hk_g17p_note_first_draw(cmd, &pass, invalid);
      CHECK(!pass.cover_draw.mask);
      hk_g17p_note_first_draw(cmd, &pass, strip);
      CHECK(pass.cover_draw.mask == 1);
      hk_g17p_elide_untouched_color(cmd, &pass);
      CHECK(pass.cover_draw.bg.usc && background_op == AGX_BG_CLEAR);
      CHECK(hk_cover_background(&pass, true, &miss) == &pass.cover_draw.bg);
      float *translate_z = &mat[rows ? 11 : 14];
      *translate_z = -0.5f;
      CHECK((hk_cover_background(&pass, true, &miss) == &pass.cover_draw.bg) ==
            (mode != HK_VS_Z_NONE));
      *translate_z = 1.5f;
      CHECK((hk_cover_background(&pass, true, &miss) == &pass.cover_draw.bg) ==
            (mode == HK_VS_Z_ZERO_W || mode == HK_VS_Z_SAT));
      *translate_z = 0;
   }
   hw_vs->info.vs.position = saved_pos;
   gfx->render.zls_first_cs = &cs;

   for (unsigned i = 0; i < 4; ++i) {
      vertices[i][0] = i & 1;
      vertices[i][1] = i >> 1;
   }
   mat[0] = mat[5] = 2;
   mat[12] = mat[13] = -1;
   CHECK(hk_cover_evaluate(&d) == NULL);
   for (unsigned i = 0; i < 4; ++i) {
      vertices[i][0] *= 1024;
      vertices[i][1] *= 512;
   }
   mat[0] /= 1024;
   mat[5] /= 512;
   CHECK(hk_cover_evaluate(&d) == NULL);
   mat[0] *= 0.5f;
   CHECK(hk_cover_evaluate(&d) != NULL);
   mat[0] *= 2;
   mat[1] = 1.0f / 1024;
   CHECK(hk_cover_evaluate(&d) != NULL);
   mat[1] = 0;
   mem.cover_mapped = false;
   CHECK(hk_cover_evaluate(&d) != NULL);
   mem.cover_mapped = true;
   addr.size--;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) != NULL);
   addr.size++;
   set.update_after_bind = true;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0) != NULL);
   set.update_after_bind = false;
   strip.start_instance = 1;
   /* load_instance_id alone is relative to firstInstance. */
   CHECK(!hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0));
   CHECK(!hk_cover_evaluate(&d));

   strip.start_instance = 0;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct vk_pipeline_layout pl = {
      .base.type = VK_OBJECT_TYPE_PIPELINE_LAYOUT, .set_count = 1,
      .set_layouts[0] = &layout->vk,
   };
   struct hk_descriptor_set *dynamic =
      calloc(1, sizeof(*dynamic) + sizeof(dynamic->dynamic_buffers[0]));
   CHECK(dynamic);
   dynamic->base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET;
   dynamic->layout = layout;
   dynamic->dynamic_buffers[0] = addr;
   layout->vk.dynamic_descriptor_count = 1;
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
   VkDescriptorSet handle = hk_descriptor_set_to_handle(dynamic);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   memcpy(slab.matrices[1], mat, 64);
   memcpy(slab.matrices[2], mat, 64);
   slab.matrices[2][0] *= 0.5f;
   desc->buffer_active = BITFIELD_BIT(1);
   for (uint32_t off = 64; off <= 256; off += 64) {
      hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&pl), 0, 1,
                               &handle, 1, &off);
      miss = hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0);
      if (off == 256) {
         CHECK(miss && !strcmp(miss, "bounds"));
      } else {
         CHECK(!miss && d.ubos[0].offset == 768 + off);
         CHECK((hk_cover_evaluate(&d) == NULL) == (off == 64));
      }
   }
   desc->buffer_active |= 1;
   CHECK(hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0));
   desc->buffer_active &= ~1u;

   struct hk_push_descriptor_set push = {0};
   desc->push[0] = &push;
   layout->vk.dynamic_descriptor_count = 0;
   layout->vk.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   layout->binding[0].offset = 16;
   layout->non_variable_descriptor_buffer_size = 32;
   p.ubos[0].push_ubo = hk_cover_push_ubo(layout, p.ubos[0].binding);
   CHECK(p.ubos[0].push_ubo == 17);
   VkDescriptorBufferInfo bi = {.buffer = hk_buffer_to_handle(&buffers[2]),
                                .range = 64};
   VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = 1, .pBufferInfo = &bi,
   };
   VkPushDescriptorSetInfoKHR pi = {
      .sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
      .layout = vk_pipeline_layout_to_handle(&pl),
      .descriptorWriteCount = 1, .pDescriptorWrites = &write,
   };
   for (unsigned i = 0; i < 2; ++i) {
      bi.offset = 64 * (i + 1);
      hk_CmdPushDescriptorSet2KHR(cb, &pi);
      CHECK(desc->push_active & 1);
      CHECK(!hk_cover_record(cmd, &d, &p, strip, HK_VS_COVER_QUAD4_STRIP, 0));
      CHECK((hk_cover_evaluate(&d) == NULL) == (i == 0));
   }
   /* The descriptor was snapped at recording, the matrix is read at
    * submission. A later write through another binding vetoes the draw. */
   memcpy(slab.matrices[2], mat, 64);
   CHECK(!hk_cover_evaluate(&d));
   mem.has_image_binding = true;
   CHECK(!strcmp(hk_cover_evaluate(&d), "image_alias"));
   mem.has_image_binding = false;
   dev->cover_physical_writes = true;
   CHECK(!strcmp(hk_cover_evaluate(&d), "bda"));
   dev->cover_physical_writes = false;
   CHECK(!hk_cover_evaluate(&d));
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   CHECK(!hk_cover_push_ubo(layout, p.ubos[0].binding));
   hk_CmdPushDescriptorSet2KHR(cb, &pi);
   CHECK(!mem.cover_gpu_written);
   CHECK(!strcmp(hk_cover_evaluate(&d), "gpu_written"));
   CHECK(!hk_cover_range_miss(&mem, 768, 128));
   memcpy(vertices, clip_quad, sizeof(clip_quad));
   CHECK(!hk_cover_evaluate(&cs.cover_draw));

   /* The output shares the slab with the live fullscreen vertex buffer.
    * Fill the gap between the two address descriptors and test both edges. */
   VkDeviceSize xfb_offset = 16, xfb_size = 48;
   hk_CmdBindTransformFeedbackBuffersEXT(cb, 0, 1, &out, &xfb_offset, &xfb_size);
   CHECK(hk_cover_range_miss(&mem, 16, 48));
   CHECK(!hk_cover_range_miss(&mem, 80, 176));
   CHECK(!hk_cover_evaluate(&cs.cover_draw));

   layout->vk.flags = 0;
   layout->binding[0].offset = 0;
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
   layout->vk.dynamic_descriptor_count = 1;
   bi = (VkDescriptorBufferInfo){.buffer = out, .offset = 192, .range = 16};
   write.dstSet = handle;
   write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
   hk_UpdateDescriptorSets(device, 1, &write, 0, NULL);
   CHECK(hk_cover_range_miss(&mem, 255, 1));
   CHECK(!hk_cover_range_miss(&mem, 80, 112));
   CHECK(!hk_cover_evaluate(&cs.cover_draw));

   struct hk_buffer_view view = {
      .vk.base.type = VK_OBJECT_TYPE_BUFFER_VIEW,
      .vk.buffer = &output.vk, .vk.offset = 128, .vk.range = 16,
   };
   VkBufferView view_handle = hk_buffer_view_to_handle(&view);
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
   layout->binding[0].stride = HK_MAX_DESCRIPTOR_SIZE;
   layout->descriptor_generation = agx_chip_descriptor_generation(dev->dev.chip);
   dynamic->mapped_ptr = record;
   dynamic->size = sizeof(record);
   write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
   write.pTexelBufferView = &view_handle;
   hk_UpdateDescriptorSets(device, 1, &write, 0, NULL);
   CHECK(hk_cover_range_miss(&mem, 127, 2));
   CHECK(!hk_cover_range_miss(&mem, 144, 48));
   CHECK(hk_cover_background(&cs, true, &miss) == &cs.cover_draw.bg);
   hk_sync_note_buffer_destroy(dev, &output);

   /* A new alias cannot forget old writes. A storage-capable binding alone
    * must leave the original draw valid until a storage descriptor is made. */
   struct hk_buffer alias = {
      .vk.base.type = VK_OBJECT_TYPE_BUFFER, .vk.base.device = &dev->vk,
      .vk.size = 320, .vk.usage = pooled,
   };
   output_bind.buffer = hk_buffer_to_handle(&alias);
   CHECK(hk_BindBufferMemory2(device, 1, &output_bind) == VK_SUCCESS);
   struct hk_cover_input input;
   CHECK(!strcmp(hk_cover_bind(dev, &input, (struct hk_addr_range){va.addr, 64},
                               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, va.addr),
                 "gpu_written"));
   CHECK(!hk_cover_evaluate(&cs.cover_draw));
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   layout->binding[0].stride = sizeof(struct hk_storage_buffer_address);
   bi = (VkDescriptorBufferInfo){.buffer = output_bind.buffer, .offset = 256,
                                 .range = VK_WHOLE_SIZE};
   write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   hk_UpdateDescriptorSets(device, 1, &write, 0, NULL);
   hk_sync_note_buffer_destroy(dev, &alias);
   CHECK(!strcmp(hk_cover_evaluate(&cs.cover_draw), "gpu_written"));
   CHECK(hk_cover_background(&cs, true, &miss) == &cs.cr.bg.main);
   CHECK(!mem.cover_gpu_written);

   /* A high usage bit must survive the 64-bit mask check. */
   alias.vk.device_address = 0;
   alias.vk.size = 64;
   alias.vk.usage |= VK_BUFFER_USAGE_2_MEMORY_DECOMPRESSION_BIT_EXT;
   output_bind.memoryOffset = 512;
   CHECK(hk_BindBufferMemory2(device, 1, &output_bind) == VK_SUCCESS);
   hk_sync_note_buffer_destroy(dev, &alias);
   CHECK(!strcmp(hk_cover_range_miss(&mem, 512, 64), "usage"));
   hk_cover_address_write(dev, va.addr + sizeof(slab), 16);
   CHECK(dev->cover_physical_writes);
   dev->cover_physical_writes = false;
   dev->vk.enabled_features.descriptorBuffer = false;
   dev->vk.enabled_features.accelerationStructure = false;
   util_dynarray_fini(&mem.cover_writes);

   desc->push[0] = NULL;
   desc->sets[0] = NULL;
   desc->buffer_active = desc->push_active = desc->push_dirty = 0;
   free(dynamic);
   free(layout);
   for (unsigned i = 0; i < ARRAY_SIZE(buffers); ++i)
      hk_sync_note_buffer_destroy(dev, &buffers[i]);
   rb_tree_remove(&dev->cover_inputs, &mem.cover_node);
   simple_mtx_destroy(&mem.shader_reach.lock);
   simple_mtx_destroy(&dev->image_va_binds_lock);
   gfx->vb[0] = (struct hk_addr_range){0};
   gfx->render.zls_first_cs = saved_cs;
   dyn->vi = NULL;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   gfx->shaders[MESA_SHADER_VERTEX] = saved;
   hk_api_shader_destroy(&dev->vk, &vs->vk, &dev->vk.alloc);
}

static void
check_chip(enum agx_chip chip, unsigned clusters)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(instance && pdev && dev && cmd);
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->dev.params.num_clusters_total = clusters;
   pdev->dev.params.num_cores_per_cluster = 10;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   cmd->vk.base.device = &dev->vk;
   check_later_stream_draw(cmd);
   if (agx_chip_agx3_path(chip)) {
      for (unsigned mode = FIXED_1X; mode <= FORCE_SAMPLE; ++mode) {
         check_depth_only_variant(dev, cmd, mode);
         while (bo_count)
            free(bos[--bo_count].bo._map);
      }
      cmd->vk.dynamic_graphics_state = (struct vk_dynamic_graphics_state){0};
   }

   if (agx_chip_agx3_path(chip))
      check_vs_prolog_mask(dev);
   agx_bg_eot_init(&dev->bg_eot, &dev->dev);
   dev->rodata.bo = __wrap_agx_bo_create(&dev->dev, 4096, 0, 0, NULL);

   struct agx_bo *ioto = __wrap_agx_bo_create(&dev->dev, 4096, 0, 0, NULL);
   cmd->ioto = (struct hk_ioto_arena){
      .bo = ioto, .map = ioto->_map, .base = ioto->va->addr, .capacity = ioto->size,
   };
   struct agx_bo *usc = __wrap_agx_bo_create(&dev->dev, 4096, 0, 0, NULL);
   cmd->uploader.usc = (struct hk_uploader){
      .map = usc->_map, .base = usc->va->addr, .capacity = usc->size,
      .cpu_cached = true,
   };
   struct agx_bo *data = __wrap_agx_bo_create(&dev->dev, 4096, 0, 0, NULL);
   cmd->uploader.main = (struct hk_uploader){
      .map = data->_map, .base = data->va->addr, .capacity = data->size,
      .cpu_cached = true,
   };

   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   struct hk_image image = {.vk.samples = VK_SAMPLE_COUNT_1_BIT};
   struct hk_image_view view = {.vk = {
      .image = &image.vk,
      .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
      .format = format,
   }};
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   gfx->render = (struct hk_rendering_state){
      .area.extent = {32, 32},
      .cr = {.width = 32, .height = 32, .layers = 1, .whole_attachments = true},
      .layer_count = 1,
      .color_att_count = 1,
      .color_att[0] = {.iview = &view, .vk_format = format,
                      .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
                      .store_op = VK_ATTACHMENT_STORE_OP_STORE},
      .tilebuffer = hk_tilebuffer_layout(dev, &format, sizeof(format), 1, 1,
                                         false, false, BITFIELD_BIT(0)),
   };
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   dyn->vp.viewport_count = dyn->vp.scissor_count = 1;
   dyn->vp.viewports[0] = (VkViewport){.width = 32, .height = 32, .maxDepth = 1};
   dyn->vp.scissors[0] = gfx->render.area;
   dyn->ms.rasterization_samples = dyn->ms.sample_mask = 1;
   dyn->cb.color_write_enables = BITFIELD_BIT(0);
   dyn->cb.attachments[0].write_mask = 0xf;
   gfx->fast_link_fs.app_color_written = BITFIELD_BIT(0);

   struct hk_api_shader *vs = fullscreen_vs(dev);
   gfx->shaders[MESA_SHADER_VERTEX] = vs;
   CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_square);
   CHECK((hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
          (HK_VS_COVER_TRI3_BIT | HK_VS_COVER_INDEP_FIRST_VERTEX_BIT |
           HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT)) ==
         (HK_VS_COVER_TRI3_BIT | HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT));
   check_draw(cmd, OPAQUE);
   check_draw(cmd, TERMINATE);
   check_draw(cmd, DEMOTE);

   /* Shared opaque FS for coverage-prover matrix tests. */
   struct hk_api_shader *opaque_fs = color_fs(dev, OPAQUE);
   gfx->shaders[MESA_SHADER_FRAGMENT] = opaque_fs;
   struct hk_cs stream = {.type = HK_CS_VDM};
   gfx->render.zls_first_cs = &stream;

   dyn->rs.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP;
   check_buffered_draws(cmd);

   /* Raw load_vertex_id depends on firstVertex: non-zero start must not cover. */
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1), .start = 3});
   CHECK(gfx->render.color_covered == 0);

   /* Zero instances never covers. */
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 0, 1)});
   CHECK(gfx->render.color_covered == 0);

   /* Non-zero start_instance and multi-instance still cover when VS ignores
    * instance system values. */
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(
      cmd, &stream,
      (struct agx_draw){.b = agx_3d(3, 2, 1), .start_instance = 7});
   CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

   /* Winding / cull_mode checks for fullscreen_vs: vertices (-1,-1),(3,-1),(-1,3)
    * have positive clip-space cross (+16 => CW for positive vp.height). */
   dyn->rs.front_face = VK_FRONT_FACE_CLOCKWISE;
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1)});
   CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1)});
   CHECK(gfx->render.color_covered == 0);

   /* Negative viewport height (DX12 Y-flip) flips framebuffer winding to CCW. */
   dyn->vp.viewports[0] = (VkViewport){.y = 32, .width = 32, .height = -32, .maxDepth = 1};
   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1)});
   CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

   dyn->rs.cull_mode = VK_CULL_MODE_FRONT_AND_BACK;
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1)});
   CHECK(gfx->render.color_covered == 0);

   dyn->vp.viewports[0] = (VkViewport){.width = 32, .height = 32, .maxDepth = 1};
   dyn->rs.cull_mode = VK_CULL_MODE_NONE;

   /* Stencil test with COMPARE_OP_ALWAYS on both faces cannot reject fragments. */
   gfx->render.stencil_att.iview = &view;
   dyn->ds.stencil.test_enable = true;
   dyn->ds.stencil.front.op.compare = VK_COMPARE_OP_ALWAYS;
   dyn->ds.stencil.back.op.compare = VK_COMPARE_OP_ALWAYS;
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1)});
   CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

   dyn->ds.stencil.front.op.compare = VK_COMPARE_OP_EQUAL;
   gfx->render.first_draw_seen = false;
   hk_g17p_note_first_draw(cmd, &stream,
                           (struct agx_draw){.b = agx_3d(3, 1, 1)});
   CHECK(gfx->render.color_covered == 0);
   dyn->ds.stencil.test_enable = false;
   gfx->render.stencil_att.iview = NULL;

   /* DX12 SV_VertexID pattern (gl_VertexIndex - gl_BaseVertex) is proven
    * independent of firstVertex, so draw.start != 0 still elides LOAD. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "sv_vertex_id tri");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *lo = nir_imm_float(&b, -1.0f), *hi = nir_imm_float(&b, 3.0f);
      nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo);
      nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *sv_vs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = sv_vs;
      CHECK((hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
             (HK_VS_COVER_TRI3_BIT | HK_VS_COVER_INDEP_FIRST_VERTEX_BIT |
              HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT)) ==
            (HK_VS_COVER_TRI3_BIT | HK_VS_COVER_INDEP_FIRST_VERTEX_BIT |
             HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT));
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(
         cmd, &stream, (struct agx_draw){.b = agx_3d(3, 1, 1), .start = 12});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));
      hk_api_shader_destroy(&dev->vk, &sv_vs->vk, &dev->vk.alloc);
   }

   /* 4-vertex TRIANGLE_STRIP fullscreen quad: (-1,-1),(1,-1),(-1,1),(1,1). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "quad strip");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *x = nir_bcsel(&b, nir_ine_imm(&b, nir_iand_imm(&b, id, 1), 0),
                             nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
      nir_def *y = nir_bcsel(&b, nir_ine_imm(&b, nir_iand_imm(&b, id, 2), 0),
                             nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.5f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *qvs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = qvs;
      CHECK((hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
             (HK_VS_COVER_QUAD4_STRIP_BIT | HK_VS_COVER_INDEP_FIRST_VERTEX_BIT |
              HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT)) ==
            (HK_VS_COVER_QUAD4_STRIP_BIT | HK_VS_COVER_INDEP_FIRST_VERTEX_BIT |
             HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT));
      CHECK(!(hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask & HK_VS_COVER_TRI3_BIT));

      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
      dyn->rs.front_face = VK_FRONT_FACE_CLOCKWISE;
      dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(
         cmd, &stream, (struct agx_draw){.b = agx_3d(4, 1, 1), .start = 8});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

      dyn->rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(4, 1, 1)});
      CHECK(!gfx->render.color_covered);
      dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;

      /* 3 vertices of a quad strip only draws half the screen: must not cover. */
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.color_covered == 0);

      /* Wrong topology (TRIANGLE_LIST with 4 verts) must not cover. */
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(4, 1, 1)});
      CHECK(gfx->render.color_covered == 0);

      dyn->rs.cull_mode = VK_CULL_MODE_NONE;
      hk_api_shader_destroy(&dev->vk, &qvs->vk, &dev->vk.alloc);
   }

   /* 4-vertex TRIANGLE_FAN fullscreen quad: (-1,-1),(1,-1),(1,1),(-1,1). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "quad fan");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *x = nir_bcsel(
         &b, nir_ior(&b, nir_ieq_imm(&b, id, 1), nir_ieq_imm(&b, id, 2)),
         nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
      nir_def *y = nir_bcsel(
         &b, nir_ige_imm(&b, id, 2),
         nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *fvs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = fvs;
      CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
            HK_VS_COVER_QUAD4_FAN_BIT);
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(4, 1, 1)});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));
      dyn->rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
      dyn->rs.front_face = VK_FRONT_FACE_CLOCKWISE;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(4, 1, 1)});
      CHECK(!gfx->render.color_covered);
      dyn->rs.cull_mode = VK_CULL_MODE_NONE;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(!gfx->render.color_covered);
      hk_api_shader_destroy(&dev->vk, &fvs->vk, &dev->vk.alloc);
   }

   /* 6-vertex TRIANGLE_LIST fullscreen quad:
    * (-1,-1),(1,-1),(-1,1) and (-1,1),(1,-1),(1,1). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "quad list");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *is_hi_x = nir_ior(
         &b, nir_ior(&b, nir_ieq_imm(&b, id, 1), nir_ieq_imm(&b, id, 4)),
         nir_ieq_imm(&b, id, 5));
      nir_def *is_hi_y = nir_ior(
         &b, nir_ior(&b, nir_ieq_imm(&b, id, 2), nir_ieq_imm(&b, id, 3)),
         nir_ieq_imm(&b, id, 5));
      nir_def *x = nir_bcsel(&b, is_hi_x, nir_imm_float(&b, 1.0f),
                             nir_imm_float(&b, -1.0f));
      nir_def *y = nir_bcsel(&b, is_hi_y, nir_imm_float(&b, 1.0f),
                             nir_imm_float(&b, -1.0f));
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *lvs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = lvs;
      CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
            HK_VS_COVER_QUAD6_LIST_BIT);
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(6, 1, 1)});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));
      hk_api_shader_destroy(&dev->vk, &lvs->vk, &dev->vk.alloc);
   }

   /* Partial 4-vertex quad covering only [-1, 0.5] x [-1, 1]: must NOT qualify. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "partial quad");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *x = nir_bcsel(&b, nir_ine_imm(&b, nir_iand_imm(&b, id, 1), 0),
                             nir_imm_float(&b, 0.5f), nir_imm_float(&b, -1.0f));
      nir_def *y = nir_bcsel(&b, nir_ine_imm(&b, nir_iand_imm(&b, id, 2), 0),
                             nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *pvs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = pvs;
      CHECK(!hk_bound_hw_vs(gfx)->info.vs.covers_clip_square);
      CHECK(hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask == 0);
      hk_api_shader_destroy(&dev->vk, &pvs->vk, &dev->vk.alloc);
   }

   /* Mixed CLEAR + LOAD MRT pass: RT0 is LOAD_OP_CLEAR with a non-zero clear
    * value, RT1 is LOAD_OP_LOAD and covered by the first draw. RT1's load must
    * be elided to CLEAR while RT0 keeps CLEAR. */
   {
      const VkFormat mrt_fmts[2] = {format, format};
      struct hk_rendering_state saved_render = gfx->render;
      const VkRenderingAttachmentInfo mrt_atts[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&view),
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
         },
         {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&view),
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         },
      };
      const VkRenderingInfo mrt_info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = saved_render.area,
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = mrt_atts,
      };
      gfx->render.color_att_count = 2;
      hk_attachment_init(&gfx->render.color_att[0], &mrt_atts[0]);
      memcpy(gfx->render.color_att[0].clear_colour, &mrt_atts[0].clearValue,
             sizeof(gfx->render.color_att[0].clear_colour));
      hk_attachment_init(&gfx->render.color_att[1], &mrt_atts[1]);
      gfx->render.tilebuffer = hk_tilebuffer_layout(
         dev, mrt_fmts, sizeof(VkFormat), 2, 1, false, false, 0x3);
      struct hk_cs mrt_stream = {.type = HK_CS_VDM};
      gfx->render.zls_first_cs = &mrt_stream;
      mrt_stream.cr.bg.main =
         hk_build_bg_eot(cmd, &mrt_info, false, false, false, NULL);
      CHECK(mrt_stream.cr.bg.main.usc);
      const uint64_t mrt_load_usc = mrt_stream.cr.bg.main.usc;
      /* Mixed CLEAR+LOAD may reorder reloads before clears in the BG key. */
      CHECK((background_ops[0] == AGX_BG_CLEAR &&
             background_ops[1] == AGX_BG_LOAD) ||
            (background_ops[0] == AGX_BG_LOAD &&
             background_ops[1] == AGX_BG_CLEAR));

      gfx->shaders[MESA_SHADER_VERTEX] = vs;
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      dyn->cb.color_write_enables = 0x3;
      dyn->cb.attachments[1].write_mask = 0xf;
      gfx->fast_link_fs.app_color_written = 0x3;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &mrt_stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.color_covered == 0x3);
      gfx->render.color_written = 0x3;
      hk_g17p_elide_untouched_color(cmd, &mrt_stream);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(mrt_stream.cr.bg.main.usc != mrt_load_usc);
      CHECK(background_ops[0] == AGX_BG_CLEAR);
      CHECK(background_ops[1] == AGX_BG_CLEAR);
      gfx->render = saved_render;
   }

   /* Negative-Z fullscreen triangle (z = -0.5, w = 1.0): sets
    * HK_VS_COVER_Z_NEG_ONE_OR_CLAMP_BIT; rejected under default [0,1] depth
    * clip, accepted with negativeOneToOne or depthClampEnable. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "neg z tri");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *lo = nir_imm_float(&b, -1.0f), *hi = nir_imm_float(&b, 3.0f);
      nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo);
      nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, -0.5f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *nz_vs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = nz_vs;
      CHECK((hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
             (HK_VS_COVER_TRI3_BIT | HK_VS_COVER_Z_NEG_ONE_OR_CLAMP_BIT)) ==
            (HK_VS_COVER_TRI3_BIT | HK_VS_COVER_Z_NEG_ONE_OR_CLAMP_BIT));
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      dyn->vp.depth_clip_negative_one_to_one = false;
      dyn->rs.depth_clamp_enable = false;
      dyn->rs.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.color_covered == 0);

      dyn->vp.depth_clip_negative_one_to_one = true;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

      dyn->vp.depth_clip_negative_one_to_one = false;
      dyn->rs.depth_clamp_enable = true;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));
      dyn->rs.depth_clamp_enable = false;
      hk_api_shader_destroy(&dev->vk, &nz_vs->vk, &dev->vk.alloc);
      gfx->shaders[MESA_SHADER_VERTEX] = vs;
   }

   /* Depth overwrite coverage: COMPARE_OP_ALWAYS + depthWriteEnable=true sets
    * depth_covered on a full-area LOAD depth attachment; COMPARE_OP_LESS does
    * not. */
   {
      gfx->render.active_depth = true;
      gfx->render.depth_att = (struct hk_attachment){
         .iview = &view,
         .vk_format = VK_FORMAT_D32_SFLOAT,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };
      dyn->ds.depth.test_enable = true;
      dyn->ds.depth.write_enable = true;
      dyn->ds.depth.compare_op = VK_COMPARE_OP_ALWAYS;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(gfx->render.depth_covered);

      dyn->ds.depth.compare_op = VK_COMPARE_OP_LESS;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(!gfx->render.depth_covered);

      /* Depth attachment flags (e.g. feedback loop / local read) refuse. */
      dyn->ds.depth.compare_op = VK_COMPARE_OP_ALWAYS;
      gfx->render.depth_att.flags = VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR;
      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(cmd, &stream,
                              (struct agx_draw){.b = agx_3d(3, 1, 1)});
      CHECK(!gfx->render.depth_covered);

      dyn->ds.depth.test_enable = false;
      dyn->ds.depth.write_enable = false;
      gfx->render.depth_att.iview = NULL;
      gfx->render.depth_att.flags = 0;
      gfx->render.active_depth = false;
   }

   /* Cross-term independence check: gl_Position shifts by
    * (firstVertex * firstInstance), so each parameter alone folds when the
    * other is 0, but joint independence is NOT proven and a draw with both
    * start != 0 and start_instance != 0 must be refused. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "cross term tri");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *fv = nir_load_first_vertex(&b);
      nir_def *bi = nir_load_base_instance(&b);
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), fv);
      nir_def *cross = nir_u2f32(&b, nir_imul(&b, fv, bi));
      nir_def *lo = nir_imm_float(&b, -1.0f), *hi = nir_imm_float(&b, 3.0f);
      nir_def *x = nir_fadd(&b, nir_bcsel(&b, nir_ieq_imm(&b, id, 1), hi, lo),
                            cross);
      nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, id, 2), hi, lo);
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      struct hk_api_shader *ct_vs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = ct_vs;
      const uint8_t m = hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask;
      CHECK(m & HK_VS_COVER_INDEP_FIRST_VERTEX_BIT);
      CHECK(m & HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT);
      CHECK(!(m & HK_VS_COVER_INDEP_BOTH_BIT));

      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(
         cmd, &stream, (struct agx_draw){.b = agx_3d(3, 1, 1), .start = 4});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(
         cmd, &stream,
         (struct agx_draw){.b = agx_3d(3, 1, 1), .start_instance = 5});
      CHECK(gfx->render.color_covered == BITFIELD_BIT(0));

      gfx->render.first_draw_seen = false;
      hk_g17p_note_first_draw(
         cmd, &stream,
         (struct agx_draw){.b = agx_3d(3, 1, 1), .start = 4, .start_instance = 5});
      CHECK(gfx->render.color_covered == 0);
      hk_api_shader_destroy(&dev->vk, &ct_vs->vk, &dev->vk.alloc);
      gfx->shaders[MESA_SHADER_VERTEX] = vs;
   }

   /* 6-vertex TRIANGLE_LIST quad whose shared diagonal matches in NDC but NOT
    * in raw clip-space (x, y, w) (w=1 vs w=2): must NOT qualify. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "mismatched w quad");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *id = nir_isub(&b, nir_load_vertex_id(&b), nir_load_base_vertex(&b));
      nir_def *is_hi_x = nir_ior(
         &b, nir_ior(&b, nir_ieq_imm(&b, id, 1), nir_ieq_imm(&b, id, 4)),
         nir_ieq_imm(&b, id, 5));
      nir_def *is_hi_y = nir_ior(
         &b, nir_ior(&b, nir_ieq_imm(&b, id, 2), nir_ieq_imm(&b, id, 3)),
         nir_ieq_imm(&b, id, 5));
      nir_def *scale = nir_bcsel(&b, nir_ige_imm(&b, id, 3),
                                 nir_imm_float(&b, 2.0f), nir_imm_float(&b, 1.0f));
      nir_def *x = nir_fmul(&b, nir_bcsel(&b, is_hi_x, nir_imm_float(&b, 1.0f),
                                          nir_imm_float(&b, -1.0f)), scale);
      nir_def *y = nir_fmul(&b, nir_bcsel(&b, is_hi_y, nir_imm_float(&b, 1.0f),
                                          nir_imm_float(&b, -1.0f)), scale);
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f), scale),
                    0xf);
      struct hk_api_shader *mw_vs = compile(dev, &b);
      gfx->shaders[MESA_SHADER_VERTEX] = mw_vs;
      CHECK(!(hk_bound_hw_vs(gfx)->info.vs.covers_clip_mask &
              HK_VS_COVER_QUAD6_LIST_BIT));
      hk_api_shader_destroy(&dev->vk, &mw_vs->vk, &dev->vk.alloc);
      gfx->shaders[MESA_SHADER_VERTEX] = vs;
   }

   hk_api_shader_destroy(&dev->vk, &opaque_fs->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &vs->vk, &dev->vk.alloc);
   hk_cmd_buffer_release_bos(cmd, &dev->dev);
   util_dynarray_fini(&cmd->large_bos);
   free(cmd->retained_set);
   agx_bg_eot_cleanup(&dev->bg_eot);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(cmd);
   free(dev);
   free(pdev);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(instance);
}

static void
check_agx2_early_reject(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   agx_bg_eot_init(&dev->bg_eot, &dev->dev);

   const struct vk_multisample_state ms = {
      .rasterization_samples = 1,
      .sample_mask = 1,
   };

   /* 1. Read-only depth test (depth_write = false): must NOT fold static_tests,
    * and must allow read-only early reject in the prolog. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2 discard readonly depth");
      b.shader->info.internal = false;
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_demote_if(&b, nir_flt_imm(&b, x, 16.0f));
      nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 0.5f),
                       nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DATA0,
                       .io_semantics.num_slots = 1,
                       .src_type = nir_type_float32);
      b.shader->info.io_lowered = true;
      hk_preprocess_nir_internal(dev->vk.physical, b.shader);
      nir_shader_gather_info(b.shader, b.impl);

      const struct vk_depth_stencil_state ds = {
         .depth = {
            .test_enable = true,
            .write_enable = false,
            .compare_op = VK_COMPARE_OP_LESS,
         },
      };
      struct vk_graphics_pipeline_state state = {.ms = &ms, .ds = &ds};
      struct vk_shader_compile_info info = {
         .stage = MESA_SHADER_FRAGMENT,
         .nir = b.shader,
         .robustness = &vk_robustness_disabled,
      };
      struct hk_api_shader *fs = NULL;
      CHECK(hk_compile_shader(dev, &info, &state, &dev->vk.enabled_features,
                              &dev->vk.alloc, &fs) == VK_SUCCESS);
      struct hk_shader *main = hk_fs_variant(fs, 1);
      CHECK(main && main->b.info.writes_sample_mask);
      CHECK(!main->info.fs.static_tests);
      CHECK(hk_g17p_fs_may_read_only_early_reject(dev, main));

      VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
      struct vk_dynamic_graphics_state dyn = {
         .ms = {.rasterization_samples = 1, .sample_mask = 1},
         .ds = ds,
         .cb = {
            .color_write_enables = 1,
            .attachments[0] = {
               .blend_enable = false,
               .src_color_blend_factor = VK_BLEND_FACTOR_ONE,
               .dst_color_blend_factor = VK_BLEND_FACTOR_ZERO,
               .color_blend_op = VK_BLEND_OP_ADD,
               .src_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
               .dst_alpha_blend_factor = VK_BLEND_FACTOR_ZERO,
               .alpha_blend_op = VK_BLEND_OP_ADD,
               .write_mask = 0xf,
            },
         },
         .cal.color_map[0] = 0,
      };
      struct hk_fs_link_inputs in = {
         .dyn = &dyn,
         .color_formats = &color_fmt,
         .color_formats_stride = sizeof(color_fmt),
         .color_att_count = 1,
         .active_color_mask = 1,
         .depth_attachment = true,
      };
      /* Unblended full-write-mask PUNCH_THROUGH must not run prolog early-Z/S
       * reject (keeps HSR and avoids losing prior tile color on discard). */
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));

      /* Trivial no-op blend (ONE, ZERO, ADD) stays PUNCH_THROUGH as well. */
      dyn.cb.attachments[0].blend_enable = true;
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));

      /* Real alpha blend reads TIB -> TRANSLUCENT_PUNCH_THROUGH -> allowed. */
      dyn.cb.attachments[0].src_color_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA;
      dyn.cb.attachments[0].dst_color_blend_factor =
         VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      CHECK(hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 4, false));
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 1, true));

      /* Partial color write mask on unblended RT also reads TIB -> allowed. */
      dyn.cb.attachments[0].blend_enable = false;
      dyn.cb.attachments[0].write_mask = 0x7;
      CHECK(hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));
      dyn.cb.attachments[0].write_mask = 0xf;

      /* Reading logic op (XOR) reads TIB -> allowed; COPY does not. */
      dyn.cb.logic_op_enable = true;
      dyn.cb.logic_op = VK_LOGIC_OP_COPY;
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));
      dyn.cb.logic_op = VK_LOGIC_OP_XOR;
      CHECK(hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));
      dyn.cb.logic_op_enable = false;

      /* Stencil-only read-only reject follows the same TIB-read rule. */
      dyn.ds.depth.test_enable = false;
      dyn.ds.stencil.test_enable = true;
      dyn.ds.stencil.front.op.compare = VK_COMPARE_OP_EQUAL;
      dyn.ds.stencil.back.op.compare = VK_COMPARE_OP_EQUAL;
      in.depth_attachment = false;
      in.stencil_attachment = true;
      CHECK(!hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));
      dyn.cb.attachments[0].blend_enable = true;
      CHECK(hk_g17p_read_only_early_reject_in(dev, main, &in, 1, false));

      /* Read-only early-reject prolog itself marks uses_fbfetch_output so the
       * linker keeps TRANSLUCENT_PUNCH_THROUGH and blocks HSR promotion. */
      {
         nir_builder pb = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "early_reject_prolog");
         struct agx_fs_prolog_key pkey = {
            .api_sample_mask = 0xff,
            .run_zs_tests = true,
            .nr_samples = 1,
         };
         agx_nir_fs_prolog(&pb, &pkey);
         CHECK(pb.shader->info.fs.uses_fbfetch_output);
         ralloc_free(pb.shader);
      }
      hk_api_shader_destroy(&dev->vk, &fs->vk, &dev->vk.alloc);
   }

   /* 2. Depth-writing static pipeline: folds static_tests and disables
    * read-only early reject. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2 discard depth write");
      b.shader->info.internal = false;
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      nir_demote_if(&b, nir_flt_imm(&b, x, 16.0f));
      b.shader->info.io_lowered = true;
      hk_preprocess_nir_internal(dev->vk.physical, b.shader);
      nir_shader_gather_info(b.shader, b.impl);

      const struct vk_depth_stencil_state ds = {
         .depth = {
            .test_enable = true,
            .write_enable = true,
            .compare_op = VK_COMPARE_OP_LESS,
         },
      };
      struct vk_graphics_pipeline_state state = {.ms = &ms, .ds = &ds};
      struct vk_shader_compile_info info = {
         .stage = MESA_SHADER_FRAGMENT,
         .nir = b.shader,
         .robustness = &vk_robustness_disabled,
      };
      struct hk_api_shader *fs = NULL;
      CHECK(hk_compile_shader(dev, &info, &state, &dev->vk.enabled_features,
                              &dev->vk.alloc, &fs) == VK_SUCCESS);
      struct hk_shader *main = hk_fs_variant(fs, 1);
      CHECK(main && main->b.info.writes_sample_mask);
      CHECK(main->info.fs.static_tests);
      CHECK(!hk_g17p_fs_may_read_only_early_reject(dev, main));
      hk_api_shader_destroy(&dev->vk, &fs->vk, &dev->vk.alloc);
   }

   agx_bg_eot_cleanup(&dev->bg_eot);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(dev);
   free(pdev);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(instance);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_abs_product();
   check_agx2_early_reject(AGX_CHIP_G13G);
   check_agx2_early_reject(AGX_CHIP_G14G);
   check_agx2_early_reject(AGX_CHIP_G16G);
   check_agx2_early_reject(AGX_CHIP_G17P);
   check_agx2_early_reject(AGX_CHIP_G17G);
   check_chip(AGX_CHIP_G13G, 1);
   check_chip(AGX_CHIP_G14G, 1);
   check_chip(AGX_CHIP_G15S, 2);
   check_chip(AGX_CHIP_G16G, 1);
   check_chip(AGX_CHIP_G17P, 1);
   check_chip(AGX_CHIP_G17C, 4);
   check_chip(AGX_CHIP_G17D, 8);
   check_chip(AGX_CHIP_G17S, 2);
   check_chip(AGX_CHIP_G17G, 1);
   check_chip(AGX_CHIP_G18G, 1);
   glsl_type_singleton_decref();
   return 0;
}
