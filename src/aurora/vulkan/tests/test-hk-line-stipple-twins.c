/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Emulation twins of a vertex shader that can draw stippled Bresenham lines.
 * A twin is compiled without pipeline state, so it must take the stipple mode
 * of the shader it stands in for:
 *  1. Lazily stippled (shader object): the custom-border twin saves its own
 *     software vertex source, and the software variant built from it keeps
 *     the border emulation the twin exists for.
 *  2. Statically stippled pipeline: the twin builds the software variant
 *     eagerly, like its parent.
 *  3. Stipple statically off: the twin builds neither.
 *  4. The mode survives a serialize/deserialize round trip of the parent.
 *
 * Also exercise serialization of fragment and compute optimization twins.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/blob.h"
#include "vk_graphics_state.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[512];
static unsigned fake_code_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_code_next; ++i) {
      free(fake_code_storage[i].data);
      fake_code_storage[i].data = NULL;
   }
   fake_code_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(fake_code_next < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[fake_code_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr =
      dev->shader_base + 0x100000 + (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   /* Hold a fixture reference until free_fake_bos() releases the storage. */
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_fake_bo(dev, size);
}

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   return VK_SUCCESS;
}

/* A vertex shader whose position comes from a combined image sampler: the
 * sample takes custom-border emulation, which the device compiles in lazily. */
static nir_shader *
build_sampling_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "line stipple twin vs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_def *vid = nir_i2f32(&b, nir_load_vertex_id(&b));
   nir_def *uv = nir_fmul_imm(&b, nir_vec2(&b, vid, vid), 0.0625f);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_store_output(&b, &txl->def, nir_imm_int(&b, 0),
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1},
                    .write_mask = 0xf);
   b.shader->info.outputs_written = VARYING_BIT_POS;
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

struct fixture {
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   struct hk_descriptor_set_layout *layout;
   struct vk_descriptor_set_layout *layouts[1];
};

static void
fixture_init(struct fixture *f, enum agx_chip chip)
{
   f->instance = calloc(1, sizeof(*f->instance));
   f->pdev = calloc(1, sizeof(*f->pdev));
   f->dev = calloc(1, sizeof(*f->dev));
   CHECK(f->instance && f->pdev && f->dev);

   struct hk_instance *instance = f->instance;
   struct hk_physical_device *pdev = f->pdev;
   struct hk_device *dev = f->dev;

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_VERTEX_BIT;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.customBorderColors = true;
   dev->vk.enabled_features.customBorderColorWithoutFormat = true;
   dev->vk.enabled_features.bresenhamLines = true;
   dev->vk.enabled_features.stippledBresenhamLines = true;
   dev->dev = pdev->dev;
   u_rwlock_init(&dev->shader_binary_cache.lock);

   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NULL, &stride,
      &alignment);
   CHECK(stride > 0);
   f->layout = calloc(1, sizeof(*f->layout) + sizeof(f->layout->binding[0]));
   CHECK(f->layout);
   f->layout->descriptor_generation = agx_chip_descriptor_generation(chip);
   f->layout->binding_count = 1;
   f->layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .array_size = 1,
      .stride = stride,
      .offset = 0,
   };
   f->layouts[0] = &f->layout->vk;
}

static void
fixture_fini(struct fixture *f)
{
   hk_shader_binary_cache_finish(f->dev);
   free(f->layout);
   free(f->dev);
   free(f->pdev);
   free(f->instance);
   free_fake_bos();
}

static struct hk_api_shader *
compile_vs(struct fixture *f, const struct vk_graphics_pipeline_state *state)
{
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_VERTEX,
      .nir = build_sampling_vs(),
      .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 1,
      .set_layouts = f->layouts,
   };
   struct hk_api_shader *shader = NULL;
   VkResult res = hk_compile_shader(f->dev, &info, state,
                                    &f->dev->vk.enabled_features,
                                    &f->dev->vk.alloc, &shader);
   CHECK(res == VK_SUCCESS && shader != NULL);
   return shader;
}

static struct hk_api_shader *
round_trip(struct fixture *f, struct hk_api_shader *shader)
{
   struct blob blob;
   blob_init_fixed(&blob, NULL, SIZE_MAX);
   CHECK(shader->vk.ops->serialize(&f->dev->vk, &shader->vk, &blob));
   const size_t size = blob.size;
   blob_finish(&blob);
   blob_init(&blob);
   CHECK(shader->vk.ops->serialize(&f->dev->vk, &shader->vk, &blob));
   CHECK(!blob.out_of_memory && blob.size == size);

   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *deser = NULL;
   VkResult res = hk_device_shader_ops.deserialize(
      &f->dev->vk, &reader, hk_shader_binary_version(f->pdev->dev.chip),
      &f->dev->vk.alloc, &deser);
   CHECK(res == VK_SUCCESS && deser != NULL);
   CHECK(!reader.overrun && reader.current == reader.end);
   blob_finish(&blob);
   return container_of(deser, struct hk_api_shader, vk);
}

static bool
has_sw(const struct hk_api_shader *shader)
{
   return shader->variants[HK_VS_VARIANT_SW].compiled;
}

static unsigned
sw_instrs(struct hk_api_shader *shader)
{
   CHECK(has_sw(shader));
   return shader->variants[HK_VS_VARIANT_SW].b.info.stats.instrs;
}

static void
destroy(struct fixture *f, struct hk_api_shader *shader)
{
   hk_api_shader_destroy(&f->dev->vk, &shader->vk, &f->dev->vk.alloc);
}

/* A shader object: stippling is decided at draw time. */
static void
check_lazy(struct fixture *f, bool deserialized)
{
   p_atomic_set(&f->pdev->border_emulation, 0);
   struct hk_api_shader *lazy = compile_vs(f, NULL);
   if (deserialized) {
      struct hk_api_shader *copy = round_trip(f, lazy);
      destroy(f, lazy);
      lazy = copy;
   }
   CHECK(lazy->border_source && !lazy->border_emulating);
   CHECK(lazy->sw_vs_source && !has_sw(lazy));

   /* The first stippled draw without border emulation. */
   struct hk_api_shader *lazy_sw = hk_sw_vs_twin(f->dev, lazy);
   CHECK(lazy_sw && has_sw(lazy_sw));
   CHECK(hk_api_shader_sw_vs(lazy) == &lazy_sw->variants[HK_VS_VARIANT_SW]);

   /* A custom-border sampler appears: draws bind the emulating twin, which
    * saves its own software source rather than sharing its parent's. */
   p_atomic_set(&f->pdev->border_emulation, 1);
   struct hk_api_shader *border = hk_border_twin(f->dev, lazy);
   CHECK(border && border->border_emulating && !border->border_source);
   CHECK(border->sw_vs_source && border->sw_vs_source != lazy->sw_vs_source);
   CHECK(!has_sw(border));

   struct hk_api_shader *border_sw = hk_sw_vs_twin(f->dev, border);
   CHECK(border_sw && border_sw->border_emulating);
   CHECK(hk_api_shader_sw_vs(border) ==
         &border_sw->variants[HK_VS_VARIANT_SW]);
   CHECK(sw_instrs(border_sw) > sw_instrs(lazy_sw));

   destroy(f, lazy);
}

static void
init_line_state(struct vk_graphics_pipeline_state *state,
                struct vk_input_assembly_state *ia,
                struct vk_rasterization_state *rs, bool stipple)
{
   memset(state, 0, sizeof(*state));
   memset(ia, 0, sizeof(*ia));
   memset(rs, 0, sizeof(*rs));
   ia->primitive_topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
   rs->line.mode = VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;
   rs->line.width = 1.0f;
   rs->line.stipple.enable = stipple;
   rs->line.stipple.factor = 3;
   rs->line.stipple.pattern = 0x0f0f;
   state->ia = ia;
   state->rs = rs;
}

/* A pipeline with static state: stippling on or off for every draw. */
static void
check_static(struct fixture *f, bool stipple, bool deserialized)
{
   struct vk_graphics_pipeline_state state;
   struct vk_input_assembly_state ia;
   struct vk_rasterization_state rs;
   init_line_state(&state, &ia, &rs, stipple);

   p_atomic_set(&f->pdev->border_emulation, 0);
   /* A static zero-to-one viewport can cross the feature boundary,
    * including the lazy twin compiled without pipeline state below.
    */
   const struct vk_viewport_state vp = {0};
   state.vp = &vp;
   f->dev->vk.enabled_features.depthClipControl = deserialized && stipple;
   struct hk_api_shader *parent = compile_vs(f, &state);
   if (deserialized) {
      f->dev->vk.enabled_features.depthClipControl = !stipple;
      struct hk_api_shader *copy = round_trip(f, parent);
      destroy(f, parent);
      parent = copy;
   }
   CHECK(parent->border_source && !parent->sw_vs_source);
   CHECK(has_sw(parent) == stipple);

   p_atomic_set(&f->pdev->border_emulation, 1);
   struct hk_api_shader *border = hk_border_twin(f->dev, parent);
   CHECK(border && border->border_emulating);
   CHECK(!border->sw_vs_source);
   CHECK(has_sw(border) == stipple);
   if (stipple)
      CHECK(sw_instrs(border) > sw_instrs(parent));

   destroy(f, parent);
   f->dev->vk.enabled_features.depthClipControl = false;
}

static void
check_chip(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f, chip);
   for (unsigned deserialized = 0; deserialized < 2; ++deserialized) {
      check_lazy(&f, deserialized);
      check_static(&f, true, deserialized);
      check_static(&f, false, deserialized);
   }
   fixture_fini(&f);
}

static nir_shader *
build_simple_fs(float red)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "twin round-trip fs");
   b.shader->info.internal = false;

   nir_def *color = nir_imm_vec4(&b, red, 0.25f, 0.5f, 1.0f);
   nir_store_output(&b, color, nir_imm_int(&b, 0),
                    .io_semantics = {.location = FRAG_RESULT_DATA0,
                                     .num_slots = 1},
                    .write_mask = 0xf);
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
check_g18g_frag_mono_round_trip(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G18G);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = build_simple_fs(1.0f),
      .robustness = &vk_robustness_disabled,
   };
   struct hk_api_shader *shader = NULL;
   VkResult res = hk_compile_shader(f.dev, &info, NULL,
                                    &f.dev->vk.enabled_features,
                                    &f.dev->vk.alloc, &shader);
   CHECK(res == VK_SUCCESS && shader != NULL);
   CHECK(shader->variants[0].g17p_mono_nir != NULL);
   CHECK(shader->variants[0].g17p_mono_preoptimized);

   struct hk_api_shader *copy = round_trip(&f, shader);
   CHECK(copy->variants[0].g17p_mono_nir != NULL);
   CHECK(copy->variants[0].g17p_mono_preoptimized);
   CHECK(copy->variants[0].g17p_mono_nir_size ==
         shader->variants[0].g17p_mono_nir_size);

   destroy(&f, copy);
   destroy(&f, shader);
   fixture_fini(&f);
}

static nir_shader *
build_simple_cs(unsigned add)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "twin round-trip cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                         .base = 0, .range = 8);
   nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *addr = nir_iadd(&b, ptr, nir_ishl_imm(&b, nir_u2u64(&b, id), 2));
   nir_store_global(&b, nir_iadd_imm(&b, id, add), addr, .align_mul = 4);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Publish two distinguishable compiled binaries by hand so both snapshots
 * are deterministic and neither import has access to a disk cache.
 */
static void
check_tier1_round_trip(mesa_shader_stage stage)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G15S);
   struct hk_api_shader *shaders[2] = {0};
   for (unsigned i = 0; i < 2; ++i) {
      struct vk_shader_compile_info info = {
         .stage = stage,
         .nir = stage == MESA_SHADER_FRAGMENT ? build_simple_fs(i)
                                               : build_simple_cs(i),
         .robustness = &vk_robustness_disabled,
      };
      CHECK(hk_compile_shader(f.dev, &info, NULL, &f.dev->vk.enabled_features,
                              &f.dev->vk.alloc, &shaders[i]) == VK_SUCCESS);
      CHECK(hk_api_num_variants(shaders[i]) == 1);
   }

   /* Neither a CS nor a FS needs a clip remap to import the binary. */
   f.dev->vk.enabled_features.depthClipControl = true;
   struct hk_api_shader *base = shaders[0];
   base->is_tier0 = true;
   base->has_tier1_cache_key = true;
   memset(base->tier1_cache_key, 0x5a, sizeof(base->tier1_cache_key));
   /* Give the variants distinct backend metadata even on chips that
    * lower a constant fragment output entirely into the epilog.
    */
   base->variants[0].b.info.stats.instrs = 1234;
   CHECK(shaders[1]->variants[0].b.info.stats.instrs != 1234);

   for (unsigned i = 0; i < 2; ++i) {
      if (i)
         __atomic_store_n(&base->tier1_twin, shaders[1], __ATOMIC_RELEASE);
      struct hk_api_shader *copy = round_trip(&f, base);
      CHECK(copy->vk.stage == stage);
      CHECK(copy->is_tier0 == (i == 0));
      CHECK(copy->has_tier1_cache_key == (i == 0));
      CHECK(!copy->tier1_reopt && !copy->tier1_twin && !copy->tier0_origin);
      if (!i)
         CHECK(!memcmp(copy->tier1_cache_key, base->tier1_cache_key,
                       sizeof(base->tier1_cache_key)));

      const struct hk_shader *src = &shaders[i]->variants[0];
      const struct hk_shader *dst = &copy->variants[0];
      CHECK(dst->compiled && dst->info.stage == stage);
      CHECK(dst->b.info.stats.instrs == src->b.info.stats.instrs);
      CHECK(dst->root_descriptor_size == src->root_descriptor_size);
      CHECK(dst->b.info.has_preamble == src->b.info.has_preamble);
      CHECK(dst->code_size == src->code_size && dst->data_size == src->data_size);
      if (src->code_size)
         CHECK(!memcmp(dst->code_ptr, src->code_ptr, src->code_size));
      if (src->data_size)
         CHECK(!memcmp(dst->data_ptr, src->data_ptr, src->data_size));
      CHECK(dst->g17p_mono_nir_size == src->g17p_mono_nir_size);
      if (src->g17p_mono_nir_size)
         CHECK(!memcmp(dst->g17p_mono_nir, src->g17p_mono_nir,
                       src->g17p_mono_nir_size));
      destroy(&f, copy);
   }
   __atomic_store_n(&base->tier1_twin, NULL, __ATOMIC_RELEASE);
   destroy(&f, shaders[1]);
   destroy(&f, base);
   fixture_fini(&f);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_chip(AGX_CHIP_G15S);
   check_chip(AGX_CHIP_G16G);
   check_chip(AGX_CHIP_G17P);
   check_chip(AGX_CHIP_G17S);
   check_g18g_frag_mono_round_trip();
   check_tier1_round_trip(MESA_SHADER_FRAGMENT);
   check_tier1_round_trip(MESA_SHADER_COMPUTE);
   glsl_type_singleton_decref();
   printf("hk_line_stipple_twins: OK\n");
   return 0;
}
