/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify Gen4 lazy mipLodBias twin specialization on G15G/G15S/G15C,
 * 9-tap shadow PCF instruction-count savings, hk_CreateSampler trigger
 * behavior, commutativity with minLod and custom-border twins, binary
 * serialize/deserialize promotion and rejection, disable_lazy_lod_bias,
 * and non-Gen4 chip invariance (G16G, G17P, G17S, G18G).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_entrypoints.h"
#include "aurora/vulkan/hk_image_view.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_nir_lower_image_view_min_lod.h"
#include "aurora/vulkan/hk_nir_sampler_bias.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_sampler.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"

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
static struct hk_rc_sampler fake_sampler_entry;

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
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);
VkResult __wrap_hk_sampler_heap_add(
   struct hk_device *dev, const struct hk_native_sampler_descriptor *desc,
   struct hk_rc_sampler **out);
void __wrap_hk_sampler_heap_remove(struct hk_device *dev,
                                   struct hk_rc_sampler *rc);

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

VkResult
__wrap_hk_sampler_heap_add(struct hk_device *dev,
                           const struct hk_native_sampler_descriptor *desc,
                           struct hk_rc_sampler **out)
{
   *out = &fake_sampler_entry;
   return VK_SUCCESS;
}

void
__wrap_hk_sampler_heap_remove(struct hk_device *dev, struct hk_rc_sampler *rc)
{
   CHECK(rc == &fake_sampler_entry);
}

static unsigned
instrs(struct hk_api_shader *shader)
{
   return hk_only_variant(shader)->b.info.stats.instrs;
}

static unsigned
binary_bytes(struct hk_api_shader *shader)
{
   return hk_only_variant(shader)->b.info.binary_size;
}

static void
count_tex_ops(const nir_shader *nir, unsigned *tex_out, unsigned *txb_out)
{
   unsigned tex_cnt = 0, txb_cnt = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            const nir_tex_instr *t = nir_instr_as_tex(instr);
            if (t->op == nir_texop_tex)
               tex_cnt++;
            else if (t->op == nir_texop_txb)
               txb_cnt++;
         }
      }
   }
   *tex_out = tex_cnt;
   *txb_out = txb_cnt;
}

static struct hk_descriptor_set_layout *
create_sampled_layout(struct hk_physical_device *pdev)
{
   const size_t size = sizeof(struct hk_descriptor_set_layout) +
                       sizeof(struct hk_descriptor_set_binding_layout);
   struct hk_descriptor_set_layout *layout = calloc(1, size);
   CHECK(layout);
   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NULL, &stride,
      &alignment);
   CHECK(stride > 0);
   layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   layout->vk.ref_cnt = 1;
   layout->descriptor_generation =
      agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 1;
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
   layout->binding[0].array_size = 1;
   layout->binding[0].offset = 0;
   layout->binding[0].stride = stride;
   return layout;
}

static void
init_fake_device(enum agx_chip chip, struct hk_instance **instance_out,
                 struct hk_physical_device **pdev_out,
                 struct hk_device **dev_out)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   instance->drirc.misc.image_view_min_lod = true;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 8;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.minLod = true;
   dev->vk.enabled_features.customBorderColors = true;
   dev->vk.enabled_features.geometryShader = true;
   dev->vk.enabled_features.fragmentShaderBarycentric = true;
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   *instance_out = instance;
   *pdev_out = pdev;
   *dev_out = dev;
}

static void
destroy_fake_device(struct hk_instance *instance,
                    struct hk_physical_device *pdev, struct hk_device *dev)
{
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, false);
   free(dev);
   free(pdev);
   free(instance);
   free_fake_bos();
}

static nir_shader *
build_2d_sampled_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                                  "sampled_2d_fs");
   b.shader->info.internal = false;
   const struct glsl_type *sampler_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
   nir_variable *var =
      nir_variable_create(b.shader, nir_var_uniform, sampler_type, "tex");
   var->data.descriptor_set = 0;
   var->data.binding = 0;

   nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_vec2_type(), "uv");
   in_uv->data.location = VARYING_SLOT_VAR0;
   nir_def *uv = nir_load_var(&b, in_uv);

   nir_deref_instr *deref = nir_build_deref_var(&b, var);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->op = nir_texop_tex;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, &tex->def, 0xf);
   return b.shader;
}

static nir_shader *
build_9tap_shadow_pcf_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                                  "shadow_pcf_9tap_fs");
   b.shader->info.internal = false;
   const struct glsl_type *sampler_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, true, false, GLSL_TYPE_FLOAT);
   nir_variable *var =
      nir_variable_create(b.shader, nir_var_uniform, sampler_type, "shadow");
   var->data.descriptor_set = 0;
   var->data.binding = 0;

   nir_variable *in_coord = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec_type(3), "coord");
   in_coord->data.location = VARYING_SLOT_VAR0;
   nir_def *coord3 = nir_load_var(&b, in_coord);
   nir_def *uv = nir_channels(&b, coord3, 0x3);
   nir_def *ref = nir_channel(&b, coord3, 2);

   nir_def *sum = nir_imm_float(&b, 0.0f);
   const float texel = 1.0f / 2048.0f;
   for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
         nir_def *off =
            nir_imm_vec2(&b, (float)dx * texel, (float)dy * texel);
         nir_def *tap_uv = nir_fadd(&b, uv, off);
         nir_deref_instr *deref = nir_build_deref_var(&b, var);
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->is_shadow = true;
         tex->is_new_style_shadow = true;
         tex->op = nir_texop_tex;
         tex->coord_components = 2;
         tex->dest_type = nir_type_float32;
         tex->src[0] =
            nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
         tex->src[1] =
            nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, tap_uv);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_comparator, ref);
         nir_def_init(&tex->instr, &tex->def, 1, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         sum = nir_fadd(&b, sum, &tex->def);
      }
   }

   nir_def *avg = nir_fmul_imm(&b, sum, 1.0f / 9.0f);
   nir_def *rgba = nir_vec4(&b, avg, avg, avg, nir_imm_float(&b, 1.0f));
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, rgba, 0xf);
   return b.shader;
}

static nir_shader *
build_tg4_only_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                                  "tg4_only_fs");
   b.shader->info.internal = false;
   const struct glsl_type *sampler_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
   nir_variable *var =
      nir_variable_create(b.shader, nir_var_uniform, sampler_type, "tex");
   var->data.descriptor_set = 0;
   var->data.binding = 0;

   nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_vec2_type(), "uv");
   in_uv->data.location = VARYING_SLOT_VAR0;
   nir_def *uv = nir_load_var(&b, in_uv);

   nir_deref_instr *deref = nir_build_deref_var(&b, var);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->op = nir_texop_tg4;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, &tex->def, 0xf);
   return b.shader;
}

static struct hk_api_shader *
compile_fragment(struct hk_device *dev, nir_shader *nir,
                 struct vk_descriptor_set_layout *const *layouts,
                 uint32_t layout_count)
{
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = nir,
      .robustness = &dev->vk.robustness_state,
      .set_layout_count = layout_count,
      .set_layouts = layouts,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &dev->vk.enabled_features, &dev->vk.alloc,
      &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

static void
destroy_shader(struct hk_device *dev, struct hk_api_shader *s)
{
   if (s)
      s->vk.ops->destroy(&dev->vk, &s->vk, &dev->vk.alloc);
}

static VkResult
roundtrip_shader(struct hk_device *dev, struct hk_api_shader *src,
                 struct hk_api_shader **out)
{
   *out = NULL;
   struct blob blob;
   blob_init(&blob);
   CHECK(src->vk.ops->serialize(&dev->vk, &src->vk, &blob));
   CHECK(!blob.out_of_memory);

   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *vk_out = NULL;
   VkResult res = hk_device_shader_ops.deserialize(
      &dev->vk, &reader, hk_shader_binary_version(dev->dev.chip),
      &dev->vk.alloc, &vk_out);
   blob_finish(&blob);
   if (res == VK_SUCCESS) {
      CHECK(vk_out != NULL);
      *out = container_of(vk_out, struct hk_api_shader, vk);
   }
   return res;
}

static void
test_gen4_chip(enum agx_chip chip, const char *name)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(chip, &instance, &pdev, &dev);
   CHECK(agx_chip_sampler_generation(chip) == AGX_SAMPLER_GENERATION_GEN4);

   struct hk_descriptor_set_layout *layout = create_sampled_layout(pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   const uint32_t bit_2d =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);

   /* 0. tg4-only shader ignores LOD bias and never attaches lod_bias_source. */
   nir_shader *tg4_nir = build_tg4_only_fs();
   CHECK(!hk_nir_has_lod_bias_ops(tg4_nir));
   struct hk_api_shader *tg4_s = compile_fragment(dev, tg4_nir, layouts, 1);
   CHECK(!tg4_s->lod_bias_source && !tg4_s->lod_bias_emulating);
   destroy_shader(dev, tg4_s);

   /* 1. 9-tap shadow PCF: lazy compile (lod_bias=0) vs biased twin (lod_bias=1)
    *    and eager compile. Confirm native tex path drops instruction count. */
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 0);

   nir_shader *pcf_nir = build_9tap_shadow_pcf_fs();
   CHECK(hk_nir_has_lod_bias_ops(pcf_nir));
   struct hk_api_shader *pcf_lazy = compile_fragment(dev, pcf_nir, layouts, 1);
   CHECK(pcf_lazy->lod_bias_source != NULL && !pcf_lazy->lod_bias_emulating);

   /* Check hk_CreateSampler with mipLodBias == 0.0f keeps lod_bias_emulation == 0. */
   VkSampler zero_sampler = VK_NULL_HANDLE;
   const VkSamplerCreateInfo zero_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipLodBias = 0.0f,
   };
   CHECK(hk_CreateSampler(hk_device_to_handle(dev), &zero_info, NULL,
                          &zero_sampler) == VK_SUCCESS);
   CHECK(p_atomic_read(&pdev->lod_bias_emulation) == 0);
   CHECK(hk_resolve_emulation_twin(dev, pcf_lazy, false) == pcf_lazy);
   hk_DestroySampler(hk_device_to_handle(dev), zero_sampler, NULL);

   /* Check hk_CreateSampler with non-zero mipLodBias flips lod_bias_emulation == 1. */
   VkSampler bias_sampler = VK_NULL_HANDLE;
   const VkSamplerCreateInfo bias_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipLodBias = -0.5f,
   };
   CHECK(hk_CreateSampler(hk_device_to_handle(dev), &bias_info, NULL,
                          &bias_sampler) == VK_SUCCESS);
   CHECK(p_atomic_read(&pdev->lod_bias_emulation) == 1);
   hk_DestroySampler(hk_device_to_handle(dev), bias_sampler, NULL);

   struct hk_api_shader *pcf_twin = hk_lod_bias_twin(dev, pcf_lazy);
   CHECK(pcf_twin && pcf_twin != pcf_lazy);
   CHECK(pcf_twin->lod_bias_emulating && !pcf_twin->lod_bias_source);
   CHECK(!pcf_twin->border_emulating && !pcf_twin->border_source);
   CHECK(hk_lod_bias_twin(dev, pcf_lazy) == pcf_twin);

   struct hk_api_shader *pcf_eager =
      compile_fragment(dev, build_9tap_shadow_pcf_fs(), layouts, 1);
   CHECK(pcf_eager->lod_bias_emulating && !pcf_eager->lod_bias_source);

   /* Verify post-desc LOD-bias lowering turns all 9 native tex ops into txb
    * ops, and the promoted twin produces byte-for-byte identical machine code
    * to the eager compile. */
   {
      struct hk_shader *twin_v = hk_only_variant(pcf_twin);
      struct hk_shader *eager_v = hk_only_variant(pcf_eager);
      CHECK(twin_v->b.info.binary_size == eager_v->b.info.binary_size);
      CHECK(memcmp(twin_v->b.binary, eager_v->b.binary,
                   eager_v->b.info.binary_size) == 0);

      nir_shader *check_nir = build_9tap_shadow_pcf_fs();
      unsigned tex_cnt = 0, txb_cnt = 0;
      count_tex_ops(check_nir, &tex_cnt, &txb_cnt);
      CHECK(tex_cnt == 9 && txb_cnt == 0);
      ralloc_free(check_nir);
   }

   const unsigned pcf_lazy_bytes = binary_bytes(pcf_lazy);
   const unsigned pcf_twin_bytes = binary_bytes(pcf_twin);
   const unsigned pcf_eager_bytes = binary_bytes(pcf_eager);
   const unsigned pcf_lazy_instrs = instrs(pcf_lazy);
   const unsigned pcf_twin_instrs = instrs(pcf_twin);
   const unsigned pcf_eager_instrs = instrs(pcf_eager);
   fprintf(stderr,
           "%s 9-tap shadow PCF: lazy=%uB (%u IR) twin=%uB (%u IR) eager=%uB (%u IR) (-%u bytes)\n",
           name, pcf_lazy_bytes, pcf_lazy_instrs, pcf_twin_bytes,
           pcf_twin_instrs, pcf_eager_bytes, pcf_eager_instrs,
           pcf_eager_bytes - pcf_lazy_bytes);
   CHECK(pcf_lazy_bytes < pcf_eager_bytes);
   CHECK(pcf_twin_bytes == pcf_eager_bytes);
   destroy_shader(dev, pcf_eager);
   destroy_shader(dev, pcf_lazy);

   /* 2. Commutativity across lod_bias, border_emulation, and min_lod. */
   p_atomic_set(&pdev->border_emulation, 1);
   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d);
   p_atomic_set(&pdev->lod_bias_emulation, 1);
   struct hk_api_shader *all_fresh =
      compile_fragment(dev, build_2d_sampled_fs(), layouts, 1);
   CHECK(all_fresh->border_emulating && !all_fresh->border_source);
   CHECK(all_fresh->min_lod_emulating && !all_fresh->min_lod_source);
   CHECK(all_fresh->lod_bias_emulating && !all_fresh->lod_bias_source);

   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 1);
   struct hk_api_shader *bias_only_fresh =
      compile_fragment(dev, build_2d_sampled_fs(), layouts, 1);
   CHECK(!bias_only_fresh->border_emulating && bias_only_fresh->border_source);
   CHECK(!bias_only_fresh->min_lod_emulating && bias_only_fresh->min_lod_source);
   CHECK(bias_only_fresh->lod_bias_emulating && !bias_only_fresh->lod_bias_source);

   /* Order A: lod_bias first (must NOT force border_emulating=true!), then
    * border, then min_lod. */
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   struct hk_api_shader *lazy_a =
      compile_fragment(dev, build_2d_sampled_fs(), layouts, 1);
   CHECK(lazy_a->lod_bias_source && !lazy_a->lod_bias_emulating);
   CHECK(lazy_a->border_source && !lazy_a->border_emulating);
   CHECK(lazy_a->min_lod_source && !lazy_a->min_lod_emulating);
   CHECK(binary_bytes(lazy_a) < binary_bytes(bias_only_fresh));

   p_atomic_set(&pdev->lod_bias_emulation, 1);
   struct hk_api_shader *a_bias = hk_resolve_emulation_twin(dev, lazy_a, false);
   CHECK(a_bias && a_bias->lod_bias_emulating && !a_bias->lod_bias_source);
   CHECK(!a_bias->border_emulating && a_bias->border_source != NULL);
   CHECK(!a_bias->min_lod_emulating && a_bias->min_lod_source != NULL);

   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *a_bias_border =
      hk_resolve_emulation_twin(dev, lazy_a, false);
   CHECK(a_bias_border && a_bias_border->lod_bias_emulating &&
         !a_bias_border->lod_bias_source);
   CHECK(a_bias_border->border_emulating && !a_bias_border->border_source);
   CHECK(!a_bias_border->min_lod_emulating &&
         a_bias_border->min_lod_source != NULL);

   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d);
   struct hk_api_shader *a_all = hk_resolve_emulation_twin(dev, lazy_a, false);
   CHECK(a_all && a_all->lod_bias_emulating && !a_all->lod_bias_source);
   CHECK(a_all->border_emulating && !a_all->border_source);
   CHECK(a_all->min_lod_emulating && !a_all->min_lod_source);

   /* Order B: border first, then lod_bias, then min_lod. */
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   struct hk_api_shader *lazy_b =
      compile_fragment(dev, build_2d_sampled_fs(), layouts, 1);

   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *b_border =
      hk_resolve_emulation_twin(dev, lazy_b, false);
   CHECK(b_border && b_border->border_emulating && !b_border->border_source);
   CHECK(!b_border->lod_bias_emulating && b_border->lod_bias_source != NULL);
   CHECK(!b_border->min_lod_emulating && b_border->min_lod_source != NULL);

   p_atomic_set(&pdev->lod_bias_emulation, 1);
   struct hk_api_shader *b_border_bias =
      hk_resolve_emulation_twin(dev, lazy_b, false);
   CHECK(b_border_bias && b_border_bias->border_emulating &&
         !b_border_bias->border_source);
   CHECK(b_border_bias->lod_bias_emulating && !b_border_bias->lod_bias_source);
   CHECK(!b_border_bias->min_lod_emulating &&
         b_border_bias->min_lod_source != NULL);

   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d);
   struct hk_api_shader *b_all = hk_resolve_emulation_twin(dev, lazy_b, false);
   CHECK(b_all && b_all->border_emulating && b_all->lod_bias_emulating &&
         b_all->min_lod_emulating);
   CHECK(!b_all->border_source && !b_all->lod_bias_source &&
         !b_all->min_lod_source);

   /* Order C: min_lod first, then lod_bias. */
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   struct hk_api_shader *lazy_c =
      compile_fragment(dev, build_2d_sampled_fs(), layouts, 1);

   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d);
   struct hk_api_shader *c_min_lod =
      hk_resolve_emulation_twin(dev, lazy_c, false);
   CHECK(c_min_lod && c_min_lod->min_lod_emulating &&
         !c_min_lod->min_lod_source);
   CHECK(!c_min_lod->lod_bias_emulating && c_min_lod->lod_bias_source != NULL);

   p_atomic_set(&pdev->lod_bias_emulation, 1);
   struct hk_api_shader *c_all = hk_resolve_emulation_twin(dev, lazy_c, false);
   CHECK(c_all && c_all->min_lod_emulating && c_all->lod_bias_emulating &&
         c_all->border_emulating);
   CHECK(!c_all->min_lod_source && !c_all->lod_bias_source &&
         !c_all->border_source);

   /* force_full = true promotes everything even when device flags are 0. */
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   struct hk_api_shader *lazy_f =
      compile_fragment(dev, build_2d_sampled_fs(), layouts, 1);
   struct hk_api_shader *forced = hk_resolve_emulation_twin(dev, lazy_f, true);
   CHECK(forced && forced->lod_bias_emulating && forced->min_lod_emulating &&
         forced->border_emulating);
   CHECK(!forced->lod_bias_source && !forced->min_lod_source &&
         !forced->border_source);

   /* 3. Binary serialize / deserialize round-trips:
    *    - unbiased round-trip when lod_bias=0
    *    - promotion when lod_bias=1 (border=0 stays border-free!)
    *    - simultaneous promotion (lod_bias + border + min_lod)
    *    - promotion when disable_lazy_lod_bias=true
    *    - rejection of biased binary when lod_bias=0 & !disable_lazy_lod_bias */
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   struct hk_api_shader *ser_lazy =
      compile_fragment(dev, build_2d_sampled_fs(), layouts, 1);

   struct hk_api_shader *deser_lazy = NULL;
   CHECK(roundtrip_shader(dev, ser_lazy, &deser_lazy) == VK_SUCCESS);
   CHECK(deser_lazy->lod_bias_source != NULL && !deser_lazy->lod_bias_emulating);
   CHECK(deser_lazy->border_source != NULL && !deser_lazy->border_emulating);
   CHECK(deser_lazy->min_lod_source != NULL && !deser_lazy->min_lod_emulating);
   destroy_shader(dev, deser_lazy);

   p_atomic_set(&pdev->lod_bias_emulation, 1);
   struct hk_api_shader *deser_bias = NULL;
   CHECK(roundtrip_shader(dev, ser_lazy, &deser_bias) == VK_SUCCESS);
   CHECK(deser_bias->lod_bias_emulating && !deser_bias->lod_bias_source);
   CHECK(!deser_bias->border_emulating && deser_bias->border_source != NULL);
   CHECK(!deser_bias->min_lod_emulating && deser_bias->min_lod_source != NULL);

   p_atomic_set(&pdev->border_emulation, 1);
   p_atomic_set(&pdev->min_lod_emulation_mask, bit_2d);
   struct hk_api_shader *deser_all = NULL;
   CHECK(roundtrip_shader(dev, ser_lazy, &deser_all) == VK_SUCCESS);
   CHECK(deser_all->lod_bias_emulating && !deser_all->lod_bias_source);
   CHECK(deser_all->border_emulating && !deser_all->border_source);
   CHECK(deser_all->min_lod_emulating && !deser_all->min_lod_source);
   destroy_shader(dev, deser_all);

   /* Biased binary rejected when lod_bias_emulation == 0 and !disable_lazy_lod_bias. */
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   struct hk_api_shader *deser_reject = NULL;
   CHECK(roundtrip_shader(dev, deser_bias, &deser_reject) ==
         VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   /* disable_lazy_lod_bias accepts biased binaries and promotes unbiased ones. */
   dev->disable_lazy_lod_bias = true;
   struct hk_api_shader *deser_accept_disabled = NULL;
   CHECK(roundtrip_shader(dev, deser_bias, &deser_accept_disabled) ==
         VK_SUCCESS);
   CHECK(deser_accept_disabled->lod_bias_emulating &&
         !deser_accept_disabled->lod_bias_source);
   destroy_shader(dev, deser_accept_disabled);

   struct hk_api_shader *deser_promote_disabled = NULL;
   CHECK(roundtrip_shader(dev, ser_lazy, &deser_promote_disabled) == VK_SUCCESS);
   CHECK(deser_promote_disabled->lod_bias_emulating &&
         !deser_promote_disabled->lod_bias_source);
   destroy_shader(dev, deser_promote_disabled);

   struct hk_api_shader *fresh_disabled =
      compile_fragment(dev, build_2d_sampled_fs(), layouts, 1);
   CHECK(!fresh_disabled->lod_bias_source && !fresh_disabled->lod_bias_emulating);
   CHECK(instrs(fresh_disabled) == instrs(bias_only_fresh));
   destroy_shader(dev, fresh_disabled);
   dev->disable_lazy_lod_bias = false;

   destroy_shader(dev, deser_bias);
   destroy_shader(dev, ser_lazy);
   destroy_shader(dev, lazy_f);
   destroy_shader(dev, lazy_c);
   destroy_shader(dev, lazy_b);
   destroy_shader(dev, lazy_a);
   destroy_shader(dev, bias_only_fresh);
   destroy_shader(dev, all_fresh);
   free(layout);
   destroy_fake_device(instance, pdev, dev);
}

static nir_shader *
build_2d_txl_fs(bool const_zero_lod)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options,
                                                  const_zero_lod ? "txl0_fs"
                                                                 : "txl_dyn_fs");
   b.shader->info.internal = false;

   const struct glsl_type *sampler_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
   nir_variable *var =
      nir_variable_create(b.shader, nir_var_uniform, sampler_type, "tex");
   var->data.descriptor_set = 0;
   var->data.binding = 0;

   nir_variable *in_uv =
      nir_variable_create(b.shader, nir_var_shader_in, glsl_vector_type(GLSL_TYPE_FLOAT, 3), "uv");
   in_uv->data.location = VARYING_SLOT_VAR0;
   nir_def *uv3 = nir_load_var(&b, in_uv);

   nir_deref_instr *deref = nir_build_deref_var(&b, var);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->op = nir_texop_txl;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_trim_vector(&b, uv3, 2));
   tex->src[3] = nir_tex_src_for_ssa(
      nir_tex_src_lod,
      const_zero_lod ? nir_imm_float(&b, 0.0f) : nir_channel(&b, uv3, 2));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_variable *out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "out");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, &tex->def, 0xf);
   return b.shader;
}

static void
test_agx3_hw_bias_chip(enum agx_chip chip)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(chip, &instance, &pdev, &dev);
   glsl_type_singleton_init_or_ref();
   CHECK(agx_chip_sampler_generation(chip) != AGX_SAMPLER_GENERATION_GEN4);
   CHECK(agx_chip_agx3_path(chip) && agx_chip_sampler_has_lod_bias(chip));

   struct hk_descriptor_set_layout *layout = create_sampled_layout(pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 0);

   /* Implicit-LOD tex and shadow PCF use hardware sampler bias natively and
    * never attach lod_bias_source on AGX3 hw-bias chips. */
   struct hk_api_shader *pcf =
      compile_fragment(dev, build_9tap_shadow_pcf_fs(), layouts, 1);
   CHECK(pcf->lod_bias_source == NULL && !pcf->lod_bias_emulating &&
         pcf->lod_bias_trigger_mask == 0);
   destroy_shader(dev, pcf);

   struct hk_api_shader *implicit =
      compile_fragment(dev, build_2d_sampled_fs(), layouts, 1);
   CHECK(implicit->lod_bias_source == NULL && !implicit->lod_bias_emulating &&
         implicit->lod_bias_trigger_mask == 0);
   destroy_shader(dev, implicit);

   /* Explicit txl(0.0) only needs promotion for HK_LOD_BIAS_EMU_ALL; dynamic
    * txl needs promotion for both ALL and NONZERO_ONLY (d3d_nearest_mip). */
   struct hk_api_shader *txl0 =
      compile_fragment(dev, build_2d_txl_fs(true), layouts, 1);
   CHECK(txl0->lod_bias_source != NULL && !txl0->lod_bias_emulating);
   CHECK(txl0->lod_bias_trigger_mask == HK_LOD_BIAS_EMU_ALL);

   struct hk_api_shader *txl_dyn =
      compile_fragment(dev, build_2d_txl_fs(false), layouts, 1);
   CHECK(txl_dyn->lod_bias_source != NULL && !txl_dyn->lod_bias_emulating);
   CHECK(txl_dyn->lod_bias_trigger_mask == HK_LOD_BIAS_EMU_MASK);

   /* Zero-bias sampler without d3d_nearest_mip leaves lod_bias_emulation == 0. */
   VkSampler zero_sampler = VK_NULL_HANDLE;
   const VkSamplerCreateInfo zero_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .mipLodBias = 0.0f,
   };
   CHECK(hk_CreateSampler(hk_device_to_handle(dev), &zero_info, NULL,
                          &zero_sampler) == VK_SUCCESS);
   CHECK(p_atomic_read(&pdev->lod_bias_emulation) == 0);
   hk_DestroySampler(hk_device_to_handle(dev), zero_sampler, NULL);

   /* With d3d_nearest_mip, a nearest-mip equal-filter sampler sets only
    * NONZERO_ONLY: txl(0.0) stays unpromoted while dynamic txl promotes. */
   instance->drirc.misc.d3d_nearest_mip = true;
   VkSampler d3d_noop_sampler = VK_NULL_HANDLE;
   CHECK(hk_CreateSampler(hk_device_to_handle(dev), &zero_info, NULL,
                          &d3d_noop_sampler) == VK_SUCCESS);
   CHECK(p_atomic_read(&pdev->lod_bias_emulation) ==
         HK_LOD_BIAS_EMU_NONZERO_ONLY);
   CHECK(!hk_api_shader_needs_lod_bias_twin(pdev, txl0));
   CHECK(hk_api_shader_needs_lod_bias_twin(pdev, txl_dyn));

   struct hk_api_shader *txl_dyn_twin = hk_lod_bias_twin(dev, txl_dyn);
   CHECK(txl_dyn_twin && txl_dyn_twin != txl_dyn);
   CHECK(txl_dyn_twin->lod_bias_emulating && !txl_dyn_twin->lod_bias_source);
   CHECK(txl_dyn_twin->lod_bias_trigger_mask == HK_LOD_BIAS_EMU_MASK);

   /* Round-trip txl0 while only NONZERO_ONLY is active: must stay unpromoted. */
   struct hk_api_shader *txl0_rt = NULL;
   CHECK(roundtrip_shader(dev, txl0, &txl0_rt) == VK_SUCCESS && txl0_rt != NULL);
   CHECK(txl0_rt->lod_bias_source != NULL && !txl0_rt->lod_bias_emulating &&
         txl0_rt->lod_bias_trigger_mask == HK_LOD_BIAS_EMU_ALL);
   destroy_shader(dev, txl0_rt);

   /* Round-trip txl_dyn while NONZERO_ONLY is active: must eagerly promote. */
   struct hk_api_shader *txl_dyn_rt = NULL;
   CHECK(roundtrip_shader(dev, txl_dyn, &txl_dyn_rt) == VK_SUCCESS &&
         txl_dyn_rt != NULL);
   CHECK(txl_dyn_rt->lod_bias_emulating && txl_dyn_rt->lod_bias_source == NULL);
   destroy_shader(dev, txl_dyn_rt);
   hk_DestroySampler(hk_device_to_handle(dev), d3d_noop_sampler, NULL);

   /* With d3d_nearest_mip, a nearest-mip sampler with magFilter != minFilter
    * cannot treat +1/64 as a no-op at level 0 (it crosses the mag/min switch),
    * so it must set HK_LOD_BIAS_EMU_ALL and promote txl0. */
   VkSampler d3d_diff_sampler = VK_NULL_HANDLE;
   const VkSamplerCreateInfo diff_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .mipLodBias = 0.0f,
   };
   CHECK(hk_CreateSampler(hk_device_to_handle(dev), &diff_info, NULL,
                          &d3d_diff_sampler) == VK_SUCCESS);
   CHECK((p_atomic_read(&pdev->lod_bias_emulation) & HK_LOD_BIAS_EMU_ALL) != 0);
   CHECK(hk_api_shader_needs_lod_bias_twin(pdev, txl0));
   hk_DestroySampler(hk_device_to_handle(dev), d3d_diff_sampler, NULL);
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   instance->drirc.misc.d3d_nearest_mip = false;

   /* Non-zero mipLodBias sampler sets HK_LOD_BIAS_EMU_ALL and promotes txl0. */
   VkSampler bias_sampler = VK_NULL_HANDLE;
   const VkSamplerCreateInfo bias_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipLodBias = -0.5f,
   };
   CHECK(hk_CreateSampler(hk_device_to_handle(dev), &bias_info, NULL,
                          &bias_sampler) == VK_SUCCESS);
   CHECK((p_atomic_read(&pdev->lod_bias_emulation) & HK_LOD_BIAS_EMU_ALL) != 0);
   CHECK(hk_api_shader_needs_lod_bias_twin(pdev, txl0));

   struct hk_api_shader *txl0_twin = hk_lod_bias_twin(dev, txl0);
   CHECK(txl0_twin && txl0_twin != txl0);
   CHECK(txl0_twin->lod_bias_emulating && !txl0_twin->lod_bias_source);
   CHECK(txl0_twin->lod_bias_trigger_mask == HK_LOD_BIAS_EMU_ALL);

   /* Biased binary is rejected when lod_bias_emulation == 0 & !disable_lazy. */
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   struct hk_api_shader *rejected = NULL;
   CHECK(roundtrip_shader(dev, txl0_twin, &rejected) ==
         VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   /* disable_lazy_lod_bias accepts biased binaries and promotes unbiased ones. */
   dev->disable_lazy_lod_bias = true;
   struct hk_api_shader *accepted = NULL;
   CHECK(roundtrip_shader(dev, txl0_twin, &accepted) == VK_SUCCESS && accepted);
   CHECK(accepted->lod_bias_emulating && !accepted->lod_bias_source);
   destroy_shader(dev, accepted);
   struct hk_api_shader *promoted = NULL;
   CHECK(roundtrip_shader(dev, txl0, &promoted) == VK_SUCCESS && promoted);
   CHECK(promoted->lod_bias_emulating && !promoted->lod_bias_source);
   destroy_shader(dev, promoted);
   dev->disable_lazy_lod_bias = false;

   hk_DestroySampler(hk_device_to_handle(dev), bias_sampler, NULL);
   destroy_shader(dev, txl_dyn);
   destroy_shader(dev, txl0);
   glsl_type_singleton_decref();
   free(layout);
   destroy_fake_device(instance, pdev, dev);
}

static nir_shader *
build_2d_sampled_gs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options,
                                                  "sampled_2d_gs");
   b.shader->info.internal = false;
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   const struct glsl_type *sampler_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
   nir_variable *var =
      nir_variable_create(b.shader, nir_var_uniform, sampler_type, "tex");
   var->data.descriptor_set = 0;
   var->data.binding = 0;

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_array_type(glsl_vec4_type(), 3, 0),
      "in_pos");
   in_pos->data.location = VARYING_SLOT_POS;

   nir_variable *out_pos = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "out_pos");
   out_pos->data.location = VARYING_SLOT_POS;

   nir_variable *out_col = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "out_col");
   out_col->data.location = VARYING_SLOT_VAR0;

   for (unsigned i = 0; i < 3; ++i) {
      nir_deref_instr *pos_deref = nir_build_deref_array_imm(
         &b, nir_build_deref_var(&b, in_pos), i);
      nir_def *pos = nir_load_deref(&b, pos_deref);
      nir_def *uv = nir_channels(&b, pos, 0x3);
      nir_deref_instr *tex_deref = nir_build_deref_var(&b, var);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->op = nir_texop_txl;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
      tex->src[1] =
         nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &tex_deref->def);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      nir_store_var(&b, out_pos, pos, 0xf);
      nir_store_var(&b, out_col, &tex->def, 0xf);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   return b.shader;
}

static struct hk_api_shader *
compile_geometry(struct hk_device *dev, nir_shader *nir,
                 struct vk_descriptor_set_layout *const *layouts,
                 uint32_t layout_count)
{
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_GEOMETRY,
      .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
      .nir = nir,
      .robustness = &dev->vk.robustness_state,
      .set_layout_count = layout_count,
      .set_layouts = layouts,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &dev->vk.enabled_features, &dev->vk.alloc,
      &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

static void
test_gen4_per_vertex_gs_twin(enum agx_chip chip)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(chip, &instance, &pdev, &dev);
   CHECK(agx_chip_sampler_generation(chip) == AGX_SAMPLER_GENERATION_GEN4);
   CHECK(agx_chip_clipped_barycentrics(chip));

   struct hk_descriptor_set_layout *layout = create_sampled_layout(pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 0);

   glsl_type_singleton_init_or_ref();
   /* Compile two GS instances before any biased sampler exists: both
    * mesh_source (for PerVertexKHR) and lod_bias_source must be preserved. */
   struct hk_api_shader *gs =
      compile_geometry(dev, build_2d_sampled_gs(), layouts, 1);
   struct hk_api_shader *gs2 =
      compile_geometry(dev, build_2d_sampled_gs(), layouts, 1);
   CHECK(gs->mesh_source != NULL && gs2->mesh_source != NULL);
   CHECK(gs->lod_bias_source != NULL && !gs->lod_bias_emulating);
   CHECK(gs2->lod_bias_source != NULL && !gs2->lod_bias_emulating);
   CHECK(!gs->per_vertex_twin && !gs2->per_vertex_twin);

   /* Take the per-vertex twin BEFORE triggering LOD-bias emulation: it must
    * carry lod_bias_source so a later biased sampler upgrades it in place. */
   struct hk_api_shader *pv = hk_per_vertex_twin(dev, gs);
   CHECK(pv != NULL && pv != gs);
   CHECK(pv->per_vertex_twin);
   CHECK(!pv->lod_bias_emulating && pv->lod_bias_source != NULL);
   const uint32_t pv_stride =
      pv->variants[HK_GS_VARIANT_RAST].info.gs.per_vertex_stride_B;
   CHECK(pv_stride != 0);

   /* Create a biased sampler and upgrade the per-vertex twin: the resulting
    * twin must preserve per_vertex_twin and its per-vertex layout while
    * emulating mipLodBias. */
   VkSampler bias_sampler = VK_NULL_HANDLE;
   const VkSamplerCreateInfo bias_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipLodBias = 1.0f,
   };
   CHECK(hk_CreateSampler(hk_device_to_handle(dev), &bias_info, NULL,
                          &bias_sampler) == VK_SUCCESS);
   CHECK(p_atomic_read(&pdev->lod_bias_emulation) != 0);

   struct hk_api_shader *pv_bias = hk_lod_bias_twin(dev, pv);
   CHECK(pv_bias != NULL && pv_bias != pv);
   CHECK(pv_bias->per_vertex_twin);
   CHECK(pv_bias->lod_bias_emulating && pv_bias->lod_bias_source == NULL);
   CHECK(pv_bias->variants[HK_GS_VARIANT_RAST].info.gs.per_vertex_stride_B ==
         pv_stride);

   /* Also verify taking a per-vertex twin AFTER the LOD-bias trigger on gs2
    * (compiled before the trigger) still preserves lod_bias_source and
    * promotes cleanly, and a GS compiled after the trigger produces an
    * already-emulating per-vertex twin. */
   struct hk_api_shader *pv_after = hk_per_vertex_twin(dev, gs2);
   CHECK(pv_after != NULL && pv_after != gs2 && pv_after->per_vertex_twin);
   CHECK(!pv_after->lod_bias_emulating && pv_after->lod_bias_source != NULL);
   struct hk_api_shader *pv_after_bias = hk_lod_bias_twin(dev, pv_after);
   CHECK(pv_after_bias != NULL && pv_after_bias != pv_after);
   CHECK(pv_after_bias->per_vertex_twin && pv_after_bias->lod_bias_emulating);
   CHECK(pv_after_bias->lod_bias_source == NULL);
   CHECK(pv_after_bias->variants[HK_GS_VARIANT_RAST].info.gs.per_vertex_stride_B ==
         pv_stride);

   struct hk_api_shader *gs_eager =
      compile_geometry(dev, build_2d_sampled_gs(), layouts, 1);
   CHECK(gs_eager->mesh_source != NULL && gs_eager->lod_bias_emulating &&
         gs_eager->lod_bias_source == NULL);
   struct hk_api_shader *pv_eager = hk_per_vertex_twin(dev, gs_eager);
   CHECK(pv_eager != NULL && pv_eager != gs_eager && pv_eager->per_vertex_twin);
   CHECK(pv_eager->lod_bias_emulating && pv_eager->lod_bias_source == NULL);
   CHECK(pv_eager->variants[HK_GS_VARIANT_RAST].info.gs.per_vertex_stride_B ==
         pv_stride);

   hk_DestroySampler(hk_device_to_handle(dev), bias_sampler, NULL);
   destroy_shader(dev, gs_eager);
   destroy_shader(dev, gs2);
   destroy_shader(dev, gs);
   glsl_type_singleton_decref();
   free(layout);
   destroy_fake_device(instance, pdev, dev);
}

static void
test_gen4_lod_bias_and_minmax_interplay(enum agx_chip chip)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(chip, &instance, &pdev, &dev);
   glsl_type_singleton_init_or_ref();

   struct hk_descriptor_set_layout *layout = create_sampled_layout(pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   p_atomic_set(&pdev->minmax_emulation, 0);

   /* Compile two identical fragment shaders before either trigger fires. */
   struct hk_api_shader *s_a =
      compile_fragment(dev, build_2d_sampled_fs(), layouts, 1);
   struct hk_api_shader *s_b =
      compile_fragment(dev, build_2d_sampled_fs(), layouts, 1);
   CHECK(s_a->lod_bias_source != NULL && !s_a->lod_bias_emulating);
   CHECK(s_a->minmax_source != NULL && !s_a->minmax_emulating);
   CHECK(s_b->lod_bias_source != NULL && !s_b->lod_bias_emulating);
   CHECK(s_b->minmax_source != NULL && !s_b->minmax_emulating);

   /* Binary round-trip preserves both deferred sources in variant_flags5. */
   struct hk_api_shader *s_rt = NULL;
   CHECK(roundtrip_shader(dev, s_a, &s_rt) == VK_SUCCESS && s_rt != NULL);
   CHECK(s_rt->lod_bias_source != NULL && !s_rt->lod_bias_emulating);
   CHECK(s_rt->minmax_source != NULL && !s_rt->minmax_emulating);
   destroy_shader(dev, s_rt);

   /* Order 1: LOD-bias first, then minmax. */
   p_atomic_set(&pdev->lod_bias_emulation, 1);
   struct hk_api_shader *a_bias = hk_lod_bias_twin(dev, s_a);
   CHECK(a_bias && a_bias != s_a);
   CHECK(a_bias->lod_bias_emulating && a_bias->lod_bias_source == NULL);
   CHECK(!a_bias->minmax_emulating && a_bias->minmax_source != NULL);

   p_atomic_set(&pdev->minmax_emulation, 1);
   struct hk_api_shader *a_both = hk_minmax_twin(dev, a_bias);
   CHECK(a_both && a_both != a_bias);
   CHECK(a_both->lod_bias_emulating && a_both->lod_bias_source == NULL);
   CHECK(a_both->minmax_emulating && a_both->minmax_source == NULL);

   /* Order 2: minmax first, then LOD-bias. */
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   struct hk_api_shader *b_mm = hk_minmax_twin(dev, s_b);
   CHECK(b_mm && b_mm != s_b);
   CHECK(b_mm->minmax_emulating && b_mm->minmax_source == NULL);
   CHECK(!b_mm->lod_bias_emulating && b_mm->lod_bias_source != NULL);

   p_atomic_set(&pdev->lod_bias_emulation, 1);
   struct hk_api_shader *b_both = hk_lod_bias_twin(dev, b_mm);
   CHECK(b_both && b_both != b_mm);
   CHECK(b_both->minmax_emulating && b_both->minmax_source == NULL);
   CHECK(b_both->lod_bias_emulating && b_both->lod_bias_source == NULL);

   /* Binary round-trip preserves both emulating flags in variant_flags5. */
   struct hk_api_shader *b_rt = NULL;
   CHECK(roundtrip_shader(dev, b_both, &b_rt) == VK_SUCCESS && b_rt != NULL);
   CHECK(b_rt->minmax_emulating && b_rt->minmax_source == NULL);
   CHECK(b_rt->lod_bias_emulating && b_rt->lod_bias_source == NULL);
   destroy_shader(dev, b_rt);

   destroy_shader(dev, s_b);
   destroy_shader(dev, s_a);
   glsl_type_singleton_decref();
   free(layout);
   destroy_fake_device(instance, pdev, dev);
}

static unsigned
count_global_const_loads(const nir_shader *nir)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_global_constant)
               count++;
         }
      }
   }
   return count;
}

static void
test_post_desc_lod_bias_bcsel_and_g15_lod(void)
{
   static const nir_shader_compiler_options opts = {0};

   /* 1. Vector bcsel condition + non-zero component swizzle on sampler handle:
    *    must extract the matching scalar condition & arm components, emit a
    *    single global load of the selected 64-bit address (no speculative
    *    untaken-arm read), and pass NIR validation. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &opts, "lod_bias_vec_bcsel");
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *c0 = nir_ieq_imm(&b, lane, 0);
      nir_def *c1 = nir_ine_imm(&b, lane, 0);
      nir_def *cond2 = nir_vec2(&b, c0, c1);

      nir_def *s0 = nir_bindless_sampler_agx(
         &b, nir_imm_int(&b, 0), nir_imm_intN_t(&b, 0, 16), .desc_set = 0);
      nir_def *s1 = nir_bindless_sampler_agx(
         &b, nir_imm_int(&b, 64), nir_imm_intN_t(&b, 1, 16), .desc_set = 0);
      nir_def *s2 = nir_bindless_sampler_agx(
         &b, nir_imm_int(&b, 128), nir_imm_intN_t(&b, 2, 16), .desc_set = 0);
      nir_def *s3 = nir_bindless_sampler_agx(
         &b, nir_imm_int(&b, 192), nir_imm_intN_t(&b, 3, 16), .desc_set = 0);

      nir_def *sel2 =
         nir_bcsel(&b, cond2, nir_vec2(&b, s0, s1), nir_vec2(&b, s2, s3));
      nir_def *chosen = nir_channel(&b, sel2, 1);

      nir_def *tex_h =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.25f, 0.5f));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, chosen);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DATA0);

      nir_validate_shader(b.shader, "before vec bcsel lod bias");
      CHECK(hk_nir_lower_lod_bias_post_desc(b.shader, 9));
      nir_validate_shader(b.shader, "after vec bcsel lod bias");

      /* Exactly one load_global_constant (for the bcsel-selected address). */
      CHECK(count_global_const_loads(b.shader) == 1);
      CHECK(tex->op == nir_texop_txb);
      int bias_idx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
      CHECK(bias_idx >= 0);
      nir_instr *bi = nir_def_instr(tex->src[bias_idx].src.ssa);
      CHECK(bi->type == nir_instr_type_intrinsic &&
            nir_instr_as_intrinsic(bi)->intrinsic ==
               nir_intrinsic_load_global_constant);
      /* Verify the selected address bcsel uses channel 1 (c1) and channel 1's
       * descriptor offsets (64 and 192, not channel 0's 0 and 128). */
      nir_def *addr = nir_instr_as_intrinsic(bi)->src[0].ssa;
      CHECK(nir_def_is_alu(addr) && nir_def_as_alu(addr)->op == nir_op_bcsel);
      nir_alu_instr *addr_sel = nir_def_as_alu(addr);
      nir_scalar c_sc = nir_scalar_chase_movs(nir_get_scalar(
         addr_sel->src[0].src.ssa, addr_sel->src[0].swizzle[0]));
      CHECK(c_sc.def == c1 && c_sc.comp == 0);
      nir_def *t_off_u64 = nir_def_as_alu(addr_sel->src[1].src.ssa)->src[1].src.ssa;
      nir_def *f_off_u64 = nir_def_as_alu(addr_sel->src[2].src.ssa)->src[1].src.ssa;
      nir_def *t_off = nir_def_as_alu(t_off_u64)->src[0].src.ssa;
      nir_def *f_off = nir_def_as_alu(f_off_u64)->src[0].src.ssa;
      CHECK(nir_src_as_uint(nir_def_as_alu(t_off)->src[0].src) == 64);
      CHECK(nir_src_as_uint(nir_def_as_alu(f_off)->src[0].src) == 192);
      ralloc_free(b.shader);
   }

   /* 2. bcsel with one unresolvable arm must fail cleanly without leaking a
    *    dead speculative global load for the resolvable arm. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &opts, "lod_bias_partial_bcsel");
      nir_def *cond = nir_ine_imm(&b, nir_load_subgroup_invocation(&b), 0);
      nir_def *s0 = nir_bindless_sampler_agx(
         &b, nir_imm_int(&b, 0), nir_imm_intN_t(&b, 0, 16), .desc_set = 0);
      nir_def *opaque = nir_u2u16(&b, nir_load_subgroup_invocation(&b));
      nir_def *sel = nir_bcsel(&b, cond, s0, opaque);

      nir_def *tex_h =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.25f, 0.5f));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sel);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DATA0);

      nir_validate_shader(b.shader, "before partial bcsel lod bias");
      CHECK(!hk_nir_lower_lod_bias_post_desc(b.shader, 9));
      nir_validate_shader(b.shader, "after partial bcsel lod bias");
      CHECK(count_global_const_loads(b.shader) == 0);
      ralloc_free(b.shader);
   }

   /* 3. G15 (descriptor_generation == 9) post-desc nir_texop_lod must NOT
    *    attach nir_tex_src_bias directly to the hardware query (G15 reports
    *    nonzero LOD on null descriptors when biased); it must mirror
    *    lower_gen4_biased_lod_query() with query_levels + ALU clamping. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &opts, "lod_bias_g15_query_lod");
      nir_def *tex_h =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *samp_h = nir_bindless_sampler_agx(
         &b, nir_imm_int(&b, 0), nir_imm_intN_t(&b, 0, 16), .desc_set = 0);

      nir_tex_instr *lod = nir_tex_instr_create(b.shader, 3);
      lod->op = nir_texop_lod;
      lod->sampler_dim = GLSL_SAMPLER_DIM_2D;
      lod->coord_components = 2;
      lod->dest_type = nir_type_float32;
      lod->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.25f, 0.5f));
      lod->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
      lod->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
      nir_def_init(&lod->instr, &lod->def, 2, 32);
      nir_builder_instr_insert(&b, &lod->instr);
      nir_store_output(&b, &lod->def, nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DATA0);

      nir_validate_shader(b.shader, "before g15 query lod bias");
      CHECK(hk_nir_lower_lod_bias_post_desc(b.shader, 9));
      nir_validate_shader(b.shader, "after g15 query lod bias");

      CHECK(nir_tex_instr_src_index(lod, nir_tex_src_bias) < 0);
      unsigned query_levels_count = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_tex &&
                   nir_instr_as_tex(instr)->op == nir_texop_query_levels)
                  query_levels_count++;
            }
         }
      }
      CHECK(query_levels_count == 1);
      ralloc_free(b.shader);
   }

   /* 4. End-to-end G15S compile & lazy HK_TWIN_LOD_BIAS promotion for a
    *    fragment shader using textureQueryLod (nir_texop_lod). */
   {
      struct hk_instance *instance = NULL;
      struct hk_physical_device *pdev = NULL;
      struct hk_device *dev = NULL;
      init_fake_device(AGX_CHIP_G15S, &instance, &pdev, &dev);
      struct hk_descriptor_set_layout *layout = create_sampled_layout(pdev);
      struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
      glsl_type_singleton_init_or_ref();

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "g15_query_lod_e2e");
      b.shader->info.internal = false;
      const struct glsl_type *sampler_type =
         glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
      nir_variable *var =
         nir_variable_create(b.shader, nir_var_uniform, sampler_type, "tex");
      var->data.descriptor_set = 0;
      var->data.binding = 0;
      nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec2_type(), "uv");
      in_uv->data.location = VARYING_SLOT_VAR0;
      nir_def *uv = nir_load_var(&b, in_uv);

      nir_deref_instr *deref = nir_build_deref_var(&b, var);
      nir_tex_instr *lod = nir_tex_instr_create(b.shader, 3);
      lod->sampler_dim = GLSL_SAMPLER_DIM_2D;
      lod->op = nir_texop_lod;
      lod->coord_components = 2;
      lod->dest_type = nir_type_float32;
      lod->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
      lod->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
      lod->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      nir_def_init(&lod->instr, &lod->def, 2, 32);
      nir_builder_instr_insert(&b, &lod->instr);

      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec2_type(), "res");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out, &lod->def, 0x3);

      p_atomic_set(&pdev->lod_bias_emulation, 0);
      struct hk_api_shader *s = compile_fragment(dev, b.shader, layouts, 1);
      CHECK(s->lod_bias_source != NULL && !s->lod_bias_emulating);

      p_atomic_set(&pdev->lod_bias_emulation, 1);
      struct hk_api_shader *twin = hk_lod_bias_twin(dev, s);
      CHECK(twin && twin != s && twin->lod_bias_emulating);

      destroy_shader(dev, s);
      glsl_type_singleton_decref();
      free(layout);
      destroy_fake_device(instance, pdev, dev);
   }
}

int
main(void)
{
   test_post_desc_lod_bias_bcsel_and_g15_lod();

   /* Verify post-desc AGX3 hw-bias bcsel emits exactly 2 global loads (bias +
    * unbiased sampler index) without speculative untaken-arm loads and clears
    * private COMBINED_BIAS / CLAMP_TO_1_ALT flags cleanly. */
   {
      static const nir_shader_compiler_options opts = {0};
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &opts, "g17p_lod_bias_bcsel");
      nir_def *cond = nir_ine_imm(&b, nir_load_subgroup_invocation(&b), 0);
      nir_def *s0 = nir_bindless_sampler_agx(
         &b, nir_imm_int(&b, 0), nir_imm_intN_t(&b, 1, 16), .desc_set = 0);
      nir_def *s1 = nir_bindless_sampler_agx(
         &b, nir_imm_int(&b, 64), nir_imm_intN_t(&b, 2, 16), .desc_set = 0);
      nir_def *sel = nir_bcsel(&b, cond, s0, s1);
      nir_def *tex_h =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.25f, 0.5f));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sel);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                       .io_semantics.location = FRAG_RESULT_DATA0);

      nir_validate_shader(b.shader, "before g17p bcsel");
      CHECK(hk_nir_lower_g17p_sampler_bias_post_desc(b.shader, 9, false));
      nir_validate_shader(b.shader, "after g17p bcsel");
      CHECK(count_global_const_loads(b.shader) == 2);
      CHECK((tex->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS) != 0);
      CHECK(hk_nir_clear_combined_bias_flags(b.shader));
      CHECK((tex->backend_flags &
             (HK_TEXTURE_FLAG_COMBINED_BIAS | HK_TEXTURE_FLAG_CLAMP_TO_1_ALT)) ==
            0);
      ralloc_free(b.shader);
   }
   test_gen4_chip(AGX_CHIP_G13G, "G13G");
   test_gen4_chip(AGX_CHIP_G14G, "G14G");
   test_gen4_chip(AGX_CHIP_G15G, "G15G");
   test_gen4_chip(AGX_CHIP_G15S, "G15S");
   test_gen4_chip(AGX_CHIP_G15C, "G15C");
   test_gen4_per_vertex_gs_twin(AGX_CHIP_G14G);
   test_gen4_per_vertex_gs_twin(AGX_CHIP_G15S);
   test_gen4_lod_bias_and_minmax_interplay(AGX_CHIP_G15S);

   test_agx3_hw_bias_chip(AGX_CHIP_G16G);
   test_agx3_hw_bias_chip(AGX_CHIP_G17P);
   test_agx3_hw_bias_chip(AGX_CHIP_G17S);
   test_agx3_hw_bias_chip(AGX_CHIP_G18G);

   printf("PASS hk_lazy_lod_bias_test\n");
   return 0;
}
