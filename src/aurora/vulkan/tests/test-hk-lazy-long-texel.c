/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify AGX3 lazy > 2^28-element texel-buffer twin specialization on
 * G17P/G17S/G18G: instruction-count savings for integer samplerBuffer and
 * imageBuffer accesses, float/non-buffer invariance, twin promotion,
 * commutativity with border/minLod/sparse_bda twins, late-descriptor
 * (UPDATE_AFTER_BIND / descriptor buffer) handling, binary serialize/
 * deserialize promotion and rejection, disable_lazy_long_texel, and AGX2
 * chip invariance.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_entrypoints.h"
#include "aurora/vulkan/hk_fs2cs.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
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

static struct hk_descriptor_set_layout *
create_layout(struct hk_physical_device *pdev, uint32_t binding_count,
              const VkDescriptorType *types,
              const VkDescriptorBindingFlags *bflags,
              VkDescriptorSetLayoutCreateFlags lflags)
{
   const size_t size = sizeof(struct hk_descriptor_set_layout) +
                       binding_count *
                          sizeof(struct hk_descriptor_set_binding_layout);
   struct hk_descriptor_set_layout *layout = calloc(1, size);
   CHECK(layout);
   layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   layout->vk.ref_cnt = 1;
   layout->vk.flags = lflags;
   layout->descriptor_generation =
      agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = binding_count;

   uint32_t offset = 0;
   for (uint32_t i = 0; i < binding_count; ++i) {
      uint32_t stride = 0, alignment = 0;
      hk_descriptor_stride_align_for_type(pdev, types[i], NULL, &stride,
                                          &alignment);
      CHECK(stride > 0);
      offset = align(offset, MAX2(alignment, 1u));
      layout->binding[i].type = types[i];
      layout->binding[i].array_size = 1;
      layout->binding[i].offset = offset;
      layout->binding[i].stride = stride;
      layout->binding[i].flags = bflags ? bflags[i] : 0;
      offset += stride;
   }
   return layout;
}

static void
init_fake_device(enum agx_chip chip, bool sparse_residency,
                 struct hk_instance **instance_out,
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
   dev->vk.enabled_features.sparseResidencyBuffer = sparse_residency;
   dev->dev = pdev->dev;
   if (sparse_residency) {
      dev->physical_sparse_map = alloc_fake_bo(&dev->dev, 4096);
   }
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
build_sampler_buffer_cs(enum glsl_base_type base_type, nir_alu_type dest_type,
                        const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const struct glsl_type *buf_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, base_type);
   nir_variable *tex_var =
      nir_variable_create(b.shader, nir_var_uniform, buf_type, "tbuf");
   tex_var->data.descriptor_set = 0;
   tex_var->data.binding = 0;

   const struct glsl_type *out_type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT);
   nir_variable *out_var =
      nir_variable_create(b.shader, nir_var_image, out_type, "out_img");
   out_var->data.descriptor_set = 0;
   out_var->data.binding = 1;
   out_var->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *idx = nir_channel(&b, gid, 0);

   nir_deref_instr *deref = nir_build_deref_var(&b, tex_var);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   tex->op = nir_texop_txf;
   tex->coord_components = 1;
   tex->dest_type = dest_type;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, idx);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *val = base_type == GLSL_TYPE_FLOAT ? &tex->def
                                               : nir_u2f32(&b, &tex->def);
   nir_deref_instr *out_deref = nir_build_deref_var(&b, out_var);
   nir_def *coord =
      nir_vec4(&b, idx, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
               nir_imm_int(&b, 0));
   nir_image_deref_store(&b, &out_deref->def, coord, nir_imm_int(&b, 0), val,
                         nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
                         .src_type = nir_type_float32);
   return b.shader;
}

static nir_shader *
build_image_buffer_cs(enum pipe_format format, enum glsl_base_type base_type,
                      nir_alu_type data_type, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   const struct glsl_type *img_type =
      glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, base_type);
   nir_variable *img_var =
      nir_variable_create(b.shader, nir_var_image, img_type, "ibuf");
   img_var->data.descriptor_set = 0;
   img_var->data.binding = 0;
   img_var->data.image.format = format;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *idx = nir_channel(&b, gid, 0);
   nir_def *coord =
      nir_vec4(&b, idx, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
               nir_imm_int(&b, 0));

   nir_deref_instr *deref = nir_build_deref_var(&b, img_var);
   nir_def *loaded = nir_image_deref_load(
      &b, 4, 32, &deref->def, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_BUF, .format = format,
      .dest_type = data_type);
   nir_def *next = base_type == GLSL_TYPE_FLOAT
                      ? nir_fadd_imm(&b, loaded, 1.0f)
                      : nir_iadd_imm(&b, loaded, 1);
   nir_image_deref_store(&b, &deref->def, coord, nir_imm_int(&b, 0), next,
                         nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_BUF,
                         .format = format, .src_type = data_type);
   return b.shader;
}

static nir_shader *
build_combined_2d_and_tbuf_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "combined_2d_tbuf_fs");
   b.shader->info.internal = false;

   const struct glsl_type *buf_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, GLSL_TYPE_UINT);
   nir_variable *tbuf_var =
      nir_variable_create(b.shader, nir_var_uniform, buf_type, "tbuf");
   tbuf_var->data.descriptor_set = 0;
   tbuf_var->data.binding = 0;

   const struct glsl_type *sampler_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
   nir_variable *tex_var =
      nir_variable_create(b.shader, nir_var_uniform, sampler_type, "tex2d");
   tex_var->data.descriptor_set = 0;
   tex_var->data.binding = 1;

   nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_vec2_type(), "uv");
   in_uv->data.location = VARYING_SLOT_VAR0;
   nir_def *uv = nir_load_var(&b, in_uv);

   nir_deref_instr *tbuf_deref = nir_build_deref_var(&b, tbuf_var);
   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2);
   txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   txf->op = nir_texop_txf;
   txf->coord_components = 1;
   txf->dest_type = nir_type_uint32;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tbuf_deref->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_f2u32(&b, nir_channel(&b, uv, 0)));
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex_var);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->op = nir_texop_tex;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &tex_deref->def);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *sum = nir_fadd(&b, &tex->def, nir_u2f32(&b, &txf->def));
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, sum, 0xf);
   return b.shader;
}

static struct hk_api_shader *
compile_one(struct hk_device *dev, nir_shader *nir,
            struct hk_descriptor_set_layout *layout)
{
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   struct vk_shader_compile_info info = {
      .stage = nir->info.stage,
      .next_stage_mask = nir->info.stage == MESA_SHADER_VERTEX
                            ? VK_SHADER_STAGE_FRAGMENT_BIT
                            : 0,
      .nir = nir,
      .robustness = &dev->vk.robustness_state,
      .set_layout_count = layout ? 1 : 0,
      .set_layouts = layout ? layouts : NULL,
   };
   struct hk_api_shader *shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &dev->vk.enabled_features,
                                    NULL, &shader);
   CHECK(res == VK_SUCCESS && shader != NULL);
   return shader;
}

static void
serialize_shader(struct hk_device *dev, struct hk_api_shader *shader,
                 struct blob *blob)
{
   blob_init(blob);
   CHECK(shader->vk.ops->serialize(&dev->vk, &shader->vk, blob));
   CHECK(!blob->out_of_memory && blob->size > 0);
}

static VkResult
deserialize_shader(struct hk_device *dev, const struct blob *blob,
                   struct hk_api_shader **out)
{
   *out = NULL;
   struct blob_reader reader;
   blob_reader_init(&reader, blob->data, blob->size);
   struct vk_shader *vk_s = NULL;
   VkResult res = dev->vk.shader_ops->deserialize(
      &dev->vk, &reader, hk_shader_binary_version(dev->dev.chip), NULL, &vk_s);
   if (res == VK_SUCCESS) {
      CHECK(!reader.overrun && reader.current == reader.end && vk_s != NULL);
      *out = container_of(vk_s, struct hk_api_shader, vk);
   }
   return res;
}

static void
check_m5_sampler_and_image_buffers(void)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G17S, false, &instance, &pdev, &dev);

   const VkDescriptorType tbuf_types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   struct hk_descriptor_set_layout *tbuf_layout =
      create_layout(pdev, 2, tbuf_types, NULL, 0);

   const VkDescriptorType ibuf_types[1] = {
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };
   struct hk_descriptor_set_layout *ibuf_layout =
      create_layout(pdev, 1, ibuf_types, NULL, 0);

   /* 1. Integer usamplerBuffer: deferred when long_texel_buffer == 0,
    * strictly smaller than eager, and promotes identically. */
   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *s_uint_lazy = compile_one(
      dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "uint_tbuf"),
      tbuf_layout);
   CHECK(s_uint_lazy->long_texel_source != NULL &&
         !s_uint_lazy->long_texel_lowered);
   CHECK(!s_uint_lazy->late_desc_lazy_twin);

   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *s_uint_eager = compile_one(
      dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "uint_tbuf"),
      tbuf_layout);
   CHECK(s_uint_eager->long_texel_source == NULL &&
         s_uint_eager->long_texel_lowered);
   CHECK(instrs(s_uint_lazy) < instrs(s_uint_eager));
   CHECK(binary_bytes(s_uint_lazy) < binary_bytes(s_uint_eager));

   struct hk_api_shader *s_uint_twin = hk_long_texel_twin(dev, s_uint_lazy);
   CHECK(s_uint_twin != NULL && s_uint_twin != s_uint_lazy);
   CHECK(s_uint_twin->long_texel_lowered && s_uint_twin->long_texel_source == NULL);
   CHECK(instrs(s_uint_twin) == instrs(s_uint_eager));
   CHECK(binary_bytes(s_uint_twin) == binary_bytes(s_uint_eager));

   /* 2. Float samplerBuffer: never deferred and never marked lowered. */
   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *s_flt = compile_one(
      dev, build_sampler_buffer_cs(GLSL_TYPE_FLOAT, nir_type_float32, "flt_tbuf"),
      tbuf_layout);
   CHECK(s_flt->long_texel_source == NULL && !s_flt->long_texel_lowered);

   /* 3. Formatless and typed R32_UINT storage texel buffer (load + store). */
   const enum pipe_format fmts[2] = {PIPE_FORMAT_NONE, PIPE_FORMAT_R32_UINT};
   for (unsigned f = 0; f < 2; ++f) {
      p_atomic_set(&pdev->long_texel_buffer, 0);
      struct hk_api_shader *img_lazy = compile_one(
         dev, build_image_buffer_cs(fmts[f], GLSL_TYPE_UINT, nir_type_uint32, "uimg"),
         ibuf_layout);
      CHECK(img_lazy->long_texel_source != NULL && !img_lazy->long_texel_lowered);

      p_atomic_set(&pdev->long_texel_buffer, 1);
      struct hk_api_shader *img_eager = compile_one(
         dev, build_image_buffer_cs(fmts[f], GLSL_TYPE_UINT, nir_type_uint32, "uimg"),
         ibuf_layout);
      CHECK(img_eager->long_texel_source == NULL && img_eager->long_texel_lowered);
      CHECK(instrs(img_lazy) < instrs(img_eager));

      struct hk_api_shader *img_twin = hk_long_texel_twin(dev, img_lazy);
      CHECK(img_twin != NULL && img_twin->long_texel_lowered &&
            img_twin->long_texel_source == NULL);
      CHECK(instrs(img_twin) == instrs(img_eager));

      hk_api_shader_destroy(&dev->vk, &img_lazy->vk, NULL);
      hk_api_shader_destroy(&dev->vk, &img_eager->vk, NULL);
   }

   /* 4. Float imageBuffer: never deferred. */
   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *fimg = compile_one(
      dev,
      build_image_buffer_cs(PIPE_FORMAT_R32_FLOAT, GLSL_TYPE_FLOAT,
                            nir_type_float32, "fimg"),
      ibuf_layout);
   CHECK(fimg->long_texel_source == NULL && !fimg->long_texel_lowered);

   /* 5. Serialize/deserialize round-trip, eager promotion, demotion refusal,
    *    and disable_lazy_long_texel escape hatch. */
   struct blob lazy_blob, eager_blob;
   serialize_shader(dev, s_uint_lazy, &lazy_blob);
   serialize_shader(dev, s_uint_eager, &eager_blob);

   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *d_lazy_at_0 = NULL;
   CHECK(deserialize_shader(dev, &lazy_blob, &d_lazy_at_0) == VK_SUCCESS);
   CHECK(d_lazy_at_0->long_texel_source != NULL &&
         !d_lazy_at_0->long_texel_lowered);

   struct hk_api_shader *d_eager_at_0 = NULL;
   CHECK(deserialize_shader(dev, &eager_blob, &d_eager_at_0) ==
         VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *d_lazy_at_1 = NULL;
   CHECK(deserialize_shader(dev, &lazy_blob, &d_lazy_at_1) == VK_SUCCESS);
   CHECK(d_lazy_at_1->long_texel_lowered &&
         d_lazy_at_1->long_texel_source == NULL);
   CHECK(instrs(d_lazy_at_1) == instrs(s_uint_eager));

   struct hk_api_shader *d_eager_at_1 = NULL;
   CHECK(deserialize_shader(dev, &eager_blob, &d_eager_at_1) == VK_SUCCESS);
   CHECK(d_eager_at_1->long_texel_lowered &&
         d_eager_at_1->long_texel_source == NULL);

   /* disable_lazy_long_texel accepts lowered binaries and promotes lazy ones. */
   p_atomic_set(&pdev->long_texel_buffer, 0);
   dev->disable_lazy_long_texel = true;
   struct hk_api_shader *d_disabled_eager = NULL;
   CHECK(deserialize_shader(dev, &eager_blob, &d_disabled_eager) == VK_SUCCESS);
   CHECK(d_disabled_eager->long_texel_lowered &&
         !d_disabled_eager->long_texel_source);
   struct hk_api_shader *d_disabled_promote = NULL;
   CHECK(deserialize_shader(dev, &lazy_blob, &d_disabled_promote) == VK_SUCCESS);
   CHECK(d_disabled_promote->long_texel_lowered &&
         !d_disabled_promote->long_texel_source);
   struct hk_api_shader *fresh_disabled = compile_one(
      dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "uint_dis"),
      tbuf_layout);
   CHECK(!fresh_disabled->long_texel_source &&
         !fresh_disabled->long_texel_lowered);
   CHECK(instrs(fresh_disabled) == instrs(s_uint_eager));
   dev->disable_lazy_long_texel = false;

   blob_finish(&lazy_blob);
   blob_finish(&eager_blob);
   hk_api_shader_destroy(&dev->vk, &d_lazy_at_0->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &d_lazy_at_1->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &d_eager_at_1->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &d_disabled_eager->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &d_disabled_promote->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &fresh_disabled->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &fimg->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s_flt->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s_uint_lazy->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s_uint_eager->vk, NULL);
   free(ibuf_layout);
   free(tbuf_layout);
   destroy_fake_device(instance, pdev, dev);
}

static void
check_late_descriptors(void)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G17S, false, &instance, &pdev, &dev);

   const VkDescriptorType types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   const VkDescriptorBindingFlags uab_flags[2] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, 0,
   };
   struct hk_descriptor_set_layout *uab_layout =
      create_layout(pdev, 2, types, uab_flags, 0);
   struct hk_descriptor_set_layout *db_layout = create_layout(
      pdev, 2, types, NULL,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT);

   struct hk_descriptor_set_layout *layouts[2] = {uab_layout, db_layout};
   for (unsigned i = 0; i < 2; ++i) {
      p_atomic_set(&pdev->long_texel_buffer, 0);
      struct hk_api_shader *s = compile_one(
         dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "late"),
         layouts[i]);
      CHECK(s->long_texel_source != NULL && !s->long_texel_lowered);
      CHECK(s->late_desc_lazy_twin && s->lazy_twin_ref != NULL);

      struct blob blob;
      serialize_shader(dev, s, &blob);
      struct hk_api_shader *d = NULL;
      CHECK(deserialize_shader(dev, &blob, &d) == VK_SUCCESS);
      CHECK(d->long_texel_source != NULL && d->late_desc_lazy_twin &&
            d->lazy_twin_ref != NULL);

      struct hk_api_shader *full = hk_resolve_emulation_twin(dev, d, true);
      CHECK(full != NULL && full->long_texel_lowered &&
            full->long_texel_source == NULL);

      /* Disabling late-desc lazy twins compiles eagerly and refuses the
       * late-desc binary. */
      dev->disable_late_desc_lazy_twins = true;
      struct hk_api_shader *refused = NULL;
      CHECK(deserialize_shader(dev, &blob, &refused) ==
            VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      struct hk_api_shader *eager = compile_one(
         dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "late_e"),
         layouts[i]);
      CHECK(!eager->late_desc_lazy_twin && !eager->long_texel_source);
      dev->disable_late_desc_lazy_twins = false;

      blob_finish(&blob);
      hk_api_shader_destroy(&dev->vk, &eager->vk, NULL);
      hk_api_shader_destroy(&dev->vk, &d->vk, NULL);
      hk_api_shader_destroy(&dev->vk, &s->vk, NULL);
   }

   free(db_layout);
   free(uab_layout);
   destroy_fake_device(instance, pdev, dev);
}

static void
check_twin_composition(void)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G17S, true, &instance, &pdev, &dev);

   const VkDescriptorType types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(pdev, 2, types, NULL, 0);

   p_atomic_set(&pdev->long_texel_buffer, 0);
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);

   struct hk_api_shader *s1 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   struct hk_api_shader *s2 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   struct hk_api_shader *s3 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   struct hk_api_shader *s4 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   struct hk_api_shader *s5 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   struct hk_api_shader *s6 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   CHECK(s1->long_texel_source && s1->min_lod_source && s1->border_source &&
         s1->sparse_bda_source);

   /* Path A: minLod -> long_texel */
   p_atomic_set(&pdev->min_lod_emulation_mask, s1->min_lod_candidate_mask);
   struct hk_api_shader *a1 = hk_min_lod_twin(dev, s1);
   CHECK(a1 && a1->min_lod_emulating && !a1->min_lod_source &&
         a1->long_texel_source != NULL && !a1->long_texel_lowered);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *a2 = hk_long_texel_twin(dev, a1);
   CHECK(a2 && a2->min_lod_emulating && a2->long_texel_lowered &&
         !a2->long_texel_source);

   /* Path B: long_texel -> minLod */
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *b1 = hk_long_texel_twin(dev, s2);
   CHECK(b1 && b1->long_texel_lowered && !b1->long_texel_source &&
         b1->min_lod_source != NULL && !b1->min_lod_emulating);
   p_atomic_set(&pdev->min_lod_emulation_mask, b1->min_lod_candidate_mask);
   struct hk_api_shader *b2 = hk_min_lod_twin(dev, b1);
   CHECK(b2 && b2->min_lod_emulating && b2->long_texel_lowered &&
         !b2->long_texel_source);

   /* Path C: sparse_bda -> long_texel */
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->long_texel_buffer, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *c1 = hk_sparse_bda_twin(dev, s3);
   CHECK(c1 && c1->sparse_bda_guarded && !c1->sparse_bda_source &&
         c1->long_texel_source != NULL && !c1->long_texel_lowered);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *c2 = hk_long_texel_twin(dev, c1);
   CHECK(c2 && c2->sparse_bda_guarded && c2->long_texel_lowered &&
         !c2->long_texel_source);

   /* Path D: long_texel -> sparse_bda */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *d1 = hk_long_texel_twin(dev, s4);
   CHECK(d1 && d1->long_texel_lowered && !d1->long_texel_source &&
         d1->sparse_bda_source != NULL && d1->sparse_bda_deferred_long_texel);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *d2 = hk_sparse_bda_twin(dev, d1);
   CHECK(d2 && d2->sparse_bda_guarded && d2->long_texel_lowered &&
         !d2->long_texel_source && !d2->sparse_bda_source);

   /* Path E: border -> long_texel and long_texel -> border */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->long_texel_buffer, 0);
   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *e1 = hk_border_twin(dev, s5);
   CHECK(e1 && e1->border_emulating && !e1->border_source &&
         e1->long_texel_source != NULL && !e1->long_texel_lowered);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *e2 = hk_long_texel_twin(dev, e1);
   CHECK(e2 && e2->border_emulating && e2->long_texel_lowered &&
         !e2->border_source && !e2->long_texel_source);

   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *f1 = hk_long_texel_twin(dev, s6);
   CHECK(f1 && f1->long_texel_lowered && !f1->long_texel_source &&
         f1->border_source != NULL && !f1->border_emulating);
   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *f2 = hk_border_twin(dev, f1);
   CHECK(f2 && f2->border_emulating && f2->long_texel_lowered &&
         !f2->border_source && !f2->long_texel_source);

   /* Path F: deserialize multi-promote (border + minLod + long_texel) */
   struct blob blob;
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->long_texel_buffer, 0);
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   serialize_shader(dev, s1, &blob);
   p_atomic_set(&pdev->border_emulation, 1);
   p_atomic_set(&pdev->min_lod_emulation_mask, s1->min_lod_candidate_mask);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *promoted = NULL;
   CHECK(deserialize_shader(dev, &blob, &promoted) == VK_SUCCESS);
   CHECK(promoted->border_emulating && promoted->min_lod_emulating &&
         promoted->long_texel_lowered && !promoted->border_source &&
         !promoted->min_lod_source && !promoted->long_texel_source);

   blob_finish(&blob);
   hk_api_shader_destroy(&dev->vk, &promoted->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s1->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s2->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s3->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s4->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s5->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &s6->vk, NULL);
   free(layout);
   destroy_fake_device(instance, pdev, dev);

   /* Gen4 (G15G) commutativity: lod_bias <-> long_texel in both orders. */
   init_fake_device(AGX_CHIP_G15G, false, &instance, &pdev, &dev);
   layout = create_layout(pdev, 2, types, NULL, 0);
   p_atomic_set(&pdev->long_texel_buffer, 0);
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);

   struct hk_api_shader *g1 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   struct hk_api_shader *g2 =
      compile_one(dev, build_combined_2d_and_tbuf_fs(), layout);
   CHECK(g1->lod_bias_source != NULL && g1->long_texel_source != NULL);

   /* lod_bias first -> long_texel second */
   p_atomic_set(&pdev->lod_bias_emulation, 1);
   struct hk_api_shader *gb1 = hk_lod_bias_twin(dev, g1);
   CHECK(gb1 && gb1->lod_bias_emulating && !gb1->lod_bias_source &&
         gb1->long_texel_source != NULL && !gb1->long_texel_lowered);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *gb2 = hk_long_texel_twin(dev, gb1);
   CHECK(gb2 && gb2->lod_bias_emulating && gb2->long_texel_lowered &&
         !gb2->lod_bias_source && !gb2->long_texel_source);

   /* long_texel first -> lod_bias second */
   p_atomic_set(&pdev->lod_bias_emulation, 0);
   p_atomic_set(&pdev->long_texel_buffer, 1);
   struct hk_api_shader *gl1 = hk_long_texel_twin(dev, g2);
   CHECK(gl1 && gl1->long_texel_lowered && !gl1->long_texel_source &&
         gl1->lod_bias_source != NULL && !gl1->lod_bias_emulating);
   p_atomic_set(&pdev->lod_bias_emulation, 1);
   struct hk_api_shader *gl2 = hk_lod_bias_twin(dev, gl1);
   CHECK(gl2 && gl2->lod_bias_emulating && gl2->long_texel_lowered &&
         !gl2->lod_bias_source && !gl2->long_texel_source);

   hk_api_shader_destroy(&dev->vk, &g1->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &g2->vk, NULL);
   free(layout);
   destroy_fake_device(instance, pdev, dev);
}

static void
check_chip_matrix(void)
{
   const enum agx_chip agx3_chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx3_chips); ++i) {
      struct hk_instance *instance = NULL;
      struct hk_physical_device *pdev = NULL;
      struct hk_device *dev = NULL;
      init_fake_device(agx3_chips[i], false, &instance, &pdev, &dev);
      const VkDescriptorType types[2] = {
         VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      };
      struct hk_descriptor_set_layout *layout =
         create_layout(pdev, 2, types, NULL, 0);

      p_atomic_set(&pdev->long_texel_buffer, 0);
      struct hk_api_shader *lazy = compile_one(
         dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "chip"),
         layout);
      CHECK(lazy->long_texel_source != NULL && !lazy->long_texel_lowered);

      p_atomic_set(&pdev->long_texel_buffer, 1);
      struct hk_api_shader *twin = hk_long_texel_twin(dev, lazy);
      CHECK(twin && twin->long_texel_lowered && !twin->long_texel_source);
      CHECK(instrs(lazy) < instrs(twin));

      hk_api_shader_destroy(&dev->vk, &lazy->vk, NULL);
      free(layout);
      destroy_fake_device(instance, pdev, dev);
   }

   /* Non-AGX3 (AGX2): never defers or marks long_texel_lowered. */
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G14X, false, &instance, &pdev, &dev);
   const VkDescriptorType types[2] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(pdev, 2, types, NULL, 0);
   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *s = compile_one(
      dev, build_sampler_buffer_cs(GLSL_TYPE_UINT, nir_type_uint32, "g14x"),
      layout);
   CHECK(s->long_texel_source == NULL && !s->long_texel_lowered);
   hk_api_shader_destroy(&dev->vk, &s->vk, NULL);
   free(layout);
   destroy_fake_device(instance, pdev, dev);
}

static nir_shader *
build_fullscreen_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "fs2cs_vs");
   b.shader->info.internal = false;
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *u = nir_u2f32(&b, nir_ishl_imm(&b, nir_iand_imm(&b, vid, 1), 1));
   nir_def *v = nir_u2f32(&b, nir_iand_imm(&b, vid, 2));
   nir_def *pos = nir_vec4(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, u, 2.0f), -1.0f),
                           nir_fadd_imm(&b, nir_fmul_imm(&b, v, 2.0f), -1.0f),
                           nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_io_semantics out_sem = {
      .location = VARYING_SLOT_POS,
      .num_slots = 1,
   };
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .io_semantics = out_sem,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_uint_tbuf_fs(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.internal = false;

   const struct glsl_type *buf_type =
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, GLSL_TYPE_UINT);
   nir_variable *tbuf_var =
      nir_variable_create(b.shader, nir_var_uniform, buf_type, "tbuf");
   tbuf_var->data.descriptor_set = 0;
   tbuf_var->data.binding = 0;

   nir_def *fc = nir_load_frag_coord(&b);
   nir_deref_instr *deref = nir_build_deref_var(&b, tbuf_var);
   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2);
   txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   txf->op = nir_texop_txf;
   txf->coord_components = 1;
   txf->dest_type = nir_type_uint32;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_f2u32(&b, nir_channel(&b, fc, 0)));
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   nir_io_semantics out_sem = {
      .location = FRAG_RESULT_DATA0,
      .num_slots = 1,
   };
   nir_store_output(&b, nir_u2f32(&b, &txf->def), nir_imm_int(&b, 0),
                    .io_semantics = out_sem, .write_mask = 0xf,
                    .src_type = nir_type_float32);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
check_fs2cs_and_graphics_rebind(void)
{
   struct hk_instance *instance = NULL;
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = NULL;
   init_fake_device(AGX_CHIP_G17S, false, &instance, &pdev, &dev);

   const VkDescriptorType types[1] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
   };
   const VkDescriptorBindingFlags uab_flags[1] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
   };
   struct hk_descriptor_set_layout *static_layout =
      create_layout(pdev, 1, types, NULL, 0);
   struct hk_descriptor_set_layout *uab_layout =
      create_layout(pdev, 1, types, uab_flags, 0);

   p_atomic_set(&pdev->long_texel_buffer, 0);
   struct hk_api_shader *vs =
      compile_one(dev, build_fullscreen_vs(), static_layout);
   struct hk_api_shader *fs_static =
      compile_one(dev, build_uint_tbuf_fs("fs2cs_static"), static_layout);
   struct hk_api_shader *fs_uab =
      compile_one(dev, build_uint_tbuf_fs("fs2cs_uab"), uab_layout);
   CHECK(fs_static->long_texel_source != NULL && !fs_static->late_desc_lazy_twin);
   CHECK(fs_uab->long_texel_source != NULL && fs_uab->late_desc_lazy_twin);
   CHECK(vs->variants[HK_VS_VARIANT_HW].fs2cs_nir != NULL);
   CHECK(fs_static->variants[0].fs2cs_nir != NULL);
   CHECK(fs_uab->variants[0].fs2cs_nir != NULL);

   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(cmd);
   cmd->vk.base.device = &dev->vk;
   struct hk_shader *out_vs = NULL, *out_fs = NULL;

   /* Static layout at long_texel_buffer == 0: admitted into FS2CS. */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_VERTEX, vs);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_static);
   CHECK(cmd->state.gfx.long_texel_free_stages ==
         BITFIELD_BIT(MESA_SHADER_FRAGMENT));
   CHECK(hk_fs2cs_get_bound_shaders(cmd, &out_vs, &out_fs));

   /* Late-descriptor lazy-twin FS at long_texel_buffer == 0: admitted into
    * FS2CS because FS2CS records an HK_LAZY_TWIN_SITE_FS2CS for submit-time
    * patching if long_texel_buffer activates after vkEndCommandBuffer(). */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_uab);
   CHECK(hk_fs2cs_get_bound_shaders(cmd, &out_vs, &out_fs));
   CHECK(out_vs == &vs->variants[HK_VS_VARIANT_HW] &&
         out_fs == &fs_uab->variants[0]);

   /* No-op stage unbinds (inactive stages) and identical shader rebinds must
    * not flush a deferred FS2CS draw. */
   cmd->state.fs2cs.pending = true;
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_GEOMETRY, NULL);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_TESS_CTRL, NULL);
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_uab);
   CHECK(cmd->state.fs2cs.pending);
   cmd->state.fs2cs.pending = false;

   /* Once long_texel_buffer flips to 1 WITHOUT rebinding, FS2CS promotes the
    * bound shader directly via hk_resolve_emulation_twin() instead of refusing. */
   p_atomic_set(&pdev->long_texel_buffer, 1);
   CHECK(hk_fs2cs_get_bound_shaders(cmd, &out_vs, &out_fs));
   CHECK(cmd->state.gfx.long_texel_free_stages == 0);
   CHECK(cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]->long_texel_lowered);
   CHECK(out_fs == &cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]->variants[0]);

   /* Rebinding fs_static at long_texel_buffer == 1 also promotes cleanly. */
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_static);
   CHECK(cmd->state.gfx.long_texel_free_stages == 0);
   CHECK(cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]->long_texel_lowered);
   CHECK(hk_fs2cs_get_bound_shaders(cmd, &out_vs, &out_fs));

   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs_uab);
   CHECK(cmd->state.gfx.long_texel_free_stages == 0);
   CHECK(cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]->long_texel_lowered);
   CHECK(cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]->long_texel_source == NULL);
   CHECK(hk_fs2cs_get_bound_shaders(cmd, &out_vs, &out_fs));

   free(cmd);
   hk_api_shader_destroy(&dev->vk, &fs_uab->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &fs_static->vk, NULL);
   hk_api_shader_destroy(&dev->vk, &vs->vk, NULL);
   free(uab_layout);
   free(static_layout);
   destroy_fake_device(instance, pdev, dev);
}

int
main(void)
{
   check_m5_sampler_and_image_buffers();
   check_late_descriptors();
   check_twin_composition();
   check_chip_matrix();
   check_fs2cs_and_graphics_rebind();
   printf("PASS hk_lazy_long_texel_test\n");
   return 0;
}
