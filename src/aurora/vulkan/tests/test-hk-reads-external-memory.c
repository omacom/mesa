/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify hk_shader_info::reads_external_memory through the real
 * hk_device_shader_ops.compile() (hk_compile_shaders()) path:
 *  - Pure fullscreen-quad, VBO/UBO/push-constant, and metadata-query-only
 *    (txs / imageSize / imageSamples) vertex shaders compile with
 *    reads_external_memory == false (both standalone and paired with a
 *    fragment shader, and across serialize/deserialize).
 *  - Vertex shaders reading an SSBO, BDA / global pointer, sampled image,
 *    storage image, uniform/storage texel buffer, image samples_identical,
 *    or ray query compile with reads_external_memory == true.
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

struct fixture {
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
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
   pdev->vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->dev = pdev->dev;
   dev->gen1_native_rq = agx_chip_native_agx3(chip);
   dev->gen1_native_graphics_rq = agx_chip_native_agx3(chip);
   dev->m5_native_as = agx_chip_g17_m5(chip);
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);
}

static void
fixture_fini(struct fixture *f)
{
   hk_destroy_internal_shaders(f->dev, &f->dev->prolog_epilog, true);
   free(f->dev);
   free(f->pdev);
   free(f->instance);
   free_fake_bos();
}

static struct hk_descriptor_set_layout *
make_layout(struct fixture *f, unsigned count, const VkDescriptorType *types)
{
   const size_t size = sizeof(struct hk_descriptor_set_layout) +
                       count * sizeof(struct hk_descriptor_set_binding_layout);
   struct hk_descriptor_set_layout *layout = calloc(1, size);
   CHECK(layout);
   layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   layout->vk.ref_cnt = 1;
   layout->descriptor_generation =
      agx_chip_descriptor_generation(f->pdev->dev.chip);
   layout->binding_count = count;

   uint32_t offset = 0;
   for (unsigned i = 0; i < count; ++i) {
      uint32_t stride = 0, align = 0;
      hk_descriptor_stride_align_for_type(f->pdev, types[i], NULL, &stride,
                                          &align);
      CHECK(stride > 0);
      offset = align ? ALIGN_NPOT(offset, align) : offset;
      layout->binding[i] = (struct hk_descriptor_set_binding_layout){
         .type = types[i],
         .array_size = 1,
         .stride = stride,
         .offset = offset,
      };
      offset += stride;
   }
   return layout;
}

static void
emit_pos_out(nir_builder *b, nir_def *pos)
{
   nir_variable *out = nir_variable_create(b->shader, nir_var_shader_out,
                                           glsl_vec4_type(), "gl_Position");
   out->data.location = VARYING_SLOT_POS;
   nir_store_var(b, out, pos, 0xf);
   nir_shader_gather_info(b->shader, b->impl);
}

static nir_shader *
build_fullscreen_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fullscreen vs");
   b.shader->info.internal = false;
   nir_def *vid = nir_i2f32(&b, nir_load_vertex_id(&b));
   emit_pos_out(&b, nir_vec4(&b, vid, vid, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)));
   return b.shader;
}

static nir_shader *
build_vbo_ubo_push_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vbo ubo push vs");
   b.shader->info.internal = false;

   nir_variable *attr = nir_variable_create(b.shader, nir_var_shader_in,
                                            glsl_vec4_type(), "attr0");
   attr->data.location = VERT_ATTRIB_GENERIC0;
   nir_def *v = nir_load_var(&b, attr);

   const nir_address_format ubo_fmt =
      hk_ubo_addr_format(vk_robustness_disabled.uniform_buffers);
   const unsigned ubo_comps = nir_address_format_num_components(ubo_fmt);
   const unsigned ubo_bits = nir_address_format_bit_size(ubo_fmt);
   nir_def *idx = nir_vulkan_resource_index(
      &b, ubo_comps, ubo_bits, nir_imm_int(&b, 0),
      .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_uniform_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(
      &b, ubo_comps, ubo_bits, idx,
      .desc_type = nir_descriptor_type_uniform_buffer);
   nir_deref_instr *ubo_deref = nir_build_deref_cast(
      &b, desc, nir_var_mem_ubo, glsl_vec4_type(), 16);
   nir_def *u = nir_load_deref(&b, ubo_deref);

   nir_def *pc = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0),
                                        .base = 0, .range = 16);
   emit_pos_out(&b, nir_fadd(&b, nir_fadd(&b, v, u), pc));
   return b.shader;
}

static nir_shader *
build_metadata_queries_only_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "metadata query only vs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "tex2d");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txs = nir_tex_instr_create(b.shader, 2);
   txs->op = nir_texop_txs;
   txs->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txs->dest_type = nir_type_int32;
   txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   txs->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
   nir_def_init(&txs->instr, &txs->def, 2, 32);
   nir_builder_instr_insert(&b, &txs->instr);

   nir_variable *img = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "img2d");
   img->data.descriptor_set = 0;
   img->data.binding = 1;
   img->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;
   nir_deref_instr *img_deref = nir_build_deref_var(&b, img);
   nir_def *img_sz = nir_image_deref_size(
      &b, 2, 32, &img_deref->def, nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false);

   nir_def *sum = nir_i2f32(&b, nir_iadd(&b, &txs->def, img_sz));
   emit_pos_out(&b, nir_vec4(&b, nir_channel(&b, sum, 0),
                             nir_channel(&b, sum, 1),
                             nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)));
   return b.shader;
}

static nir_shader *
build_ssbo_vs(enum agx_chip chip)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "ssbo vs");
   b.shader->info.internal = false;

   const nir_address_format ssbo_fmt = hk_buffer_addr_format(
      vk_robustness_disabled.storage_buffers, false, hk_ssbo_addr_has_map(chip),
      false);
   const unsigned comps = nir_address_format_num_components(ssbo_fmt);
   const unsigned bits = nir_address_format_bit_size(ssbo_fmt);
   nir_def *idx = nir_vulkan_resource_index(
      &b, comps, bits, nir_imm_int(&b, 0),
      .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(
      &b, comps, bits, idx,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, desc, nir_var_mem_ssbo, glsl_vec4_type(), 16, 16, 0);
   nir_deref_instr *elem =
      nir_build_deref_ptr_as_array(&b, base, nir_load_vertex_id(&b));
   emit_pos_out(&b, nir_load_deref(&b, elem));
   return b.shader;
}

static nir_shader *
build_bda_vs(bool write)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "bda vs");
   b.shader->info.internal = false;

   nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                         .base = 0, .range = 8);
   nir_def *off = nir_ishl_imm(&b, nir_u2u64(&b, nir_load_vertex_id(&b)), 4);
   nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
      &b, nir_iadd(&b, ptr, off), nir_var_mem_global, glsl_vec4_type(), 0, 16, 0);
   emit_pos_out(&b, nir_load_deref(&b, deref));
   if (write)
      nir_store_deref(&b, deref, nir_imm_vec4(&b, 0, 0, 0, 1), 0xf);
   return b.shader;
}

static nir_shader *
build_sampled_image_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "sampled image vs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "tex");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_def *vid = nir_i2f32(&b, nir_load_vertex_id(&b));
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, vid, vid));
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   emit_pos_out(&b, &txl->def);
   return b.shader;
}

static nir_shader *
build_storage_image_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "storage image vs");
   b.shader->info.internal = false;

   nir_variable *img = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "img");
   img->data.descriptor_set = 0;
   img->data.binding = 0;
   img->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;

   nir_deref_instr *deref = nir_build_deref_var(&b, img);
   nir_def *coord = nir_vec4(&b, nir_load_vertex_id(&b), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_def *val = nir_image_deref_load(
      &b, 4, 32, &deref->def, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
   emit_pos_out(&b, val);
   return b.shader;
}

static nir_shader *
build_uniform_texel_buffer_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "uniform texel buffer vs");
   b.shader->info.internal = false;

   nir_variable *tbuf = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, GLSL_TYPE_FLOAT),
      "tbuf");
   tbuf->data.descriptor_set = 0;
   tbuf->data.binding = 0;

   nir_deref_instr *deref = nir_build_deref_var(&b, tbuf);
   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2);
   txf->op = nir_texop_txf;
   txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   txf->coord_components = 1;
   txf->dest_type = nir_type_float32;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_load_vertex_id(&b));
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   emit_pos_out(&b, &txf->def);
   return b.shader;
}

static nir_shader *
build_storage_texel_buffer_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "storage texel buffer vs");
   b.shader->info.internal = false;

   nir_variable *ibuf = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_FLOAT), "ibuf");
   ibuf->data.descriptor_set = 0;
   ibuf->data.binding = 0;
   ibuf->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;

   nir_deref_instr *deref = nir_build_deref_var(&b, ibuf);
   nir_def *coord = nir_vec4(&b, nir_load_vertex_id(&b), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_def *val = nir_image_deref_load(
      &b, 4, 32, &deref->def, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_BUF, .dest_type = nir_type_float32,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
   emit_pos_out(&b, val);
   return b.shader;
}

static nir_shader *
build_samples_identical_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "samples identical vs");
   b.shader->info.internal = false;

   nir_variable *img = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_MS, false, GLSL_TYPE_FLOAT), "img_ms");
   img->data.descriptor_set = 0;
   img->data.binding = 0;
   img->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;

   nir_deref_instr *deref = nir_build_deref_var(&b, img);
   nir_def *coord = nir_vec4(&b, nir_load_vertex_id(&b), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_def *eq = nir_image_deref_samples_identical(
      &b, 1, &deref->def, coord, .image_dim = GLSL_SAMPLER_DIM_MS);
   nir_def *f = nir_b2f32(&b, eq);
   emit_pos_out(&b, nir_vec4(&b, f, f, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)));
   return b.shader;
}

static nir_shader *
build_ray_query_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "ray query vs");
   b.shader->info.internal = false;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "rq");
   query->data.ray_query = true;
   b.shader->info.ray_queries = 1;
   nir_def *rq = &nir_build_deref_var(&b, query)->def;

   /* Pass AS address via push constant so only the ray query triggers
    * reads_external_memory (not a global load). */
   nir_def *as = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                        .base = 0, .range = 8);
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, 1), nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   nir_pop_loop(&b, NULL);
   nir_def *hit = nir_i2f32(
      &b, nir_rq_load(&b, 1, 32, rq,
                      .ray_query_value = nir_ray_query_value_intersection_type,
                      .committed = true));
   emit_pos_out(&b, nir_vec4(&b, hit, hit, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)));
   return b.shader;
}

static nir_shader *
build_simple_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "simple fs");
   b.shader->info.internal = false;
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color0");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f), 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static struct hk_api_shader *
compile_vs_via_ops(struct fixture *f, nir_shader *nir,
                   struct hk_descriptor_set_layout *layout)
{
   hk_device_shader_ops.preprocess_nir(&f->pdev->vk, nir,
                                       &vk_robustness_disabled);
   CHECK(nir->info.io_lowered);
   struct vk_descriptor_set_layout *layouts[1] = {
      layout ? &layout->vk : NULL,
   };
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_VERTEX,
      .nir = nir,
      .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = layout ? 1 : 0,
      .set_layouts = layout ? layouts : NULL,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &f->dev->vk, 1, &info, NULL, &f->dev->vk.enabled_features,
      &f->dev->vk.alloc, &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

static struct hk_api_shader *
round_trip(struct fixture *f, struct hk_api_shader *shader)
{
   struct blob blob;
   blob_init(&blob);
   CHECK(shader->vk.ops->serialize(&f->dev->vk, &shader->vk, &blob));
   CHECK(!blob.out_of_memory);

   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *deser = NULL;
   VkResult res = hk_device_shader_ops.deserialize(
      &f->dev->vk, &reader, hk_shader_binary_version(f->pdev->dev.chip),
      &f->dev->vk.alloc, &deser);
   blob_finish(&blob);
   CHECK(res == VK_SUCCESS && deser != NULL);
   return container_of(deser, struct hk_api_shader, vk);
}

static void
check_chip(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f, chip);

   /* 1. Pure fullscreen VS (no descriptors) -> reads_external_memory == false
    *    and reads_ubo == false. */
   {
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_fullscreen_vs(), NULL);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_ubo);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
   }

   /* 1b. Push-constant-only VS -> reads_external_memory == false and
    *     reads_ubo == false (push constants do not need UNIFORM_READ). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "push const vs");
      b.shader->info.internal = false;
      nir_def *pc = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0),
                                           .base = 0, .range = 16);
      emit_pos_out(&b, pc);
      struct hk_api_shader *vs = compile_vs_via_ops(&f, b.shader, NULL);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_ubo);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
   }

   /* 2. VBO + UBO + push-constant VS -> reads_external_memory == false,
    *    reads_ubo == true, both standalone and after serialize/deserialize
    *    round-trip, and when compiled in a 2-stage graphics pipeline with a
    *    fragment shader. */
   {
      const VkDescriptorType ubo_types[] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER};
      struct hk_descriptor_set_layout *ubo_layout =
         make_layout(&f, 1, ubo_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_vbo_ubo_push_vs(), ubo_layout);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_ubo);

      struct hk_api_shader *copy = round_trip(&f, vs);
      CHECK(vs->cover_no_physical && copy->cover_no_physical);
      CHECK(!copy->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(copy->variants[HK_VS_VARIANT_HW].info.reads_ubo);
      hk_api_shader_destroy(&f.dev->vk, &copy->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);

      /* Complete 2-stage pipeline (VS + FS) through preprocess_nir() +
       * hk_compile_shaders(). */
      nir_shader *pipe_vs_nir = build_vbo_ubo_push_vs();
      nir_shader *pipe_fs_nir = build_simple_fs();
      hk_device_shader_ops.preprocess_nir(&f.pdev->vk, pipe_vs_nir,
                                          &vk_robustness_disabled);
      hk_device_shader_ops.preprocess_nir(&f.pdev->vk, pipe_fs_nir,
                                          &vk_robustness_disabled);
      CHECK(pipe_vs_nir->info.io_lowered);
      struct vk_descriptor_set_layout *layouts[1] = {&ubo_layout->vk};
      struct vk_shader_compile_info infos[2] = {
         {
            .stage = MESA_SHADER_VERTEX,
            .nir = pipe_vs_nir,
            .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
            .robustness = &vk_robustness_disabled,
            .set_layout_count = 1,
            .set_layouts = layouts,
         },
         {
            .stage = MESA_SHADER_FRAGMENT,
            .nir = pipe_fs_nir,
            .next_stage_mask = 0,
            .robustness = &vk_robustness_disabled,
            .set_layout_count = 1,
            .set_layouts = layouts,
         },
      };
      struct vk_shader *vk_shaders[2] = {NULL, NULL};
      VkResult res = hk_device_shader_ops.compile(
         &f.dev->vk, 2, infos, NULL, &f.dev->vk.enabled_features,
         &f.dev->vk.alloc, vk_shaders);
      CHECK(res == VK_SUCCESS && vk_shaders[0] && vk_shaders[1]);
      struct hk_api_shader *pipe_vs =
         container_of(vk_shaders[0], struct hk_api_shader, vk);
      struct hk_api_shader *pipe_fs =
         container_of(vk_shaders[1], struct hk_api_shader, vk);
      CHECK(!pipe_vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(pipe_vs->variants[HK_VS_VARIANT_HW].info.reads_ubo);
      CHECK(hk_only_variant(pipe_fs)->info.reads_external_memory);
      hk_api_shader_destroy(&f.dev->vk, &pipe_vs->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &pipe_fs->vk, &f.dev->vk.alloc);
      free(ubo_layout);
   }

   /* 3. Metadata-only queries (2D txs + 2D imageSize):
    *    hk_shader_reads_external_memory() returns false on pre-lowered NIR,
    *    while post-lowering reads_images stays conservative on bindless_image_agx. */
   {
      nir_shader *meta_nir = build_metadata_queries_only_vs();
      CHECK(!hk_shader_reads_external_memory(meta_nir));
      const VkDescriptorType meta_types[] = {
         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      };
      struct hk_descriptor_set_layout *meta_layout =
         make_layout(&f, 2, meta_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, meta_nir, meta_layout);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory ==
            vs->variants[HK_VS_VARIANT_HW].info.reads_images);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(meta_layout);
   }

   /* 4. SSBO read VS -> true (and survives serialize/deserialize). */
   {
      const VkDescriptorType ssbo_types[] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
      struct hk_descriptor_set_layout *ssbo_layout =
         make_layout(&f, 1, ssbo_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_ssbo_vs(chip), ssbo_layout);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);

      struct hk_api_shader *copy = round_trip(&f, vs);
      CHECK(copy->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      hk_api_shader_destroy(&f.dev->vk, &copy->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(ssbo_layout);
   }

   /* 5. Conservatively exclude physical pointers, even a read-only one.
    * A cached physical store must still disqualify addressable slabs. */
   for (unsigned write = 0; write < 2; ++write) {
      struct hk_api_shader *vs = compile_vs_via_ops(&f, build_bda_vs(write), NULL);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      struct hk_api_shader *copy = round_trip(&f, vs);
      CHECK(!vs->cover_no_physical && !copy->cover_no_physical);
      hk_api_shader_destroy(&f.dev->vk, &copy->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
   }

   /* 6. Sampled 2D image VS -> true. */
   {
      const VkDescriptorType tex_types[] = {
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      };
      struct hk_descriptor_set_layout *tex_layout =
         make_layout(&f, 1, tex_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_sampled_image_vs(), tex_layout);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(tex_layout);
   }

   /* 7. Storage 2D image load VS -> true. */
   {
      const VkDescriptorType img_types[] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
      struct hk_descriptor_set_layout *img_layout =
         make_layout(&f, 1, img_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_storage_image_vs(), img_layout);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(img_layout);
   }

   /* 8. Uniform texel buffer VS -> true. */
   {
      const VkDescriptorType tbuf_types[] = {
         VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      };
      struct hk_descriptor_set_layout *tbuf_layout =
         make_layout(&f, 1, tbuf_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_uniform_texel_buffer_vs(), tbuf_layout);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(tbuf_layout);
   }

   /* 9. Storage texel buffer VS -> true. */
   {
      const VkDescriptorType ibuf_types[] = {
         VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      };
      struct hk_descriptor_set_layout *ibuf_layout =
         make_layout(&f, 1, ibuf_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_storage_texel_buffer_vs(), ibuf_layout);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(ibuf_layout);
   }

   /* 10. image_deref_samples_identical VS -> true (not misclassified as
    *     *_samples metadata query). */
   {
      nir_shader *si_nir = build_samples_identical_vs();
      CHECK(hk_shader_reads_external_memory(si_nir));
      ralloc_free(si_nir);
   }

   /* 11. Ray-query VS -> true. */
   {
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_ray_query_vs(), NULL);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
   }

   fixture_fini(&f);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_chip(AGX_CHIP_G17P);
   check_chip(AGX_CHIP_G17S);
   glsl_type_singleton_decref();
   printf("PASS hk_reads_external_memory\n");
   return 0;
}
