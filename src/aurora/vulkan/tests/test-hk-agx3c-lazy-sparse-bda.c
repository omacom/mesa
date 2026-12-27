/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify M5 lazy sparse-buffer shader specialization:
 *  1. Unguarded fast path when sparseResidencyBuffer is enabled but no
 *     sparse-residency buffer has been created yet (sparse_bda_residency == 0).
 *  2. Cache key differentiation via hash_state() across sparse_bda_residency
 *     0 -> 1.
 *  3. Lazy guarded twin upgrade via hk_sparse_bda_twin() matching a freshly
 *     compiled guarded shader.
 *  4. Serialize/deserialize round-trip for both unguarded (with twin source)
 *     and guarded binaries (refused when unguarded is active).
 *  5. SSBO store/atomic lazy specialization (both direct 5-component address
 *     and real descriptor-set SSBO preserving the residency map slot).
 *  6. Adjacent SSBO stores that can straddle a 16 KiB sparse page stay
 *     separately guarded in the twin, as in a fresh guarded compile.
 *  7. Texel-buffer fetches defer their residency check to the twin.
 *  8. Image-view minLod and sparse-buffer deferral compose in either order.
 *  9. A storage buffer the shader only writes defers nothing, so its binary
 *     is the same with and without sparseResidencyBuffer.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_buffer.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_agx3c_acceleration_structure.h"
#include "aurora/vulkan/hk_nir_lower_image_view_min_lod.h"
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

static struct fake_code_bo fake_code_storage[256];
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

static nir_shader *
build_bda_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 lazy sparse bda test");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *in_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                            .base = 0, .range = 8);
   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8),
                                             .base = 8, .range = 8);
   nir_def *tid =
      nir_u2u64(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
   nir_def *off = nir_ishl_imm(&b, tid, 4);

   nir_def *p0 = nir_iadd(&b, in_ptr, off);
   nir_def *p1 = nir_iadd_imm(&b, p0, 4);
   nir_def *p2 = nir_iadd_imm(&b, p0, 8);
   nir_def *p3 = nir_iadd_imm(&b, p0, 12);

   nir_def *v0 = nir_load_deref(&b, nir_build_deref_cast_with_alignment(
      &b, p0, nir_var_mem_global, glsl_uint_type(), 0, 4, 0));
   nir_def *v1 = nir_load_deref(&b, nir_build_deref_cast_with_alignment(
      &b, p1, nir_var_mem_global, glsl_uint_type(), 0, 4, 0));
   nir_def *v2 = nir_load_deref(&b, nir_build_deref_cast_with_alignment(
      &b, p2, nir_var_mem_global, glsl_uint_type(), 0, 4, 0));
   nir_def *v3 = nir_load_deref(&b, nir_build_deref_cast_with_alignment(
      &b, p3, nir_var_mem_global, glsl_uint_type(), 0, 4, 0));

   nir_def *sum = nir_iadd(&b, nir_iadd(&b, v0, v1), nir_iadd(&b, v2, v3));
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      &b, nir_iadd(&b, out_ptr, nir_ishl_imm(&b, tid, 2)),
      nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_store_deref(&b, dst, sum, 1);

   return b.shader;
}

static nir_shader *
build_bda_readonly_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 bda readonly compute test");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *in_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                            .base = 0, .range = 8);
   nir_def *tid =
      nir_u2u64(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
   nir_def *p0 = nir_iadd(&b, in_ptr, nir_ishl_imm(&b, tid, 4));
   nir_def *v0 = nir_load_deref(&b, nir_build_deref_cast_with_alignment(
      &b, p0, nir_var_mem_global, glsl_uint_type(), 0, 4, 0));

   nir_variable *img = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "out_img");
   img->data.descriptor_set = 0;
   img->data.binding = 0;
   nir_deref_instr *img_deref = nir_build_deref_var(&b, img);
   nir_def *coord = nir_vec4(&b, nir_u2u32(&b, tid), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_image_deref_store(&b, &img_deref->def, coord, nir_imm_int(&b, 0),
                         nir_vec4(&b, v0, v0, v0, v0), nir_imm_int(&b, 0),
                         .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R32_UINT);
   return b.shader;
}

static nir_shader *
build_bda_load_ssbo_store_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 bda load + ssbo store test");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *in_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                            .base = 0, .range = 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *loaded = nir_load_deref(
      &b, nir_build_deref_cast_with_alignment(
             &b, nir_iadd(&b, in_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
             nir_var_mem_global, glsl_uint_type(), 0, 4, 0));

   nir_def *idx = nir_vulkan_resource_index(
      &b, 5, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 5, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_deref_instr *elem = nir_build_deref_ptr_as_array(&b, base, tid);
   nir_store_deref(&b, elem, loaded, 1);
   return b.shader;
}

static nir_shader *
build_non_bda_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 non-bda compute test");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                             .base = 0, .range = 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      &b, nir_iadd(&b, out_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
      nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_store_deref(&b, dst, tid, 1);

   return b.shader;
}

static nir_shader *
build_ssbo_store_atomic_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 lazy sparse ssbo test");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   /* 5-component G17 M5 SSBO address: (lo, hi, size, dyn_off, map_page). */
   nir_def *addr = nir_load_push_constant(&b, 5, 32, nir_imm_int(&b, 0),
                                          .base = 0, .range = 20);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_deref_instr *elem = nir_build_deref_ptr_as_array(&b, base, tid);

   nir_def *old = nir_load_deref(&b, elem);
   nir_def *sum = nir_iadd_imm(&b, old, 1);
   nir_store_deref(&b, elem, sum, 1);
   nir_deref_atomic(&b, 32, &elem->def, nir_imm_int(&b, 1),
                    .atomic_op = nir_atomic_op_iadd);

   return b.shader;
}

static nir_shader *
build_desc_ssbo_store_atomic_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 lazy sparse desc ssbo test");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *idx = nir_vulkan_resource_index(
      &b, 5, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 5, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_deref_instr *elem = nir_build_deref_ptr_as_array(&b, base, tid);

   nir_def *old = nir_load_deref(&b, elem);
   nir_def *sum = nir_iadd_imm(&b, old, 1);
   nir_store_deref(&b, elem, sum, 1);
   nir_deref_atomic(&b, 32, &elem->def, nir_imm_int(&b, 1),
                    .atomic_op = nir_atomic_op_iadd);

   return b.shader;
}

/* The shader-object CTS compute shader: each invocation writes its index to a
 * descriptor-set SSBO it never reads back, so no store takes a residency
 * guard. */
static nir_shader *
build_desc_ssbo_store_only_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 sparse store-only ssbo");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *idx = nir_vulkan_resource_index(
      &b, 5, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 5, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_store_deref(&b, nir_build_deref_ptr_as_array(&b, base, tid), tid, 1);

   return b.shader;
}

static void
serialize_shader(struct hk_device *dev, struct hk_api_shader *shader,
                 struct blob *blob)
{
   blob_init(blob);
   CHECK(shader->vk.ops->serialize(&dev->vk, &shader->vk, blob));
   CHECK(!blob->out_of_memory);
}

/* Two stores to one std430 struct { uint a, b, c; } (stride 12) in a
 * descriptor-set SSBO: invocation 0 writes a and b at bytes 16380 and 16384,
 * either side of a 16 KiB sparse page boundary. The shader reads c back, so
 * both stores take residency guards. Merged into one 8-byte store, a single
 * check on its first byte would also cover b's page. */
static nir_shader *
build_page_crossing_ssbo_store_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 lazy sparse page crossing");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *idx = nir_vulkan_resource_index(
      &b, 5, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 5, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *field_a = nir_iadd_imm(&b, nir_imul_imm(&b, tid, 3), 16380 / 4);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_def *c = nir_load_deref(
      &b, nir_build_deref_ptr_as_array(&b, base,
                                       nir_iadd_imm(&b, field_a, 2)));
   nir_store_deref(&b, nir_build_deref_ptr_as_array(&b, base, field_a), c, 1);
   nir_store_deref(&b,
                   nir_build_deref_ptr_as_array(
                      &b, base, nir_iadd_imm(&b, field_a, 1)),
                   nir_iadd_imm(&b, c, 1), 1);

   return b.shader;
}

/* Stores what a fetch returned through a BDA pointer: a global store, which
 * on its own takes no sparse guard. */
static void
store_global_result(nir_builder *b, nir_def *value)
{
   nir_def *out_ptr = nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0),
                                             .base = 0, .range = 8);
   nir_def *tid = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      b, nir_iadd(b, out_ptr, nir_ishl_imm(b, nir_u2u64(b, tid), 2)),
      nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_store_deref(b, dst, value, 1);
}

static nir_shader *
build_texel_buffer_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 lazy sparse texel buffer");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tb = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT),
      "texel_buffer");
   tb->data.descriptor_set = 0;
   tb->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *texel =
      nir_txf(&b, tid, .texture_deref = nir_build_deref_var(&b, tb));
   store_global_result(&b, nir_channel(&b, texel, 0));

   return b.shader;
}

/* A texelFetch() from a sampled image (image-view minLod emulation) next to a
 * BDA load (sparse-buffer guards). */
static nir_shader *
build_min_lod_bda_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 lazy sparse min lod");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT),
      "sampled_image");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *texel = nir_txf(&b, nir_vec2(&b, tid, tid),
                            .texture_deref = nir_build_deref_var(&b, tex));

   nir_def *in_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8),
                                            .base = 8, .range = 8);
   nir_def *loaded = nir_load_deref(
      &b, nir_build_deref_cast_with_alignment(
             &b, nir_iadd(&b, in_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
             nir_var_mem_global, glsl_uint_type(), 0, 4, 0));

   store_global_result(&b, nir_iadd(&b, nir_channel(&b, texel, 0), loaded));

   return b.shader;
}

/* A physical BDA load combined with a descriptor-set SSBO store/atomic: on
 * G17P soft-fault devices, the SSBO store triggers lazy sparse deferral, and
 * the upgraded twin must guard the SSBO store without emitting physical BDA
 * map loads against G17P's NULL physical_sparse_map. */
static nir_shader *
build_bda_and_desc_ssbo_compute_shader(unsigned ssbo_comps)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "g17p lazy sparse bda+ssbo");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *in_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                            .base = 0, .range = 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *loaded = nir_load_deref(
      &b, nir_build_deref_cast_with_alignment(
             &b, nir_iadd(&b, in_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
             nir_var_mem_global, glsl_uint_type(), 0, 4, 0));

   nir_def *idx = nir_vulkan_resource_index(
      &b, ssbo_comps, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, ssbo_comps, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_deref_instr *elem = nir_build_deref_ptr_as_array(&b, base, tid);
   nir_store_deref(&b, elem, loaded, 1);
   nir_deref_atomic(&b, 32, &elem->def, loaded,
                    .atomic_op = nir_atomic_op_iadd);
   return b.shader;
}

/* A texelFetch() from a 2D sampled image (image-view minLod emulation) next
 * to a uniform texel buffer fetch (sparse texel residency). */
static nir_shader *
build_min_lod_texel_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "g17p lazy sparse min lod texel");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT),
      "sampled_image");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *tb = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT),
      "texel_buffer");
   tb->data.descriptor_set = 1;
   tb->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *img_val = nir_txf(&b, nir_vec2(&b, tid, tid),
                              .texture_deref = nir_build_deref_var(&b, tex));
   nir_def *buf_val =
      nir_txf(&b, tid, .texture_deref = nir_build_deref_var(&b, tb));

   store_global_result(&b, nir_iadd(&b, nir_channel(&b, img_val, 0),
                                    nir_channel(&b, buf_val, 0)));
   return b.shader;
}

static nir_shader *
build_minmax_texel_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "lazy sparse minmax texel");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *tb = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT),
      "texel_buffer");
   tb->data.descriptor_set = 1;
   tb->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *u = nir_fmul_imm(&b, nir_u2f32(&b, tid), 0.125f);
   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *t = nir_tex_instr_create(b.shader, 4);
   t->op = nir_texop_txl;
   t->sampler_dim = GLSL_SAMPLER_DIM_2D;
   t->coord_components = 2;
   t->dest_type = nir_type_float32;
   t->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, u, u));
   t->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   t->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   t->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &tex_deref->def);
   nir_def_init(&t->instr, &t->def, 4, 32);
   nir_builder_instr_insert(&b, &t->instr);
   nir_def *samp = &t->def;
   nir_def *buf_val =
      nir_txf(&b, tid, .texture_deref = nir_build_deref_var(&b, tb));

   store_global_result(&b, nir_iadd(&b, nir_f2u32(&b, nir_channel(&b, samp, 0)),
                                    nir_channel(&b, buf_val, 0)));
   return b.shader;
}

/* A one-binding gen-10 set layout of the given descriptor type. */
static struct hk_descriptor_set_layout *
create_single_binding_layout(struct hk_physical_device *pdev,
                             VkDescriptorType type)
{
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(pdev, type, NULL, &stride, &alignment);
   CHECK(stride > 0);
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = type,
      .array_size = 1,
      .stride = stride,
      .offset = 0,
   };
   return layout;
}

static unsigned
instrs(struct hk_api_shader *shader)
{
   return hk_only_variant(shader)->b.info.stats.instrs;
}

static struct hk_api_shader *
compile_compute_with_layouts(struct hk_device *dev, nir_shader *nir,
                             uint32_t set_layout_count,
                             struct vk_descriptor_set_layout *const *set_layouts)
{
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .nir = nir,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &dev->vk.enabled_features, &dev->vk.alloc,
      &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

static struct hk_api_shader *
compile_compute(struct hk_device *dev, nir_shader *nir)
{
   return compile_compute_with_layouts(dev, nir, 0, NULL);
}

static void
check_direct_refit(struct hk_device *dev)
{
   static const uint32_t generic[] = {
#include "bvh/hk_agx3c_legacy_direct_refit.spv.h"
   };
   static const uint32_t f32[] = {
#include "bvh/hk_agx3c_legacy_direct_refit_f32.spv.h"
   };
   static const uint32_t f16[] = {
#include "bvh/hk_agx3c_legacy_direct_refit_f16.spv.h"
   };
   const VkShaderModuleCreateInfo modules[] = {
      {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof(generic), generic},
      {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof(f32), f32},
      {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof(f16), f16},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(modules); i++) {
      const VkPipelineShaderStageCreateInfo stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &modules[i],
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      };
      nir_shader *nir;
      CHECK(hk_m5_direct_refit_stage_to_nir(&dev->vk, &stage, &nir) == VK_SUCCESS);

      unsigned versioned_reads = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_physical_sparse_nonempty_agx) {
               nir_foreach_if_use(use, &intr->def)
                  versioned_reads++;
            }
         }
      }
      CHECK(versioned_reads == 2);

      dev->vk.shader_ops->preprocess_nir(dev->vk.physical, nir,
                                          &vk_robustness_disabled);
      struct hk_api_shader *shader = compile_compute(dev, nir);
      CHECK(instrs(shader) > 0 && shader->sparse_bda_source == NULL);
      hk_api_shader_destroy(&dev->vk, &shader->vk, &dev->vk.alloc);
   }
}

static void
check_chip(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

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
   pdev->dev.params.features = UINT64_C(0x3d3e7cfe7c07);
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1, sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.sparseResidencyBuffer = true;
   dev->vk.enabled_features.bufferDeviceAddress = true;
   dev->dev = pdev->dev;

   /* 1. Cache key differs across sparse_bda_residency 0 -> 1. */
   blake3_hash hash_unguarded, hash_guarded;
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, hash_unguarded);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, hash_guarded);
   CHECK(memcmp(hash_unguarded, hash_guarded, sizeof(blake3_hash)) != 0);

   p_atomic_set(&pdev->sparse_bda_residency, 0);

   check_direct_refit(dev);

   /* 2. Unguarded fast path for BDA shader; non-BDA shader keeps no source. */
   struct hk_api_shader *non_bda = compile_compute(dev, build_non_bda_compute_shader());
   CHECK(non_bda->sparse_bda_source == NULL);
   CHECK(!non_bda->sparse_bda_guarded);
   hk_api_shader_destroy(&dev->vk, &non_bda->vk, &dev->vk.alloc);

   struct hk_api_shader *unguarded = compile_compute(dev, build_bda_compute_shader());
   CHECK(unguarded->sparse_bda_source != NULL);
   CHECK(!unguarded->sparse_bda_guarded);
   const unsigned unguarded_instrs =
      hk_only_variant(unguarded)->b.info.stats.instrs;
   CHECK(unguarded_instrs > 0);

   /* 3. Serialize unguarded shader before triggering twin. */
   struct blob unguarded_blob;
   blob_init(&unguarded_blob);
   CHECK(unguarded->vk.ops->serialize(&dev->vk, &unguarded->vk, &unguarded_blob));
   CHECK(!unguarded_blob.out_of_memory);

   /* 4. Simulate first vkCreateBuffer(VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT). */
   p_atomic_set(&pdev->sparse_bda_residency, 1);

   struct hk_api_shader *twin = hk_sparse_bda_twin(dev, unguarded);
   CHECK(twin != NULL && twin != unguarded);
   CHECK(twin->sparse_bda_guarded);
   CHECK(twin->sparse_bda_source == NULL);
   CHECK(hk_sparse_bda_twin(dev, unguarded) == twin);

   const unsigned twin_instrs =
      hk_only_variant(twin)->b.info.stats.instrs;
   CHECK(twin_instrs > unguarded_instrs);

   /* Freshly compiled guarded shader matches the upgraded twin. */
   struct hk_api_shader *fresh_guarded = compile_compute(dev, build_bda_compute_shader());
   CHECK(fresh_guarded->sparse_bda_guarded);
   CHECK(fresh_guarded->sparse_bda_source == NULL);
   const unsigned fresh_guarded_instrs =
      hk_only_variant(fresh_guarded)->b.info.stats.instrs;
   CHECK(fresh_guarded_instrs == twin_instrs);

   /* 5. Serialize guarded shader; verify refusal on unguarded device and
    * acceptance on guarded device. */
   struct blob guarded_blob;
   blob_init(&guarded_blob);
   CHECK(fresh_guarded->vk.ops->serialize(&dev->vk, &fresh_guarded->vk, &guarded_blob));
   CHECK(!guarded_blob.out_of_memory);

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct blob_reader reader;
   blob_reader_init(&reader, guarded_blob.data, guarded_blob.size);
   struct vk_shader *deser_vk = NULL;
   VkResult res = hk_device_shader_ops.deserialize(
      &dev->vk, &reader, hk_shader_binary_version(chip), &dev->vk.alloc,
      &deser_vk);
   CHECK(res == VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT && deser_vk == NULL);

   /* Deserialize unguarded shader on unguarded device, then upgrade its twin. */
   blob_reader_init(&reader, unguarded_blob.data, unguarded_blob.size);
   res = hk_device_shader_ops.deserialize(
      &dev->vk, &reader, hk_shader_binary_version(chip), &dev->vk.alloc,
      &deser_vk);
   CHECK(res == VK_SUCCESS && deser_vk != NULL);
   struct hk_api_shader *deser_unguarded =
      container_of(deser_vk, struct hk_api_shader, vk);
   CHECK(deser_unguarded->sparse_bda_source != NULL);
   CHECK(!deser_unguarded->sparse_bda_guarded);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *deser_twin = hk_sparse_bda_twin(dev, deser_unguarded);
   CHECK(deser_twin != NULL && deser_twin->sparse_bda_guarded);
   CHECK(hk_only_variant(deser_twin)->b.info.stats.instrs == twin_instrs);

   /* Deserialize guarded shader on guarded device succeeds. */
   deser_vk = NULL;
   blob_reader_init(&reader, guarded_blob.data, guarded_blob.size);
   res = hk_device_shader_ops.deserialize(
      &dev->vk, &reader, hk_shader_binary_version(chip), &dev->vk.alloc,
      &deser_vk);
   CHECK(res == VK_SUCCESS && deser_vk != NULL);
   struct hk_api_shader *deser_guarded =
      container_of(deser_vk, struct hk_api_shader, vk);
   CHECK(deser_guarded->sparse_bda_guarded);
   CHECK(deser_guarded->sparse_bda_source == NULL);

   /* 6. Direct SSBO store + atomic shader specializes lazily and upgrades cleanly. */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *ssbo_unguarded =
      compile_compute(dev, build_ssbo_store_atomic_compute_shader());
   CHECK(ssbo_unguarded->sparse_bda_source != NULL);
   CHECK(!ssbo_unguarded->sparse_bda_guarded);
   const unsigned ssbo_unguarded_instrs =
      hk_only_variant(ssbo_unguarded)->b.info.stats.instrs;

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *ssbo_twin = hk_sparse_bda_twin(dev, ssbo_unguarded);
   CHECK(ssbo_twin != NULL && ssbo_twin != ssbo_unguarded);
   CHECK(ssbo_twin->sparse_bda_guarded);
   CHECK(ssbo_twin->sparse_bda_source == NULL);
   const unsigned ssbo_twin_instrs =
      hk_only_variant(ssbo_twin)->b.info.stats.instrs;
   CHECK(ssbo_twin_instrs > ssbo_unguarded_instrs);

   /* 7. Descriptor-set SSBO store + atomic shader preserves descriptor word 3
    * (residency map page) across deferral so its guarded twin lowers real
    * residency checks instead of folding map_page == 0. */
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .array_size = 1,
      .stride = 16,
      .offset = 0,
   };
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *desc_ssbo_unguarded = compile_compute_with_layouts(
      dev, build_desc_ssbo_store_atomic_compute_shader(), 1, layouts);
   CHECK(desc_ssbo_unguarded->sparse_bda_source != NULL);
   CHECK(!desc_ssbo_unguarded->sparse_bda_guarded);
   const unsigned desc_ssbo_unguarded_instrs =
      hk_only_variant(desc_ssbo_unguarded)->b.info.stats.instrs;

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *desc_ssbo_twin =
      hk_sparse_bda_twin(dev, desc_ssbo_unguarded);
   CHECK(desc_ssbo_twin != NULL && desc_ssbo_twin != desc_ssbo_unguarded);
   CHECK(desc_ssbo_twin->sparse_bda_guarded);
   CHECK(desc_ssbo_twin->sparse_bda_source == NULL);
   const unsigned desc_ssbo_twin_instrs =
      hk_only_variant(desc_ssbo_twin)->b.info.stats.instrs;
   CHECK(desc_ssbo_twin_instrs > desc_ssbo_unguarded_instrs);

   /* 8. Stores either side of a sparse page boundary: the deferred source
    * must not merge them, so the twin guards each store's own page exactly
    * like a fresh guarded compile does. */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *cross_unguarded = compile_compute_with_layouts(
      dev, build_page_crossing_ssbo_store_shader(), 1, layouts);
   CHECK(cross_unguarded->sparse_bda_source != NULL);
   CHECK(!cross_unguarded->sparse_bda_guarded);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *cross_twin = hk_sparse_bda_twin(dev, cross_unguarded);
   CHECK(cross_twin != NULL && cross_twin->sparse_bda_guarded);
   struct hk_api_shader *cross_fresh = compile_compute_with_layouts(
      dev, build_page_crossing_ssbo_store_shader(), 1, layouts);
   CHECK(cross_fresh->sparse_bda_guarded);
   CHECK(cross_fresh->sparse_bda_source == NULL);
   CHECK(instrs(cross_twin) > instrs(cross_unguarded));
   CHECK(instrs(cross_twin) == instrs(cross_fresh));
   CHECK(hk_only_variant(cross_twin)->b.info.stats.code_size ==
         hk_only_variant(cross_fresh)->b.info.stats.code_size);

   /* 9. A texel-buffer fetch alone defers its sparse residency check. */
   struct hk_descriptor_set_layout *tb_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER);
   struct vk_descriptor_set_layout *tb_layouts[1] = {&tb_layout->vk};

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *texel_unguarded = compile_compute_with_layouts(
      dev, build_texel_buffer_compute_shader(), 1, tb_layouts);
   CHECK(texel_unguarded->sparse_bda_source != NULL);
   CHECK(!texel_unguarded->sparse_bda_guarded);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *texel_twin = hk_sparse_bda_twin(dev, texel_unguarded);
   CHECK(texel_twin != NULL && texel_twin->sparse_bda_guarded);
   CHECK(texel_twin->sparse_bda_source == NULL);
   struct hk_api_shader *texel_fresh = compile_compute_with_layouts(
      dev, build_texel_buffer_compute_shader(), 1, tb_layouts);
   CHECK(texel_fresh->sparse_bda_guarded);
   CHECK(instrs(texel_twin) > instrs(texel_unguarded));
   CHECK(instrs(texel_twin) == instrs(texel_fresh));

   /* 10. minLod and sparse-buffer deferral together: whichever the device
    * needs first, the shader ends up both emulating and guarded, matching a
    * fresh compile with both on. */
   instance->drirc.misc.image_view_min_lod = true;
   dev->vk.enabled_features.minLod = true;
   struct hk_descriptor_set_layout *img_layout =
      create_single_binding_layout(pdev, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
   struct vk_descriptor_set_layout *img_layouts[1] = {&img_layout->vk};

   const uint32_t min_lod_2d_int =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_INT);
   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *both_fresh = compile_compute_with_layouts(
      dev, build_min_lod_bda_compute_shader(), 1, img_layouts);
   CHECK(both_fresh->sparse_bda_guarded && both_fresh->min_lod_emulating);
   CHECK(!both_fresh->sparse_bda_source && !both_fresh->min_lod_source);

   /* Sparse buffer first, then minLod. */
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *lazy_a = compile_compute_with_layouts(
      dev, build_min_lod_bda_compute_shader(), 1, img_layouts);
   CHECK(lazy_a->sparse_bda_source && lazy_a->min_lod_source);
   CHECK(!lazy_a->sparse_bda_guarded && !lazy_a->min_lod_emulating);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *a_sparse = hk_sparse_bda_twin(dev, lazy_a);
   CHECK(a_sparse && a_sparse->sparse_bda_guarded);
   CHECK(!a_sparse->sparse_bda_source && a_sparse->min_lod_source);
   CHECK(!a_sparse->min_lod_emulating);
   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   struct hk_api_shader *a_both = hk_min_lod_twin(dev, a_sparse);
   CHECK(a_both && a_both->sparse_bda_guarded && a_both->min_lod_emulating);
   CHECK(!a_both->sparse_bda_source && !a_both->min_lod_source);
   CHECK(instrs(a_both) == instrs(both_fresh));

   /* minLod first, then sparse buffer. */
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *lazy_b = compile_compute_with_layouts(
      dev, build_min_lod_bda_compute_shader(), 1, img_layouts);
   CHECK(lazy_b->sparse_bda_source && lazy_b->min_lod_source);

   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   struct hk_api_shader *b_min_lod = hk_min_lod_twin(dev, lazy_b);
   CHECK(b_min_lod && b_min_lod->min_lod_emulating);
   CHECK(!b_min_lod->sparse_bda_guarded && b_min_lod->sparse_bda_source);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *b_both = hk_sparse_bda_twin(dev, b_min_lod);
   CHECK(b_both && b_both->sparse_bda_guarded && b_both->min_lod_emulating);
   CHECK(!b_both->sparse_bda_source && !b_both->min_lod_source);
   CHECK(instrs(b_both) == instrs(both_fresh));
   CHECK(instrs(both_fresh) > instrs(lazy_a));

   /* 11. Stores to a storage buffer the shader never reads back take no
    * residency guard, so the shader defers nothing and keeps no twin source:
    * its binary is the same with and without sparseResidencyBuffer, as
    * dEQP-VK.shader_object.binary.device_features.* requires. */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *write_only = compile_compute_with_layouts(
      dev, build_desc_ssbo_store_only_compute_shader(), 1, layouts);
   CHECK(write_only->sparse_bda_source == NULL);
   CHECK(!write_only->sparse_bda_guarded);
   dev->vk.enabled_features.sparseResidencyBuffer = false;
   struct hk_api_shader *write_only_plain = compile_compute_with_layouts(
      dev, build_desc_ssbo_store_only_compute_shader(), 1, layouts);
   dev->vk.enabled_features.sparseResidencyBuffer = true;
   struct blob write_only_blob, write_only_plain_blob;
   serialize_shader(dev, write_only, &write_only_blob);
   serialize_shader(dev, write_only_plain, &write_only_plain_blob);
   CHECK(write_only_blob.size == write_only_plain_blob.size);
   CHECK(memcmp(write_only_blob.data, write_only_plain_blob.data,
                write_only_blob.size) == 0);
   blob_finish(&write_only_plain_blob);
   blob_finish(&write_only_blob);
   hk_api_shader_destroy(&dev->vk, &write_only_plain->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &write_only->vk, &dev->vk.alloc);

   /* 12. With soft faults leaving unbound sparse pages unmapped, read-only BDA
    * shaders (writing only to a 2D image) need no physical_sparse_map guard at
    * all; without soft faults they still defer and guard BDA loads. Also, a
    * shader combining a BDA load with a write-only SSBO store must guard the
    * SSBO store because the BDA pointer can alias that SSBO. */
   struct hk_descriptor_set_layout *simg_layout =
      create_single_binding_layout(pdev, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
   struct vk_descriptor_set_layout *simg_layouts[1] = {&simg_layout->vk};
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *ro_soft = compile_compute_with_layouts(
      dev, build_bda_readonly_compute_shader(), 1, simg_layouts);
   CHECK(ro_soft->sparse_bda_source == NULL);
   CHECK(!ro_soft->sparse_bda_guarded);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *ro_soft_eager = compile_compute_with_layouts(
      dev, build_bda_readonly_compute_shader(), 1, simg_layouts);
   CHECK(instrs(ro_soft_eager) == instrs(ro_soft));
   hk_api_shader_destroy(&dev->vk, &ro_soft_eager->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &ro_soft->vk, &dev->vk.alloc);

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *bda_ssbo_un = compile_compute_with_layouts(
      dev, build_bda_load_ssbo_store_compute_shader(), 1, layouts);
   CHECK(bda_ssbo_un->sparse_bda_source != NULL);
   CHECK(!bda_ssbo_un->sparse_bda_guarded);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *bda_ssbo_tw = hk_sparse_bda_twin(dev, bda_ssbo_un);
   CHECK(bda_ssbo_tw != NULL && bda_ssbo_tw->sparse_bda_guarded);
   CHECK(instrs(bda_ssbo_tw) > instrs(bda_ssbo_un));
   struct hk_api_shader *bda_ssbo_fr = compile_compute_with_layouts(
      dev, build_bda_load_ssbo_store_compute_shader(), 1, layouts);
   CHECK(instrs(bda_ssbo_tw) == instrs(bda_ssbo_fr));
   hk_api_shader_destroy(&dev->vk, &bda_ssbo_fr->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &bda_ssbo_un->vk, &dev->vk.alloc);

   const uint64_t saved_features = dev->dev.params.features;
   dev->dev.params.features &= ~DRM_ASAHI_FEATURE_SOFT_FAULTS;
   pdev->dev.params.features = dev->dev.params.features;
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *ro_nosoft = compile_compute_with_layouts(
      dev, build_bda_readonly_compute_shader(), 1, simg_layouts);
   CHECK(ro_nosoft->sparse_bda_source != NULL);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *ro_nosoft_tw = hk_sparse_bda_twin(dev, ro_nosoft);
   CHECK(ro_nosoft_tw != NULL && ro_nosoft_tw->sparse_bda_guarded);
   CHECK(instrs(ro_nosoft_tw) > instrs(ro_nosoft));
   hk_api_shader_destroy(&dev->vk, &ro_nosoft->vk, &dev->vk.alloc);
   dev->dev.params.features = saved_features;
   pdev->dev.params.features = saved_features;
   free(simg_layout);

   /* Guarded -> unguarded: what deferral saves until a sparse buffer
    * exists. */
   fprintf(stderr,
           "chip %u lazy sparse (guarded->unguarded): bda=%u->%u (-%u), "
           "ssbo=%u->%u (-%u), desc_ssbo=%u->%u (-%u), "
           "page_cross=%u->%u (-%u), texel=%u->%u (-%u), "
           "min_lod_bda=%u->%u (-%u)\n",
           chip, twin_instrs, unguarded_instrs, twin_instrs - unguarded_instrs,
           ssbo_twin_instrs, ssbo_unguarded_instrs,
           ssbo_twin_instrs - ssbo_unguarded_instrs, desc_ssbo_twin_instrs,
           desc_ssbo_unguarded_instrs,
           desc_ssbo_twin_instrs - desc_ssbo_unguarded_instrs,
           instrs(cross_twin), instrs(cross_unguarded),
           instrs(cross_twin) - instrs(cross_unguarded), instrs(texel_twin),
           instrs(texel_unguarded),
           instrs(texel_twin) - instrs(texel_unguarded), instrs(both_fresh),
           instrs(lazy_a), instrs(both_fresh) - instrs(lazy_a));

   instance->drirc.misc.image_view_min_lod = false;
   dev->vk.enabled_features.minLod = false;
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);

   blob_finish(&unguarded_blob);
   blob_finish(&guarded_blob);
   hk_api_shader_destroy(&dev->vk, &lazy_b->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &lazy_a->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &both_fresh->vk, &dev->vk.alloc);
   free(img_layout);
   hk_api_shader_destroy(&dev->vk, &texel_fresh->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &texel_unguarded->vk, &dev->vk.alloc);
   free(tb_layout);
   hk_api_shader_destroy(&dev->vk, &cross_fresh->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &cross_unguarded->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &desc_ssbo_unguarded->vk, &dev->vk.alloc);
   free(layout);
   hk_api_shader_destroy(&dev->vk, &ssbo_unguarded->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &deser_guarded->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &deser_unguarded->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &fresh_guarded->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &unguarded->vk, &dev->vk.alloc);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static nir_shader *
build_sampled_2d_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx2 lazy border min_lod");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, nir_vec2(&b, tid, tid)), 0.0625f);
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
   store_global_result(&b, nir_f2u32(&b, nir_channel(&b, &txl->def, 0)));
   return b.shader;
}

static void
check_agx2_lazy_border_min_lod(enum agx_chip chip)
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
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 8;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1, sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.customBorderColors = true;
   dev->vk.enabled_features.customBorderColorWithoutFormat = true;
   dev->vk.enabled_features.minLod = true;
   dev->dev = pdev->dev;

   /* 1. Cache key stays stable across border_emulation and min_lod_emulation
    * (mismatched emulating / deferred-twin blobs are rejected at deserialize
    * instead, so shaders without eligible ops stay cached). */
   const uint32_t min_lod_2d_float =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);
   blake3_hash h00, h10, h01, h11;
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, h00);
   p_atomic_set(&pdev->border_emulation, 1);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, h10);
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, h01);
   p_atomic_set(&pdev->border_emulation, 1);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, h11);
   CHECK(memcmp(h00, h10, sizeof(blake3_hash)) == 0);
   CHECK(memcmp(h00, h01, sizeof(blake3_hash)) == 0);
   CHECK(memcmp(h00, h11, sizeof(blake3_hash)) == 0);

   struct hk_descriptor_set_layout *samp_layout =
      create_single_binding_layout(pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
   struct vk_descriptor_set_layout *samp_layouts[1] = {&samp_layout->vk};

   /* 2. Fresh compile with both enabled vs fully lazy compile. */
   p_atomic_set(&pdev->border_emulation, 1);
   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
   struct hk_api_shader *both_fresh = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   CHECK(both_fresh->border_emulating && both_fresh->min_lod_emulating);
   CHECK(!both_fresh->border_source && !both_fresh->min_lod_source);

   /* Serialization of emulating binary must be rejected when either flag is 0
    * (demotion is not possible without un-emulating source NIR). */
   struct blob both_blob;
   blob_init(&both_blob);
   CHECK(both_fresh->vk.ops->serialize(&dev->vk, &both_fresh->vk, &both_blob));
   CHECK(!both_blob.out_of_memory);

   const uint32_t demote_cases[3][2] = {{0, 0}, {1, 0}, {0, min_lod_2d_float}};
   for (unsigned i = 0; i < ARRAY_SIZE(demote_cases); ++i) {
      p_atomic_set(&pdev->border_emulation, demote_cases[i][0]);
      p_atomic_set(&pdev->min_lod_emulation_mask, demote_cases[i][1]);
      struct blob_reader reader;
      blob_reader_init(&reader, both_blob.data, both_blob.size);
      struct vk_shader *deser = NULL;
      VkResult res = hk_device_shader_ops.deserialize(
         &dev->vk, &reader, hk_shader_binary_version(chip),
         &dev->vk.alloc, &deser);
      CHECK(res == VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT && deser == NULL);
   }
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);

   /* 3. Flip border first, then minLod. */
   struct hk_api_shader *lazy_a = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   CHECK(lazy_a->border_source && lazy_a->min_lod_source);
   CHECK(!lazy_a->border_emulating && !lazy_a->min_lod_emulating);
   CHECK(instrs(both_fresh) > instrs(lazy_a));

   /* Serialization of deferred-twin binary must succeed when flags are 0, and
    * eagerly promote to match the current emulation flags once border_emulation
    * and/or min_lod_emulation flips to 1 (including after the (0, 0) binary
    * was already cached in dev->shader_binary_cache). */
   {
      struct blob lazy_blob;
      blob_init(&lazy_blob);
      CHECK(lazy_a->vk.ops->serialize(&dev->vk, &lazy_a->vk, &lazy_blob));
      CHECK(!lazy_blob.out_of_memory);

      struct blob_reader reader;
      struct vk_shader *deser = NULL;
      blob_reader_init(&reader, lazy_blob.data, lazy_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(chip),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *d00 = container_of(deser, struct hk_api_shader, vk);
      CHECK(!d00->border_emulating && d00->border_source);
      CHECK(!d00->min_lod_emulating && d00->min_lod_source);
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      p_atomic_set(&pdev->border_emulation, 1);
      deser = NULL;
      blob_reader_init(&reader, lazy_blob.data, lazy_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(chip),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *d10 = container_of(deser, struct hk_api_shader, vk);
      CHECK(d10->border_emulating && !d10->border_source);
      CHECK(!d10->min_lod_emulating && d10->min_lod_source);
      CHECK(instrs(d10) > instrs(lazy_a));
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      p_atomic_set(&pdev->border_emulation, 0);
      p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
      struct hk_api_shader *min_lod_fresh = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
      CHECK(!min_lod_fresh->border_emulating && min_lod_fresh->border_source);
      CHECK(min_lod_fresh->min_lod_emulating && !min_lod_fresh->min_lod_source);

      deser = NULL;
      blob_reader_init(&reader, lazy_blob.data, lazy_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(chip),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *d01 = container_of(deser, struct hk_api_shader, vk);
      CHECK(!d01->border_emulating && d01->border_source);
      CHECK(d01->min_lod_emulating && !d01->min_lod_source);
      CHECK(instrs(d01) == instrs(min_lod_fresh));
      CHECK(hk_only_variant(d01)->code_size !=
               hk_only_variant(lazy_a)->code_size ||
            memcmp(hk_only_variant(d01)->code_ptr,
                   hk_only_variant(lazy_a)->code_ptr,
                   hk_only_variant(d01)->code_size) != 0);
      hk_api_shader_destroy(&dev->vk, &min_lod_fresh->vk, &dev->vk.alloc);
      p_atomic_set(&pdev->border_emulation, 1);
      struct hk_api_shader *d01_border = hk_border_twin(dev, d01);
      CHECK(d01_border && d01_border->border_emulating &&
            d01_border->min_lod_emulating);
      CHECK(!d01_border->border_source && !d01_border->min_lod_source);
      CHECK(instrs(d01_border) == instrs(both_fresh));
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      /* (1, 1): eagerly promotes both border and minLod in one step. */
      deser = NULL;
      blob_reader_init(&reader, lazy_blob.data, lazy_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(chip),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *d11 = container_of(deser, struct hk_api_shader, vk);
      CHECK(d11->border_emulating && !d11->border_source);
      CHECK(d11->min_lod_emulating && !d11->min_lod_source);
      CHECK(instrs(d11) == instrs(both_fresh));
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      p_atomic_set(&pdev->border_emulation, 0);
      p_atomic_set(&pdev->min_lod_emulation_mask, 0);
      blob_finish(&lazy_blob);
   }

   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *a_border = hk_border_twin(dev, lazy_a);
   CHECK(a_border && a_border->border_emulating && !a_border->border_source);
   CHECK(!a_border->min_lod_emulating && a_border->min_lod_source);
   CHECK(instrs(a_border) > instrs(lazy_a));

   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
   struct hk_api_shader *a_both = hk_min_lod_twin(dev, a_border);
   CHECK(a_both && a_both->border_emulating && a_both->min_lod_emulating);
   CHECK(!a_both->border_source && !a_both->min_lod_source);
   CHECK(instrs(a_both) == instrs(both_fresh));

   /* 4. Flip minLod first: hk_min_lod_twin() compiles a twin (twin_of != NULL),
    * which keeps custom-border emulation in as well and matches both_fresh. */
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   struct hk_api_shader *lazy_b = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   CHECK(lazy_b->border_source && lazy_b->min_lod_source);

   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
   struct hk_api_shader *b_min_lod = hk_min_lod_twin(dev, lazy_b);
   CHECK(b_min_lod && b_min_lod->min_lod_emulating && !b_min_lod->min_lod_source);
   CHECK(b_min_lod->border_emulating && !b_min_lod->border_source);
   CHECK(instrs(b_min_lod) == instrs(both_fresh));

   fprintf(stderr,
           "chip %u AGX2 lazy border+min_lod: both=%u border_only=%u "
           "lazy=%u (-%u instrs)\n",
           chip, instrs(both_fresh), instrs(a_border),
           instrs(lazy_a), instrs(both_fresh) - instrs(lazy_a));

   /* 5. Late-updated sampled descriptors (UPDATE_AFTER_BIND,
    * UPDATE_UNUSED_WHILE_PENDING, and non-push descriptor buffers) keep the
    * fast non-emulating twin with CB patch-site tracking on supported chips
    * (AGX2, native AGX3, M5, G18G), fall back to eager compilation when
    * HK_LATE_DESC_LAZY_TWINS=0 (disable_late_desc_lazy_twins), and serialize/
    * deserialize cleanly. Unrelated UPDATE_AFTER_BIND storage buffers do not
    * mark late_desc_lazy_twin or disable lazy deferral. */
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   const bool chip_late_patchable =
      agx_chip_agx3_path(chip) ||
      agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX2;
   const struct {
      VkDescriptorSetLayoutCreateFlags set_flags;
      VkDescriptorBindingFlags binding_flags;
      bool is_late;
   } late_cases[] = {
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
       VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, true},
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
       VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT, true},
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0, true},
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR |
          VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
       0, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(late_cases); ++i) {
      struct hk_descriptor_set_layout *late_layout =
         create_single_binding_layout(pdev,
                                      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
      late_layout->vk.flags = late_cases[i].set_flags;
      late_layout->binding[0].flags = late_cases[i].binding_flags;
      late_layout->has_update_after_bind = late_cases[i].binding_flags != 0;
      struct vk_descriptor_set_layout *late_layouts[1] = {&late_layout->vk};

      struct hk_api_shader *s = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 1, late_layouts);
      if (late_cases[i].is_late && chip_late_patchable) {
         CHECK(s->late_desc_lazy_twin && s->lazy_twin_ref != NULL);
         CHECK(s->border_source && s->min_lod_source);
         CHECK(!s->border_emulating && !s->min_lod_emulating);
         CHECK(instrs(s) == instrs(lazy_a));

         /* Serialize/deserialize preserves late_desc_lazy_twin and refuses the
          * binary when disable_late_desc_lazy_twins is set. */
         struct blob late_blob;
         blob_init(&late_blob);
         CHECK(s->vk.ops->serialize(&dev->vk, &s->vk, &late_blob));
         struct blob_reader reader;
         blob_reader_init(&reader, late_blob.data, late_blob.size);
         struct vk_shader *deser = NULL;
         CHECK(hk_device_shader_ops.deserialize(
                  &dev->vk, &reader, hk_shader_binary_version(chip),
                  &dev->vk.alloc, &deser) == VK_SUCCESS &&
               deser != NULL);
         struct hk_api_shader *d = container_of(deser, struct hk_api_shader, vk);
         CHECK(d->late_desc_lazy_twin && d->lazy_twin_ref != NULL);
         CHECK(d->border_source && d->min_lod_source);
         hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

         dev->disable_late_desc_lazy_twins = true;
         deser = NULL;
         blob_reader_init(&reader, late_blob.data, late_blob.size);
         CHECK(hk_device_shader_ops.deserialize(
                  &dev->vk, &reader, hk_shader_binary_version(chip),
                  &dev->vk.alloc, &deser) != VK_SUCCESS);
         blob_finish(&late_blob);

         /* Escape hatch forces eager compilation on late layouts. */
         struct hk_api_shader *eager_s = compile_compute_with_layouts(
            dev, build_sampled_2d_compute_shader(), 1, late_layouts);
         CHECK(!eager_s->late_desc_lazy_twin);
         CHECK(!eager_s->border_source && !eager_s->minmax_source &&
               !eager_s->min_lod_source && !eager_s->lod_bias_source);
         if (agx_chip_sampler_generation(chip) == AGX_SAMPLER_GENERATION_GEN5) {
            p_atomic_set(&pdev->border_emulation, 1);
            p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
            p_atomic_set(&pdev->lod_bias_emulation, HK_LOD_BIAS_EMU_ALL);
            struct hk_api_shader *all_fresh = compile_compute_with_layouts(
               dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
            CHECK(instrs(eager_s) == instrs(all_fresh));
            hk_api_shader_destroy(&dev->vk, &all_fresh->vk, &dev->vk.alloc);
            p_atomic_set(&pdev->border_emulation, 0);
            p_atomic_set(&pdev->min_lod_emulation_mask, 0);
            p_atomic_set(&pdev->lod_bias_emulation, 0);
         } else {
            p_atomic_set(&pdev->border_emulation, 1);
            p_atomic_set(&pdev->minmax_emulation, 1);
            p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
            struct hk_api_shader *all_fresh = compile_compute_with_layouts(
               dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
            /* Descriptor-scoped minmax stays lazy even when minmax_emulation=1. */
            CHECK(!all_fresh->minmax_emulating && all_fresh->minmax_source != NULL);
            struct hk_api_shader *all_with_minmax =
               hk_minmax_twin(dev, all_fresh);
            CHECK(all_with_minmax && all_with_minmax->minmax_emulating);
            CHECK(instrs(eager_s) == instrs(all_with_minmax));
            hk_api_shader_destroy(&dev->vk, &all_fresh->vk, &dev->vk.alloc);
            p_atomic_set(&pdev->border_emulation, 0);
            p_atomic_set(&pdev->minmax_emulation, 0);
            p_atomic_set(&pdev->min_lod_emulation_mask, 0);
         }
         hk_api_shader_destroy(&dev->vk, &eager_s->vk, &dev->vk.alloc);
         dev->disable_late_desc_lazy_twins = false;
      } else if (late_cases[i].is_late) {
         CHECK(!s->late_desc_lazy_twin);
         CHECK(!s->border_source && !s->min_lod_source);
         CHECK(!s->border_emulating && !s->min_lod_emulating);
         CHECK(instrs(s) == instrs(both_fresh));
         /* Eager binary must also deserialize while device flags are 0. */
         struct blob eager_blob;
         blob_init(&eager_blob);
         CHECK(s->vk.ops->serialize(&dev->vk, &s->vk, &eager_blob));
         struct blob_reader reader;
         blob_reader_init(&reader, eager_blob.data, eager_blob.size);
         struct vk_shader *deser = NULL;
         CHECK(hk_device_shader_ops.deserialize(
                  &dev->vk, &reader, hk_shader_binary_version(chip),
                  &dev->vk.alloc, &deser) == VK_SUCCESS &&
               deser != NULL);
         hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);
         blob_finish(&eager_blob);
      } else {
         CHECK(!s->late_desc_lazy_twin);
         CHECK(s->border_source && s->min_lod_source);
         CHECK(instrs(s) == instrs(lazy_a));
      }
      hk_api_shader_destroy(&dev->vk, &s->vk, &dev->vk.alloc);
      free(late_layout);
   }

   /* An UPDATE_AFTER_BIND storage buffer in another set does not force eager
    * emulation on a static sampled binding. */
   {
      struct hk_descriptor_set_layout *uab_ssbo =
         create_single_binding_layout(pdev, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      uab_ssbo->vk.flags =
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
      uab_ssbo->binding[0].flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
      uab_ssbo->has_update_after_bind = true;
      struct vk_descriptor_set_layout *two_sets[2] = {&samp_layout->vk,
                                                      &uab_ssbo->vk};
      struct hk_api_shader *s = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 2, two_sets);
      CHECK(s->border_source && s->min_lod_source);
      CHECK(instrs(s) == instrs(lazy_a));
      hk_api_shader_destroy(&dev->vk, &s->vk, &dev->vk.alloc);
      free(uab_ssbo);
   }

   blob_finish(&both_blob);
   hk_api_shader_destroy(&dev->vk, &lazy_b->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &lazy_a->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &both_fresh->vk, &dev->vk.alloc);
   free(samp_layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_g17p_lazy_sparse(bool soft_fault)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = AGX_CHIP_G17P;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.params.features = soft_fault ? DRM_ASAHI_FEATURE_SOFT_FAULTS : 0;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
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
   dev->vk.enabled_features.sparseResidencyBuffer = true;
   dev->vk.enabled_features.bufferDeviceAddress = true;
   dev->dev = pdev->dev;

   /* 1. Cache key differentiates sparse_bda_residency 0 -> 1 on G17P. */
   blake3_hash hash_unguarded, hash_guarded;
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, hash_unguarded);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, hash_guarded);
   CHECK(memcmp(hash_unguarded, hash_guarded, sizeof(blake3_hash)) != 0);

   /* 2. Physical BDA load alone does not defer on G17P (G17P has no
    * physical_sparse_map and does not run lower_physical_sparse_load). */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *bda_only =
      compile_compute(dev, build_bda_compute_shader());
   CHECK(bda_only->sparse_bda_source == NULL);
   CHECK(!bda_only->sparse_bda_guarded);
   hk_api_shader_destroy(&dev->vk, &bda_only->vk, &dev->vk.alloc);

   /* 3. Descriptor-set SSBO store + BDA load: defers only when soft faults
    * leave unbound sparse buffer pages unmapped. When deferred, its lazy twin
    * must match a fresh eager guarded compile (no physical_sparse_map read on
    * the BDA load) and both unguarded & guarded binaries must round-trip
    * through serialize/deserialize. */
   struct hk_descriptor_set_layout *ssbo_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   ssbo_layout->binding[0].stride = 16;
   struct vk_descriptor_set_layout *ssbo_layouts[1] = {&ssbo_layout->vk};

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *ssbo_unguarded = compile_compute_with_layouts(
      dev, build_bda_and_desc_ssbo_compute_shader(hk_ssbo_addr_has_map(pdev->dev.chip) ? 5 : 4), 1, ssbo_layouts);
   if (soft_fault) {
      CHECK(ssbo_unguarded->sparse_bda_source != NULL);
      CHECK(!ssbo_unguarded->sparse_bda_guarded);

      struct blob unguarded_blob;
      blob_init(&unguarded_blob);
      CHECK(ssbo_unguarded->vk.ops->serialize(&dev->vk, &ssbo_unguarded->vk,
                                              &unguarded_blob));
      CHECK(!unguarded_blob.out_of_memory);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *ssbo_twin =
         hk_sparse_bda_twin(dev, ssbo_unguarded);
      CHECK(ssbo_twin != NULL && ssbo_twin->sparse_bda_guarded);
      CHECK(ssbo_twin->sparse_bda_source == NULL);

      struct hk_api_shader *ssbo_fresh = compile_compute_with_layouts(
         dev, build_bda_and_desc_ssbo_compute_shader(hk_ssbo_addr_has_map(pdev->dev.chip) ? 5 : 4), 1, ssbo_layouts);
      CHECK(ssbo_fresh->sparse_bda_guarded);
      CHECK(ssbo_fresh->sparse_bda_source == NULL);
      CHECK(instrs(ssbo_twin) > instrs(ssbo_unguarded));
      CHECK(instrs(ssbo_twin) == instrs(ssbo_fresh));
      CHECK(hk_only_variant(ssbo_twin)->b.info.stats.code_size ==
            hk_only_variant(ssbo_fresh)->b.info.stats.code_size);

      struct blob guarded_blob;
      blob_init(&guarded_blob);
      CHECK(ssbo_fresh->vk.ops->serialize(&dev->vk, &ssbo_fresh->vk,
                                          &guarded_blob));
      CHECK(!guarded_blob.out_of_memory);

      /* Guarded binary must be refused while sparse_bda_residency == 0,
       * unguarded binary must succeed, and guarded must succeed once == 1. */
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct blob_reader reader;
      struct vk_shader *deser = NULL;
      blob_reader_init(&reader, guarded_blob.data, guarded_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(AGX_CHIP_G17P),
               &dev->vk.alloc, &deser) ==
               VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT &&
            deser == NULL);

      blob_reader_init(&reader, unguarded_blob.data, unguarded_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(AGX_CHIP_G17P),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *deser_unguarded =
         container_of(deser, struct hk_api_shader, vk);
      CHECK(deser_unguarded->sparse_bda_source != NULL &&
            !deser_unguarded->sparse_bda_guarded);
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      deser = NULL;
      blob_reader_init(&reader, guarded_blob.data, guarded_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(AGX_CHIP_G17P),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *deser_guarded =
         container_of(deser, struct hk_api_shader, vk);
      CHECK(deser_guarded->sparse_bda_guarded &&
            deser_guarded->sparse_bda_source == NULL);
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      blob_finish(&guarded_blob);
      blob_finish(&unguarded_blob);
      hk_api_shader_destroy(&dev->vk, &ssbo_fresh->vk, &dev->vk.alloc);
   } else {
      CHECK(ssbo_unguarded->sparse_bda_source == NULL);
      CHECK(!ssbo_unguarded->sparse_bda_guarded);
   }
   hk_api_shader_destroy(&dev->vk, &ssbo_unguarded->vk, &dev->vk.alloc);

   /* 4. minLod + sparse texel buffer composition on G17P: minLod twin while
    * sparse_bda_residency == 0 keeps sparse texel checks deferred until
    * sparse_bda_residency flips to 1. */
   instance->drirc.misc.image_view_min_lod = true;
   dev->vk.enabled_features.minLod = true;
   struct hk_descriptor_set_layout *img_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
   struct hk_descriptor_set_layout *tb_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER);
   struct vk_descriptor_set_layout *both_layouts[2] = {&img_layout->vk,
                                                       &tb_layout->vk};

   const uint32_t min_lod_2d_int =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_INT);
   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *both_fresh = compile_compute_with_layouts(
      dev, build_min_lod_texel_compute_shader(), 2, both_layouts);
   CHECK(both_fresh->min_lod_emulating && both_fresh->sparse_bda_guarded);

   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *lazy = compile_compute_with_layouts(
      dev, build_min_lod_texel_compute_shader(), 2, both_layouts);
   CHECK(lazy->min_lod_source != NULL && lazy->sparse_bda_source != NULL);

   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   struct hk_api_shader *min_lod_only = hk_min_lod_twin(dev, lazy);
   CHECK(min_lod_only && min_lod_only->min_lod_emulating);
   CHECK(!min_lod_only->sparse_bda_guarded &&
         min_lod_only->sparse_bda_source != NULL);
   CHECK(instrs(min_lod_only) < instrs(both_fresh));

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *upgraded = hk_sparse_bda_twin(dev, min_lod_only);
   CHECK(upgraded && upgraded->min_lod_emulating &&
         upgraded->sparse_bda_guarded);
   CHECK(instrs(upgraded) == instrs(both_fresh));

   /* 5. Verify hk_reserve_sparse_scratch does not underflow on G17P. */
   CHECK(dev->sparse_scratch_B == 0);
   CHECK(hk_reserve_sparse_scratch(dev, 65536) == VK_SUCCESS);
   CHECK(dev->sparse_scratch_B == 0);

   hk_api_shader_destroy(&dev->vk, &lazy->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &both_fresh->vk, &dev->vk.alloc);
   free(tb_layout);
   free(img_layout);
   free(ssbo_layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}


static void
check_classic_lazy_sparse(enum agx_chip chip, bool soft_fault)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.params.features = soft_fault ? DRM_ASAHI_FEATURE_SOFT_FAULTS : 0;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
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
   dev->vk.enabled_features.sparseResidencyBuffer = true;
   dev->vk.enabled_features.bufferDeviceAddress = true;
   dev->dev = pdev->dev;

   /* 1. Cache key differentiates sparse_bda_residency 0 -> 1 on G16G. */
   blake3_hash hash_unguarded, hash_guarded;
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, hash_unguarded);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, hash_guarded);
   CHECK(memcmp(hash_unguarded, hash_guarded, sizeof(blake3_hash)) != 0);

   /* 2. Physical BDA load alone does not defer on G16G (G16G has no
    * physical_sparse_map and does not run lower_physical_sparse_load). */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *bda_only =
      compile_compute(dev, build_bda_compute_shader());
   CHECK(bda_only->sparse_bda_source == NULL);
   CHECK(!bda_only->sparse_bda_guarded);
   hk_api_shader_destroy(&dev->vk, &bda_only->vk, &dev->vk.alloc);

   /* 3. Descriptor-set SSBO store + BDA load does not defer on G16G even when
    * DRM_ASAHI_FEATURE_SOFT_FAULTS is set (hk_sparse_buffer_unmapped stays
    * false on G16G and SSBO addresses keep the 4-component format). */
   struct hk_descriptor_set_layout *ssbo_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   ssbo_layout->binding[0].stride = 16;
   struct vk_descriptor_set_layout *ssbo_layouts[1] = {&ssbo_layout->vk};

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *ssbo_shader = compile_compute_with_layouts(
      dev, build_bda_and_desc_ssbo_compute_shader(hk_ssbo_addr_has_map(pdev->dev.chip) ? 5 : 4), 1, ssbo_layouts);
   CHECK(ssbo_shader->sparse_bda_source == NULL);
   CHECK(!ssbo_shader->sparse_bda_guarded);
   hk_api_shader_destroy(&dev->vk, &ssbo_shader->vk, &dev->vk.alloc);

   /* 4. Texel buffer shader defers sparse texel residency checks on G16G while
    * sparse_bda_residency == 0, upgrades cleanly via hk_sparse_bda_twin() to
    * match a fresh eager guarded compile, and round-trips both unguarded and
    * guarded binaries through HK_CLASSIC_SHADER_BINARY_VERSION. */
   struct hk_descriptor_set_layout *tb_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER);
   struct vk_descriptor_set_layout *tb_layouts[1] = {&tb_layout->vk};

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *texel_unguarded = compile_compute_with_layouts(
      dev, build_texel_buffer_compute_shader(), 1, tb_layouts);
   CHECK(texel_unguarded->sparse_bda_source != NULL);
   CHECK(!texel_unguarded->sparse_bda_guarded);

   struct blob unguarded_blob;
   blob_init(&unguarded_blob);
   CHECK(texel_unguarded->vk.ops->serialize(&dev->vk, &texel_unguarded->vk,
                                            &unguarded_blob));
   CHECK(!unguarded_blob.out_of_memory);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *texel_twin =
      hk_sparse_bda_twin(dev, texel_unguarded);
   CHECK(texel_twin != NULL && texel_twin->sparse_bda_guarded);
   CHECK(texel_twin->sparse_bda_source == NULL);

   struct hk_api_shader *texel_fresh = compile_compute_with_layouts(
      dev, build_texel_buffer_compute_shader(), 1, tb_layouts);
   CHECK(texel_fresh->sparse_bda_guarded);
   CHECK(texel_fresh->sparse_bda_source == NULL);
   CHECK(instrs(texel_twin) > instrs(texel_unguarded));
   CHECK(instrs(texel_twin) == instrs(texel_fresh));
   CHECK(hk_only_variant(texel_twin)->b.info.stats.code_size ==
         hk_only_variant(texel_fresh)->b.info.stats.code_size);

   struct blob guarded_blob;
   blob_init(&guarded_blob);
   CHECK(texel_fresh->vk.ops->serialize(&dev->vk, &texel_fresh->vk,
                                        &guarded_blob));
   CHECK(!guarded_blob.out_of_memory);

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct blob_reader reader;
   struct vk_shader *deser = NULL;
   blob_reader_init(&reader, guarded_blob.data, guarded_blob.size);
   CHECK(hk_device_shader_ops.deserialize(
            &dev->vk, &reader, hk_shader_binary_version(chip),
            &dev->vk.alloc, &deser) ==
            VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT &&
         deser == NULL);

   blob_reader_init(&reader, unguarded_blob.data, unguarded_blob.size);
   CHECK(hk_device_shader_ops.deserialize(
            &dev->vk, &reader, hk_shader_binary_version(chip),
            &dev->vk.alloc, &deser) == VK_SUCCESS &&
         deser != NULL);
   struct hk_api_shader *deser_unguarded =
      container_of(deser, struct hk_api_shader, vk);
   CHECK(deser_unguarded->sparse_bda_source != NULL &&
         !deser_unguarded->sparse_bda_guarded);
   hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   deser = NULL;
   blob_reader_init(&reader, guarded_blob.data, guarded_blob.size);
   CHECK(hk_device_shader_ops.deserialize(
            &dev->vk, &reader, hk_shader_binary_version(chip),
            &dev->vk.alloc, &deser) == VK_SUCCESS &&
         deser != NULL);
   struct hk_api_shader *deser_guarded =
      container_of(deser, struct hk_api_shader, vk);
   CHECK(deser_guarded->sparse_bda_guarded &&
         deser_guarded->sparse_bda_source == NULL);
   hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

   blob_finish(&guarded_blob);
   blob_finish(&unguarded_blob);
   hk_api_shader_destroy(&dev->vk, &texel_fresh->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &texel_unguarded->vk, &dev->vk.alloc);

   /* 5. minLod + sparse texel buffer composition on G16G: minLod twin while
    * sparse_bda_residency == 0 keeps sparse texel checks deferred until
    * sparse_bda_residency flips to 1. */
   instance->drirc.misc.image_view_min_lod = true;
   dev->vk.enabled_features.minLod = true;
   struct hk_descriptor_set_layout *img_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
   struct vk_descriptor_set_layout *both_layouts[2] = {&img_layout->vk,
                                                       &tb_layout->vk};

   const uint32_t min_lod_2d_int =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_INT);
   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *both_fresh = compile_compute_with_layouts(
      dev, build_min_lod_texel_compute_shader(), 2, both_layouts);
   CHECK(both_fresh->min_lod_emulating && both_fresh->sparse_bda_guarded);

   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *lazy = compile_compute_with_layouts(
      dev, build_min_lod_texel_compute_shader(), 2, both_layouts);
   CHECK(lazy->min_lod_source != NULL && lazy->sparse_bda_source != NULL);

   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   struct hk_api_shader *min_lod_only = hk_min_lod_twin(dev, lazy);
   CHECK(min_lod_only && min_lod_only->min_lod_emulating);
   CHECK(!min_lod_only->sparse_bda_guarded &&
         min_lod_only->sparse_bda_source != NULL);
   CHECK(instrs(min_lod_only) < instrs(both_fresh));

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *upgraded = hk_sparse_bda_twin(dev, min_lod_only);
   CHECK(upgraded && upgraded->min_lod_emulating &&
         upgraded->sparse_bda_guarded);
   CHECK(instrs(upgraded) > instrs(min_lod_only));
   if (agx_chip_native_preamble(chip))
      CHECK(instrs(upgraded) == instrs(both_fresh));
   else
      CHECK(instrs(upgraded) + 1 >= instrs(both_fresh) &&
            instrs(upgraded) <= instrs(both_fresh) + 1);

   /* Reverse upgrade order (sparse first, then minLod) produces the same
    * guarded + minLod twin. */
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *lazy_rev = compile_compute_with_layouts(
      dev, build_min_lod_texel_compute_shader(), 2, both_layouts);
   CHECK(lazy_rev->min_lod_source != NULL && lazy_rev->sparse_bda_source != NULL);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *sparse_only = hk_sparse_bda_twin(dev, lazy_rev);
   CHECK(sparse_only && sparse_only->sparse_bda_guarded &&
         !sparse_only->min_lod_emulating && sparse_only->min_lod_source != NULL);

   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   struct hk_api_shader *upgraded_rev = hk_min_lod_twin(dev, sparse_only);
   CHECK(upgraded_rev && upgraded_rev->min_lod_emulating &&
         upgraded_rev->sparse_bda_guarded);
   CHECK(instrs(upgraded_rev) == instrs(upgraded));
   hk_api_shader_destroy(&dev->vk, &lazy_rev->vk, &dev->vk.alloc);

   /* 5b. minmax + sparse texel buffer composition on non-native-minmax chips:
    * both upgrade orders (minmax->sparse and sparse->minmax) must preserve
    * both MIN/MAX lowering and sparse residency guards. */
   if (!agx_chip_g17_m5(chip) && chip != AGX_CHIP_G18G) {
      struct hk_descriptor_set_layout *cs_layout = create_single_binding_layout(
         pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
      struct vk_descriptor_set_layout *mm_layouts[2] = {&cs_layout->vk,
                                                        &tb_layout->vk};

      p_atomic_set(&pdev->min_lod_emulation_mask, 0);
      p_atomic_set(&pdev->minmax_emulation, 1);
      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *mm_both_base = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, mm_layouts);
      /* Fresh compile keeps minmax lazy even when minmax_emulation=1. */
      CHECK(!mm_both_base->minmax_emulating && mm_both_base->minmax_source != NULL &&
            mm_both_base->sparse_bda_guarded);
      struct hk_api_shader *mm_both_fresh = hk_minmax_twin(dev, mm_both_base);
      CHECK(mm_both_fresh && mm_both_fresh->minmax_emulating &&
            mm_both_fresh->sparse_bda_guarded);

      p_atomic_set(&pdev->minmax_emulation, 0);
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct hk_api_shader *mm_lazy = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, mm_layouts);
      CHECK(mm_lazy->minmax_source != NULL && mm_lazy->sparse_bda_source != NULL &&
            !mm_lazy->minmax_emulating && !mm_lazy->sparse_bda_guarded);

      /* Order A: minmax twin first, then sparse-BDA twin. */
      p_atomic_set(&pdev->minmax_emulation, 1);
      struct hk_api_shader *mm_only = hk_minmax_twin(dev, mm_lazy);
      CHECK(mm_only && mm_only->minmax_emulating && !mm_only->sparse_bda_guarded &&
            mm_only->sparse_bda_source != NULL &&
            mm_only->sparse_bda_deferred_minmax);
      CHECK(instrs(mm_only) < instrs(mm_both_fresh));

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *mm_upgraded = hk_sparse_bda_twin(dev, mm_only);
      CHECK(mm_upgraded && mm_upgraded->minmax_emulating &&
            mm_upgraded->sparse_bda_guarded && mm_upgraded->minmax_source == NULL);
      CHECK(instrs(mm_upgraded) > instrs(mm_only));
      CHECK(instrs(mm_upgraded) >= instrs(mm_both_fresh));

      /* Order B: sparse-BDA twin first (with minmax=0), then minmax twin. */
      p_atomic_set(&pdev->minmax_emulation, 0);
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct hk_api_shader *mm_lazy_rev = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, mm_layouts);
      CHECK(mm_lazy_rev->minmax_source != NULL &&
            mm_lazy_rev->sparse_bda_source != NULL);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *mm_sparse_only = hk_sparse_bda_twin(dev, mm_lazy_rev);
      CHECK(mm_sparse_only && mm_sparse_only->sparse_bda_guarded &&
            !mm_sparse_only->minmax_emulating &&
            mm_sparse_only->minmax_source != NULL);

      p_atomic_set(&pdev->minmax_emulation, 1);
      struct hk_api_shader *mm_upgraded_rev = hk_minmax_twin(dev, mm_sparse_only);
      CHECK(mm_upgraded_rev && mm_upgraded_rev->minmax_emulating &&
            mm_upgraded_rev->sparse_bda_guarded);
      CHECK(instrs(mm_upgraded_rev) > instrs(mm_sparse_only));
      CHECK(instrs(mm_upgraded_rev) >= instrs(mm_both_fresh));
      CHECK(instrs(mm_upgraded_rev) == instrs(mm_upgraded));

      p_atomic_set(&pdev->minmax_emulation, 0);
      hk_api_shader_destroy(&dev->vk, &mm_lazy_rev->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &mm_lazy->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &mm_both_base->vk, &dev->vk.alloc);
      free(cs_layout);
   }

   /* 6. Verify hk_reserve_sparse_scratch does not underflow on G16G. */
   CHECK(dev->sparse_scratch_B == 0);
   CHECK(hk_reserve_sparse_scratch(dev, 65536) == VK_SUCCESS);
   CHECK(dev->sparse_scratch_B == 0);

   hk_api_shader_destroy(&dev->vk, &lazy->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &both_fresh->vk, &dev->vk.alloc);
   free(tb_layout);
   free(img_layout);
   free(ssbo_layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_g17p_lazy_border(void)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = AGX_CHIP_G17P;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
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
   dev->vk.enabled_features.customBorderColors = true;
   dev->dev = pdev->dev;

   struct hk_descriptor_set_layout *samp_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
   struct vk_descriptor_set_layout *samp_layouts[1] = {&samp_layout->vk};

   /* G17P border emulation must still defer cleanly with the alt clamp-to-1
    * branch inside the custom-border if, and hk_border_twin() must recover
    * the exact emulating shader once border_emulation transitions 0 -> 1. */
   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *eager = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   CHECK(eager->border_emulating && !eager->border_source);

   p_atomic_set(&pdev->border_emulation, 0);
   struct hk_api_shader *lazy = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   CHECK(!lazy->border_emulating && lazy->border_source != NULL);
   CHECK(instrs(lazy) < instrs(eager));

   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *twin = hk_border_twin(dev, lazy);
   CHECK(twin && twin->border_emulating && !twin->border_source);
   CHECK(instrs(twin) == instrs(eager));

   hk_api_shader_destroy(&dev->vk, &lazy->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &eager->vk, &dev->vk.alloc);
   free(samp_layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_native_lazy_border_late_layouts(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1, sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.customBorderColors = true;
   dev->vk.enabled_features.customBorderColorWithoutFormat = true;
   /* Enabling device-wide descriptorBuffer / update-after-bind must not
    * disable border-free twins for shaders whose layouts are static. */
   dev->vk.enabled_features.descriptorBuffer = true;
   dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind = true;
   dev->dev = pdev->dev;

   struct hk_descriptor_set_layout *samp_layout =
      create_single_binding_layout(pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
   struct vk_descriptor_set_layout *samp_layouts[1] = {&samp_layout->vk};

   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *eager = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   CHECK(eager->border_emulating && !eager->border_source);

   p_atomic_set(&pdev->border_emulation, 0);
   struct hk_api_shader *lazy = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   CHECK(lazy->border_source && !lazy->border_emulating);
   CHECK(instrs(eager) > instrs(lazy));

   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *twin = hk_border_twin(dev, lazy);
   CHECK(twin && twin->border_emulating && !twin->border_source);
   CHECK(instrs(twin) == instrs(eager));

   p_atomic_set(&pdev->border_emulation, 0);
   const bool chip_late_patchable =
      agx_chip_agx3_path(chip) ||
      agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX2;
   const struct {
      VkDescriptorSetLayoutCreateFlags set_flags;
      VkDescriptorBindingFlags binding_flags;
      bool is_late;
   } late_cases[] = {
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
       VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, true},
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
       VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT, true},
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0, true},
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR |
          VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
       0, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(late_cases); ++i) {
      struct hk_descriptor_set_layout *late_layout =
         create_single_binding_layout(pdev,
                                      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
      late_layout->vk.flags = late_cases[i].set_flags;
      late_layout->binding[0].flags = late_cases[i].binding_flags;
      late_layout->has_update_after_bind = late_cases[i].binding_flags != 0;
      struct vk_descriptor_set_layout *late_layouts[1] = {&late_layout->vk};

      struct hk_api_shader *s = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 1, late_layouts);
      if (late_cases[i].is_late && chip_late_patchable) {
         CHECK(s->late_desc_lazy_twin && s->lazy_twin_ref != NULL);
         CHECK(s->border_source && !s->border_emulating);
         CHECK(instrs(s) == instrs(lazy));

         /* Escape hatch forces eager border emulation on late layouts. */
         dev->disable_late_desc_lazy_twins = true;
         struct hk_api_shader *eager_s = compile_compute_with_layouts(
            dev, build_sampled_2d_compute_shader(), 1, late_layouts);
         CHECK(!eager_s->late_desc_lazy_twin);
         CHECK(!eager_s->border_source && !eager_s->border_emulating);
         CHECK(instrs(eager_s) == instrs(eager));
         hk_api_shader_destroy(&dev->vk, &eager_s->vk, &dev->vk.alloc);
         dev->disable_late_desc_lazy_twins = false;
      } else if (late_cases[i].is_late) {
         CHECK(!s->late_desc_lazy_twin);
         CHECK(!s->border_source && !s->border_emulating);
         CHECK(instrs(s) == instrs(eager));
      } else {
         CHECK(!s->late_desc_lazy_twin);
         CHECK(s->border_source && !s->border_emulating);
         CHECK(instrs(s) == instrs(lazy));
      }
      hk_api_shader_destroy(&dev->vk, &s->vk, &dev->vk.alloc);
      free(late_layout);
   }

   /* Unrelated UPDATE_AFTER_BIND storage buffer does not disable lazy twins. */
   {
      struct hk_descriptor_set_layout *uab_ssbo =
         create_single_binding_layout(pdev, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      uab_ssbo->vk.flags =
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
      uab_ssbo->binding[0].flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
      uab_ssbo->has_update_after_bind = true;
      struct vk_descriptor_set_layout *two_sets[2] = {&samp_layout->vk,
                                                      &uab_ssbo->vk};
      struct hk_api_shader *s = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 2, two_sets);
      CHECK(s->border_source && !s->border_emulating);
      CHECK(instrs(s) == instrs(lazy));
      hk_api_shader_destroy(&dev->vk, &s->vk, &dev->vk.alloc);
      free(uab_ssbo);
   }

   hk_api_shader_destroy(&dev->vk, &lazy->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &eager->vk, &dev->vk.alloc);
   free(samp_layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_g17s_residency(void)
{
   check_chip(AGX_CHIP_G17S);
}

static void
check_g17g_residency(void)
{
   check_chip(AGX_CHIP_G17G);
}

static void
check_g17p_residency(void)
{
   check_g17p_lazy_sparse(true);
   check_g17p_lazy_sparse(false);
}

static void
check_classic_sparse_residency(void)
{
   check_classic_lazy_sparse(AGX_CHIP_G15G, true);
   check_classic_lazy_sparse(AGX_CHIP_G15G, false);
   check_classic_lazy_sparse(AGX_CHIP_G15S, true);
   check_classic_lazy_sparse(AGX_CHIP_G15S, false);
   check_classic_lazy_sparse(AGX_CHIP_G15C, true);
   check_classic_lazy_sparse(AGX_CHIP_G15C, false);
   check_classic_lazy_sparse(AGX_CHIP_G16G, true);
   check_classic_lazy_sparse(AGX_CHIP_G16G, false);
   check_classic_lazy_sparse(AGX_CHIP_G18G, false);
}

static void
check_border_emulation(void)
{
   check_g17p_lazy_border();
   check_agx2_lazy_border_min_lod(AGX_CHIP_G13G);
   check_agx2_lazy_border_min_lod(AGX_CHIP_G14G);
   check_agx2_lazy_border_min_lod(AGX_CHIP_G17P);
   check_agx2_lazy_border_min_lod(AGX_CHIP_G18G);
}

int
main(int argc, char **argv)
{
   static const struct {
      const char *name;
      void (*run)(void);
   } groups[] = {
      {"g17s", check_g17s_residency},
      {"g17g", check_g17g_residency},
      {"g17p", check_g17p_residency},
      {"classic", check_classic_sparse_residency},
      {"border", check_border_emulation},
   };

   /* Meson schedules the groups separately. A direct run still checks all. */
   bool ran = false;
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < ARRAY_SIZE(groups); ++i) {
      if (argc == 1 || (argc == 2 && !strcmp(argv[1], groups[i].name))) {
         groups[i].run();
         printf("PASS %s\n", groups[i].name);
         ran = true;
      }
   }
   glsl_type_singleton_decref();

   if (!ran) {
      fprintf(stderr, "Usage: %s [g17s|g17g|g17p|classic|border]\n", argv[0]);
      return EXIT_FAILURE;
   }

   return EXIT_SUCCESS;
}
