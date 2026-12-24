/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression tests for #2665: direct geometry-shader draw count-buffer,
 * dynamic index-buffer, raster vertex-count, and VS output-buffer 32-bit
 * overflow guards.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../hk_cmd_draw.c"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct gs_overflow_fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_api_shader *vs;
   struct hk_api_shader *gs;
   struct hk_api_shader *fs;
   struct hk_cmd_bo main_bo;
   uint8_t *main_mem;
};

static void
fixture_init(struct gs_overflow_fixture *f)
{
   memset(f, 0, sizeof(*f));
   f->main_mem = calloc(1, 256 * 1024);
   f->vs = calloc(1, sizeof(struct hk_api_shader) + 4 * sizeof(struct hk_shader));
   f->gs = calloc(1, sizeof(struct hk_api_shader) + 8 * sizeof(struct hk_shader));
   f->fs = calloc(1, sizeof(struct hk_api_shader) + 4 * sizeof(struct hk_shader));
   CHECK(f->main_mem && f->vs && f->gs && f->fs);

   f->pdev.dev.chip = AGX_CHIP_G14G;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G14G;

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();

   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   f->cmd.vk.dynamic_graphics_state.ms.rasterization_samples =
      VK_SAMPLE_COUNT_1_BIT;
   f->cmd.vk.dynamic_graphics_state.ia.primitive_topology =
      VK_PRIMITIVE_TOPOLOGY_POINT_LIST;

   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.control_streams);

   f->main_bo.map = f->main_mem;
   f->main_bo.addr = 0x10000000ULL;
   f->main_bo.size = 256 * 1024;
   list_addtail(&f->main_bo.link, &f->cmd.uploader.main.bos);

   f->cmd.uploader.main.current_bo = &f->main_bo;
   f->cmd.uploader.main.map = f->main_mem;
   f->cmd.uploader.main.base = f->main_bo.addr;
   f->cmd.uploader.main.offset = 0;
   f->cmd.uploader.main.capacity = f->main_bo.size;

   f->vs->vk.stage = MESA_SHADER_VERTEX;
   f->gs->vk.stage = MESA_SHADER_GEOMETRY;
   f->fs->vk.stage = MESA_SHADER_FRAGMENT;
   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = f->vs;
   f->cmd.state.gfx.shaders[MESA_SHADER_GEOMETRY] = f->gs;
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = f->fs;
}

static void
fixture_fini(struct gs_overflow_fixture *f)
{
   free(f->fs);
   free(f->gs);
   free(f->vs);
   free(f->main_mem);
}

static void
test_direct_gs_draw_sizes_helper(void)
{
   uint32_t count_B = 0xdeadbeefu, index_B = 0xdeadbeefu;

   /* Zero primitives/instances always fit with 0 bytes. */
   CHECK(hk_direct_gs_draw_sizes(POLY_GS_SHAPE_DYNAMIC_INDEXED, 4, 0,
                                 0x20000008u, true, 8, &count_B, &index_B));
   CHECK(count_B == 0 && index_B == 0);
   CHECK(hk_direct_gs_draw_sizes(POLY_GS_SHAPE_DYNAMIC_INDEXED, 4, 0x20000008u,
                                 0, true, 8, &count_B, &index_B));
   CHECK(count_B == 0 && index_B == 0);
   CHECK(hk_direct_gs_draw_sizes(POLY_GS_SHAPE_STATIC_PER_INSTANCE, 4,
                                 0x40000001u, 0, false, 0, &count_B, &index_B));
   CHECK(count_B == 0 && index_B == 0);

   /* Exact issue #2665 example: 0x20000008 points * 8-byte stride wraps to 64 B;
    * 2^29 points * 8-byte stride wraps to 0 B. Both must be rejected. */
   count_B = index_B = 0xdeadbeefu;
   CHECK(!hk_direct_gs_draw_sizes(POLY_GS_SHAPE_STATIC_PER_PRIM, 1,
                                  0x20000008u, 1, true, 8, &count_B, &index_B));
   CHECK(count_B == 0xdeadbeefu && index_B == 0xdeadbeefu);
   CHECK(!hk_direct_gs_draw_sizes(POLY_GS_SHAPE_STATIC_PER_PRIM, 1,
                                  1u << 29, 1, true, 8, &count_B, &index_B));
   /* 2^29 - 1 fits exactly at 0xfffffff8 bytes. */
   CHECK(hk_direct_gs_draw_sizes(POLY_GS_SHAPE_STATIC_PER_PRIM, 1,
                                 (1u << 29) - 1u, 1, true, 8, &count_B,
                                 &index_B));
   CHECK(count_B == (((1u << 29) - 1u) * 8u) && index_B == 0);

   /* input_primitives = prim_per_instance * instance_count wrapping 32 bits. */
   CHECK(!hk_direct_gs_draw_sizes(POLY_GS_SHAPE_STATIC_PER_PRIM, 1,
                                  1u << 16, 1u << 16, false, 0, &count_B,
                                  &index_B));
   CHECK(!hk_direct_gs_draw_sizes(POLY_GS_SHAPE_STATIC_INDEXED, 3,
                                  UINT32_MAX, UINT32_MAX, false, 0, &count_B,
                                  &index_B));

   /* DYNAMIC_INDEXED: max_indices * input_primitives * 4 wrapping 32 bits. */
   CHECK(!hk_direct_gs_draw_sizes(POLY_GS_SHAPE_DYNAMIC_INDEXED, 4,
                                  1u << 28, 1, false, 0, &count_B, &index_B));
   CHECK(!hk_direct_gs_draw_sizes(POLY_GS_SHAPE_DYNAMIC_INDEXED, 4,
                                  (1u << 28) + 1u, 1, false, 0, &count_B,
                                  &index_B));
   CHECK(!hk_direct_gs_draw_sizes(POLY_GS_SHAPE_DYNAMIC_INDEXED, 1024,
                                  1u << 22, 1, false, 0, &count_B, &index_B));
   CHECK(hk_direct_gs_draw_sizes(POLY_GS_SHAPE_DYNAMIC_INDEXED, 4,
                                 (1u << 28) - 1u, 1, false, 0, &count_B,
                                 &index_B));
   CHECK(count_B == 0 && index_B == (((1u << 28) - 1u) * 16u));

   /* STATIC_PER_INSTANCE: max_indices * prim_per_instance wrapping 32 bits. */
   CHECK(!hk_direct_gs_draw_sizes(POLY_GS_SHAPE_STATIC_PER_INSTANCE, 4,
                                  1u << 30, 1, false, 0, &count_B, &index_B));
   CHECK(hk_direct_gs_draw_sizes(POLY_GS_SHAPE_STATIC_PER_INSTANCE, 4,
                                 (1u << 30) - 1u, 1, false, 0, &count_B,
                                 &index_B));
   CHECK(count_B == 0 && index_B == 0);
}

static void
test_direct_vs_output_size_helper(void)
{
   uint32_t size_B = 0xdeadbeefu;

   CHECK(hk_direct_vs_output_size_B(0x20000008u, 1, 0, &size_B) && size_B == 0);
   CHECK(hk_direct_vs_output_size_B(0, 0x20000008u, BITFIELD64_BIT(0), &size_B) &&
         size_B == 0);
   CHECK(hk_direct_vs_output_size_B(0x20000008u, 0, BITFIELD64_BIT(0), &size_B) &&
         size_B == 0);

   /* 1 output = 16 B/vert: 2^28 - 1 fits; 2^28 wraps to 0; 0x20000008 wraps to 128 B. */
   CHECK(hk_direct_vs_output_size_B((1u << 28) - 1u, 1, BITFIELD64_BIT(0),
                                    &size_B) &&
         size_B == (((1u << 28) - 1u) * 16u));
   size_B = 0xdeadbeefu;
   CHECK(!hk_direct_vs_output_size_B(1u << 28, 1, BITFIELD64_BIT(0), &size_B));
   CHECK(size_B == 0xdeadbeefu);
   CHECK(!hk_direct_vs_output_size_B(0x20000008u, 1, BITFIELD64_BIT(0), &size_B));
   CHECK(!hk_direct_vs_output_size_B(1u << 16, 1u << 16, BITFIELD64_BIT(0),
                                     &size_B));
}

static void
test_upload_geometry_params_overflow(void)
{
   /* 1. Count buffer byte wrap (0x20000008 * 8 wraps to 64 B without guard). */
   {
      struct gs_overflow_fixture f;
      fixture_init(&f);
      struct hk_shader *count = hk_count_gs_variant(f.gs);
      count->info.gs.prefix_sum = true;
      count->info.gs.count_words = 2;
      count->info.gs.shape = POLY_GS_SHAPE_STATIC_PER_PRIM;
      count->info.gs.max_indices = 1;

      struct agx_draw draw = { .b.count = { 0x20000008u, 1u } };
      uint64_t gpu = hk_upload_geometry_params(&f.cmd, draw);
      CHECK(gpu == 0);
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      CHECK(f.cmd.uploader.main.offset == 0);
      fixture_fini(&f);
   }

   /* 2. Count buffer byte wrap to exact 0 (2^29 * 8 == 2^32 == 0 in 32-bit). */
   {
      struct gs_overflow_fixture f;
      fixture_init(&f);
      struct hk_shader *count = hk_count_gs_variant(f.gs);
      count->info.gs.prefix_sum = true;
      count->info.gs.count_words = 2;
      count->info.gs.shape = POLY_GS_SHAPE_STATIC_PER_PRIM;
      count->info.gs.max_indices = 1;

      struct agx_draw draw = { .b.count = { 1u << 29, 1u } };
      uint64_t gpu = hk_upload_geometry_params(&f.cmd, draw);
      CHECK(gpu == 0);
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      CHECK(f.cmd.uploader.main.offset == 0);
      fixture_fini(&f);
   }

   /* 3. DYNAMIC_INDEXED output index buffer byte wrap (geom_index_count * 4). */
   {
      struct gs_overflow_fixture f;
      fixture_init(&f);
      struct hk_shader *count = hk_count_gs_variant(f.gs);
      count->info.gs.prefix_sum = false;
      count->info.gs.count_words = 1;
      count->info.gs.shape = POLY_GS_SHAPE_DYNAMIC_INDEXED;
      count->info.gs.max_indices = 4;

      struct agx_draw draw = { .b.count = { (1u << 28) + 1u, 1u } };
      uint64_t gpu = hk_upload_geometry_params(&f.cmd, draw);
      CHECK(gpu == 0);
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      /* Rejected before the 16-byte !prefix_sum count buffer allocation. */
      CHECK(f.cmd.uploader.main.offset == 0);
      fixture_fini(&f);
   }

   /* 4. Valid small direct GS draw still succeeds with exact sizes. */
   {
      struct gs_overflow_fixture f;
      fixture_init(&f);
      struct hk_shader *count = hk_count_gs_variant(f.gs);
      count->info.gs.prefix_sum = true;
      count->info.gs.count_words = 2;
      count->info.gs.shape = POLY_GS_SHAPE_DYNAMIC_INDEXED;
      count->info.gs.max_indices = 6;

      struct agx_draw draw = { .b.count = { 4u, 2u } };
      uint64_t gpu = hk_upload_geometry_params(&f.cmd, draw);
      CHECK(gpu != 0);
      CHECK(f.cmd.vk.record_result == VK_SUCCESS);
      CHECK(f.cmd.geom_index_count == 48u);
      CHECK(f.cmd.geom_instance_count == 1u);
      CHECK(f.cmd.geom_index_buffer != 0);
      const struct poly_geometry_params *p =
         (const struct poly_geometry_params *)(f.main_mem +
                                               (gpu - f.main_bo.addr));
      CHECK(p->input_primitives == 8u);
      CHECK(p->count_buffer_stride == 8u);
      CHECK(p->count_buffer != 0);
      CHECK(p->output_index_buffer == f.cmd.geom_index_buffer);
      fixture_fini(&f);
   }
}

static void
test_upload_vertex_params_overflow(void)
{
   /* Overflowing direct VS->GS output buffer drops the draw with OOM. */
   {
      struct gs_overflow_fixture f;
      fixture_init(&f);
      struct hk_shader *vs = hk_bound_sw_vs(&f.cmd.state.gfx);
      vs->b.info.outputs = BITFIELD64_BIT(0);

      struct agx_draw draw = { .b.count = { 0x20000008u, 1u } };
      uint64_t gpu = hk_upload_vertex_params(&f.cmd, draw);
      CHECK(gpu == 0);
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      CHECK(f.cmd.uploader.main.offset == 0);
      fixture_fini(&f);
   }

   /* Valid small direct VS->GS draw succeeds. */
   {
      struct gs_overflow_fixture f;
      fixture_init(&f);
      struct hk_shader *vs = hk_bound_sw_vs(&f.cmd.state.gfx);
      vs->b.info.outputs = BITFIELD64_BIT(0);

      struct agx_draw draw = { .b.count = { 4u, 2u } };
      uint64_t gpu = hk_upload_vertex_params(&f.cmd, draw);
      CHECK(gpu != 0);
      CHECK(f.cmd.vk.record_result == VK_SUCCESS);
      fixture_fini(&f);
   }
}

int
main(void)
{
   test_direct_gs_draw_sizes_helper();
   test_direct_vs_output_size_helper();
   test_upload_geometry_params_overflow();
   test_upload_vertex_params_overflow();
   printf("PASS hk_gs_direct_overflow\n");
   return 0;
}
