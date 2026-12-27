/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression tests for #2742 and #2743: direct tessellated draw patch-buffer
 * layout 32-bit overflow guards and direct adjacency draw remap-count /
 * index-buffer 32-bit overflow guards.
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

static bool fail_slow_pool_alloc;
static unsigned slow_pool_alloc_calls;

struct agx_ptr __real_hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd,
                                              struct hk_uploader *uploader,
                                              uint32_t size, uint32_t alignment,
                                              enum hk_cmd_bo_type type);
struct agx_ptr __wrap_hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd,
                                              struct hk_uploader *uploader,
                                              uint32_t size, uint32_t alignment,
                                              enum hk_cmd_bo_type type);

struct agx_ptr
__wrap_hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd,
                               struct hk_uploader *uploader, uint32_t size,
                               uint32_t alignment, enum hk_cmd_bo_type type)
{
   slow_pool_alloc_calls++;
   if (fail_slow_pool_alloc) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return (struct agx_ptr){0};
   }
   return __real_hk_pool_alloc_from_slow(cmd, uploader, size, alignment, type);
}

struct direct_overflow_fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_api_shader *tcs;
   struct agx_va heap_va;
   struct agx_bo heap_bo;
   struct hk_cmd_bo main_bo;
   uint8_t *main_mem;
};

static void
fixture_init(struct direct_overflow_fixture *f, enum agx_chip chip)
{
   memset(f, 0, sizeof(*f));
   f->main_mem = calloc(1, 256 * 1024);
   f->tcs = calloc(1, sizeof(struct hk_api_shader) + 4 * sizeof(struct hk_shader));
   CHECK(f->main_mem && f->tcs);

   f->pdev.dev.chip = chip;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = chip;

   f->heap_va.addr = 0x20000000ULL;
   f->heap_bo.va = &f->heap_va;
   f->dev.heap_slots[0] = &f->heap_bo;
   f->dev.rodata.heap = 0x30000000ULL;

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();

   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.heap_slot = 0;
   f->cmd.heap_slot_assigned = true;
   f->cmd.uses_heap = true;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   f->cmd.vk.dynamic_graphics_state.ms.rasterization_samples =
      VK_SAMPLE_COUNT_1_BIT;
   f->cmd.vk.dynamic_graphics_state.ts.patch_control_points = 1;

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

   f->tcs->vk.stage = MESA_SHADER_TESS_CTRL;
   f->cmd.state.gfx.shaders[MESA_SHADER_TESS_CTRL] = f->tcs;
}

static void
fixture_fini(struct direct_overflow_fixture *f)
{
   free(f->tcs);
   free(f->main_mem);
}

static void
test_direct_tess_blob_layout_helper(void)
{
   struct hk_direct_tess_blob_layout layout;
   memset(&layout, 0xaa, sizeof(layout));

   /* Zero input patch size must be rejected without mutating output. */
   CHECK(!hk_direct_tess_blob_layout(16, 1, 0, 4, 8, &layout));
   CHECK(layout.total_B == 0xaaaaaaaaU);

   /* Zero unrolled patches (incomplete patch or 0 instances) still needs the
    * 20-byte indirect draw record. */
   CHECK(hk_direct_tess_blob_layout(3, 2, 4, 4, 4222, &layout));
   CHECK(layout.in_patches == 0 && layout.unrolled_patches == 0);
   CHECK(layout.tcs_out_offs == 0 && layout.patch_coord_offs == 0 &&
         layout.count_offs == 0 && layout.draw_offs == 0 &&
         layout.total_B == HK_TESS_OUT_DRAW_STRIDE_B);

   CHECK(hk_direct_tess_blob_layout(254400, 0, 1, 32, 4222, &layout));
   CHECK(layout.in_patches == 254400 && layout.unrolled_patches == 0 &&
         layout.total_B == HK_TESS_OUT_DRAW_STRIDE_B);

   /* Issue #2742 example 1: max-size TCS (stride 4222 words = 16,888 B/patch,
    * total 16,896 B/patch) with 254,400 patches needs ~4.3 GB -> wraps 32-bit
    * alloc without guard. Max fitting count is (UINT32_MAX - 20) / 16896. */
   const uint32_t max_tcs_patches =
      (UINT32_MAX - HK_TESS_OUT_DRAW_STRIDE_B) / (4222u * 4u + 8u);
   CHECK(max_tcs_patches == 254200u);
   CHECK(hk_direct_tess_blob_layout(max_tcs_patches, 1, 1, 32, 4222, &layout));
   CHECK(layout.unrolled_patches == max_tcs_patches);
   CHECK(layout.total_B ==
         max_tcs_patches * (4222u * 4u + 8u) + HK_TESS_OUT_DRAW_STRIDE_B);
   memset(&layout, 0xbb, sizeof(layout));
   CHECK(!hk_direct_tess_blob_layout(max_tcs_patches + 1u, 1, 1, 32, 4222,
                                     &layout));
   CHECK(layout.total_B == 0xbbbbbbbbU);
   CHECK(!hk_direct_tess_blob_layout(254400u, 1, 1, 32, 4222, &layout));

   /* Issue #2742 example 2: 65536 patches * 65536 instances wraps
    * unrolled_patches to 0 in 32-bit. */
   CHECK(!hk_direct_tess_blob_layout(1u << 16, 1u << 16, 1, 4, 8, &layout));
   CHECK(!hk_direct_tess_blob_layout(UINT32_MAX, UINT32_MAX, 1, 1, 0, &layout));

   /* Tail + 20-byte draw record wrap boundary (per_patch_B == 8 when
    * tcs_stride_el == 0): 0x1ffffffd fits (0xfffffffc B); 0x1ffffffe wraps. */
   const uint32_t max_zero_stride = (UINT32_MAX - HK_TESS_OUT_DRAW_STRIDE_B) / 8u;
   CHECK(max_zero_stride == 0x1ffffffdu);
   CHECK(hk_direct_tess_blob_layout(max_zero_stride, 1, 1, 1, 0, &layout));
   CHECK(layout.total_B == 0xfffffffcu);
   CHECK(!hk_direct_tess_blob_layout(max_zero_stride + 1u, 1, 1, 1, 0, &layout));

   /* Extreme tcs_stride_el must not overflow 64-bit per_patch_B. */
   CHECK(!hk_direct_tess_blob_layout(1, 1, 1, 1, UINT32_MAX, &layout));

   /* Downstream grid_tcs (in_patches * output_patch_size) 32-bit overflow. */
   CHECK(!hk_direct_tess_blob_layout(1u << 27, 1, 1, 32, 0, &layout));
}

static void
test_upload_tess_params_overflow(void)
{
   /* 1. Issue #2742 example 1: max-size TCS + 254,400 patches -> OOM, 0 alloc. */
   {
      struct direct_overflow_fixture f;
      fixture_init(&f, AGX_CHIP_G15G);
      struct hk_shader *tcs = hk_only_variant(f.tcs);
      tcs->info.tess.tcs_output_stride = 4222u * 4u;
      tcs->info.tess.tcs_output_patch_size = 32;
      f.cmd.vk.dynamic_graphics_state.ts.patch_control_points = 1;

      struct poly_tess_params out = {0};
      struct agx_draw draw = { .b.count = { 254400u, 1u } };
      CHECK(!hk_upload_tess_params(&f.cmd, &out, draw));
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      CHECK(f.cmd.uploader.main.offset == 0);
      CHECK(f.cmd.state.gfx.tess.out_draws == 0);
      fixture_fini(&f);
   }

   /* 2. Issue #2742 example 2: 65536 * 65536 unrolled_patches wrap -> OOM. */
   {
      struct direct_overflow_fixture f;
      fixture_init(&f, AGX_CHIP_G15G);
      struct hk_shader *tcs = hk_only_variant(f.tcs);
      tcs->info.tess.tcs_output_stride = 32;
      tcs->info.tess.tcs_output_patch_size = 4;
      f.cmd.vk.dynamic_graphics_state.ts.patch_control_points = 1;

      struct poly_tess_params out = {0};
      struct agx_draw draw = { .b.count = { 1u << 16, 1u << 16 } };
      CHECK(!hk_upload_tess_params(&f.cmd, &out, draw));
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      CHECK(f.cmd.uploader.main.offset == 0);
      CHECK(f.cmd.state.gfx.tess.out_draws == 0);
      fixture_fini(&f);
   }

   /* 3. Pool allocation OOM on a valid-sized direct draw (>256 KiB main_bo)
    * must return false without publishing bogus zero-based GPU pointers. */
   {
      struct direct_overflow_fixture f;
      fixture_init(&f, AGX_CHIP_G15G);
      struct hk_shader *tcs = hk_only_variant(f.tcs);
      tcs->info.tess.tcs_output_stride = 4096;
      tcs->info.tess.tcs_output_patch_size = 4;
      f.cmd.vk.dynamic_graphics_state.ts.patch_control_points = 1;

      fail_slow_pool_alloc = true;
      slow_pool_alloc_calls = 0;
      struct poly_tess_params out = {0};
      struct agx_draw draw = { .b.count = { 128u, 1u } };
      CHECK(!hk_upload_tess_params(&f.cmd, &out, draw));
      fail_slow_pool_alloc = false;

      CHECK(slow_pool_alloc_calls == 1);
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      CHECK(f.cmd.state.gfx.tess.out_draws == 0);
      CHECK(out.tcs_buffer == 0 && out.out_draws == 0);
      fixture_fini(&f);
   }

   /* 4. Valid small direct tess draw populates exact offsets & pointers. */
   {
      struct direct_overflow_fixture f;
      fixture_init(&f, AGX_CHIP_G15G);
      struct hk_shader *tcs = hk_only_variant(f.tcs);
      tcs->info.tess.tcs_output_stride = 32; /* 8 words */
      tcs->info.tess.tcs_output_patch_size = 4;
      f.cmd.vk.dynamic_graphics_state.ts.patch_control_points = 3;

      struct poly_tess_params out = {0};
      struct agx_draw draw = { .b.count = { 9u, 2u } }; /* 3 * 2 = 6 patches */
      CHECK(hk_upload_tess_params(&f.cmd, &out, draw));
      CHECK(f.cmd.vk.record_result == VK_SUCCESS);
      CHECK(out.patches_per_instance == 3u);
      CHECK(out.nr_patches == 6u);
      CHECK(out.tcs_buffer == f.main_bo.addr);
      CHECK(out.coord_allocs == f.main_bo.addr + 192u);
      CHECK(out.counts == f.main_bo.addr + 216u);
      CHECK(out.out_draws == f.main_bo.addr + 240u);
      CHECK(f.cmd.state.gfx.tess.out_draws == out.out_draws);
      CHECK(f.cmd.uploader.main.offset == 260u);
      fixture_fini(&f);
   }

   /* 5. Incomplete patch direct draw (0 patches) allocates the 20-byte record. */
   {
      struct direct_overflow_fixture f;
      fixture_init(&f, AGX_CHIP_G15G);
      struct hk_shader *tcs = hk_only_variant(f.tcs);
      tcs->info.tess.tcs_output_stride = 32;
      tcs->info.tess.tcs_output_patch_size = 4;
      f.cmd.vk.dynamic_graphics_state.ts.patch_control_points = 4;

      struct poly_tess_params out = {0};
      struct agx_draw draw = { .b.count = { 3u, 2u } };
      CHECK(hk_upload_tess_params(&f.cmd, &out, draw));
      CHECK(f.cmd.vk.record_result == VK_SUCCESS);
      CHECK(out.patches_per_instance == 0u && out.nr_patches == 0u);
      CHECK(out.out_draws == f.main_bo.addr);
      CHECK(f.cmd.uploader.main.offset == HK_TESS_OUT_DRAW_STRIDE_B);
      fixture_fini(&f);
   }
}

static void
test_direct_adj_remap_helper(void)
{
   uint32_t count = 0xdeadbeefu, ib_B = 0xdeadbeefu;

   /* Small / under-minimum counts match libagx_remap_adj_count(). */
   CHECK(hk_direct_adj_remap(0, MESA_PRIM_LINE_STRIP_ADJACENCY, true, &count,
                             &ib_B) &&
         count == 0 && ib_B == 0);
   CHECK(hk_direct_adj_remap(3, MESA_PRIM_LINE_STRIP_ADJACENCY, true, &count,
                             &ib_B) &&
         count == 0 && ib_B == 0);
   CHECK(hk_direct_adj_remap(5, MESA_PRIM_LINE_STRIP_ADJACENCY, true, &count,
                             &ib_B) &&
         count == 4 && ib_B == 16);
   CHECK(hk_direct_adj_remap(10, MESA_PRIM_TRIANGLE_STRIP_ADJACENCY, true,
                             &count, &ib_B) &&
         count == 9 && ib_B == 36);

   /* LINES_ADJACENCY & TRIANGLES_ADJACENCY: count = v / 2.
    * AGX3 IB fits up to v = 0x7fffffff (count = 0x3fffffff, ib_B = 0xfffffffc);
    * v = 0x80000000 wraps ib_B to 0 on AGX3, fits non-AGX3. */
   const enum mesa_prim list_prims[2] = {
      MESA_PRIM_LINES_ADJACENCY,
      MESA_PRIM_TRIANGLES_ADJACENCY,
   };
   for (unsigned i = 0; i < 2; i++) {
      CHECK(hk_direct_adj_remap(0x7fffffffu, list_prims[i], true, &count,
                                &ib_B) &&
            count == 0x3fffffffu && ib_B == 0xfffffffcu);
      count = ib_B = 0xdeadbeefu;
      CHECK(!hk_direct_adj_remap(0x80000000u, list_prims[i], true, &count,
                                 &ib_B));
      CHECK(count == 0xdeadbeefu && ib_B == 0xdeadbeefu);
      CHECK(!hk_direct_adj_remap(0x80000004u, list_prims[i], true, &count,
                                 &ib_B));
      CHECK(hk_direct_adj_remap(0x80000000u, list_prims[i], false, &count,
                                &ib_B) &&
            count == 0x40000000u && ib_B == 0);
   }

   /* LINE_STRIP_ADJACENCY: count = 2 * (v - 3).
    * Issue #2743 example: v = 0x20000004 -> count = 0x40000002 -> 8 B wrap!
    * v = 0x80000003 wraps count itself to 0 in 32-bit (must fail both). */
   CHECK(hk_direct_adj_remap(0x20000002u, MESA_PRIM_LINE_STRIP_ADJACENCY, true,
                             &count, &ib_B) &&
         count == 0x3ffffffeu && ib_B == 0xfffffff8u);
   count = ib_B = 0xdeadbeefu;
   CHECK(!hk_direct_adj_remap(0x20000003u, MESA_PRIM_LINE_STRIP_ADJACENCY, true,
                              &count, &ib_B));
   CHECK(count == 0xdeadbeefu && ib_B == 0xdeadbeefu);
   CHECK(!hk_direct_adj_remap(0x20000004u, MESA_PRIM_LINE_STRIP_ADJACENCY, true,
                              &count, &ib_B));
   CHECK(hk_direct_adj_remap(0x80000002u, MESA_PRIM_LINE_STRIP_ADJACENCY, false,
                             &count, &ib_B) &&
         count == 0xfffffffeu && ib_B == 0);
   CHECK(!hk_direct_adj_remap(0x80000003u, MESA_PRIM_LINE_STRIP_ADJACENCY,
                              false, &count, &ib_B));
   CHECK(!hk_direct_adj_remap(0x80000004u, MESA_PRIM_LINE_STRIP_ADJACENCY,
                              false, &count, &ib_B));

   /* TRIANGLE_STRIP_ADJACENCY: count = 3 * ((v - 4) / 2).
    * AGX3 fits up to v = 0x2aaaaaaf (count = 0x3fffffff, ib_B = 0xfffffffc);
    * v = 0x2aaaaab0 -> count = 0x40000002 -> 8 B wrap on AGX3.
    * Non-AGX3 fits up to v = 0xaaaaaaaf (count = 0xffffffff);
    * v = 0xaaaaaab0 wraps count to 2 in 32-bit (must fail both). */
   CHECK(hk_direct_adj_remap(0x2aaaaaafu, MESA_PRIM_TRIANGLE_STRIP_ADJACENCY,
                             true, &count, &ib_B) &&
         count == 0x3fffffffu && ib_B == 0xfffffffcu);
   CHECK(!hk_direct_adj_remap(0x2aaaaab0u, MESA_PRIM_TRIANGLE_STRIP_ADJACENCY,
                              true, &count, &ib_B));
   CHECK(hk_direct_adj_remap(0xaaaaaaafu, MESA_PRIM_TRIANGLE_STRIP_ADJACENCY,
                             false, &count, &ib_B) &&
         count == 0xffffffffu && ib_B == 0);
   CHECK(!hk_direct_adj_remap(0xaaaaaab0u, MESA_PRIM_TRIANGLE_STRIP_ADJACENCY,
                              false, &count, &ib_B));
}

static void
test_lower_direct_adj_draw_overflow(void)
{
   /* 1. AGX3 issue #2743 examples: line strip adj 0x20000004 (8 B wrap) and
    * line list adj 0x80000000 (0 B wrap) must fail with OOM and 0 pool bytes. */
   const struct {
      enum mesa_prim prim;
      uint32_t verts;
   } agx3_overflows[] = {
      { MESA_PRIM_LINE_STRIP_ADJACENCY, 0x20000003u },
      { MESA_PRIM_LINE_STRIP_ADJACENCY, 0x20000004u },
      { MESA_PRIM_LINE_STRIP_ADJACENCY, 0x80000003u },
      { MESA_PRIM_LINES_ADJACENCY, 0x80000000u },
      { MESA_PRIM_TRIANGLES_ADJACENCY, 0x80000004u },
      { MESA_PRIM_TRIANGLE_STRIP_ADJACENCY, 0x2aaaaab0u },
      { MESA_PRIM_TRIANGLE_STRIP_ADJACENCY, 0xaaaaaab0u },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx3_overflows); i++) {
      struct direct_overflow_fixture f;
      fixture_init(&f, AGX_CHIP_G17P);
      struct agx_draw in = { .b.count = { agx3_overflows[i].verts, 1u } };
      struct agx_draw out = {0};
      CHECK(!hk_lower_direct_adj_draw(&f.cmd, in, agx3_overflows[i].prim, &out));
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      CHECK(f.cmd.uploader.main.offset == 0);
      fixture_fini(&f);
   }

   /* 2. AGX3 pool allocation OOM on a valid-sized IB (>256 KiB main_bo) must
    * drop the draw cleanly before dispatching libagx_write_adj_indices(). */
   {
      struct direct_overflow_fixture f;
      fixture_init(&f, AGX_CHIP_G17P);
      fail_slow_pool_alloc = true;
      slow_pool_alloc_calls = 0;
      struct agx_draw in = { .b.count = { 100000u, 1u } };
      struct agx_draw out = {0};
      CHECK(!hk_lower_direct_adj_draw(&f.cmd, in,
                                      MESA_PRIM_LINE_STRIP_ADJACENCY, &out));
      fail_slow_pool_alloc = false;

      CHECK(slow_pool_alloc_calls == 1);
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      fixture_fini(&f);
   }

   /* 3. AGX3 under-minimum count (0 remapped indices) succeeds with no IB. */
   {
      struct direct_overflow_fixture f;
      fixture_init(&f, AGX_CHIP_G17P);
      struct agx_draw in = { .b.count = { 3u, 2u } };
      struct agx_draw out = {0};
      CHECK(hk_lower_direct_adj_draw(&f.cmd, in, MESA_PRIM_LINE_STRIP_ADJACENCY,
                                     &out));
      CHECK(f.cmd.vk.record_result == VK_SUCCESS);
      CHECK(out.b.count[0] == 0u && out.b.count[1] == 2u);
      CHECK(f.cmd.uploader.main.offset == 0);
      fixture_fini(&f);
   }

   /* 4. Non-AGX3 (G14G) rejects 32-bit count wraps and passes valid counts. */
   {
      struct direct_overflow_fixture f;
      fixture_init(&f, AGX_CHIP_G14G);
      struct agx_draw in = { .b.count = { 0x80000003u, 1u } };
      struct agx_draw out = {0};
      CHECK(!hk_lower_direct_adj_draw(&f.cmd, in,
                                      MESA_PRIM_LINE_STRIP_ADJACENCY, &out));
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      fixture_fini(&f);
   }
   {
      struct direct_overflow_fixture f;
      fixture_init(&f, AGX_CHIP_G14G);
      struct agx_draw in = { .b.count = { 0xaaaaaab0u, 1u } };
      struct agx_draw out = {0};
      CHECK(!hk_lower_direct_adj_draw(
         &f.cmd, in, MESA_PRIM_TRIANGLE_STRIP_ADJACENCY, &out));
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      fixture_fini(&f);
   }
   {
      struct direct_overflow_fixture f;
      fixture_init(&f, AGX_CHIP_G14G);
      struct agx_draw in = { .b.count = { 10u, 3u } };
      struct agx_draw out = {0};
      CHECK(hk_lower_direct_adj_draw(
         &f.cmd, in, MESA_PRIM_TRIANGLE_STRIP_ADJACENCY, &out));
      CHECK(f.cmd.vk.record_result == VK_SUCCESS);
      CHECK(out.b.count[0] == 9u && out.b.count[1] == 3u);
      fixture_fini(&f);
   }
   /* 5. G15G (M3, AGX3 path) rejects IB overflow before allocating or dispatching. */
   {
      struct direct_overflow_fixture f;
      fixture_init(&f, AGX_CHIP_G15G);
      struct agx_draw in = { .b.count = { 0x20000004u, 1u } };
      struct agx_draw out = {0};
      CHECK(!hk_lower_direct_adj_draw(&f.cmd, in,
                                      MESA_PRIM_LINE_STRIP_ADJACENCY, &out));
      CHECK(f.cmd.vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      CHECK(f.cmd.uploader.main.offset == 0);
      fixture_fini(&f);
   }
}

int
main(void)
{
   test_direct_tess_blob_layout_helper();
   test_upload_tess_params_overflow();
   test_direct_adj_remap_helper();
   test_lower_direct_adj_draw_overflow();
   printf("PASS hk_tess_adj_direct_overflow\n");
   return 0;
}
