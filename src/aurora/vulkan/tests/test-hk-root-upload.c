/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for hk_cmd_buffer_upload_root() / hk_cmd_buffer_upload_compute_root():
 *   1. Cold device-constant tail fields are skipped when root_size <=
 *      offsetof(printf_buffer_address) and populated when root_size exceeds it.
 *   2. Root reuse succeeds when desc->uploaded_root_size >= root_size (both
 *      graphics and compute), preserving desc->uploaded_root_size and
 *      cmd->state.gfx.root_size, maintaining AGX_DBG_VERIFY shadow parity, and
 *      allocating fresh when root_size grows past desc->uploaded_root_size.
 *   3. Trimmed tail upload copies only dynamic_buffer_sizes[0..dynamic_buffer_end)
 *      (leaving unused slots untouched), copies g16_host_unif only when
 *      root_size > offsetof(g16_host_unif), and reuses cleanly without reading
 *      uninitialized dynamic_buffer_sizes[] tail bytes.
 *   4. Dirty range tracking marks only head_B when tail_B >= root_size and
 *      tail_head_end_B when root_size <= offsetof(g16_host_unif).
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_chip.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct root_upload_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cmd_bo root_bo;
   struct agx_va sampler_va;
   struct agx_bo sampler_bo;
   struct agx_va sparse_va;
   struct agx_bo sparse_bo;
   struct agx_va atomic_va;
   struct agx_bo atomic_bo;
   struct hk_api_shader *vs_api;
   struct hk_api_shader *fs_api;
   struct hk_shader cs_shader;
   uint8_t *root_mem;
};

static void
fixture_init(struct root_upload_fixture *f, uint8_t fill_byte)
{
   memset(f, 0, sizeof(*f));
   const size_t root_mem_size = 64 * 1024;
   f->root_mem = malloc(root_mem_size);
   f->vs_api = calloc(1, sizeof(struct hk_api_shader) +
                            (HK_VS_VARIANT_HW + 1) * sizeof(struct hk_shader));
   f->fs_api = calloc(1, sizeof(struct hk_api_shader) +
                            sizeof(struct hk_shader));
   CHECK(f->root_mem && f->vs_api && f->fs_api);
   memset(f->root_mem, fill_byte, root_mem_size);

   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->dev.vk.base.device = &f->dev.vk;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.debug = AGX_DBG_PERF;
   f->dev.dev.printf_buffer_address = UINT64_C(0x1111222233330000);
   f->dev.dev.main_heap_base = UINT64_C(0x4444555500000000);
   f->dev.dev.main_heap_size = UINT64_C(0x0000000100000000);

   f->sampler_va.addr = UINT64_C(0x2222333344440000);
   f->sampler_bo.va = &f->sampler_va;
   f->dev.samplers.table.bo = &f->sampler_bo;

   f->sparse_va.addr = UINT64_C(0x3333444455550000);
   f->sparse_bo.va = &f->sparse_va;
   f->dev.physical_sparse_map = &f->sparse_bo;

   f->atomic_va.addr = UINT64_C(0x5555666677770000);
   f->atomic_bo.va = &f->atomic_va;
   f->dev.shared_atomic64_locks = &f->atomic_bo;

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();

   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;

   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.streams.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);

   f->root_bo.map = f->root_mem;
   f->root_bo.addr = UINT64_C(0x800000000);
   f->root_bo.size = (uint32_t)root_mem_size;
   list_addtail(&f->root_bo.link, &f->cmd.uploader.root.bos);

   f->cmd.uploader.root.current_bo = &f->root_bo;
   f->cmd.uploader.root.map = f->root_mem;
   f->cmd.uploader.root.base = f->root_bo.addr;
   f->cmd.uploader.root.offset = 0;
   f->cmd.uploader.root.capacity = f->root_bo.size;
   f->cmd.uploader.root.cpu_cached = true;

   f->vs_api->vk.stage = MESA_SHADER_VERTEX;
   f->vs_api->variants[HK_VS_VARIANT_HW].compiled = true;
   f->fs_api->vk.stage = MESA_SHADER_FRAGMENT;
   f->fs_api->variants[0].compiled = true;
   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = f->vs_api;
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = f->fs_api;
}

static void
fixture_fini(struct root_upload_fixture *f)
{
   free(f->vs_api);
   free(f->fs_api);
   free(f->root_mem);
}

static void
set_gfx_root_size(struct root_upload_fixture *f, uint32_t size)
{
   f->vs_api->variants[HK_VS_VARIANT_HW].root_descriptor_size = size;
   f->fs_api->variants[0].root_descriptor_size = size;
}

static void
test_cold_tail_skip_and_head_dirty_range(void)
{
   struct root_upload_fixture f;
   fixture_init(&f, 0xaa);

   struct hk_descriptor_state *desc = &f.cmd.state.gfx.descriptors;
   const uint64_t sentinel = UINT64_C(0xdeadbeefcafebabe);
   desc->root.printf_buffer_address = sentinel;
   desc->root.sampler_heap_address = sentinel;
   desc->root.physical_sparse_map = sentinel;
   desc->root.physical_sparse_base = sentinel;
   desc->root.physical_sparse_size = sentinel;
   desc->root.shared_atomic64_locks = sentinel;
   desc->dynamic_buffer_end = 2;
   desc->generation = 1;

   /* root_size <= offsetof(set_dynamic_buffer_start) <= offsetof(printf_buffer_address)
    * with a large unused dynamic_buffers[2..63] gap. */
   const uint32_t small_size =
      (uint32_t)hk_root_descriptor_offset(set_dynamic_buffer_start);
   const uint32_t expected_head_B =
      (uint32_t)(hk_root_descriptor_offset(dynamic_buffers) +
                 desc->dynamic_buffer_end *
                    sizeof(desc->root.dynamic_buffers[0]));
   CHECK(expected_head_B < small_size);
   set_gfx_root_size(&f, small_size);

   const uint64_t gpu1 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu1 != 0);
   /* Cold tail writes were skipped. */
   CHECK(desc->root.printf_buffer_address == sentinel);
   CHECK(desc->root.sampler_heap_address == sentinel);
   CHECK(desc->root.physical_sparse_map == sentinel);
   CHECK(desc->root.physical_sparse_base == sentinel);
   CHECK(desc->root.physical_sparse_size == sentinel);
   CHECK(desc->root.shared_atomic64_locks == sentinel);
   /* Unused dynamic_buffers[2..63] hole in the uploaded buffer was untouched. */
   const uint8_t *up1 = desc->uploaded_root.cpu;
   for (size_t i = expected_head_B; i < small_size; ++i)
      CHECK(up1[i] == 0xaa);
   /* Dirty range only covers head_B when tail_B >= root_size. */
   CHECK(f.root_bo.dirty_start == 0);
   CHECK(f.root_bo.dirty_end == expected_head_B);
   CHECK(f.cmd.state.upload_stats.root_uploads == 1);
   CHECK(f.cmd.state.upload_stats.root_bytes == expected_head_B);

   /* Growing root_size past printf_buffer_address populates all 6 cold fields. */
   const uint32_t full_size = sizeof(struct hk_root_descriptor_table);
   set_gfx_root_size(&f, full_size);
   const uint64_t gpu2 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu2 != 0 && gpu2 != gpu1);
   CHECK(desc->root.printf_buffer_address == f.dev.dev.printf_buffer_address);
   CHECK(desc->root.sampler_heap_address == f.sampler_va.addr);
   CHECK(desc->root.physical_sparse_map == f.sparse_va.addr);
   CHECK(desc->root.physical_sparse_base == f.dev.dev.main_heap_base);
   CHECK(desc->root.physical_sparse_size == f.dev.dev.main_heap_size);
   CHECK(desc->root.shared_atomic64_locks == f.atomic_va.addr);
   CHECK(f.cmd.state.upload_stats.root_uploads == 2);

   fixture_fini(&f);
}

static void
test_relaxed_reuse_smaller_root_size(void)
{
   struct root_upload_fixture f;
   fixture_init(&f, 0x55);
   f.dev.dev.debug |= AGX_DBG_VERIFY;

   struct hk_descriptor_state *desc = &f.cmd.state.gfx.descriptors;
   desc->root.sets[0] = UINT64_C(0x100000);
   desc->root.push[0] = 0x42;
   desc->dynamic_buffer_end = 1;
   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x200000),
      .size = 256,
   };
   desc->root.dynamic_buffer_sizes[0] = 256;
   desc->generation = 7;

   const uint32_t large_size = sizeof(struct hk_root_descriptor_table);
   const uint32_t medium_size =
      (uint32_t)hk_root_descriptor_offset(set_dynamic_buffer_start);
   const uint32_t small_size = (uint32_t)hk_root_descriptor_offset(push) + 16u;

   set_gfx_root_size(&f, large_size);
   const uint64_t gpu1 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu1 != 0);
   CHECK(desc->uploaded_root_size == large_size);
   CHECK(f.cmd.state.gfx.root_size == large_size);
   CHECK(f.cmd.state.upload_stats.root_uploads == 1);
   CHECK(f.cmd.state.upload_stats.root_reuses == 0);

   /* Subsequent draw with smaller root_size reuses the larger uploaded root,
    * preserving desc->uploaded_root_size and cmd->state.gfx.root_size. */
   f.cmd.state.gfx.root_fragment_snapshot_cpu = NULL;
   set_gfx_root_size(&f, small_size);
   const uint64_t gpu2 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu2 == gpu1);
   CHECK(desc->uploaded_root_size == large_size);
   CHECK(f.cmd.state.gfx.root_size == large_size);
   CHECK(f.cmd.state.upload_stats.root_uploads == 1);
   CHECK(f.cmd.state.upload_stats.root_reuses == 1);
   /* AGX_DBG_VERIFY snapshot must match full uploaded_root_size. */
   struct hk_root_fragment_snapshot expected_snap;
   hk_root_fragment_snapshot_store(&expected_snap, desc->uploaded_root.cpu,
                                   large_size);
   CHECK(f.cmd.state.gfx.root_fragment_snapshot_cpu == desc->uploaded_root.cpu);
   CHECK(memcmp(&expected_snap, &f.cmd.state.gfx.root_fragment_snapshot,
                sizeof(expected_snap)) == 0);

   /* Returning to medium or large size still reuses the same root. */
   set_gfx_root_size(&f, medium_size);
   CHECK(hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) ==
         gpu1);
   set_gfx_root_size(&f, large_size);
   CHECK(hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) ==
         gpu1);
   CHECK(f.cmd.state.upload_stats.root_reuses == 3);
   CHECK(f.cmd.state.upload_stats.root_uploads == 1);

   /* Compute path: upload a larger root with skip_draw_gap, then reuse with a
    * smaller root_size (including one falling in (cs_end_B, push_off_B]). */
   struct hk_descriptor_state *cs_desc = &f.cmd.state.cs.descriptors;
   cs_desc->root.sets[0] = UINT64_C(0x300000);
   cs_desc->root.cs.constant_data_addr = UINT64_C(0x400000);
   cs_desc->root.push[0] = 0x99;
   cs_desc->generation = 3;

   f.cs_shader.root_descriptor_size =
      (uint32_t)hk_root_descriptor_offset(push) + 32u;
   const uint64_t cs_gpu1 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(cs_gpu1 != 0);
   CHECK(cs_desc->uploaded_root_size == f.cs_shader.root_descriptor_size);

   /* Smaller compute root inside (cs_end_B, push_off_B] must still reuse safely
    * without reading the skipped union.draw gap. */
   const uint32_t cs_gap_size =
      (uint32_t)(hk_root_descriptor_offset(cs) + sizeof(cs_desc->root.cs) + 32u);
   CHECK(cs_gap_size <= hk_root_descriptor_offset(push));
   f.cs_shader.root_descriptor_size = cs_gap_size;
   const uint64_t cs_gpu2 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(cs_gpu2 == cs_gpu1);
   CHECK(cs_desc->uploaded_root_size ==
         hk_root_descriptor_offset(push) + 32u);

   /* Growing compute root_size past uploaded_root_size allocates a fresh root. */
   f.cs_shader.root_descriptor_size = sizeof(struct hk_root_descriptor_table);
   const uint64_t cs_gpu3 =
      hk_cmd_buffer_upload_compute_root(&f.cmd, &f.cs_shader);
   CHECK(cs_gpu3 != 0 && cs_gpu3 != cs_gpu1);
   CHECK(cs_desc->uploaded_root_size == sizeof(struct hk_root_descriptor_table));

   fixture_fini(&f);
}

static void
test_trimmed_dynamic_buffer_sizes_and_g16_host_unif(void)
{
   struct root_upload_fixture f;
   fixture_init(&f, 0xaa);

   struct hk_descriptor_state *desc = &f.cmd.state.gfx.descriptors;
   desc->dynamic_buffer_end = 2;
   desc->generation = 11;
   desc->root.dynamic_buffer_sizes[0] = UINT64_C(0x11110000);
   desc->root.dynamic_buffer_sizes[1] = UINT64_C(0x22220000);
   desc->root.dynamic_buffer_sizes[2] = UINT64_C(0x33330000);
   desc->root.dynamic_buffer_sizes[63] = UINT64_C(0x44440000);
   desc->root.g16_host_unif[0] = UINT32_C(0x12345678);

   const size_t dyn_sizes_off = hk_root_descriptor_offset(dynamic_buffer_sizes);
   const size_t g16_off = hk_root_descriptor_offset(g16_host_unif);
   const size_t active_dyn_sizes_end =
      dyn_sizes_off + desc->dynamic_buffer_end * sizeof(uint64_t);

   /* Case 1: root_size == offsetof(g16_host_unif): copies only
    * dynamic_buffer_sizes[0..1], skips [2..63], skips g16_host_unif, and marks
    * dirty only up to active_dyn_sizes_end. */
   set_gfx_root_size(&f, (uint32_t)g16_off);
   const uint64_t gpu1 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu1 != 0);
   const struct hk_root_descriptor_table *up1 = desc->uploaded_root.cpu;
   CHECK(up1->dynamic_buffer_sizes[0] == UINT64_C(0x11110000));
   CHECK(up1->dynamic_buffer_sizes[1] == UINT64_C(0x22220000));
   const uint8_t *up1_bytes = (const uint8_t *)up1;
   for (size_t i = active_dyn_sizes_end; i < g16_off; ++i)
      CHECK(up1_bytes[i] == 0xaa);
   CHECK(f.root_bo.dirty_start == 0);
   CHECK(f.root_bo.dirty_end == active_dyn_sizes_end);

   /* Re-uploading with identical state MUST reuse even though
    * dynamic_buffer_sizes[2..63] holds 0xaa sentinel bytes! */
   const uint64_t gpu1_reuse =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu1_reuse == gpu1);
   CHECK(f.cmd.state.upload_stats.root_reuses == 1);

   /* Case 2: full root_size (> offsetof(g16_host_unif)): copies
    * dynamic_buffer_sizes[0..1] AND g16_host_unif, while STILL skipping
    * dynamic_buffer_sizes[2..63]! */
   const uint32_t full_size = sizeof(struct hk_root_descriptor_table);
   set_gfx_root_size(&f, full_size);
   const uint64_t gpu2 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu2 != 0 && gpu2 != gpu1);
   const struct hk_root_descriptor_table *up2 = desc->uploaded_root.cpu;
   const uint8_t *up2_bytes = (const uint8_t *)up2;
   CHECK(up2->dynamic_buffer_sizes[0] == UINT64_C(0x11110000));
   CHECK(up2->dynamic_buffer_sizes[1] == UINT64_C(0x22220000));
   for (size_t i = active_dyn_sizes_end; i < g16_off; ++i)
      CHECK(up2_bytes[i] == 0xaa);
   CHECK(up2->g16_host_unif[0] == UINT32_C(0x12345678));

   /* Re-upload at full size reuses despite 0xaa in dynamic_buffer_sizes[2..63]. */
   CHECK(hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) ==
         gpu2);
   /* Modifying g16_host_unif[0] invalidates reuse and uploads fresh. */
   desc->root.g16_host_unif[0] = UINT32_C(0x87654321);
   const uint64_t gpu3 =
      hk_cmd_buffer_upload_root(&f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gpu3 != 0 && gpu3 != gpu2);
   CHECK(((const struct hk_root_descriptor_table *)desc->uploaded_root.cpu)
            ->g16_host_unif[0] == UINT32_C(0x87654321));

   fixture_fini(&f);
}

int
main(void)
{
   test_cold_tail_skip_and_head_dirty_range();
   test_relaxed_reuse_smaller_root_size();
   test_trimmed_dynamic_buffer_sizes_and_g16_host_unif();
   printf("hk root upload: PASS\n");
   return 0;
}
