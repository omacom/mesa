/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for G17P native mesh/object Ioto loader caching and per-CB reuse
 * in hk_upload_native_mesh_program():
 *   1. Mesh shader program caching on linked->g17p_gfx_loaders (including
 *      threadgroup_memory_size_B, scratch_size, root + rodata ranges), exact
 *      per-CB reuse on unchanged ranges, in-place patching on moved root, and
 *      byte-for-byte parity with agx3_g17p_graphics_program_generate().
 *   2. Object shader program caching on obj_linked->g17p_gfx_loaders, reuse of
 *      the 8-byte uniform0 object_params pointer upload, g17p_ioto[2] slot
 *      isolation from g17p_ioto[0], and clean command-buffer reset.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx3_graphics_program.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_vdm_hal200_direct_draw_core.h"
#include "aurora/lib/agx_vdm_stream_link_core.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

/* Keep assert() active in NDEBUG builds, while letting NIR headers above see
 * the build's NDEBUG so nir_validate_shader() matches libnir (inline no-op
 * when NDEBUG is defined). */
#undef NDEBUG
#include <assert.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct test_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct agx_va arena_va;
   struct agx_bo arena_bo;
   struct agx_va main_va;
   struct agx_bo main_bo;
   struct agx_va mesh_code_va;
   struct agx_bo mesh_code_bo;
   struct agx_va mesh_linked_va;
   struct agx_bo mesh_linked_bo;
   struct agx_va obj_code_va;
   struct agx_bo obj_code_bo;
   struct agx_va obj_linked_va;
   struct agx_bo obj_linked_bo;
   uint8_t *ioto_map;
   uint8_t *main_map;
   struct hk_shader mesh_s;
   struct hk_linked_shader mesh_linked;
   struct hk_shader obj_s;
   struct hk_linked_shader obj_linked;
};

static unsigned
count_loaders(const struct hk_linked_shader *linked)
{
   unsigned n = 0;
   for (struct hk_g17p_gfx_loader *it = linked->g17p_gfx_loaders; it;
        it = *(struct hk_g17p_gfx_loader **)it)
      n++;
   return n;
}

static void
fixture_init(struct test_fixture *f)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_cap = 64 * 1024;
   const size_t main_cap = 64 * 1024;

   f->ioto_map = calloc(1, ioto_cap);
   f->main_map = calloc(1, main_cap);
   CHECK(f->ioto_map && f->main_map);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_utils.instance_callbacks);
   mtx_init(&f->inst.vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.fd = -1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.fd = -1;
   f->dev.dev.shader_base = shader_base;
   f->dev.dev.params.num_clusters_total = 1;
   f->dev.rodata.mesh_launch_indices = UINT64_C(0x1000080000);
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   hk_cmd_pending_init(&f->dev);

   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&f->pool.free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&f->pool.free_spans[t][b]);
   }
   list_inithead(&f->pool.free_ioto_spans);
   list_inithead(&f->pool.free_vdm_spans);
   list_inithead(&f->pool.free_cs);

   vk_object_base_init(&f->dev.vk, &f->cmd.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.large_bos, NULL);

   f->arena_va = (struct agx_va){.addr = shader_base + 0x20000, .size_B = ioto_cap};
   f->arena_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->arena_va, .size = ioto_cap, .refcnt = 1};
   f->main_va = (struct agx_va){.addr = UINT64_C(0x50000000), .size_B = main_cap};
   f->main_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->main_va, .size = main_cap, .refcnt = 1};

   f->mesh_code_va = (struct agx_va){.addr = shader_base + 0x40000, .size_B = 4096};
   f->mesh_code_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->mesh_code_va, .size = 4096, .refcnt = 1};
   f->mesh_linked_va = (struct agx_va){.addr = shader_base + 0x42000, .size_B = 4096};
   f->mesh_linked_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->mesh_linked_va, .size = 4096, .refcnt = 1};

   f->obj_code_va = (struct agx_va){.addr = shader_base + 0x44000, .size_B = 4096};
   f->obj_code_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->obj_code_va, .size = 4096, .refcnt = 1};
   f->obj_linked_va = (struct agx_va){.addr = shader_base + 0x46000, .size_B = 4096};
   f->obj_linked_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->obj_linked_va, .size = 4096, .refcnt = 1};

   f->cmd.ioto = (struct hk_ioto_arena){
      .bo = &f->arena_bo,
      .map = f->ioto_map,
      .base = f->arena_va.addr,
      .capacity = ioto_cap,
   };
   f->cmd.uploader.main.map = f->main_map;
   f->cmd.uploader.main.base = f->main_va.addr;
   f->cmd.uploader.main.capacity = main_cap;
   f->cmd.uploader.main.offset = 0;

   /* Native G17P mesh shader with threadgroup memory, scratch, root, and rodata. */
   f->mesh_s.bo = &f->mesh_code_bo;
   f->mesh_s.info.stage = MESA_SHADER_MESH;
   f->mesh_s.b.info.stage = MESA_SHADER_MESH;
   f->mesh_s.b.info.binary_size = 512;
   f->mesh_s.b.info.scratch_size = 128;
   f->mesh_s.b.info.local_size = 4096;
   f->mesh_s.b.info.rodata.base_uniform = 64;
   f->mesh_s.b.info.rodata.size_16 = 8;
   f->mesh_s.b.info.rodata.offset = 64;
   f->mesh_s.info.agx3_uses_root = true;
   f->mesh_s.info.agx3_root_uniform = 4;
   f->mesh_s.info.set_count = 2;

   f->mesh_linked.b.bo = &f->mesh_linked_bo;
   f->mesh_linked.b.entry_offset = 0x80;
   f->mesh_linked.b.size = 512;
   f->mesh_linked.b.scratch_size = 64;
   f->mesh_linked.b.nr_gprs = 32;
   f->mesh_linked.b.g17p_compiler_d_valid = true;
   f->mesh_linked.b.g17p_compiler_d = 32;

   /* Native G17P predicated object shader with rodata. */
   f->obj_s.bo = &f->obj_code_bo;
   f->obj_s.info.stage = MESA_SHADER_TASK;
   f->obj_s.b.info.stage = MESA_SHADER_TASK;
   f->obj_s.b.info.binary_size = 256;
   f->obj_s.b.info.local_size = 0;
   f->obj_s.b.info.rodata.base_uniform = 16;
   f->obj_s.b.info.rodata.size_16 = 4;
   f->obj_s.b.info.rodata.offset = 32;

   f->obj_linked.b.bo = &f->obj_linked_bo;
   f->obj_linked.b.entry_offset = 0x80;
   f->obj_linked.b.size = 256;
   f->obj_linked.b.nr_gprs = 16;
   f->obj_linked.b.g17p_compiler_d_valid = true;
   f->obj_linked.b.g17p_compiler_d = 16;
}

static void
fixture_fini(struct test_fixture *f)
{
   vk_free(&f->pool.vk.alloc, f->pool.mesh_bodies);
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->mesh_linked);
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->obj_linked);
   util_dynarray_fini(&f->cmd.large_bos);
   free(f->cmd.retained_set);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->ioto_map);
   free(f->main_map);
}

static void
assert_matches_fresh(const struct test_fixture *f, uint64_t va,
                     uint32_t emitted_len, const struct hk_shader *s,
                     const struct hk_linked_shader *linked,
                     const struct agx3_ioto_uniform_range *ranges,
                     size_t range_count, bool object, bool patchable)
{
   CHECK(va >= f->arena_va.addr &&
         va + emitted_len <= f->arena_va.addr + f->arena_va.size_B);
   const struct agx3_g17p_graphics_program_desc d = {
      .usc_clusters = f->dev.dev.params.num_clusters_total,
      .program_va = va,
      .shader_va = linked->b.bo->va->addr + linked->b.entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
      .shader_binary_size = linked->b.size,
      .scratch_size = MAX3(linked->b.scratch_size, s->b.info.scratch_size,
                           linked->b.agx3_spectpr_scratch_size),
      .nr_gprs = linked->b.nr_gprs,
      .compiler_d_valid = linked->b.g17p_compiler_d_valid,
      .compiler_d = linked->b.g17p_compiler_d,
      .threadgroup_memory_size_B = object ? 0 : s->b.info.local_size,
      .patchable = patchable,
   };
   struct agx3_g17p_graphics_program fresh;
   CHECK(agx3_g17p_graphics_program_generate(f->dev.dev.chip, &d, &fresh));
   CHECK(fresh.length == emitted_len);
   const uint8_t *got = f->ioto_map + (va - f->arena_va.addr);
   CHECK(memcmp(got, fresh.bytes, fresh.length) == 0);
}

static void
test_mesh_and_object_loader_caching(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;

   /* 1. Initial mesh program publish creates 1 cached loader and writes into
    *    cmd->ioto with byte-for-byte parity against fresh generation. */
   const uint64_t root0 = UINT64_C(0x60000000);
   cmd->state.gfx.root = root0;
   const uint64_t m_va0 = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va0 != 0);
   CHECK(cmd->ioto.programs == 1);
   CHECK(cmd->g17p_gfx_caches_used);
   CHECK(cmd->used_gfx);
   CHECK(count_loaders(&f.mesh_linked) == 1);
   const uint32_t m_len0 = cmd->ioto.cursor - (uint32_t)(m_va0 - f.arena_va.addr);
   struct agx3_ioto_uniform_range m_ranges[3] = {
      {.start_halfs = 0, .size_halfs = 2,
       .address = f.dev.rodata.mesh_launch_indices},
      {.start_halfs = 4, .size_halfs = 12, .address = root0},
      {.start_halfs = 64, .size_halfs = 8,
       .address = f.mesh_code_va.addr + f.mesh_s.b.info.rodata.offset},
   };
   assert_matches_fresh(&f, m_va0, m_len0, &f.mesh_s, &f.mesh_linked,
                        m_ranges, 3, false, false);

   /* 2. Exact reuse on unchanged root emits 0 new Ioto bytes. */
   const uint32_t cursor_after_m0 = cmd->ioto.cursor;
   const uint64_t m_va0_dup = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va0_dup == m_va0);
   CHECK(cmd->ioto.programs == 1);
   CHECK(cmd->ioto.cursor == cursor_after_m0);
   CHECK(count_loaders(&f.mesh_linked) == 1);

   /* 3. Object program uses g17p_ioto[2], caches loader on obj_linked, and
    *    caches the 8-byte uniform0 pointer upload. */
   const uint64_t params0 = UINT64_C(0x50001000);
   cmd->state.gfx.mesh.object_params = params0;
   const uint32_t main_off_before_o0 = cmd->uploader.main.offset;
   const uint64_t o_va0 = hk_upload_native_mesh_program(
      cmd, &f.obj_s, &f.obj_linked, true, false);
   CHECK(o_va0 != 0);
   CHECK(cmd->ioto.programs == 2);
   CHECK(cmd->uploader.main.offset > main_off_before_o0);
   CHECK(cmd->state.gfx.mesh.last_object_ptr_src == params0);
   CHECK(cmd->state.gfx.mesh.last_object_ptr_va != 0);
   CHECK(count_loaders(&f.obj_linked) == 1);
   const uint32_t o_len0 = cmd->ioto.cursor - (uint32_t)(o_va0 - f.arena_va.addr);
   struct agx3_ioto_uniform_range o_ranges[2] = {
      {.start_halfs = 0, .size_halfs = 4,
       .address = cmd->state.gfx.mesh.last_object_ptr_va},
      {.start_halfs = 16, .size_halfs = 4,
       .address = f.obj_code_va.addr + f.obj_s.b.info.rodata.offset},
   };
   assert_matches_fresh(&f, o_va0, o_len0, &f.obj_s, &f.obj_linked,
                        o_ranges, 2, true, false);

   /* 4. Repeated object program with identical object_params reuses BOTH the
    *    8-byte pointer upload and g17p_ioto[2] (0 bytes uploaded/emitted). */
   const uint32_t main_off_after_o0 = cmd->uploader.main.offset;
   const uint32_t cursor_after_o0 = cmd->ioto.cursor;
   const uint64_t o_va0_dup = hk_upload_native_mesh_program(
      cmd, &f.obj_s, &f.obj_linked, true, false);
   CHECK(o_va0_dup == o_va0);
   CHECK(cmd->uploader.main.offset == main_off_after_o0);
   CHECK(cmd->ioto.programs == 2);
   CHECK(cmd->ioto.cursor == cursor_after_o0);

   /* 5. Mesh slot g17p_ioto[0] was NOT clobbered by object slot [2]. */
   const uint64_t m_va0_still = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va0_still == m_va0);
   CHECK(cmd->ioto.programs == 2);

   /* 6. Moved object_params uploads a new 8-byte pointer and patches the
    *    existing cached object loader in-place without rebuilding. */
   const uint64_t params1 = UINT64_C(0x50001040);
   cmd->state.gfx.mesh.object_params = params1;
   const uint64_t o_va1 = hk_upload_native_mesh_program(
      cmd, &f.obj_s, &f.obj_linked, true, false);
   CHECK(o_va1 != 0 && o_va1 != o_va0);
   CHECK(cmd->ioto.programs == 3);
   CHECK(count_loaders(&f.obj_linked) == 1);
   const uint32_t o_len1 = cmd->ioto.cursor - (uint32_t)(o_va1 - f.arena_va.addr);
   o_ranges[0].address = cmd->state.gfx.mesh.last_object_ptr_va;
   assert_matches_fresh(&f, o_va1, o_len1, &f.obj_s, &f.obj_linked,
                        o_ranges, 2, true, false);

   /* 7. Moved mesh root patches existing cached mesh loader in-place. */
   const uint64_t root1 = root0 + 0x400;
   cmd->state.gfx.root = root1;
   const uint64_t m_va1 = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va1 != 0 && m_va1 != m_va0);
   CHECK(cmd->ioto.programs == 4);
   CHECK(count_loaders(&f.mesh_linked) == 1);
   const uint32_t m_len1 = cmd->ioto.cursor - (uint32_t)(m_va1 - f.arena_va.addr);
   m_ranges[1].address = root1;
   assert_matches_fresh(&f, m_va1, m_len1, &f.mesh_s, &f.mesh_linked,
                        m_ranges, 3, false, false);

   /* 7b. Advancing mesh.launch patches the cached mesh loader in-place without
    *     rebuilding or touching the descriptor root. */
   cmd->state.gfx.mesh.launch = 1;
   const uint64_t m_va2 = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va2 != 0 && m_va2 != m_va1);
   CHECK(cmd->ioto.programs == 5);
   CHECK(count_loaders(&f.mesh_linked) == 1);
   const uint32_t m_len2 = cmd->ioto.cursor - (uint32_t)(m_va2 - f.arena_va.addr);
   m_ranges[0].address = f.dev.rodata.mesh_launch_indices + 4;
   assert_matches_fresh(&f, m_va2, m_len2, &f.mesh_s, &f.mesh_linked,
                        m_ranges, 3, false, false);

   /* 7c. 4-entry per-stage LRU Ioto cache reuses previously emitted programs
    *     across alternating draws with 0 bytes emitted and 0 arena growth. */
   const uint32_t cursor_before_lru = cmd->ioto.cursor;
   cmd->state.gfx.root = root0;
   cmd->state.gfx.mesh.launch = 0;
   CHECK(hk_upload_native_mesh_program(cmd, &f.mesh_s, &f.mesh_linked, false,
                                       false) == m_va0);
   cmd->state.gfx.root = root1;
   cmd->state.gfx.mesh.launch = 0;
   CHECK(hk_upload_native_mesh_program(cmd, &f.mesh_s, &f.mesh_linked, false,
                                       false) == m_va1);
   cmd->state.gfx.mesh.launch = 1;
   CHECK(hk_upload_native_mesh_program(cmd, &f.mesh_s, &f.mesh_linked, false,
                                       false) == m_va2);
   CHECK(cmd->ioto.programs == 5);
   CHECK(cmd->ioto.cursor == cursor_before_lru);

   /* 7d. A 4th distinct state fills the 4-entry cache; all 4 entries hit with
    *     0 emits. A 5th distinct state evicts the LRU entry (m_va0). */
   const uint64_t root2 = root0 + 0x800;
   cmd->state.gfx.root = root2;
   cmd->state.gfx.mesh.launch = 0;
   const uint64_t m_va3 = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va3 != 0 && m_va3 != m_va0 && m_va3 != m_va1 && m_va3 != m_va2);
   CHECK(cmd->ioto.programs == 6);
   CHECK(cmd->state.gfx.g17p_ioto[0].history_count == 3);
   /* Revisit m_va0..m_va3 in order: all 4 hit with 0 new emits; m_va1 becomes
    * LRU after touching m_va0, m_va2, m_va3. */
   const uint32_t cursor_4 = cmd->ioto.cursor;
   cmd->state.gfx.root = root0;
   cmd->state.gfx.mesh.launch = 0;
   CHECK(hk_upload_native_mesh_program(cmd, &f.mesh_s, &f.mesh_linked, false,
                                       false) == m_va0);
   cmd->state.gfx.root = root1;
   cmd->state.gfx.mesh.launch = 1;
   CHECK(hk_upload_native_mesh_program(cmd, &f.mesh_s, &f.mesh_linked, false,
                                       false) == m_va2);
   cmd->state.gfx.root = root2;
   cmd->state.gfx.mesh.launch = 0;
   CHECK(hk_upload_native_mesh_program(cmd, &f.mesh_s, &f.mesh_linked, false,
                                       false) == m_va3);
   CHECK(cmd->ioto.programs == 6);
   CHECK(cmd->ioto.cursor == cursor_4);

   /* 5th state evicts m_va1 (LRU), while m_va0/m_va2/m_va3 remain cached. */
   const uint64_t root3 = root0 + 0xc00;
   cmd->state.gfx.root = root3;
   const uint64_t m_va4 = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va4 != 0 && m_va4 != m_va3);
   CHECK(cmd->ioto.programs == 7);
   const uint32_t cursor_5 = cmd->ioto.cursor;
   cmd->state.gfx.root = root0;
   CHECK(hk_upload_native_mesh_program(cmd, &f.mesh_s, &f.mesh_linked, false,
                                       false) == m_va0);
   CHECK(cmd->ioto.programs == 7 && cmd->ioto.cursor == cursor_5);
   cmd->state.gfx.root = root1;
   cmd->state.gfx.mesh.launch = 0;
   const uint64_t m_va1_re = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va1_re != 0 && m_va1_re != m_va1);
   CHECK(cmd->ioto.programs == 8);

   /* 8. Command-buffer reset clears all 3 g17p_ioto slots (including LRU
    *    history) and mesh upload caches cleanly, while cached loaders survive. */
   hk_reset_cmd_buffer_quiesced(cmd, 0, true);
   CHECK(!cmd->g17p_gfx_caches_used);
   CHECK(cmd->state.gfx.g17p_ioto[0].loader_program == 0);
   CHECK(cmd->state.gfx.g17p_ioto[0].history_count == 0);
   CHECK(cmd->state.gfx.g17p_ioto[2].loader_program == 0);
   CHECK(cmd->state.gfx.g17p_ioto[2].history_count == 0);
   CHECK(cmd->state.gfx.mesh.last_object_ptr_va == 0);
   CHECK(cmd->state.gfx.mesh.last_g17p_params.va == 0);
   CHECK(count_loaders(&f.mesh_linked) == 1);
   CHECK(count_loaders(&f.obj_linked) == 1);

   fixture_fini(&f);
   printf("PASS test_mesh_and_object_loader_caching\n");
}

static void
count_cf_ops(struct exec_list *cf_list, unsigned *alu_out, unsigned *div_out)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            (*alu_out)++;
            if (alu->op == nir_op_udiv || alu->op == nir_op_umod ||
                alu->op == nir_op_frcp)
               (*div_out)++;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         count_cf_ops(&nif->then_list, alu_out, div_out);
         count_cf_ops(&nif->else_list, alu_out, div_out);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         count_cf_ops(&loop->body, alu_out, div_out);
      }
   }
}

static void
assert_object_whole_fastpath(nir_shader *nir, const char *name)
{
   CHECK(nir != NULL);
   nir_validate_shader(nir, name);

   /* Find the deepest dont_flatten if/else whose else branch holds the
    * multi-launch division fallback while then holds the whole-grid path. */
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool found_whole_split = false;
   nir_foreach_block(block, impl) {
      nir_cf_node *next = nir_cf_node_next(&block->cf_node);
      if (!next || next->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(next);
      unsigned then_alu = 0, then_div = 0;
      unsigned else_alu = 0, else_div = 0;
      count_cf_ops(&nif->then_list, &then_alu, &then_div);
      count_cf_ops(&nif->else_list, &else_alu, &else_div);
      if (else_div > 0) {
         CHECK(nif->control == nir_selection_control_dont_flatten);
         CHECK(then_div == 0);
         CHECK(then_alu < else_alu);
         found_whole_split = true;
      }
   }
   CHECK(found_whole_split);
   ralloc_free(nir);
}

static void
test_g17p_mesh_object_nir_fastpath(void)
{
   assert_object_whole_fastpath(
      hk_build_predicated_mesh_object(AGX_CHIP_G17P),
      "predicated_mesh_object_g17p");
   assert_object_whole_fastpath(
      hk_build_task_mesh_object(AGX_CHIP_G17P),
      "task_mesh_object_g17p");

   /* Non-gen1 mesh chips keep a valid passthrough predicated object. */
   nir_shader *m5 = hk_build_predicated_mesh_object(AGX_CHIP_G17S);
   CHECK(m5 != NULL);
   nir_validate_shader(m5, "predicated_mesh_object_g17s");
   ralloc_free(m5);

   printf("PASS test_g17p_mesh_object_nir_fastpath\n");
}

static void
test_vdm_mesh_state_elision(void)
{
   struct hk_cs cs;
   memset(&cs, 0, sizeof(cs));

   struct agx_vdm_mesh_state_info info = {
      .raw_prefix = {4u | (5u << 8), 0x30u, 0, 0},
      .object_pipeline = UINT64_C(0x1000040000),
      .mesh_pipeline = UINT64_C(0x1000040100),
      .raw_object_template = 0,
      .raw_mesh_template = 0x40,
      .raw_tail = {0, 63u | ((63u >> 4) << 16), 32u | (1u << 11) | (1u << 22), 0, 0},
   };
   CHECK(agx_vdm_m5_mesh_set_output_limits(&info, 64, 64, 4));

   uint8_t mesh_a[AGX_VDM_MESH_STATE_LENGTH];
   uint8_t mesh_b[AGX_VDM_MESH_STATE_LENGTH];
   CHECK(agx_vdm_mesh_state_pack(AGX_CHIP_G17P, &info, mesh_a));

   /* 1. First mesh state emits; identical repeat elides. */
   CHECK(hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_a, sizeof(mesh_a)));
   CHECK(!hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_a, sizeof(mesh_a)));

   /* 2. Changing object_pipeline forces emission; repeat elides. */
   info.object_pipeline += 0x40;
   CHECK(agx_vdm_mesh_state_pack(AGX_CHIP_G17P, &info, mesh_b));
   CHECK(hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_b, sizeof(mesh_b)));
   CHECK(!hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_b, sizeof(mesh_b)));

   /* 3. Interleaving a 28-byte VDM vertex state invalidates the 56-byte mesh
    *    state cleanly (and vice versa). */
   uint8_t vs_state[AGX_VDM_STATE_UPDATE_LENGTH];
   memset(vs_state, 0x5a, sizeof(vs_state));
   CHECK(hk_cs_should_emit_agx3_vdm_vs(&cs, vs_state, sizeof(vs_state)));
   CHECK(!hk_cs_should_emit_agx3_vdm_vs(&cs, vs_state, sizeof(vs_state)));
   CHECK(hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_b, sizeof(mesh_b)));
   CHECK(!hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_b, sizeof(mesh_b)));

   /* 4. Explicit stream invalidation forces re-emission. */
   hk_cs_invalidate_vdm_vertex_state(&cs);
   CHECK(hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_b, sizeof(mesh_b)));

   printf("PASS test_vdm_mesh_state_elision\n");
}

static void
test_mesh_skip_marks_stream_linked_and_patch_bo(void)
{
   struct test_fixture f;
   fixture_init(&f);

   uint8_t *stream_mem = calloc(1, 32768);
   CHECK(stream_mem);

   struct hk_cmd_bo stream_bo;
   memset(&stream_bo, 0, sizeof(stream_bo));
   stream_bo.map = stream_mem;
   stream_bo.addr = AGX_G17P_VDM_USER_BASE + 0x100000ULL;
   stream_bo.size = 32768;
   stream_bo.stream_only = true;
   list_addtail(&stream_bo.link, &f.cmd.uploader.main.bos);

   struct hk_cs cs, pre_cs;
   memset(&cs, 0, sizeof(cs));
   memset(&pre_cs, 0, sizeof(pre_cs));
   cs.cmd = &f.cmd;
   cs.type = HK_CS_VDM;
   cs.start = stream_mem;
   cs.current = stream_mem + 256;
   cs.end = stream_mem + 32768;
   cs.chunk.cpu = stream_mem;
   cs.chunk.gpu = stream_bo.addr;
   cs.g17p_bind_tail.valid = true;
   cs.restart_index_set = true;
   cs.agx3_vdm_vs_emitted_valid = true;

   pre_cs.cmd = &f.cmd;
   pre_cs.type = HK_CS_CDM;
   f.cmd.current_cs.gfx = &cs;
   f.cmd.current_cs.pre_gfx = &pre_cs;

   uint8_t *patch_cpu = cs.current;
   const uint64_t patch_addr = hk_cs_current_addr(&cs);
   const uint32_t orig[2] = {UINT32_C(0x40000d2c), UINT32_C(0x11223344)};
   memcpy(patch_cpu, orig, sizeof(orig));
   cs.current += 9 * (AGX_VDM_MESH_STATE_LENGTH + AGX_VDM_MESH_DISPATCH_LENGTH);

   CHECK(!cs.stream_linked);
   CHECK(!stream_bo.stream_linked);

   hk_g17p_queue_mesh_skip_link(&f.cmd, &cs, patch_cpu, patch_addr,
                                UINT64_C(0x500000), 0, 0, 7, 0);

   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(cs.stream_linked);
   CHECK(stream_bo.stream_linked);
   CHECK(!cs.g17p_bind_tail.valid);
   CHECK(!cs.restart_index_set);
   CHECK(!cs.agx3_vdm_vs_emitted_valid);
   CHECK(pre_cs.g17p_mesh_skip_pending.count == 1);

   const struct libagx_g17p_mesh_skip_job *job =
      pre_cs.g17p_mesh_skip_pending.jobs.cpu;
   CHECK(job->patch_addr == patch_addr);
   CHECK(job->orig_w0 == orig[0] && job->orig_w1 == orig[1]);
   CHECK((job->skip_w0 & AGX_VDM_STREAM_LINK_CORE_HEADER_MASK) ==
         AGX_VDM_STREAM_LINK_CORE_HEADER);

   list_del(&stream_bo.link);
   free(stream_mem);
   fixture_fini(&f);
   printf("PASS test_mesh_skip_marks_stream_linked_and_patch_bo\n");
}

static void
test_mesh_skip_decision_logic(void)
{
   const uint32_t orig_w0 = UINT32_C(0x40000d2c), orig_w1 = UINT32_C(0x11223344);
   const uint32_t skip_w0 = UINT32_C(0x30000000), skip_w1 = UINT32_C(0x55667788);
   uint32_t target[2] = {0, 0};

   struct {
      uint32_t grid[3];
      bool has_count;
      uint32_t draw_id, draw_count;
      bool has_pred;
      uint32_t pred, inverted;
      bool expect_tail;
   } cases[] = {
      /* Fits in launch 0 (<= 524287 and y <= 65535) -> patch skip link. */
      {{1, 1, 1}, false, 0, 0, false, 0, 0, false},
      {{524287, 1, 1}, false, 0, 0, false, 0, 0, false},
      {{1, 65535, 1}, false, 0, 0, false, 0, 0, false},
      {{8, 65535, 1}, false, 0, 0, false, 0, 0, false}, /* 524280 */
      /* Exceeds launch 0 -> restore orig words. */
      {{524288, 1, 1}, false, 0, 0, false, 0, 0, true},
      {{1, 65536, 1}, false, 0, 0, false, 0, 0, true},
      {{8, 65536, 1}, false, 0, 0, false, 0, 0, true},
      /* 32-bit overflow in y*z or x*(y*z) -> must still detect needs_tail. */
      {{1, 0x10000u, 0x10000u}, false, 0, 0, false, 0, 0, true},
      {{0x10000u, 0x10000u, 1}, false, 0, 0, false, 0, 0, true},
      /* Zero dimension -> disabled/skip even when another axis > 65535. */
      {{0, 65536, 1}, false, 0, 0, false, 0, 0, false},
      {{524288, 0, 1}, false, 0, 0, false, 0, 0, false},
      {{524288, 1, 0}, false, 0, 0, false, 0, 0, false},
      /* Indirect count enabled vs disabled. */
      {{524288, 1, 1}, true, 2, 3, false, 0, 0, true},
      {{524288, 1, 1}, true, 3, 3, false, 0, 0, false},
      /* Predicated (normal & inverted). */
      {{524288, 1, 1}, false, 0, 0, true, 1, 0, true},
      {{524288, 1, 1}, false, 0, 0, true, 0, 0, false},
      {{524288, 1, 1}, false, 0, 0, true, 0, 1, true},
      {{524288, 1, 1}, false, 0, 0, true, 1, 1, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      uint32_t grid[3] = {cases[i].grid[0], cases[i].grid[1], cases[i].grid[2]};
      uint32_t count = cases[i].draw_count;
      uint32_t pred = cases[i].pred;
      struct libagx_g17p_mesh_skip_job job = {
         .patch_addr = (uintptr_t)target,
         .grid_addr = (uintptr_t)grid,
         .count_addr = cases[i].has_count ? (uintptr_t)&count : 0,
         .pred_addr = cases[i].has_pred ? (uintptr_t)&pred : 0,
         .draw_id = cases[i].draw_id,
         .inverted = cases[i].inverted,
         .orig_w0 = orig_w0,
         .orig_w1 = orig_w1,
         .skip_w0 = skip_w0,
         .skip_w1 = skip_w1,
      };
      target[0] = target[1] = 0;
      libagx_g17p_patch_mesh_skip_one(&job);
      CHECK(target[0] == (cases[i].expect_tail ? orig_w0 : skip_w0));
      CHECK(target[1] == (cases[i].expect_tail ? orig_w1 : skip_w1));
   }

   /* Disabled by count_addr or pred_addr must NOT dereference grid_addr
    * (passing NULL catches any out-of-bounds indirect-buffer read). */
   uint32_t zero_count = 0, zero_pred = 0;
   struct libagx_g17p_mesh_skip_job oob_count_job = {
      .patch_addr = (uintptr_t)target,
      .grid_addr = 0,
      .count_addr = (uintptr_t)&zero_count,
      .draw_id = 0,
      .orig_w0 = orig_w0,
      .orig_w1 = orig_w1,
      .skip_w0 = skip_w0,
      .skip_w1 = skip_w1,
   };
   libagx_g17p_patch_mesh_skip_one(&oob_count_job);
   CHECK(target[0] == skip_w0 && target[1] == skip_w1);

   struct libagx_g17p_mesh_skip_job oob_pred_job = {
      .patch_addr = (uintptr_t)target,
      .grid_addr = 0,
      .pred_addr = (uintptr_t)&zero_pred,
      .inverted = 0,
      .orig_w0 = orig_w0,
      .orig_w1 = orig_w1,
      .skip_w0 = skip_w0,
      .skip_w1 = skip_w1,
   };
   libagx_g17p_patch_mesh_skip_one(&oob_pred_job);
   CHECK(target[0] == skip_w0 && target[1] == skip_w1);

   printf("PASS test_mesh_skip_decision_logic\n");
}

static void
test_mesh_cprog_loader_caching(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;

   /* Populate a realistic external G17P mesh CProg in mesh_s with TPS inputs,
    * threadgroup memory, and NO rodata (verifying s->bo retention for CProg). */
   static uint8_t fake_binary[512];
   memset(fake_binary, 0x0e, sizeof(fake_binary));
   f.mesh_s.code_ptr = fake_binary;
   f.mesh_s.code_size = sizeof(fake_binary);
   f.mesh_s.b.info.binary_size = sizeof(fake_binary);
   f.mesh_s.b.info.rodata.size_16 = 0;
   f.mesh_s.b.info.has_preamble = true;
   f.mesh_s.b.info.preamble_offset = 0;
   f.mesh_s.b.info.preamble_size = 128;
   f.mesh_s.b.info.nr_preamble_gprs = 16;
   f.mesh_s.b.info.agx3_preamble_staging_known = true;
   f.mesh_s.b.info.agx3_preamble_uniform_inputs = true;
   f.mesh_s.b.info.agx3_preamble_tps_inputs = true;
   const uint64_t input_halves[AGX3_CPROG_INPUT_WORDS] = {
      /* Root pointer at uniform halves 4..7 (two dwords). */
      UINT64_C(0xf) << 4,
   };
   CHECK(agx3_cprog_inputs_init(input_halves,
                                &f.mesh_s.b.info.agx3_preamble_inputs));
   f.mesh_s.b.info.preamble_scratch_size =
      f.mesh_s.b.info.agx3_preamble_inputs.storage_bytes;
   CHECK(hk_g17p_native_cprog_qualified(&f.mesh_s.b.info));

   const uint64_t root0 = UINT64_C(0x60000000);
   cmd->state.gfx.root = root0;
   const uint64_t va0 = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(va0 != 0);
   CHECK(cmd->ioto.programs == 1);
   CHECK(count_loaders(&f.mesh_linked) == 1);
   const uint32_t len0 = cmd->ioto.cursor - (uint32_t)(va0 - f.arena_va.addr);

   struct agx3_ioto_uniform_range ranges[2] = {
      {.start_halfs = 0, .size_halfs = 2,
       .address = f.dev.rodata.mesh_launch_indices},
      {.start_halfs = 4, .size_halfs = 12, .address = root0},
   };
   struct agx_ioto_constant_program cprog = {0};
   CHECK(hk_agx3_g17p_constant_program_from_binary(
      f.mesh_s.code_ptr, f.mesh_s.code_size, f.mesh_s.b.info.preamble_offset,
      f.mesh_s.b.info.preamble_size, hk_shader_code_va(&f.mesh_s),
      f.mesh_s.b.info.binary_size, &cprog));
   cprog.request_prelude = true;

   const struct agx3_g17p_graphics_program_desc ref_desc = {
      .usc_clusters = f.dev.dev.params.num_clusters_total,
      .program_va = va0,
      .shader_va = f.mesh_linked.b.bo->va->addr + f.mesh_linked.b.entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = 2,
      .shader_binary_size = f.mesh_linked.b.size,
      .scratch_size = MAX3(f.mesh_linked.b.scratch_size,
                           f.mesh_s.b.info.scratch_size,
                           f.mesh_linked.b.agx3_spectpr_scratch_size),
      .nr_gprs = f.mesh_linked.b.nr_gprs,
      .compiler_d_valid = f.mesh_linked.b.g17p_compiler_d_valid,
      .compiler_d = f.mesh_linked.b.g17p_compiler_d,
      .threadgroup_memory_size_B = f.mesh_s.b.info.local_size,
      .constant_program = cprog,
      .cprog_inputs = &f.mesh_s.b.info.agx3_preamble_inputs,
   };
   struct agx3_g17p_graphics_program fresh;
   CHECK(agx3_g17p_graphics_program_generate(f.dev.dev.chip, &ref_desc, &fresh));
   CHECK(fresh.length == len0);
   CHECK(memcmp(f.ioto_map + (va0 - f.arena_va.addr), fresh.bytes, fresh.length) == 0);

   /* Exact per-CB reuse on unchanged root. */
   const uint32_t cursor0 = cmd->ioto.cursor;
   CHECK(hk_upload_native_mesh_program(
            cmd, &f.mesh_s, &f.mesh_linked, false, false) == va0);
   CHECK(cmd->ioto.cursor == cursor0);

   /* Moved root patches the cached CProg loader in place with exact parity. */
   const uint64_t root1 = root0 + 0x100;
   cmd->state.gfx.root = root1;
   const uint64_t va1 = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(va1 != 0 && va1 != va0);
   CHECK(count_loaders(&f.mesh_linked) == 1);
   ranges[1].address = root1;
   struct agx3_g17p_graphics_program_desc ref_desc1 = ref_desc;
   ref_desc1.program_va = va1;
   struct agx3_g17p_graphics_program fresh1;
   CHECK(agx3_g17p_graphics_program_generate(f.dev.dev.chip, &ref_desc1, &fresh1));
   const uint32_t len1 = cmd->ioto.cursor - (uint32_t)(va1 - f.arena_va.addr);
   CHECK(fresh1.length == len1);
   CHECK(memcmp(f.ioto_map + (va1 - f.arena_va.addr), fresh1.bytes, fresh1.length) == 0);

   /* Verify mesh_s.bo (the CProg code BO) was retained in cmd->large_bos. */
   bool retained_cprog_bo = false;
   util_dynarray_foreach(&cmd->large_bos, struct agx_bo *, bo) {
      if (*bo == &f.mesh_code_bo)
         retained_cprog_bo = true;
   }
   CHECK(retained_cprog_bo);

   fixture_fini(&f);
   printf("PASS test_mesh_cprog_loader_caching\n");
}

/* Regression test for fast->push_inline_imm bypass -> MRU demotion ->
 * hk_g17p_inline_push_loader_publish(). Before keeping inline_push_count,
 * inline_has_draw_params, and loader_range_count in sync across bypass draws
 * (and verifying push_count/has_draw_params on history hits), demoting an
 * inline-push bypass MRU entry left stale zero counts/values in history[0],
 * causing a false LRU hit when a later draw arrived with zeroed push/draw
 * params. */
static void
test_inline_push_bypass_lru_demote(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   const size_t root_cap = 64 * 1024;
   const size_t vdm_cap = 16 * 1024;
   uint8_t *root_map = calloc(1, root_cap);
   uint8_t *vdm_pool = calloc(1, vdm_cap);
   uint8_t *vdm_buf = calloc(1, vdm_cap);
   struct hk_api_shader *vs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, false));
   struct hk_api_shader *fs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, false));
   CHECK(root_map && vdm_pool && vdm_buf && vs_api && fs_api);

   vs_api->vk.stage = MESA_SHADER_VERTEX;
   fs_api->vk.stage = MESA_SHADER_FRAGMENT;

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &fs_api->variants[0];
   hw_vs->compiled = true;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.uses_base_param = true;
   hw_vs->info.agx3_uses_root = false;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;
   hw_vs->b.info.agx3_main_uses_root_uniform = false;
   hw_vs->b.info.agx3_uniform_dma_count = 1;
   hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = hw_vs->info.agx3_root_uniform,
      .offset_B = hk_root_descriptor_offset(push),
      .dest = 24,
      .halfs = 8,
   };
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   fs->compiled = true;
   fs->info.stage = MESA_SHADER_FRAGMENT;
   fs->b.info.stage = MESA_SHADER_FRAGMENT;
   fs->info.agx3_root_uniform = 8;
   fs->b.info.agx3_root_uniform_usage_valid = true;
   fs->b.info.agx3_main_uses_root_uniform = false;

   struct hk_linked_shader linked_vs = {0};
   linked_vs.b.bo = &f.mesh_linked_bo;
   linked_vs.b.entry_offset = 0x80;
   linked_vs.b.size = 256;
   linked_vs.b.nr_gprs = 8;
   linked_vs.b.g17p_compiler_d_valid = true;
   linked_vs.b.g17p_compiler_d = 8;
   linked_vs.b.uses_base_param = true;

   struct hk_linked_shader linked_fs = {0};
   linked_fs.b.bo = &f.obj_linked_bo;
   linked_fs.b.entry_offset = 0x200;
   linked_fs.b.size = 128;
   linked_fs.b.nr_gprs = 4;
   linked_fs.b.g17p_compiler_d_valid = true;
   linked_fs.b.g17p_compiler_d = 4;

   cmd->vk.record_result = VK_SUCCESS;
   cmd->uploader.root.map = root_map;
   cmd->uploader.root.base = UINT64_C(0x50100000);
   cmd->uploader.root.capacity = root_cap;
   cmd->uploader.root.cpu_cached = true;
   cmd->uploader.vdm = (struct hk_uploader){
      .map = vdm_pool,
      .base = UINT64_C(0x40000000),
      .vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000,
      .capacity = vdm_cap,
      .offset = 0,
   };
   list_inithead(&cmd->uploader.vdm.bos);

   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_api;
   gfx->linked[MESA_SHADER_VERTEX] = &linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->render.area = (VkRect2D){{0, 0}, {64, 64}};
   gfx->render.cr.width = 64;
   gfx->render.cr.height = 64;
   gfx->render.layer_count = 1;
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };
   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
   dyn->vp.scissor_count = 1;
   dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};
   dyn->rs.cull_mode = VK_CULL_MODE_NONE;
   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.line.width = 1.0f;
   dyn->ms.rasterization_samples = 1;

   /* Draw 1: initial LDDEV publish leaves g17p_ioto[0] with inline_push_count=0
    * and inline_has_draw_params=false while recording launch->inline_push_loader. */
   const uint32_t push1[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
   memcpy(desc->root.push, push1, sizeof(push1));
   const uint64_t root0 =
      hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(root0 != 0);
   gfx->root = root0;
   hk_root_mark_clean(desc);
   hk_cmd_upload_draw_params(cmd, 0, 0);
   CHECK(gfx->draw_params != 0 && gfx->g17p_draw_params_host_valid);

   const uint64_t vs_prog1 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
   const uint64_t fs_prog0 = hk_upload_usc_words(cmd, fs, &linked_fs);
   CHECK(vs_prog1 != 0 && fs_prog0 != 0);
   CHECK(gfx->g17p_ioto[0].loader != NULL);
   CHECK(gfx->g17p_ioto[0].inline_push_loader == NULL);
   CHECK(gfx->g17p_ioto[0].inline_push_count == 0);
   CHECK(!gfx->g17p_ioto[0].inline_has_draw_params);

   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   memset(fast, 0, sizeof(*fast));
   CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &linked_vs, fast));
   CHECK(fast->push_inline_imm && fast->draw_params_inline_imm &&
         fast->draw_params_ready && fast->push_bypass_ready &&
         fast->push_inline_count == 4 && fast->inline_push_loader != NULL);

   struct hk_cs cs = {0};
   cs.type = HK_CS_VDM;
   cs.start = vdm_buf;
   cs.current = vdm_buf;
   cs.end = vdm_buf + vdm_cap;
   cs.chunk.cpu = vdm_buf;
   cs.chunk.gpu = UINT64_C(0x900000);
   cs.g17p_bind_tail.valid = true;
   cs.g17p_bind_tail.state_compact = 0x12340;
   cs.g17p_bind_tail.fs_program = fs_prog0;
   cs.g17p_bind_tail.viewport_count = 1;
   cs.g17p_primitive_bound = 16;
   cmd->current_cs.gfx = &cs;

   fast->cs = &cs;
   fast->cs_chunk_gpu = cs.chunk.gpu;
   vk_dynamic_graphics_state_clear_dirty(dyn);
   gfx->dirty = 0;
   gfx->shaders_dirty = 0;
   gfx->linked_dirty = 0;
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = desc->non_dynbuf_generation;
   fast->vertex_buffer_generation = gfx->vertex_buffer_generation;
   fast->root = root0;
   fast->sync_epoch = cmd->sync.epoch;
   fast->bind_tail_compact = cs.g17p_bind_tail.state_compact;
   fast->is_native_agx3 = true;
   fast->root_growth_ok = true;
   fast->uses_base_param = true;
   fast->last_base_vertex = 0;
   fast->last_base_instance = 0;
   fast->topology = (uint8_t)AGX_PRIMITIVE_TRIANGLES;
   fast->draw_header_word =
      (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16) |
      ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8);
   fast->vdm_words[0] = AGX_VDM_STATE_UPDATE_HEADER;
   fast->valid = true;

   /* Draw 2: fast->push_inline_imm bypass writes V2 and draw params (3, 9). */
   const uint32_t push2[4] = {0xaaaa0001u, 0xbbbb0002u, 0xcccc0003u, 0xdddd0004u};
   memcpy(desc->root.push, push2, sizeof(push2));
   hk_root_mark_push_dirty(desc);
   hk_CmdDraw(cb, 6, 1, 3, 9);
   CHECK(fast->valid);
   const uint64_t ioto_va_2 = gfx->g17p_ioto[0].loader_program;
   CHECK(ioto_va_2 != 0 && ioto_va_2 != vs_prog1);
   CHECK(gfx->g17p_ioto[0].loader == NULL);
   CHECK(gfx->g17p_ioto[0].inline_push_loader == fast->inline_push_loader);
   CHECK(gfx->g17p_ioto[0].loader_range_count == 0);
   CHECK(gfx->g17p_ioto[0].inline_push_count == 4);
   CHECK(gfx->g17p_ioto[0].inline_has_draw_params);

   /* Draw 3: indirect (!host_valid) draw publishes via LDDEV loader and demotes
    * Draw 2's inline-push MRU entry into g17p_ioto[0].history[0]. */
   gfx->draw_params = UINT64_C(0x700000);
   gfx->g17p_draw_params_host_valid = false;
   const uint64_t ioto_va_3 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
   CHECK(ioto_va_3 != 0 && ioto_va_3 != ioto_va_2);
   CHECK(gfx->g17p_ioto[0].loader != NULL);
   CHECK(gfx->g17p_ioto[0].history_count >= 1);

   /* Draw 4a: hk_g17p_inline_push_loader_publish() with zeroed push constants
    * and draw params (0, 0) MUST NOT false-hit Draw 2's program ioto_va_2. */
   const uint32_t push_zero[4] = {0, 0, 0, 0};
   memcpy(desc->root.push, push_zero, sizeof(push_zero));
   gfx->g17p_draw_params_value[0] = 0;
   gfx->g17p_draw_params_value[1] = 0;
   gfx->g17p_draw_params_host_valid = true;
   const uint64_t ioto_va_zero = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
   CHECK(ioto_va_zero != 0 && ioto_va_zero != ioto_va_2);

   /* Draw 4b: distinct non-zero push constants and draw params also miss
    * ioto_va_2 and ioto_va_zero. */
   const uint32_t push4[4] = {0x12340001u, 0x56780002u, 0x9abc0003u, 0xdef00004u};
   memcpy(desc->root.push, push4, sizeof(push4));
   gfx->g17p_draw_params_value[0] = 11;
   gfx->g17p_draw_params_value[1] = 22;
   const uint64_t ioto_va_4 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
   CHECK(ioto_va_4 != 0 && ioto_va_4 != ioto_va_2 && ioto_va_4 != ioto_va_zero);

   /* Draw 5: restoring Draw 2's push2 + (3, 9) hits ioto_va_2 in LRU history
    * with 0 new emits and restores full MRU metadata. */
   const uint32_t progs_before_hit = cmd->ioto.programs;
   const uint32_t cursor_before_hit = cmd->ioto.cursor;
   memcpy(desc->root.push, push2, sizeof(push2));
   gfx->g17p_draw_params_value[0] = 3;
   gfx->g17p_draw_params_value[1] = 9;
   const uint64_t ioto_va_2_hit = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
   CHECK(ioto_va_2_hit == ioto_va_2);
   CHECK(cmd->ioto.programs == progs_before_hit);
   CHECK(cmd->ioto.cursor == cursor_before_hit);
   CHECK(gfx->g17p_ioto[0].loader_range_count == 0);
   CHECK(gfx->g17p_ioto[0].inline_push_count == 4);
   CHECK(gfx->g17p_ioto[0].inline_has_draw_params);
   CHECK(memcmp(gfx->g17p_ioto[0].inline_push_values, push2, sizeof(push2)) == 0);
   CHECK(gfx->g17p_ioto[0].inline_draw_params[0] == 3 &&
         gfx->g17p_ioto[0].inline_draw_params[1] == 9);

   /* Draw 6: revisiting zeroed push/draw params still hits ioto_va_zero cleanly
    * (not ioto_va_2). */
   memcpy(desc->root.push, push_zero, sizeof(push_zero));
   gfx->g17p_draw_params_value[0] = 0;
   gfx->g17p_draw_params_value[1] = 0;
   const uint64_t ioto_va_zero_hit = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
   CHECK(ioto_va_zero_hit == ioto_va_zero);
   CHECK(cmd->ioto.programs == progs_before_hit);
   CHECK(cmd->ioto.cursor == cursor_before_hit);

   hk_g17p_linked_graphics_cache_finish(&f.dev, &linked_vs);
   hk_g17p_linked_graphics_cache_finish(&f.dev, &linked_fs);
   free(vs_api);
   free(fs_api);
   free(root_map);
   free(vdm_pool);
   free(vdm_buf);
   fixture_fini(&f);
   printf("PASS test_inline_push_bypass_lru_demote\n");
}

/* Only the test builds a reference program. Check the bytes at the actual
 * USC address, including the alignment gap and unused allocation tail.
 */
static void
check_m5_upload(struct test_fixture *f, bool object, bool task,
                const struct agx3_ioto_uniform_range *ranges, size_t count)
{
   struct hk_shader *s = object ? &f->obj_s : &f->mesh_s;
   struct hk_linked_shader *linked = object ? &f->obj_linked : &f->mesh_linked;
   struct hk_uploader *usc = &f->cmd.uploader.usc;
   const uint32_t before = usc->offset;
   const uint32_t offset = align(before, AGX_IOTO_PROGRAM_ALIGNMENT);
   const uint64_t va =
      hk_upload_native_mesh_program(&f->cmd, s, linked, object, task);
   CHECK(va == usc->base + offset);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));

   const enum agx_chip chip = f->dev.dev.chip;
   size_t bound;
   CHECK(agx3_g17g_graphics_program_bound(chip, ranges, count, &bound));
   CHECK(usc->offset == offset + bound && usc->offset <= usc->capacity);
   const struct agx3_g17p_graphics_program_desc d = {
      .usc_clusters = f->dev.dev.params.num_clusters_total,
      .program_va = va,
      .shader_va = linked->b.bo->va->addr + linked->b.entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = count,
      .shader_binary_size = linked->b.size,
      .scratch_size = linked->b.scratch_size,
      .nr_gprs = linked->b.nr_gprs,
      .compiler_d_valid = linked->b.g17p_compiler_d_valid,
      .compiler_d = linked->b.g17p_compiler_d,
      .threadgroup_memory_size_B = s->b.info.local_size,
   };
   struct agx3_g17p_graphics_program reference;
   CHECK(agx3_g17g_mesh_program_generate(chip, &d, object, &reference));
   CHECK(reference.length && reference.length <= bound);
   CHECK(memcmp(f->ioto_map + offset, reference.bytes, reference.length) == 0);
   for (size_t i = before; i < offset; ++i)
      CHECK(f->ioto_map[i] == 0xa5);
   for (size_t i = offset + reference.length; i < usc->offset; ++i)
      CHECK(f->ioto_map[i] == 0xa5);
}

static void
test_m5_mesh_upload(void)
{
   struct test_fixture f;
   fixture_init(&f);
   f.dev.dev.chip = f.pdev.dev.chip = AGX_CHIP_G17S;
   f.dev.dev.params.features |= DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
   f.dev.dev.params.num_clusters_total = 2;
   f.cmd.state.gfx.root = UINT64_C(0x60000000);
   f.cmd.state.gfx.mesh.grid = UINT64_C(0x70000000);
   f.obj_s.info.agx3_uses_root = true;

   struct hk_uploader *usc = &f.cmd.uploader.usc;
   usc->map = f.ioto_map;
   usc->base = f.arena_va.addr;
   usc->capacity = f.arena_va.size_B;
   memset(usc->map, 0xa5, usc->capacity);
   usc->offset = 1;

   struct agx3_ioto_uniform_range mesh[] = {
      {4, 12, f.cmd.state.gfx.root},
      {64, 8, f.mesh_code_va.addr + f.mesh_s.b.info.rodata.offset},
   };
   check_m5_upload(&f, false, false, mesh, ARRAY_SIZE(mesh));

   /* The implicit object loads a pointer to the grid. An API task shader
    * instead loads its root and constants and uses threadgroup memory. */
   const struct agx3_ioto_uniform_range object[] = {{0, 4, f.main_va.addr}};
   check_m5_upload(&f, true, false, object, ARRAY_SIZE(object));
   CHECK(memcmp(f.main_map, &f.cmd.state.gfx.mesh.grid, sizeof(uint64_t)) == 0);
   f.obj_s.b.info.local_size = 64;
   struct agx3_ioto_uniform_range task[] = {
      {0, 4, f.cmd.state.gfx.root},
      {16, 4, f.obj_code_va.addr + f.obj_s.b.info.rodata.offset},
   };
   check_m5_upload(&f, true, true, task, ARRAY_SIZE(task));

   CHECK(f.pool.mesh_bodies && f.pool.mesh_bodies[0].size &&
         f.pool.mesh_bodies[1].size);
   for (unsigned i = 1; i <= 32; ++i) {
      f.cmd.state.gfx.root += 256;
      mesh[0].address = task[0].address = f.cmd.state.gfx.root;
      f.mesh_linked.b.entry_offset = (i & 1) ? 0x80 : 0x100;
      f.obj_s.b.info.local_size = (i & 1) ? 128 : 64;
      check_m5_upload(&f, false, false, mesh, ARRAY_SIZE(mesh));
      check_m5_upload(&f, true, true, task, ARRAY_SIZE(task));
   }
   /* Reuse should keep the original CPU template intact. */
   CHECK(f.pool.mesh_bodies[0].ranges[0].address == UINT64_C(0x60000000));
   CHECK(f.pool.mesh_bodies[1].ranges[0].address == UINT64_C(0x60000000));

   /* A linked binary extending past its BO must fail before allocation. */
   const uint32_t before = usc->offset;
   f.mesh_linked.b.size = f.mesh_linked_bo.size - f.mesh_linked.b.entry_offset + 1;
   CHECK(!hk_upload_native_mesh_program(&f.cmd, &f.mesh_s, &f.mesh_linked,
                                         false, false));
   CHECK(f.cmd.vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
   CHECK(usc->offset == before);
   for (size_t i = before; i < usc->capacity; ++i)
      CHECK(f.ioto_map[i] == 0xa5);
   fixture_fini(&f);
}

int
main(void)
{
   test_m5_mesh_upload();
   test_mesh_and_object_loader_caching();
   test_g17p_mesh_object_nir_fastpath();
   test_vdm_mesh_state_elision();
   test_mesh_skip_marks_stream_linked_and_patch_bo();
   test_mesh_skip_decision_logic();
   test_mesh_cprog_loader_caching();
   test_inline_push_bypass_lru_demote();
   return 0;
}
