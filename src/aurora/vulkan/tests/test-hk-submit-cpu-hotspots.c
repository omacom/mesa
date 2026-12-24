/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for Borealis CPU submission hotspots:
 * 1. hk_g17p_vdm_lookup() 4-entry VDM span MRU and stream/main BO cache across
 *    recording (bind=true), non-simultaneous submit (bind=false), and
 *    SIMULTANEOUS_USE read-only submit paths.
 * 2. hk_update_fast_linked() 4-entry per-stage MRU cache avoiding lock-free
 *    table lookups when alternating between 2..4 pipelines or variants.
 * 3. hk_vs_link_key_build() fused single-pass attribute key builder bit-for-bit
 *    equivalence across alignment, robustness, sparse masks, and legacy VB
 *    unaligned-slot cases.
 */

/* Match the NIR library's build mode when including hk_cmd_draw.c.
 * CHECK below still evaluates every test in release builds. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../hk_cmd_draw.c"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct submit_cpu_fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
};

static void
fixture_init(struct submit_cpu_fixture *f)
{
   memset(f, 0, sizeof(*f));
   f->pdev.dev.chip = AGX_CHIP_G17P;
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();

   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&f->cmd.control_streams);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.streams.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.vdm.bos);
}

static void
test_vdm_lookup_caches(void)
{
   struct submit_cpu_fixture f;
   fixture_init(&f);

   /* Six distinct VDM slab spans leased by the command buffer. */
   struct hk_vdm_allocation allocs[6];
   memset(allocs, 0, sizeof(allocs));
   for (unsigned i = 0; i < ARRAY_SIZE(allocs); ++i) {
      allocs[i].addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x100000000) +
                       (uint64_t)i * 0x10000;
      allocs[i].size = 0x4000;
      allocs[i].alias = AGX_G17P_VDM_ALIAS_BASE + (uint64_t)i * 0x4000;
      list_addtail(&allocs[i].link, &f.cmd.vdm_allocations);
   }

   /* Three disjoint stream/main BOs: two inside the direct payload aperture
    * and one above AGX_G17P_VDM_USER_LIMIT with a low alias. */
   struct hk_cmd_bo stream_bo0 = {
      .addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x40000000),
      .size = 0x10000,
      .stream_only = true,
   };
   struct hk_cmd_bo stream_bo1 = {
      .addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x40010000),
      .size = 0x10000,
      .stream_only = true,
   };
   struct hk_cmd_bo high_main_bo = {
      .addr = AGX_G17P_VDM_USER_LIMIT + UINT64_C(0x200000),
      .size = 0x20000,
      .g17p_vdm_alias = AGX_G17P_VDM_ALIAS_BASE + UINT64_C(0x100000),
   };
   list_addtail(&stream_bo0.link, &f.cmd.uploader.main.bos);
   list_addtail(&stream_bo1.link, &f.cmd.uploader.main.bos);
   list_addtail(&high_main_bo.link, &f.cmd.uploader.main.bos);
   f.cmd.uploader.streams.current_bo = &stream_bo1;
   f.cmd.uploader.main.current_bo = &high_main_bo;

   /* Record-time lookups (bind=true) populate the 4-entry VDM span MRU. */
   for (unsigned i = 0; i < 4; ++i) {
      const uint64_t off = 0x100 + i * 0x40;
      const uint64_t got = hk_g17p_vdm_compact(&f.cmd, allocs[i].addr + off);
      const uint64_t expect =
         (allocs[i].alias + off) - AGX_G17P_VDM_USER_BASE;
      CHECK(got == expect);
   }
   CHECK(f.cmd.g17p_vdm_last_allocation == &allocs[3]);
   CHECK(f.cmd.g17p_vdm_recent_allocations[0] == &allocs[2]);
   CHECK(f.cmd.g17p_vdm_recent_allocations[1] == &allocs[1]);
   CHECK(f.cmd.g17p_vdm_recent_allocations[2] == &allocs[0]);

   /* Alternating between stream BOs, high main BO, and VDM spans keeps all
    * 4 VDM spans cached while populating the BO cache separately. */
   for (unsigned iter = 0; iter < 8; ++iter) {
      const unsigned idx = iter & 3;
      const uint64_t off = 0x80 + iter * 16;

      CHECK(hk_g17p_vdm_compact(&f.cmd, stream_bo1.addr + off) ==
            (stream_bo1.addr + off) - AGX_G17P_VDM_USER_BASE);
      CHECK(hk_g17p_vdm_compact(&f.cmd, stream_bo0.addr + off) ==
            (stream_bo0.addr + off) - AGX_G17P_VDM_USER_BASE);
      CHECK(hk_g17p_vdm_compact(&f.cmd, high_main_bo.addr + off) ==
            (high_main_bo.g17p_vdm_alias + off) - AGX_G17P_VDM_USER_BASE);

      const uint64_t vdm_got =
         hk_g17p_vdm_compact(&f.cmd, allocs[idx].addr + off);
      CHECK(vdm_got == (allocs[idx].alias + off) - AGX_G17P_VDM_USER_BASE);
      CHECK(f.cmd.g17p_vdm_last_allocation == &allocs[idx]);
   }
   CHECK(f.cmd.g17p_vdm_recent_bos[0] == &high_main_bo);
   CHECK(f.cmd.g17p_vdm_recent_bos[1] == &stream_bo0);
   CHECK(f.cmd.g17p_vdm_recent_bos[2] == &stream_bo1);

   /* Non-SIMULTANEOUS_USE submit lookups (bind=false) update the MRU cleanly
    * when translating spans outside the current 4-entry set. */
   CHECK(!(f.cmd.usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT));
   const uint64_t alias4 = hk_g17p_vdm_alias(&f.cmd, allocs[4].addr + 0x200);
   CHECK(alias4 == allocs[4].alias + 0x200);
   CHECK(f.cmd.g17p_vdm_last_allocation == &allocs[4]);

   const uint64_t stream_alias =
      hk_g17p_vdm_alias(&f.cmd, stream_bo0.addr + 0x40);
   CHECK(stream_alias == stream_bo0.addr + 0x40);
   CHECK(f.cmd.g17p_vdm_recent_bos[0] == &stream_bo0);

   /* SIMULTANEOUS_USE submit lookups (bind=false) must stay strictly read-only
    * while still translating spans and BOs accurately. */
   f.cmd.usage_flags |= VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   struct hk_vdm_allocation *saved_last = f.cmd.g17p_vdm_last_allocation;
   struct hk_vdm_allocation *saved_recent[3];
   memcpy(saved_recent, f.cmd.g17p_vdm_recent_allocations, sizeof(saved_recent));
   struct hk_cmd_bo *saved_bos[4];
   memcpy(saved_bos, f.cmd.g17p_vdm_recent_bos, sizeof(saved_bos));

   CHECK(hk_g17p_vdm_alias(&f.cmd, allocs[5].addr + 0x300) ==
         allocs[5].alias + 0x300);
   CHECK(hk_g17p_vdm_alias(&f.cmd, stream_bo1.addr + 0x80) ==
         stream_bo1.addr + 0x80);
   CHECK(hk_g17p_vdm_alias(&f.cmd, high_main_bo.addr + 0x100) ==
         high_main_bo.g17p_vdm_alias + 0x100);

   CHECK(f.cmd.g17p_vdm_last_allocation == saved_last);
   CHECK(memcmp(f.cmd.g17p_vdm_recent_allocations, saved_recent,
                sizeof(saved_recent)) == 0);
   CHECK(memcmp(f.cmd.g17p_vdm_recent_bos, saved_bos, sizeof(saved_bos)) == 0);

   printf("PASS test_vdm_lookup_caches\n");
}

static void
seed_fast_link_variant(struct hk_shader *shader,
                       struct hk_linked_shader *linked, const void *key,
                       size_t key_size)
{
   const uint8_t idx = shader->linked.fast_count;
   CHECK(idx < HK_SHADER_FAST_LINK_SLOTS);
   memcpy(&linked->fast_key, key, key_size);
   linked->fast_key_hash = hk_shader_fast_link_key_hash(key, key_size);
   shader->linked.fast[idx] = linked;
   shader->linked.fast_hash[idx] = linked->fast_key_hash;
   shader->linked.fast_count = idx + 1;
}

static void
test_fast_link_mru(void)
{
   struct submit_cpu_fixture f;
   fixture_init(&f);

   /* 5 VS pipelines (0..3 fit in MRU; 4 tests eviction) plus a 2nd variant on
    * vs[0] to exercise same-shader multi-variant MRU lookup. */
   struct hk_shader vs[5];
   struct hk_linked_shader vs_linked[6];
   struct hk_fast_link_key_vs vs_keys[6];
   memset(vs, 0, sizeof(vs));
   memset(vs_linked, 0, sizeof(vs_linked));
   memset(vs_keys, 0, sizeof(vs_keys));

   for (unsigned i = 0; i < 5; ++i) {
      vs[i].info.stage = MESA_SHADER_VERTEX;
      vs_keys[i].prolog.hw = true;
      vs_keys[i].prolog.uniform_base = (uint8_t)(i * 2);
      vs_keys[i].uvs_flat = UINT64_C(1) << i;
      seed_fast_link_variant(&vs[i], &vs_linked[i], &vs_keys[i],
                             sizeof(vs_keys[i]));
   }
   vs_keys[5] = vs_keys[0];
   vs_keys[5].prolog.sw_index_size_B = 4;
   seed_fast_link_variant(&vs[0], &vs_linked[5], &vs_keys[5],
                          sizeof(vs_keys[5]));

   /* Warm the 4-entry VS MRU with vs[0..3]. */
   for (unsigned i = 0; i < 4; ++i) {
      f.cmd.state.gfx.linked_dirty = 0;
      CHECK(hk_update_fast_linked(&f.cmd, &vs[i], &vs_keys[i]));
      CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[i]);
      CHECK(f.cmd.state.gfx.linked_dirty == BITFIELD_BIT(MESA_SHADER_VERTEX));
      CHECK(f.cmd.state.gfx.fast_link_vs.valid);
      CHECK(f.cmd.state.gfx.fast_link_vs.shader == &vs[i]);
   }
   CHECK(f.cmd.state.gfx.fast_link_vs.recent_count == 4);

   /* Hide shader->linked.fast[] for vs[0..3] to prove subsequent alternating
    * switches are served strictly from the command-buffer 4-entry MRU with
    * zero lock-free table lookups. */
   uint8_t saved_vs_counts[4];
   for (unsigned i = 0; i < 4; ++i) {
      saved_vs_counts[i] = vs[i].linked.fast_count;
      vs[i].linked.fast_count = 0;
   }

   const unsigned order[] = {0, 2, 1, 3, 0, 1, 2, 3, 3, 1, 0};
   for (unsigned step = 0; step < ARRAY_SIZE(order); ++step) {
      const unsigned idx = order[step];
      struct hk_linked_shader *prev = f.cmd.state.gfx.linked[MESA_SHADER_VERTEX];
      f.cmd.state.gfx.linked_dirty = 0;
      CHECK(hk_update_fast_linked(&f.cmd, &vs[idx], &vs_keys[idx]));
      CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[idx]);
      CHECK(f.cmd.state.gfx.linked_dirty ==
            (prev != &vs_linked[idx] ? BITFIELD_BIT(MESA_SHADER_VERTEX) : 0));
      CHECK(f.cmd.state.gfx.fast_link_vs.recent[0].linked == &vs_linked[idx]);
   }

   /* Invalidating .valid (e.g. mesh pipeline switch) still hits recent[0]. */
   f.cmd.state.gfx.fast_link_vs.valid = false;
   f.cmd.state.gfx.linked_dirty = 0;
   CHECK(hk_update_fast_linked(&f.cmd, &vs[0], &vs_keys[0]));
   CHECK(f.cmd.state.gfx.fast_link_vs.valid);
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[0]);
   CHECK(f.cmd.state.gfx.linked_dirty == 0);

   /* Restore fast_count on vs[0], pull in a 2nd variant of vs[0] (vs_linked[5])
    * and vs[4], then hide fast_count again and alternate between both variants
    * of vs[0] strictly from MRU (skipping redundant slot-0 memcmp). */
   for (unsigned i = 0; i < 4; ++i)
      vs[i].linked.fast_count = saved_vs_counts[i];
   CHECK(hk_update_fast_linked(&f.cmd, &vs[0], &vs_keys[5]));
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[5]);
   CHECK(hk_update_fast_linked(&f.cmd, &vs[4], &vs_keys[4]));
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[4]);
   CHECK(f.cmd.state.gfx.fast_link_vs.recent_count == 4);

   vs[0].linked.fast_count = 0;
   CHECK(hk_update_fast_linked(&f.cmd, &vs[0], &vs_keys[0]));
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[0]);
   CHECK(hk_update_fast_linked(&f.cmd, &vs[0], &vs_keys[5]));
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[5]);
   CHECK(hk_update_fast_linked(&f.cmd, &vs[0], &vs_keys[0]));
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[0]);

   /* 4 FS pipelines: same MRU proof + pass-merge .valid=false recovery. */
   struct hk_shader fs[4];
   struct hk_linked_shader fs_linked[4];
   struct hk_fast_link_key_fs fs_keys[4];
   memset(fs, 0, sizeof(fs));
   memset(fs_linked, 0, sizeof(fs_linked));
   memset(fs_keys, 0, sizeof(fs_keys));

   for (unsigned i = 0; i < 4; ++i) {
      fs[i].info.stage = MESA_SHADER_FRAGMENT;
      fs_keys[i].nr_samples_shaded = i + 1;
      fs_keys[i].prolog.api_sample_mask = (uint8_t)(0xf0 | i);
      fs_keys[i].epilog.nr_samples = 1;
      seed_fast_link_variant(&fs[i], &fs_linked[i], &fs_keys[i],
                             sizeof(fs_keys[i]));
      CHECK(hk_update_fast_linked(&f.cmd, &fs[i], &fs_keys[i]));
      CHECK(f.cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] == &fs_linked[i]);
   }
   CHECK(f.cmd.state.gfx.fast_link_fs.recent_count == 4);

   for (unsigned i = 0; i < 4; ++i)
      fs[i].linked.fast_count = 0;

   for (unsigned iter = 0; iter < 8; ++iter) {
      const unsigned idx = iter & 3;
      CHECK(hk_update_fast_linked(&f.cmd, &fs[idx], &fs_keys[idx]));
      CHECK(f.cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] == &fs_linked[idx]);
   }

   f.cmd.state.gfx.fast_link_fs.valid = false;
   CHECK(hk_update_fast_linked(&f.cmd, &fs[2], &fs_keys[2]));
   CHECK(f.cmd.state.gfx.fast_link_fs.valid);
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] == &fs_linked[2]);

   /* Graphics state invalidation must clear both MRU caches. */
   f.cmd.used_gfx = true;
   hk_cmd_invalidate_graphics_state(&f.cmd);
   CHECK(!f.cmd.state.gfx.fast_link_vs.valid);
   CHECK(f.cmd.state.gfx.fast_link_vs.recent_count == 0);
   CHECK(!f.cmd.state.gfx.fast_link_fs.valid);
   CHECK(f.cmd.state.gfx.fast_link_fs.recent_count == 0);

   printf("PASS test_fast_link_mru\n");
}

/* Reference implementation of the original multi-loop hk_vs_link_key_build()
 * prolog attribute section to assert bit-for-bit key equivalence. */
static void
reference_vs_link_key_build(struct hk_device *dev, struct hk_shader *sw_vs,
                            bool hw, enum mesa_prim prim, bool flatshade_first,
                            bool indexed, enum agx_index_size index_size,
                            bool restart,
                            const struct vk_vertex_input_state *vi,
                            const uint16_t *vi_binding_strides,
                            const struct hk_addr_range *vb,
                            VkPipelineRobustnessBufferBehaviorEXT vi_robustness,
                            struct hk_fast_link_key_vs *key)
{
   *key = (struct hk_fast_link_key_vs){
      .prolog.hw = hw,
      .prolog.robustness.level =
         hk_vertex_robustness_level(dev, sw_vs, vi_robustness),
      .prolog.robustness.soft_fault = agx_has_soft_fault(&dev->dev),
      .prolog.static_vi = !sw_vs->info.vs.use_prolog,
   };

   if (mesa_prim_has_adjacency(prim)) {
      if (restart)
         prim = u_decomposed_prim(prim);
      if (hk_vs_link_key_uses_topology(dev)) {
         key->prolog.adjacency = prim;
         key->prolog.flatshade_first =
            prim == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY && flatshade_first;
      }
   }

   if (key->prolog.adjacency || !key->prolog.hw) {
      key->prolog.sw_index_size_B =
         indexed ? agx_index_size_to_B(index_size) : 0;
   }

   if (sw_vs->info.vs.use_prolog || !hw || key->prolog.adjacency) {
      key->prolog.uniform_base =
         (sw_vs->info.agx3_indexed_sampler_valid
             ? AGX_ABI_G17P_TEXTURE_POINTER_HALFS : 0) +
         (sw_vs->info.agx3_gen1_fragment_rq ? 168 : 0);
      BITSET_COPY(key->prolog.component_mask,
                  sw_vs->info.vs.attrib_components_read);
   }

   if (sw_vs->info.vs.use_prolog) {
      agx_fill_velem_keys(vi, sw_vs->info.vs.attribs_read,
                          key->prolog.attribs);

      u_foreach_bit(a, vi->attributes_valid) {
         if (!(sw_vs->info.vs.attribs_read & BITFIELD64_BIT(a)))
            continue;
         unsigned slot = util_bitcount64(sw_vs->info.vs.attribs_read &
                                         BITFIELD64_MASK(a));
         key->prolog.attribs[slot].stride =
            vi_binding_strides[vi->attributes[a].binding];
      }

      if (vb) {
         u_foreach_bit(slot, hk_vi_unaligned_slots(vi, vi_binding_strides, vb,
                                                   sw_vs->info.vs.attribs_read))
            key->prolog.attribs[slot].unaligned = true;
      }

      uint32_t binding_align4_mask = 0;
      if (key->prolog.robustness.level == AGX_ROBUSTNESS_DISABLED &&
          !dev->vk.enabled_features.legacyVertexAttributes) {
         u_foreach_bit(a, vi->attributes_valid) {
            const struct vk_vertex_attribute_state attr = vi->attributes[a];
            if (attr.binding >= 32 || (attr.offset & 3u) != 0)
               continue;
            const enum pipe_format pfmt = hk_format_to_pipe_format(attr.format);
            const enum pipe_format ifmt = agx_vbo_internal_format(pfmt);
            if (ifmt != PIPE_FORMAT_NONE &&
                util_format_get_blocksize(ifmt) >= 4)
               binding_align4_mask |= BITFIELD_BIT(attr.binding);
         }
      }
      u_foreach_bit(a, vi->attributes_valid) {
         if (!(sw_vs->info.vs.attribs_read & BITFIELD64_BIT(a)))
            continue;
         unsigned slot = util_bitcount64(sw_vs->info.vs.attribs_read &
                                         BITFIELD64_MASK(a));
         const unsigned b = vi->attributes[a].binding;
         if (b >= 32 || !(binding_align4_mask & BITFIELD_BIT(b)))
            key->prolog.attribs[slot].has_offset = false;
      }
   }
}

static void
check_vs_key_equiv(struct hk_device *dev, struct hk_shader *vs, bool hw,
                   const struct vk_vertex_input_state *vi,
                   const uint16_t *strides, const struct hk_addr_range *vb,
                   VkPipelineRobustnessBufferBehaviorEXT rob)
{
   struct hk_fast_link_key_vs got, ref;
   memset(&got, 0xa5, sizeof(got));
   memset(&ref, 0x5a, sizeof(ref));

   hk_vs_link_key_build(dev, vs, hw, MESA_PRIM_TRIANGLES, true, true,
                        AGX_INDEX_SIZE_U32, false, vi, strides, vb, rob, &got);
   reference_vs_link_key_build(dev, vs, hw, MESA_PRIM_TRIANGLES, true, true,
                               AGX_INDEX_SIZE_U32, false, vi, strides, vb, rob,
                               &ref);
   CHECK(memcmp(&got, &ref, sizeof(got)) == 0);
}

static void
test_vs_link_key_build_equivalence(void)
{
   struct submit_cpu_fixture f;
   fixture_init(&f);

   struct hk_shader vs;
   memset(&vs, 0, sizeof(vs));
   vs.info.stage = MESA_SHADER_VERTEX;
   vs.info.vs.use_prolog = true;
   vs.info.agx3_indexed_sampler_valid = true;
   BITSET_SET(vs.info.vs.attrib_components_read, 0);
   BITSET_SET(vs.info.vs.attrib_components_read, 4);

   /* Case 1: Mixed bindings:
    *  - binding 0: 2-byte attr BEFORE 4-byte attr (align4 set later in pass)
    *  - binding 1: ONLY 1-byte / 2-byte attrs (must clear has_offset!)
    *  - binding 2: read 2-byte attr + UNREAD 4-byte attr (must keep has_offset!)
    *  - binding 3: offset > UINT16_MAX (must have has_offset=false)
    *  - binding 31: instanced with divisor=3, 4-byte aligned. */
   struct vk_vertex_input_state vi;
   memset(&vi, 0, sizeof(vi));
   vi.bindings_valid = BITFIELD_BIT(0) | BITFIELD_BIT(1) | BITFIELD_BIT(2) |
                       BITFIELD_BIT(3) | BITFIELD_BIT(31);
   vi.bindings[0] = (struct vk_vertex_binding_state){.stride = 24, .divisor = 1};
   vi.bindings[1] = (struct vk_vertex_binding_state){.stride = 6, .divisor = 1};
   vi.bindings[2] = (struct vk_vertex_binding_state){.stride = 12, .divisor = 1};
   vi.bindings[3] = (struct vk_vertex_binding_state){.stride = 16, .divisor = 1};
   vi.bindings[31] = (struct vk_vertex_binding_state){
      .stride = 32,
      .divisor = 3,
      .input_rate = VK_VERTEX_INPUT_RATE_INSTANCE,
   };

   vi.attributes_valid = BITFIELD_BIT(0) | BITFIELD_BIT(1) | BITFIELD_BIT(2) |
                         BITFIELD_BIT(3) | BITFIELD_BIT(4) | BITFIELD_BIT(5) |
                         BITFIELD_BIT(6) | BITFIELD_BIT(10);
   vi.attributes[0] = (struct vk_vertex_attribute_state){
      .binding = 0, .format = VK_FORMAT_R8G8_UNORM, .offset = 0,
   };
   vi.attributes[1] = (struct vk_vertex_attribute_state){
      .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 4,
   };
   vi.attributes[2] = (struct vk_vertex_attribute_state){
      .binding = 1, .format = VK_FORMAT_R8_UNORM, .offset = 0,
   };
   vi.attributes[3] = (struct vk_vertex_attribute_state){
      .binding = 1, .format = VK_FORMAT_R8G8_UNORM, .offset = 2,
   };
   vi.attributes[4] = (struct vk_vertex_attribute_state){
      .binding = 2, .format = VK_FORMAT_R8G8_UNORM, .offset = 0,
   };
   vi.attributes[5] = (struct vk_vertex_attribute_state){
      .binding = 2, .format = VK_FORMAT_R32G32_SFLOAT, .offset = 4,
   };
   vi.attributes[6] = (struct vk_vertex_attribute_state){
      .binding = 3, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 70000,
   };
   vi.attributes[10] = (struct vk_vertex_attribute_state){
      .binding = 31, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 16,
   };

   uint16_t strides[MESA_VK_MAX_VERTEX_BINDINGS];
   memset(strides, 0, sizeof(strides));
   strides[0] = 28;
   strides[1] = 6;
   strides[2] = 16;
   strides[3] = 16;
   strides[31] = 48;

   /* Sparse attribs_read omitting attr 5 (unread 4-byte attr on binding 2) and
    * including bit 7 (absent from attributes_valid) to test slot numbering. */
   vs.info.vs.attribs_read = BITFIELD64_BIT(0) | BITFIELD64_BIT(1) |
                             BITFIELD64_BIT(2) | BITFIELD64_BIT(3) |
                             BITFIELD64_BIT(4) | BITFIELD64_BIT(6) |
                             BITFIELD64_BIT(7) | BITFIELD64_BIT(10);

   check_vs_key_equiv(&f.dev, &vs, true, &vi, strides, NULL,
                      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT);
   check_vs_key_equiv(&f.dev, &vs, false, &vi, strides, NULL,
                      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT);

   /* Verify specific expected has_offset decisions explicitly. */
   struct hk_fast_link_key_vs key;
   hk_vs_link_key_build(&f.dev, &vs, true, MESA_PRIM_TRIANGLES, true, false,
                        AGX_INDEX_SIZE_U32, false, &vi, strides, NULL,
                        VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT,
                        &key);
   CHECK(key.prolog.attribs[0].has_offset);  /* binding 0: 2B before 4B */
   CHECK(key.prolog.attribs[0].stride == 28);
   CHECK(key.prolog.attribs[1].has_offset);  /* binding 0: 4B */
   CHECK(!key.prolog.attribs[2].has_offset); /* binding 1: 1B/2B only */
   CHECK(!key.prolog.attribs[3].has_offset); /* binding 1: 1B/2B only */
   CHECK(key.prolog.attribs[4].has_offset);  /* binding 2: unread 4B attr 5 */
   CHECK(!key.prolog.attribs[5].has_offset); /* binding 3: offset > UINT16_MAX */
   /* Slot 6 is attr 7 (not in attributes_valid), slot 7 is attr 10 (binding 31). */
   CHECK(key.prolog.attribs[6].format == PIPE_FORMAT_NONE);
   CHECK(key.prolog.attribs[7].binding == 31);
   CHECK(key.prolog.attribs[7].has_offset);
   CHECK(key.prolog.attribs[7].instanced);
   CHECK(key.prolog.attribs[7].divisor == 3);
   CHECK(key.prolog.attribs[7].stride == 48);

   /* Robust buffer access mode. */
   f.dev.vk.enabled_features.robustBufferAccess = true;
   check_vs_key_equiv(&f.dev, &vs, true, &vi, strides, NULL,
                      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT);
   f.dev.vk.enabled_features.robustBufferAccess = false;

   /* Legacy vertex attributes with aligned and unaligned VBs/strides. */
   struct hk_addr_range vb[AGX_MAX_VBUFS];
   memset(vb, 0, sizeof(vb));
   vb[0].addr = 0x10002; /* 2-byte aligned: unaligned for R32G32B32_SFLOAT! */
   vb[1].addr = 0x20001; /* 1-byte aligned: unaligned for R8G8_UNORM! */
   vb[2].addr = 0x30000; /* 4-byte aligned */
   vb[3].addr = 0x40000;
   vb[31].addr = 0x50000;
   strides[2] = 14; /* 2-byte aligned stride */

   f.dev.vk.enabled_features.legacyVertexAttributes = true;
   check_vs_key_equiv(&f.dev, &vs, true, &vi, strides, vb,
                      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT);
   f.dev.vk.enabled_features.legacyVertexAttributes = false;

   printf("PASS test_vs_link_key_build_equivalence\n");
}

int
main(void)
{
   test_vdm_lookup_caches();
   test_fast_link_mru();
   test_vs_link_key_build_equivalence();
   return 0;
}
