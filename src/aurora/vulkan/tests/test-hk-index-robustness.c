/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "agx_vdm_hal200_direct_draw_core.h"
#include "libagx_dgc.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void
init_cmd(struct hk_device *dev, struct hk_cmd_buffer *cmd, enum agx_chip chip,
         bool robust)
{
   memset(dev, 0, sizeof(*dev));
   memset(cmd, 0, sizeof(*cmd));
   dev->dev.chip = chip;
   dev->vk.enabled_features.robustBufferAccess = robust;
   dev->vk.enabled_features.robustBufferAccess2 = robust;
   cmd->vk.base.device = &dev->vk;
}

int
main(void)
{
   struct hk_device dev;
   struct hk_cmd_buffer cmd;

   /* With robustness enabled, G17P (HAL200), M5 (G17G/G17S/G17C), and G18G
    * (HAL300) bound aligned 16/32-bit indirect draws within 32-bit byte bounds
    * in hardware; oversized, unaligned, and 8-bit indirect draws take the
    * software rewrite path. */
   static const enum agx_chip native_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < sizeof(native_chips) / sizeof(native_chips[0]);
        ++i) {
      assert(agx_chip_vdm_indirect_index_bounds(native_chips[i]));
      init_cmd(&dev, &cmd, native_chips[i], true);

      struct agx_draw ind_u32 = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), UINT32_C(0xfffffffc),
         AGX_INDEX_SIZE_U32, false);
      assert(!hk_needs_index_robustness(&cmd, &ind_u32, NULL));

      struct agx_draw ind_u16 = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), UINT32_C(0xfffffffc),
         AGX_INDEX_SIZE_U16, true);
      assert(!hk_needs_index_robustness(&cmd, &ind_u16, NULL));

      struct agx_draw ind_u16_unaligned = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), 6, AGX_INDEX_SIZE_U16,
         false);
      assert(hk_needs_index_robustness(&cmd, &ind_u16_unaligned, NULL));

      /* A 16-bit index buffer may start at 2 mod 4: the dword bound would
       * then cover the two bytes before it. */
      struct agx_draw ind_u16_base2 = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000002), 8, AGX_INDEX_SIZE_U16,
         false);
      assert(hk_needs_index_robustness(&cmd, &ind_u16_base2, NULL));

      struct agx_draw ind_u8 = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), 16, AGX_INDEX_SIZE_U8,
         false);
      assert(hk_needs_index_robustness(&cmd, &ind_u8, NULL));

      struct agx_draw ind_4gib = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), UINT64_C(1) << 32,
         AGX_INDEX_SIZE_U32, false);
      assert(hk_needs_index_robustness(&cmd, &ind_4gib, NULL));

      struct agx_draw ind_16gib = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), UINT64_C(1) << 34,
         AGX_INDEX_SIZE_U32, false);
      assert(hk_needs_index_robustness(&cmd, &ind_16gib, NULL));
   }

   /* Every other generation keeps the software rewrite for robust indirect
    * draws. */
   static const enum agx_chip rewrite_chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14X,
   };
   for (unsigned i = 0; i < sizeof(rewrite_chips) / sizeof(rewrite_chips[0]);
        ++i) {
      assert(!agx_chip_vdm_indirect_index_bounds(rewrite_chips[i]));
      init_cmd(&dev, &cmd, rewrite_chips[i], true);
      struct agx_draw ind_u32 = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), UINT32_C(0xfffffffc),
         AGX_INDEX_SIZE_U32, false);
      assert(hk_needs_index_robustness(&cmd, &ind_u32, NULL));
   }

   /* G18G has the HAL300 stream-link continuation for empty rewritten draws,
    * so oversized bindings without robustness route to the rewrite just like
    * M5, including an empty conditional direct record. */
   init_cmd(&dev, &cmd, AGX_CHIP_G18G, false);
   {
      struct agx_draw ind_16gib_p4 = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000),
         (UINT64_C(1) << 34) + 4, AGX_INDEX_SIZE_U32, false);
      assert(hk_needs_index_robustness(&cmd, &ind_16gib_p4, NULL));
      struct agx_draw empty_direct = agx_draw_indexed(
         0, 1, 0, 0, 0, UINT64_C(0x100000000), (UINT64_C(1) << 34) + 4,
         AGX_INDEX_SIZE_U32, false);
      assert(hk_needs_index_robustness(&cmd, &ind_16gib_p4, &empty_direct));
   }

   /* All AGX3 path chips with stream-link continuations admit both
    * representable and oversized bindings into the rewrite. */
   {
      struct agx_draw representable = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), 0x1000,
         AGX_INDEX_SIZE_U32, false);
      struct agx_draw oversized = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000),
         (UINT64_C(1) << 34) + 4, AGX_INDEX_SIZE_U32, false);

      static const enum agx_chip admitted[] = {
         AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
         AGX_CHIP_G18G,
      };
      for (unsigned i = 0; i < sizeof(admitted) / sizeof(admitted[0]); ++i) {
         init_cmd(&dev, &cmd, admitted[i], true);
         assert(hk_robust_index_rewrite_admitted(&dev, representable,
                                                 AGX_PRIMITIVE_TRIANGLES));
         assert(hk_robust_index_rewrite_admitted(&dev, oversized,
                                                 AGX_PRIMITIVE_TRIANGLES));
      }
   }

   /* The bound the hardware reads is the size word both record families
    * emit: a 0x1000-byte range is 0x400 dwords, word 0x3ff, and a 2 mod 4
    * base adds the dword it straddles. */
   for (unsigned base_mod = 0; base_mod <= 2; base_mod += 2) {
      const uint64_t ib = UINT64_C(0x100000000) + base_mod;
      const uint32_t expect = base_mod ? 0x400 : 0x3ff;

      struct agx_draw d = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), ib, 0x1000, AGX_INDEX_SIZE_U16, false);
      uint32_t size_word = 0;
      assert(agx_draw_indirect_index_buffer_size_word(d, &size_word));
      assert(size_word == expect);

      /* HAL300 (M5): State Update, header, IB, A, Unk 2, then the size. */
      struct agx_vdm_index_list_indirect_words hal300;
      assert(agx_vdm_index_list_indirect_pack_words(
         AGX_CHIP_G17C, 3, true, false, AGX_VDM_INDEX_LIST_INDEX_SIZE_U16, ib,
         UINT64_C(0x200000000), 0xffff, size_word, &hal300));
      assert(hal300.count == 9 && hal300.words[6] == 7u &&
             hal300.words[7] == expect);

      /* HAL200 (G17P family): selector, State Update, header, IB, A, then
       * the size, with no Unk 2 word. */
      const struct agx_vdm_hal200_indirect_draw_fields fields = {
         .draw_state_context_offset = 4,
         .primitive = 3,
         .indexed = true,
         .index_size_B = 2,
         .restart_index = 0xffff,
         .index_buffer = ib,
         .index_buffer_range_B = 0x1000,
         .indirect_buffer = UINT64_C(0x200000000),
      };
      struct agx_vdm_hal200_indirect_draw hal200;
      assert(agx_vdm_hal200_indirect_draw_pack(AGX_CHIP_G17P, &fields,
                                               &hal200));
      uint32_t hal200_word;
      memcpy(&hal200_word, hal200.bytes + 4 + 4 * 6, 4);
      assert(hal200.length == AGX_VDM_HAL200_INDIRECT_INDEXED_DRAW_LENGTH &&
             hal200_word == expect);
   }

   /* Oversized (> UINT32_MAX * 4) indirect and conditionally lowered direct
    * draws must always lower through the software rewrite even when no
    * robustness features are enabled, including a 1-point U32 draw at
    * firstIndex = 0 with a 16 GiB + 4 binding. */
   for (unsigned r = 0; r < 2; ++r) {
      const bool robust = r != 0;
      for (unsigned c = 0; c < 2; ++c) {
         const enum agx_chip chip = c == 0 ? AGX_CHIP_G17C : AGX_CHIP_G17P;
         init_cmd(&dev, &cmd, chip, robust);

         const uint64_t range_16gib_p4 = (UINT64_C(1) << 34) + 4;
         struct agx_draw cond_direct = agx_draw_indexed(
            1, 1, 0, 0, 0, UINT64_C(0x100000000), range_16gib_p4,
            AGX_INDEX_SIZE_U32, false);
         struct agx_draw cond_indirect = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), range_16gib_p4,
            AGX_INDEX_SIZE_U32, false);
         assert(hk_needs_index_robustness(&cmd, &cond_indirect, &cond_direct));
         assert(hk_needs_index_robustness(&cmd, &cond_indirect, NULL));

         const uint64_t range_16gib = UINT64_C(1) << 34;
         struct agx_draw cond_direct_16g = agx_draw_indexed(
            3, 1, 0, 0, 0, UINT64_C(0x100000000), range_16gib,
            AGX_INDEX_SIZE_U32, false);
         struct agx_draw cond_indirect_16g = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), range_16gib,
            AGX_INDEX_SIZE_U32, false);
         assert(
            hk_needs_index_robustness(&cmd, &cond_indirect_16g, &cond_direct_16g));

         /* In-bounds encodable binding (4 GiB) whose accessed span stays within
          * 32-bit byte addressing skips rewrite. */
         struct agx_draw cond_direct_4g = agx_draw_indexed(
            1, 1, 0, 0, 0, UINT64_C(0x100000000), UINT64_C(1) << 32,
            AGX_INDEX_SIZE_U32, false);
         struct agx_draw cond_indirect_4g = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), UINT64_C(1) << 32,
            AGX_INDEX_SIZE_U32, false);
         assert(
            !hk_needs_index_robustness(&cmd, &cond_indirect_4g, &cond_direct_4g));

         /* In-bounds 4 GiB + 4 binding with firstIndex at 4 GiB exceeds 32-bit
          * byte addressing from the unrelocated base and must take the 64-bit
          * software rewrite rather than the native indirect packet. */
         const uint64_t range_4gib_p4 = (UINT64_C(1) << 32) + 4;
         struct agx_draw cond_direct_4g_hi = agx_draw_indexed(
            1, 1, UINT32_C(0x40000000), 0, 0, UINT64_C(0x100000000),
            range_4gib_p4, AGX_INDEX_SIZE_U32, false);
         struct agx_draw cond_indirect_4g_hi = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), range_4gib_p4,
            AGX_INDEX_SIZE_U32, false);
         assert(hk_needs_index_robustness(&cmd, &cond_indirect_4g_hi,
                                          &cond_direct_4g_hi));
      }
   }

   /* With VK_EXT_pipeline_robustness enabled on the device, index robustness
    * follows the bound vertex shader's per-pipeline vertex_inputs level
    * rather than pessimistically forcing robustness on every draw. */
   {
      struct hk_api_shader api_vs;
      struct agx_draw ind_u32 = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), 0x1000,
         AGX_INDEX_SIZE_U32, false);
      struct agx_draw direct_oob = agx_draw_indexed(
         6, 1, 0, 0, 0, UINT64_C(0x100000000), 8, AGX_INDEX_SIZE_U32, false);
      struct agx_draw oversized = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000),
         (UINT64_C(1) << 34) + 4, AGX_INDEX_SIZE_U32, false);

      init_cmd(&dev, &cmd, AGX_CHIP_G17P, false);
      dev.vk.enabled_features.pipelineRobustness = true;

      /* Where the VDM bounds indirect index fetches in hardware, an aligned
       * indirect draw never needs the software rewrite, robust or not; the
       * direct draw below still follows the robustness level. */
      const bool hw_index_bounds =
         agx_chip_vdm_indirect_index_bounds(AGX_CHIP_G17P);

      memset(&api_vs, 0, sizeof(api_vs));
      api_vs.vk.stage = MESA_SHADER_VERTEX;
      api_vs.variants[HK_VS_VARIANT_HW].info.stage = MESA_SHADER_VERTEX;
      api_vs.variants[HK_VS_VARIANT_HW].info.vs.has_vertex_robustness = true;
      api_vs.variants[HK_VS_VARIANT_HW].info.vs.vertex_robustness =
         AGX_ROBUSTNESS_DISABLED;
      cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = &api_vs;

      assert(hk_vertex_robustness_level(
                &dev, &api_vs.variants[HK_VS_VARIANT_HW],
                VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT) ==
             AGX_ROBUSTNESS_DISABLED);
      assert(!hk_needs_index_robustness(&cmd, &ind_u32, NULL));
      assert(!hk_needs_index_robustness(&cmd, &direct_oob, NULL));
      /* Oversized (> 16 GiB) bindings still require the software rewrite. */
      assert(hk_needs_index_robustness(&cmd, &oversized, NULL));

      /* Fast-linked GPL vertex input library robustness overrides the
       * pre-rasterization library's vertex shader default. */
      cmd.vk.dynamic_graphics_state.vertex_input_robustness =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;
      assert(hk_vertex_robustness_level(
                &dev, &api_vs.variants[HK_VS_VARIANT_HW],
                cmd.vk.dynamic_graphics_state.vertex_input_robustness) ==
             AGX_ROBUSTNESS_D3D);
      assert(hk_needs_index_robustness(&cmd, &ind_u32, NULL) ==
             !hw_index_bounds);
      assert(hk_needs_index_robustness(&cmd, &direct_oob, NULL));
      cmd.vk.dynamic_graphics_state.vertex_input_robustness =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT;

      /* Per-pipeline ROBUST_BUFFER_ACCESS / ROBUST_BUFFER_ACCESS_2 re-enables
       * index robustness even when device-wide robustness features are off. */
      api_vs.variants[HK_VS_VARIANT_HW].info.vs.vertex_robustness =
         AGX_ROBUSTNESS_GL;
      assert(hk_vertex_robustness_level(
                &dev, &api_vs.variants[HK_VS_VARIANT_HW],
                VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT) ==
             AGX_ROBUSTNESS_GL);
      assert(hk_needs_index_robustness(&cmd, &ind_u32, NULL) ==
             !hw_index_bounds);
      assert(hk_needs_index_robustness(&cmd, &direct_oob, NULL));

      api_vs.variants[HK_VS_VARIANT_HW].info.vs.vertex_robustness =
         AGX_ROBUSTNESS_D3D;
      assert(hk_vertex_robustness_level(
                &dev, &api_vs.variants[HK_VS_VARIANT_HW],
                VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT) ==
             AGX_ROBUSTNESS_D3D);
      assert(hk_needs_index_robustness(&cmd, &ind_u32, NULL) ==
             !hw_index_bounds);
      assert(hk_needs_index_robustness(&cmd, &direct_oob, NULL));

      /* Shader objects (has_vertex_robustness == false) derive robustness from
       * device-level robustBufferAccess/robustBufferAccess2, ignoring both
       * pipelineRobustness and any previously bound pipeline's VI robustness. */
      api_vs.variants[HK_VS_VARIANT_HW].info.vs.has_vertex_robustness = false;
      api_vs.variants[HK_VS_VARIANT_HW].info.vs.vertex_robustness =
         AGX_ROBUSTNESS_DISABLED;
      cmd.vk.dynamic_graphics_state.vertex_input_robustness =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT;
      assert(hk_vertex_robustness_level(
                &dev, &api_vs.variants[HK_VS_VARIANT_HW],
                cmd.vk.dynamic_graphics_state.vertex_input_robustness) ==
             AGX_ROBUSTNESS_DISABLED);
      assert(!hk_needs_index_robustness(&cmd, &ind_u32, NULL));
      assert(!hk_needs_index_robustness(&cmd, &direct_oob, NULL));

      dev.vk.enabled_features.robustBufferAccess = true;
      assert(hk_vertex_robustness_level(
                &dev, &api_vs.variants[HK_VS_VARIANT_HW],
                cmd.vk.dynamic_graphics_state.vertex_input_robustness) ==
             AGX_ROBUSTNESS_GL);
      assert(hk_needs_index_robustness(&cmd, &ind_u32, NULL) ==
             !hw_index_bounds);
      assert(hk_needs_index_robustness(&cmd, &direct_oob, NULL));

      dev.vk.enabled_features.robustBufferAccess2 = true;
      assert(hk_vertex_robustness_level(
                &dev, &api_vs.variants[HK_VS_VARIANT_HW],
                cmd.vk.dynamic_graphics_state.vertex_input_robustness) ==
             AGX_ROBUSTNESS_D3D);
      assert(hk_needs_index_robustness(&cmd, &ind_u32, NULL) ==
             !hw_index_bounds);
      assert(hk_needs_index_robustness(&cmd, &direct_oob, NULL));
   }

   /* Non-heap robust-index inline shadow upper bound checks. */
   {
      uint32_t alloc_B = 0;
      /* 66 B = 33 u16 indices -> max 65 u16 indices = 130 B -> aligned 144 B. */
      assert(agx_robust_index_max_shadow_B(66, AGX_INDEX_SIZE_U16,
                                           AGX_PRIMITIVE_TRIANGLES, &alloc_B));
      assert(alloc_B == 144);

      /* 998 B = 499 u16 indices -> max 531 u16 indices = 1062 B -> aligned 1072 B. */
      assert(agx_robust_index_max_shadow_B(998, AGX_INDEX_SIZE_U16,
                                           AGX_PRIMITIVE_TRIANGLES, &alloc_B));
      assert(alloc_B == 1072);

      /* Point lists are unbounded because zero indices remain visible points. */
      assert(!agx_robust_index_max_shadow_B(66, AGX_INDEX_SIZE_U16,
                                            AGX_PRIMITIVE_POINTS, &alloc_B));

      /* Verify agx_robust_index_clamped_count + shadow sizes always fit in alloc_B. */
      const enum agx_index_size sizes[] = {
         AGX_INDEX_SIZE_U8, AGX_INDEX_SIZE_U16, AGX_INDEX_SIZE_U32,
      };
      for (unsigned s = 0; s < ARRAY_SIZE(sizes); ++s) {
         const uint64_t ranges[] = {
            1, 2, 3, 66, 398, 998, 4096, 16382, 65534, HK_ROBUST_INDEX_INLINE_MAX_B,
         };
         for (unsigned r = 0; r < ARRAY_SIZE(ranges); ++r) {
            uint32_t max_B = 0;
            assert(agx_robust_index_max_shadow_B(
               ranges[r], sizes[s], AGX_PRIMITIVE_TRIANGLES, &max_B));
            assert(max_B <= HK_CMD_BO_SIZE);
            const uint32_t avail =
               agx_robust_index_available(0, ranges[r], sizes[s]);
            const uint32_t clamped = agx_robust_index_clamped_count(
               UINT32_MAX, avail, AGX_PRIMITIVE_TRIANGLES);
            uint32_t payload_B = 0, need_B = 0;
            assert(agx_robust_index_shadow_sizes(clamped, sizes[s], &payload_B,
                                                 &need_B));
            assert(payload_B <= max_B && need_B <= max_B);
         }
      }
   }

   /* Inline robust-index scratch eligibility on G17P / native AGX3 / M5 / G18G:
    * odd-size R16_UINT index buffers up to 64 KiB use lazy command-pool scratch
    * without setting cmd->uses_heap, while larger buffers, point lists,
    * simultaneous-use CBs, and exhausted CB budgets fall back to the heap. */
   {
      static const enum agx_chip inline_chips[] = {
         AGX_CHIP_G15G, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17C,
         AGX_CHIP_G18G,
      };
      for (unsigned c = 0; c < ARRAY_SIZE(inline_chips); ++c) {
         init_cmd(&dev, &cmd, inline_chips[c], true);

         const uint64_t odd_ranges[] = {6, 4098, 16382, 65534, 65536};
         for (unsigned r = 0; r < ARRAY_SIZE(odd_ranges); ++r) {
            struct agx_draw d = agx_draw_indexed_indirect(
               UINT64_C(0x200000000), UINT64_C(0x100000000), odd_ranges[r],
               AGX_INDEX_SIZE_U16, false);
            if (odd_ranges[r] & 3)
               assert(hk_needs_index_robustness(&cmd, &d, NULL));
            uint32_t alloc_B = 0;
            assert(hk_robust_index_inline_eligible(
               &cmd, &d, AGX_PRIMITIVE_TRIANGLES, &alloc_B));
            assert(alloc_B > 0 && alloc_B <= HK_CMD_BO_SIZE);
            assert(!cmd.uses_heap);
         }

         /* Larger than 64 KiB falls back to the geometry heap. */
         struct agx_draw big_odd = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000),
            HK_ROBUST_INDEX_INLINE_MAX_B + 2, AGX_INDEX_SIZE_U16, false);
         assert(hk_needs_index_robustness(&cmd, &big_odd, NULL));
         assert(!hk_robust_index_inline_eligible(
            &cmd, &big_odd, AGX_PRIMITIVE_TRIANGLES, NULL));

         /* Point lists, simultaneous-use CBs, existing heap use, and native RQ
          * pre-graphics streams still reject inline scratch. */
         struct agx_draw med_odd = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), 16382,
            AGX_INDEX_SIZE_U16, false);
         assert(!hk_robust_index_inline_eligible(&cmd, &med_odd,
                                                 AGX_PRIMITIVE_POINTS, NULL));

         cmd.usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
         assert(!hk_robust_index_inline_eligible(
            &cmd, &med_odd, AGX_PRIMITIVE_TRIANGLES, NULL));
         cmd.usage_flags = 0;

         cmd.uses_heap = true;
         assert(!hk_robust_index_inline_eligible(
            &cmd, &med_odd, AGX_PRIMITIVE_TRIANGLES, NULL));
         cmd.uses_heap = false;

         struct hk_cs rq_pre = {.m5_native_rq = true};
         cmd.current_cs.pre_gfx = &rq_pre;
         assert(!hk_robust_index_inline_eligible(
            &cmd, &med_odd, AGX_PRIMITIVE_TRIANGLES, NULL));
         cmd.current_cs.pre_gfx = NULL;

         /* Budget accounting: 512 KiB per CB admits draws until exhausted. */
         uint32_t alloc_B = 0;
         assert(hk_robust_index_inline_eligible(
            &cmd, &med_odd, AGX_PRIMITIVE_TRIANGLES, &alloc_B));
         cmd.robust_index_inline_used_B =
            HK_ROBUST_INDEX_INLINE_CB_BUDGET_B - alloc_B;
         assert(hk_robust_index_inline_eligible(
            &cmd, &med_odd, AGX_PRIMITIVE_TRIANGLES, NULL));
         cmd.robust_index_inline_used_B =
            HK_ROBUST_INDEX_INLINE_CB_BUDGET_B - alloc_B + 1;
         assert(!hk_robust_index_inline_eligible(
            &cmd, &med_odd, AGX_PRIMITIVE_TRIANGLES, NULL));
         cmd.robust_index_inline_used_B = 0;
      }

      /* Non-AGX3 chips keep the existing geometry-heap path. */
      init_cmd(&dev, &cmd, AGX_CHIP_G13G, true);
      struct agx_draw small_odd = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), 66,
         AGX_INDEX_SIZE_U16, false);
      assert(!hk_robust_index_inline_eligible(
         &cmd, &small_odd, AGX_PRIMITIVE_TRIANGLES, NULL));

      init_cmd(&dev, &cmd, AGX_CHIP_G13G, true);
      assert(!hk_robust_index_inline_eligible(
         &cmd, &small_odd, AGX_PRIMITIVE_TRIANGLES, NULL));
   }

   /* Verify hk_cdm_end_stream_flush() behavior for pure robust-index pre_gfx
    * streams (no alias site recorded; pending overlapping-launch weak barrier
    * upgraded to strong at stream close). */
   {
      struct hk_device dev;
      struct hk_cmd_buffer cmd;
      init_cmd(&dev, &cmd, AGX_CHIP_G17P, true);
      dev.host_alias.dynamic = true;
      dev.host_alias.flush_word = 0x12345678u;

      uint8_t stream_buf[256 + HK_CS_SPACE_PADDING];
      memset(stream_buf, 0, sizeof(stream_buf));
      struct hk_cs cs = {0};
      cs.cmd = &cmd;
      cs.type = HK_CS_CDM;
      cs.stats.cmds = 2;
      cs.robust_index_only = true;
      cs.pending_robust_index_flush = true;
      cs.start = stream_buf;
      cs.current = stream_buf + 24;
      cs.end = stream_buf + sizeof(stream_buf);
      cs.weak_barrier_end = cs.current;
      cs.overlap_precomp_end = cs.current;

      hk_cdm_end_stream_flush(&cmd, &cs);
      assert(!cs.pending_robust_index_flush);
      assert(cs.strong_flush_end == cs.current);
      assert(cs.weak_barrier_end == NULL);
      assert(cs.alias_sites == 0);
      assert(cs.memory_flush_end == NULL);
   }

   /* Sub-element range truncation, dedicated odd-U16 zero-tail bounds,
    * conditional direct OOB hardware bounds, fully OOB direct zero-page
    * folding, and partially OOB direct-to-indirect lowering on chips with
    * hardware VDM indirect index bounds. */
   {
      for (unsigned i = 0; i < ARRAY_SIZE(native_chips); ++i) {
         init_cmd(&dev, &cmd, native_chips[i], true);
         cmd.vk.dynamic_graphics_state.ia.primitive_topology =
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

         /* U32 bindings with 1..3 trailing sub-element bytes truncate to the
          * exact whole-element dword boundary and stay on native HW bounds. */
         const uint64_t u32_sub[] = {9, 10, 11, UINT32_MAX};
         const uint64_t u32_exp[] = {8, 8, 8, UINT32_C(0xfffffffc)};
         for (unsigned k = 0; k < ARRAY_SIZE(u32_sub); ++k) {
            struct agx_draw d = agx_draw_indexed_indirect(
               UINT64_C(0x200000000), UINT64_C(0x100000000), u32_sub[k],
               AGX_INDEX_SIZE_U32, false);
            assert(!hk_needs_index_robustness(&cmd, &d, NULL));
            assert(d.index_buffer_range_B == u32_exp[k]);
         }

         /* Bindings smaller than one complete index fold to the zero page. */
         struct agx_draw u32_tiny = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), 3,
            AGX_INDEX_SIZE_U32, false);
         assert(!hk_needs_index_robustness(&cmd, &u32_tiny, NULL));
         assert(u32_tiny.index_buffer == AGX_ZERO_PAGE_ADDRESS &&
                u32_tiny.index_buffer_range_B == 4 && u32_tiny.start == 0);

         struct agx_draw u16_tiny = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), 1,
            AGX_INDEX_SIZE_U16, false);
         assert(!hk_needs_index_robustness(&cmd, &u16_tiny, NULL));
         assert(u16_tiny.index_buffer == AGX_ZERO_PAGE_ADDRESS &&
                u16_tiny.index_buffer_range_B == 4 && u16_tiny.start == 0);

         /* U16 4k+1 truncates cleanly to 4k; U16 4k+3 still needs rewrite. */
         struct agx_draw u16_4kp1 = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), 9,
            AGX_INDEX_SIZE_U16, false);
         assert(!hk_needs_index_robustness(&cmd, &u16_4kp1, NULL));
         assert(u16_4kp1.index_buffer_range_B == 8);

         struct agx_draw u16_4kp3 = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), 7,
            AGX_INDEX_SIZE_U16, false);
         assert(hk_needs_index_robustness(&cmd, &u16_4kp3, NULL));

         /* Dedicated non-host-visible odd-U16 suffix with zeroed 2B tail takes
          * native HW bounds, while mismatched range, near-4GiB wrap, near-VA
          * limit, unaligned base, and non-zero-tail bindings stay on rewrite. */
         cmd.state.gfx.index = (struct hk_index_buffer_state){
            .buffer = {.addr = UINT64_C(0x100000000), .range = 6},
            .size = AGX_INDEX_SIZE_U16,
            .odd_u16_tail_zero = true,
         };
         struct agx_draw u16_odd_safe = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), 6,
            AGX_INDEX_SIZE_U16, false);
         assert(!hk_needs_index_robustness(&cmd, &u16_odd_safe, NULL));

         struct agx_draw u16_odd_mismatch = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), 10,
            AGX_INDEX_SIZE_U16, false);
         assert(hk_needs_index_robustness(&cmd, &u16_odd_mismatch, NULL));

         cmd.state.gfx.index = (struct hk_index_buffer_state){
            .buffer = {.addr = UINT64_C(0x100000000), .range = UINT32_C(0xfffffffe)},
            .size = AGX_INDEX_SIZE_U16,
            .odd_u16_tail_zero = true,
         };
         struct agx_draw u16_odd_4g_wrap = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), UINT32_C(0xfffffffe),
            AGX_INDEX_SIZE_U16, false);
         assert(hk_needs_index_robustness(&cmd, &u16_odd_4g_wrap, NULL));

         const uint64_t va_end_addr = (UINT64_C(1) << 48) - 6;
         cmd.state.gfx.index = (struct hk_index_buffer_state){
            .buffer = {.addr = va_end_addr, .range = 6},
            .size = AGX_INDEX_SIZE_U16,
            .odd_u16_tail_zero = true,
         };
         struct agx_draw u16_odd_va_edge = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), va_end_addr, 6, AGX_INDEX_SIZE_U16, false);
         assert(hk_needs_index_robustness(&cmd, &u16_odd_va_edge, NULL));

         cmd.state.gfx.index = (struct hk_index_buffer_state){0};

         /* Empty direct draws never require index robustness even when
          * firstIndex is past the bound range. */
         struct agx_draw empty_oob = agx_draw_indexed(
            0, 1, 100, 0, 0, UINT64_C(0x100000000), 8, AGX_INDEX_SIZE_U32,
            false);
         assert(!hk_needs_index_robustness(&cmd, &empty_oob, NULL));

         /* Fully OOB direct draws fold straight to the 1-dword zero page even
          * for U8 or unaligned U16 bindings. */
         struct agx_draw full_oob_u8 = agx_draw_indexed(
            12, 1, 16, 0, 0, UINT64_C(0x100000000), 16, AGX_INDEX_SIZE_U8,
            false);
         assert(!hk_needs_index_robustness(&cmd, &full_oob_u8, NULL));
         assert(full_oob_u8.index_buffer == AGX_ZERO_PAGE_ADDRESS &&
                full_oob_u8.index_buffer_range_B == 4 &&
                full_oob_u8.start == 0);

         struct agx_draw full_oob_u16 = agx_draw_indexed(
            6, 1, 3, 0, 0, UINT64_C(0x100000002), 6, AGX_INDEX_SIZE_U16, false);
         assert(!hk_needs_index_robustness(&cmd, &full_oob_u16, NULL));
         assert(full_oob_u16.index_buffer == AGX_ZERO_PAGE_ADDRESS &&
                full_oob_u16.index_buffer_range_B == 4 &&
                full_oob_u16.start == 0);

         /* Partially OOB direct draws can lower to hardware-bounded indirect
          * draws when the binding meets exact hardware bounds, while U8,
          * unaligned U16, and >4 GiB bindings remain on software rewrite. */
         struct agx_draw part_oob_u32 = agx_draw_indexed(
            6, 1, 0, 0, 0, UINT64_C(0x100000000), 8, AGX_INDEX_SIZE_U32, false);
         assert(hk_direct_oob_can_lower_to_hw_indirect(&cmd, &part_oob_u32));

         struct agx_draw part_oob_u8 = agx_draw_indexed(
            6, 1, 0, 0, 0, UINT64_C(0x100004000), 4, AGX_INDEX_SIZE_U8, false);
         assert(!hk_direct_oob_can_lower_to_hw_indirect(&cmd, &part_oob_u8));

         struct agx_draw part_oob_u16_odd = agx_draw_indexed(
            6, 1, 0, 0, 0, UINT64_C(0x100000000), 6, AGX_INDEX_SIZE_U16, false);
         assert(
            !hk_direct_oob_can_lower_to_hw_indirect(&cmd, &part_oob_u16_odd));

         cmd.state.gfx.index = (struct hk_index_buffer_state){
            .buffer = {.addr = UINT64_C(0x100000000), .range = 6},
            .size = AGX_INDEX_SIZE_U16,
            .odd_u16_tail_zero = true,
         };
         assert(
            hk_direct_oob_can_lower_to_hw_indirect(&cmd, &part_oob_u16_odd));
         cmd.state.gfx.index = (struct hk_index_buffer_state){0};

         /* Overreading conditional direct draws use hardware indirect bounds
          * directly when aligned, and still fall back when unaligned/U8. */
         struct agx_draw cond_oob_direct = agx_draw_indexed(
            6, 1, 0, 0, 0, UINT64_C(0x100000000), 8, AGX_INDEX_SIZE_U32, false);
         struct agx_draw cond_oob_ind = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), 8,
            AGX_INDEX_SIZE_U32, false);
         assert(
            !hk_needs_index_robustness(&cmd, &cond_oob_ind, &cond_oob_direct));

         struct agx_draw cond_oob_u8_dir = agx_draw_indexed(
            6, 1, 0, 0, 0, UINT64_C(0x100004000), 4, AGX_INDEX_SIZE_U8, false);
         struct agx_draw cond_oob_u8_ind = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100004000), 4,
            AGX_INDEX_SIZE_U8, false);
         assert(hk_needs_index_robustness(&cmd, &cond_oob_u8_ind,
                                          &cond_oob_u8_dir));
      }

      /* Non-HW-bounds chips keep software rewrite for all of the above. */
      for (unsigned i = 0; i < ARRAY_SIZE(rewrite_chips); ++i) {
         init_cmd(&dev, &cmd, rewrite_chips[i], true);
         cmd.vk.dynamic_graphics_state.ia.primitive_topology =
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

         struct agx_draw part_oob = agx_draw_indexed(
            6, 1, 0, 0, 0, UINT64_C(0x100000000), 8, AGX_INDEX_SIZE_U32, false);
         assert(!hk_direct_oob_can_lower_to_hw_indirect(&cmd, &part_oob));

         struct agx_draw cond_ind = agx_draw_indexed_indirect(
            UINT64_C(0x200000000), UINT64_C(0x100000000), 8,
            AGX_INDEX_SIZE_U32, false);
         assert(hk_needs_index_robustness(&cmd, &cond_ind, &part_oob));
      }

      /* Frame anatomy breakdown records each remaining fallback reason. */
      init_cmd(&dev, &cmd, AGX_CHIP_G17P, true);
      struct hk_cs gfx_cs = {0};
      cmd.current_cs.gfx = &gfx_cs;
      dev.frame_anatomy = (struct hk_frame_anatomy *)(uintptr_t)1;

      struct agx_draw r_u8 = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), 16, AGX_INDEX_SIZE_U8,
         false);
      assert(hk_needs_index_robustness(&cmd, &r_u8, NULL));
      struct agx_draw r_4g = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), UINT64_C(1) << 32,
         AGX_INDEX_SIZE_U32, false);
      assert(hk_needs_index_robustness(&cmd, &r_4g, NULL));
      struct agx_draw r_ua = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000002), 8, AGX_INDEX_SIZE_U16,
         false);
      assert(hk_needs_index_robustness(&cmd, &r_ua, NULL));
      struct agx_draw r_ur = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), UINT64_C(0x100000000), 6, AGX_INDEX_SIZE_U16,
         false);
      assert(hk_needs_index_robustness(&cmd, &r_ur, NULL));
      struct agx_draw r_dir = agx_draw_indexed(
         6, 1, 0, 0, 0, UINT64_C(0x100000000), 8, AGX_INDEX_SIZE_U32, false);
      assert(hk_needs_index_robustness(&cmd, &r_dir, NULL));
      struct agx_draw r_va = agx_draw_indexed_indirect(
         UINT64_C(0x200000000), (UINT64_C(1) << 48) - 4, 8,
         AGX_INDEX_SIZE_U32, false);
      assert(hk_needs_index_robustness(&cmd, &r_va, NULL));

      assert(gfx_cs.anatomy_ridx[HK_ROBUST_IDX_REASON_U8] == 1);
      assert(gfx_cs.anatomy_ridx[HK_ROBUST_IDX_REASON_RANGE_GT_4G] == 1);
      assert(gfx_cs.anatomy_ridx[HK_ROBUST_IDX_REASON_ADDR_UNALIGNED] == 1);
      assert(gfx_cs.anatomy_ridx[HK_ROBUST_IDX_REASON_RANGE_UNALIGNED] == 1);
      assert(gfx_cs.anatomy_ridx[HK_ROBUST_IDX_REASON_DIRECT_OVERREAD] == 1);
      assert(gfx_cs.anatomy_ridx[HK_ROBUST_IDX_REASON_VA_LIMIT] == 1);
   }

   puts("hk_index_robustness: ok");
   return 0;
}
