/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "aurora/vulkan/hk_pass_merge.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned checks;
#define CHECK(x)                                                              \
   do {                                                                       \
      checks++;                                                               \
      if (!(x)) {                                                             \
         fprintf(stderr, "line %u: %s\n", __LINE__, #x);                      \
         exit(1);                                                             \
      }                                                                       \
   } while (0)

int
main(void)
{
   static const unsigned sample_counts[] = {0, 1, 2, 4, 8, 16};
   static const unsigned sample_sizes[] = {0, 4, 8, 12, 16, 32, 64};

   for (unsigned c = 0; c <= AGX_CHIP_UNKNOWN; ++c) {
      const enum agx_chip chip = (enum agx_chip)c;
      const bool supported = hk_pass_merge_supported(chip);

      CHECK(supported == (agx_chip_agx3bc_path(chip) || chip == AGX_CHIP_G18G ||
                          agx_chip_is_agx2(chip)));
      CHECK(hk_pass_merge_layout_proof_supported(chip) == supported);

      for (unsigned si = 0; si < sizeof(sample_counts) / sizeof(sample_counts[0]);
           ++si) {
         const unsigned s = sample_counts[si];
         const bool valid_msaa = (s == 2 || s == 4);

         for (unsigned bi = 0;
              bi < sizeof(sample_sizes) / sizeof(sample_sizes[0]); ++bi) {
            const unsigned b = sample_sizes[bi];
            const bool wide =
               b > AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE;

            /* Generic chip_id = 0 (conservative for reload defect). */
            const bool expect_generic =
               agx_chip_agx3_path(chip) && valid_msaa &&
               !(wide && agx_chip_uncovered_tile_ms_reload_defect(chip, 0, s));
            CHECK(hk_msaa_pass_merge_supported(chip, 0, s, b) ==
                  expect_generic);
         }
      }
   }

   /* Concrete HAL200 SoCs: 1-8 B/sample merges at 2x and 4x everywhere. */
   static const uint32_t g17p_ids[] = {
      AGX_CHIP_ID_A18_PRO,
      AGX_CHIP_ID_M4_PRO,
      AGX_CHIP_ID_M4_MAX,
   };
   for (unsigned i = 0; i < sizeof(g17p_ids) / sizeof(g17p_ids[0]); ++i) {
      const uint32_t id = g17p_ids[i];
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 2, 0));
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 4, 0));
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 2, 8));
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 4, 8));
      CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 1, 8));
      CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 8, 8));
      /* Wide (> 8 B/sample) respects agx_chip_uncovered_tile_ms_reload_defect:
       * M4 Pro/Max have no 2x reload defect, while 4x and A18 Pro 2x/4x do. */
      CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 2, 16) ==
            (id != AGX_CHIP_ID_A18_PRO));
      CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G17P, id, 4, 16));
   }

   /* G16G (M4) HAL200: 1-8 B/sample merges at 2x/4x; wide merges at 2x, 4x stays off. */
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G16G, 0x8132, 2, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G16G, 0x8132, 4, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G16G, 0x8132, 2, 16));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G16G, 0x8132, 4, 16));

   /* M5 (HAL300): merges 2x/4x at any sample size (no uncovered-tile defect). */
   static const enum agx_chip m5_chips[] = {
      AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
   };
   for (unsigned i = 0; i < sizeof(m5_chips) / sizeof(m5_chips[0]); ++i) {
      CHECK(hk_msaa_pass_merge_supported(m5_chips[i], 0, 2, 8));
      CHECK(hk_msaa_pass_merge_supported(m5_chips[i], 0, 4, 8));
      CHECK(hk_msaa_pass_merge_supported(m5_chips[i], 0, 2, 16));
      CHECK(hk_msaa_pass_merge_supported(m5_chips[i], 0, 4, 32));
      CHECK(!hk_msaa_pass_merge_supported(m5_chips[i], 0, 8, 8));
   }

   /* G15 (M3) AGX3B: 1-8 B/sample merges at 2x/4x; wide merges at 2x across
    * G15G/G15S/G15C, while 4x wide stays off. */
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15G, 0, 2, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15S, 0, 4, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15G, 0, 2, 16));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G15G, 0, 4, 16));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15C, 0, 2, 16));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G15C, 0, 4, 16));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G15S, 0x6030, 2, 16));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G15S, 0x6030, 4, 16));

   /* G18G (M6): merges 2x/4x at any sample size (no uncovered-tile defect). */
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 2, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 4, 8));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 2, 16));
   CHECK(hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 4, 32));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 1, 8));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G18G, 0, 8, 8));

   /* Non-AGX3B/non-M5/non-G18G chips stay off. */
   /* AGX2 (G13/G14): single-sample pass merge enabled; MSAA stays off. */
   CHECK(hk_pass_merge_supported(AGX_CHIP_G13G));
   CHECK(hk_pass_merge_supported(AGX_CHIP_G14G));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G13G, 0, 2, 8));
   CHECK(!hk_msaa_pass_merge_supported(AGX_CHIP_G14G, 0, 4, 8));

   /* Attachment-subset pass merging policy across all chips. */
   for (unsigned c = 0; c <= AGX_CHIP_UNKNOWN; ++c) {
      const enum agx_chip chip = (enum agx_chip)c;
      CHECK(hk_pass_merge_subset_supported(chip) == hk_pass_merge_supported(chip));
   }

   static const int view_tokens[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
   static const enum agx_chip supported_chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14G,
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
      AGX_CHIP_G18G,
   };
   static const enum agx_chip unsupported_chips[] = {
      AGX_CHIP_G15P, AGX_CHIP_G16P, AGX_CHIP_G17A, AGX_CHIP_UNKNOWN,
   };

   /* Build canonical deferred G-Buffer Pass 1: 5 RTs + D32F + S8. */
   struct hk_pass_merge_pass_desc gbuf = {
      .area = {.offset = {0, 0}, .extent = {1920, 1080}},
      .layer_count = 1,
      .view_mask = 0,
      .flags = 0,
      .color_count = 5,
      .samples = 1,
      .whole_attachments = true,
      .zls_precise = true,
      .width = 1920,
      .height = 1080,
   };
   for (unsigned i = 0; i < 5; ++i) {
      gbuf.color[i] = (struct hk_pass_merge_att_desc){
         .iview = &view_tokens[i],
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
         .samples = 1,
      };
   }
   gbuf.depth = (struct hk_pass_merge_att_desc){
      .iview = &view_tokens[8],
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      .samples = 1,
   };
   gbuf.stencil = (struct hk_pass_merge_att_desc){
      .iview = &view_tokens[9],
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      .samples = 1,
   };

   for (unsigned ci = 0; ci < sizeof(supported_chips) / sizeof(supported_chips[0]); ++ci) {
      const enum agx_chip chip = supported_chips[ci];
      struct hk_pass_merge_subset_result res;

      /* Case 1: 5 RTs + Z + S -> 4 RTs + Z (color subset + drop stencil). */
      struct hk_pass_merge_pass_desc p2 = gbuf;
      p2.color_count = 4;
      for (unsigned i = 0; i < 4; ++i)
         p2.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2.color[4] = (struct hk_pass_merge_att_desc){0};
      p2.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p2, &res) == NULL);
      CHECK(res.is_subset);
      CHECK(res.active_color_mask == 0x0f);
      CHECK(res.active_depth && !res.active_stencil);
      CHECK(!res.color_eot_changed && !res.zls_changed && !res.any_resolve);

      /* Case 2: 5 RTs + Z + S -> depth-only (0 RTs + Z, STORE->NONE). */
      struct hk_pass_merge_pass_desc p_zonly = gbuf;
      p_zonly.color_count = 0;
      for (unsigned i = 0; i < 5; ++i)
         p_zonly.color[i] = (struct hk_pass_merge_att_desc){0};
      p_zonly.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p_zonly.depth.store_op = VK_ATTACHMENT_STORE_OP_NONE;
      p_zonly.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_zonly, &res) == NULL);
      CHECK(res.is_subset);
      CHECK(res.active_color_mask == 0x00);
      CHECK(res.active_depth && !res.active_stencil);
      CHECK(!res.color_eot_changed && !res.zls_changed);

      /* Case 3: 5 RTs + Z + S -> depth+stencil-only (0 RTs + Z + S). */
      p_zonly.stencil = gbuf.stencil;
      p_zonly.stencil.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_zonly, &res) == NULL);
      CHECK(res.is_subset && res.active_color_mask == 0x00 &&
            res.active_depth && res.active_stencil);

      /* Case 4: sparse hole subset (colorAttachmentCount=5 with RT1 & RT3 NULL). */
      struct hk_pass_merge_pass_desc p_hole = gbuf;
      for (unsigned i = 0; i < 5; ++i)
         p_hole.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p_hole.color[1] = (struct hk_pass_merge_att_desc){0};
      p_hole.color[3] = (struct hk_pass_merge_att_desc){0};
      p_hole.depth = (struct hk_pass_merge_att_desc){0};
      p_hole.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_hole, &res) == NULL);
      CHECK(res.is_subset && res.active_color_mask == 0x15 &&
            !res.active_depth && !res.active_stencil);

      /* Case 5: subset with STORE -> DONT_CARE on active RT0 triggers EOT rebuild. */
      struct hk_pass_merge_pass_desc p_drop = p2;
      p_drop.color[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_drop, &res) == NULL);
      CHECK(res.is_subset && res.color_eot_changed && !res.zls_changed);

      /* Case 5b: LOAD_OP_DONT_CARE continuation is allowed when store_op is
       * compatible (and still refuses DONT_CARE -> STORE mismatch). */
      struct hk_pass_merge_pass_desc p_dc = p2;
      p_dc.color[0].load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_dc, &res) == NULL);
      struct hk_pass_merge_pass_desc gbuf_dc_store = gbuf;
      gbuf_dc_store.color[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf_dc_store, &p_dc, &res) != NULL);

      /* Case 6: ordered barrier with ALL resident attachments in attachment-only
       * layouts -> ALLOWED even when descriptor sets are bound! */
      bool lp = false;
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf, &p2, true, true,
                                                 false, &lp) == NULL);
      CHECK(lp);

      /* A read-only LOAD cannot prove the previous store was dropped.
       * Refuse descriptor-based proof in both producer load orders.
       */
      const VkImageLayout depth_att =
         VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL;
      const VkImageLayout stencil_att =
         VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
      CHECK(hk_pass_merge_depth_excludes_descriptors(depth_att));
      CHECK(!hk_pass_merge_stencil_excludes_descriptors(depth_att));
      CHECK(hk_pass_merge_stencil_excludes_descriptors(stencil_att));
      CHECK(!hk_pass_merge_depth_excludes_descriptors(stencil_att));
      CHECK(!hk_pass_merge_stencil_excludes_descriptors(
         VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL));

      struct hk_pass_merge_pass_desc producer = gbuf, next = p2;
      producer.depth.layout = next.depth.layout =
         VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
      const VkAttachmentLoadOp loads[] = {VK_ATTACHMENT_LOAD_OP_LOAD,
                                          VK_ATTACHMENT_LOAD_OP_CLEAR,
                                          VK_ATTACHMENT_LOAD_OP_DONT_CARE};
      for (unsigned i = 0; i < 3; ++i) {
         producer.depth.load_op = loads[i];
         for (unsigned j = 0; j < 3; ++j) {
            next.depth.load_op = loads[j];
            lp = true;
            CHECK(hk_pass_merge_ordered_subset_refusal(
                     chip, &producer, &next, true, true, false, &lp) != NULL);
            CHECK(!lp);
            lp = true;
            CHECK(hk_pass_merge_ordered_subset_refusal(
                     chip, &producer, &next, true, false, true, &lp) != NULL);
            CHECK(!lp);
         }
      }

      next = p2;
      producer = gbuf;
      producer.depth.layout = next.depth.layout = depth_att;
      producer.stencil = (struct hk_pass_merge_att_desc){0};
      lp = false;
      CHECK(hk_pass_merge_ordered_subset_refusal(
               chip, &producer, &next, true, true, true, &lp) == NULL);
      CHECK(lp);

      /* Negative 1: ordered barrier where an INACTIVE resident RT (RT4) is in
       * GENERAL layout + descriptor set bound -> MUST REFUSE when att_available,
       * ALLOWED when !att_available! */
      struct hk_pass_merge_pass_desc gbuf_gen = gbuf;
      gbuf_gen.color[4].layout = VK_IMAGE_LAYOUT_GENERAL;
      lp = true;
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_gen, &p2, true,
                                                 true, false, &lp) != NULL);
      CHECK(!lp);
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_gen, &p2, false,
                                                 true, false, &lp) == NULL);

      /* Negative 2: ordered barrier where an INACTIVE resident stencil is
       * aliasable -> MUST REFUSE when att_available, ALLOWED when !att_available! */
      struct hk_pass_merge_pass_desc gbuf_alias = gbuf;
      gbuf_alias.stencil.aliasable = true;
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_alias, &p2, true,
                                                 false, false, &lp) != NULL);
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_alias, &p2, false,
                                                 false, false, &lp) == NULL);

      /* Negative 3: ordered barrier where an INACTIVE resident RT has feedback
       * loop flag -> MUST REFUSE unconditionally (even when !att_available)! */
      struct hk_pass_merge_pass_desc gbuf_fb = gbuf;
      gbuf_fb.color[4].flags =
         VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR;
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_fb, &p2, true,
                                                 false, false, &lp) != NULL);
      CHECK(hk_pass_merge_ordered_subset_refusal(chip, &gbuf_fb, &p2, false,
                                                 false, false, &lp) != NULL);

      /* Negative 4: adding a new attachment not resident in Pass 1 -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc p_add = gbuf;
      p_add.color_count = 6;
      for (unsigned i = 0; i < 6; ++i) {
         p_add.color[i] = gbuf.color[0];
         p_add.color[i].iview = &view_tokens[i];
         p_add.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      }
      p_add.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p_add.stencil.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_add, &res) != NULL);

      /* Negative 5: adding depth when Pass 1 had no depth -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc gbuf_noz = gbuf;
      gbuf_noz.depth = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf_noz, &p2, &res) != NULL);

      /* Negative 6: attachmentless Pass 2 (0 RTs, no Z, no S) -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc p_empty = gbuf;
      p_empty.color_count = 0;
      for (unsigned i = 0; i < 5; ++i)
         p_empty.color[i] = (struct hk_pass_merge_att_desc){0};
      p_empty.depth = (struct hk_pass_merge_att_desc){0};
      p_empty.stencil = (struct hk_pass_merge_att_desc){0};
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_empty, &res) != NULL);

      /* Negative 7: LOAD_OP_CLEAR on active subset attachment -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc p_clr = p2;
      p_clr.color[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_clr, &res) != NULL);

      /* Negative 8: view mismatch on active subset attachment -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc p_view = p2;
      p_view.color[2].iview = &view_tokens[7];
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf, &p_view, &res) != NULL);

      /* Negative 9: incompatible store op (DONT_CARE -> STORE) -> MUST REFUSE! */
      struct hk_pass_merge_pass_desc gbuf_dc = gbuf;
      gbuf_dc.color[0].store_op = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      CHECK(hk_pass_merge_eval_subset(chip, &gbuf_dc, &p2, &res) != NULL);
   }

   /* Unsupported chips MUST refuse subset merges. */
   for (unsigned ci = 0; ci < sizeof(unsupported_chips) / sizeof(unsupported_chips[0]); ++ci) {
      struct hk_pass_merge_pass_desc p2 = gbuf;
      p2.color_count = 4;
      for (unsigned i = 0; i < 4; ++i)
         p2.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2.color[4] = (struct hk_pass_merge_att_desc){0};
      p2.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2.stencil = (struct hk_pass_merge_att_desc){0};
      struct hk_pass_merge_subset_result res;
      CHECK(hk_pass_merge_eval_subset(unsupported_chips[ci], &gbuf, &p2, &res) != NULL);
   }

   /* Epilog colour remap helper checks (including alpha-to-coverage on RT0). */
   CHECK(hk_pass_merge_effective_color_remap(2, true, false, 2) == 2);
   CHECK(hk_pass_merge_effective_color_remap(-1, true, false, 2) == -1);
   CHECK(hk_pass_merge_effective_color_remap(2, false, false, 2) == -1);
   CHECK(hk_pass_merge_effective_color_remap(0, false, false, 0) == -1);
   CHECK(hk_pass_merge_effective_color_remap(0, false, true, 0) == 0);
   CHECK(hk_pass_merge_effective_color_remap(1, false, true, 1) == -1);

   /* Attachment-local att_available narrowing and Vulkan execution-chain
    * promotion invariant (HK_PASS_MERGE_LOCAL_ATT). */
   {
      CHECK(hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         false, false));
      CHECK(hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         false, false));
      /* Buffer, transition, empty dstStage, non-local stage, or non-local
       * access MUST NOT classify as attachment-local-only. */
      CHECK(!hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT, true, false));
      CHECK(!hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT, false, true));
      CHECK(!hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_NONE, 0, false, false));
      CHECK(!hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0, false, false));
      CHECK(!hk_pass_merge_barrier_is_att_local_only(
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_SHADER_READ_BIT, false, false));

      /* 1. COLOR_OUT[COL_W] -> COLOR_OUT[COL_R|COL_W] on an ALIAS_BIT RT
       * records att_local_avail_stages without setting att_available, so
       * aliasable RT merges cleanly; chaining COLOR_OUT[0] -> FS[SHADER_READ]
       * promotes att_available=true and refuses aliasable RT. */
      bool att_avail = false;
      VkPipelineStageFlags2 local_stages = 0;
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         false, false, false, false, true, true);
      CHECK(!att_avail);
      CHECK(local_stages != 0);

      struct hk_pass_merge_pass_desc p_alias = gbuf;
      struct hk_pass_merge_pass_desc p2_alias = gbuf;
      p_alias.color[0].aliasable = true;
      p2_alias.color[0].aliasable = true;
      for (unsigned i = 0; i < 5; ++i)
         p2_alias.color[i].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2_alias.depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      p2_alias.stencil.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      bool lp = false;
      CHECK(hk_pass_merge_ordered_subset_refusal(
               AGX_CHIP_G17P, &p_alias, &p2_alias, att_avail, true, false,
               &lp) == NULL);

      /* Earlier stage VERTEX_SHADER does NOT chain from COLOR_OUT. */
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, 0,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
         false, false, false, false, true, true);
      CHECK(!att_avail);

      /* Unrelated local image barrier from ALL_GRAPHICS -> FRAGMENT_SHADER
       * extends execution chain without promoting att_available. */
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, false, false, true, false, true,
         true);
      CHECK(!att_avail);
      CHECK((local_stages & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) != 0);

      /* Subsequent global FRAGMENT_SHADER[0] -> FRAGMENT_SHADER[SHADER_READ]
       * chains through the extended stages and MUST promote att_available! */
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
         false, false, false, false, true, true);
      CHECK(att_avail);
      CHECK(hk_pass_merge_ordered_subset_refusal(
               AGX_CHIP_G17P, &p_alias, &p2_alias, att_avail, true, false,
               &lp) != NULL);

      /* 2. Direct chaining from COLOR_OUT / ALL_GRAPHICS / ALL_COMMANDS /
       * BOTTOM_OF_PIPE all promote att_available immediately. */
      static const VkPipelineStageFlags2 chain_srcs[] = {
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
      };
      for (unsigned i = 0; i < sizeof(chain_srcs) / sizeof(chain_srcs[0]); ++i) {
         att_avail = false;
         local_stages = 0;
         hk_pass_merge_note_att_avail(
            &att_avail, &local_stages,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            false, false, false, false, true, true);
         CHECK(!att_avail);
         hk_pass_merge_note_att_avail(
            &att_avail, &local_stages, chain_srcs[i], 0,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT, false, false, false, false, true,
            true);
         CHECK(att_avail);
      }

      /* 3. EARLY_Z logically precedes FRAGMENT_SHADER: EARLY_Z[DS_W] ->
       * EARLY_Z[DS_R] followed by FRAGMENT_SHADER[0] -> FS[SHADER_READ] MUST
       * promote att_available! */
      att_avail = false;
      local_stages = 0;
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages,
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT, false, false, false,
         false, true, true);
      CHECK(!att_avail);
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
         false, false, false, false, true, true);
      CHECK(att_avail);

      /* 4. Escape hatch local_att_enabled=false sets att_available immediately. */
      att_avail = false;
      local_stages = 0;
      hk_pass_merge_note_att_avail(
         &att_avail, &local_stages,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         false, false, false, false, true, false);
      CHECK(att_avail);
      CHECK(local_stages == 0);

      /* 5. ACCELERATION_STRUCTURE_COPY_BIT_KHR is part of ALL_TRANSFER_BIT. */
      CHECK((hk_pass_merge_stage_after_mask(
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT) &
             VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR) != 0);
      CHECK((hk_pass_merge_stage_after_mask(
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR) &
             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT) != 0);

      /* 6. hk_pass_merge_chain multi-hop replay, append, and fail-closed
       * overflow semantics (zero incoming stages stay zero/unpromoted). */
      struct hk_pass_merge_chain c1 = {0}, c2 = {0};
      hk_pass_merge_chain_add(
         &c1, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, false);
      hk_pass_merge_chain_add(
         &c2, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, true);
      hk_pass_merge_chain_append(&c1, &c2);

      att_avail = false;
      local_stages = 0;
      hk_pass_merge_chain_replay(&c1, &att_avail, &local_stages);
      CHECK(!att_avail && local_stages == 0);

      local_stages =
         hk_pass_merge_stage_after_mask(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
      hk_pass_merge_chain_replay(&c1, &att_avail, &local_stages);
      CHECK(att_avail);
      CHECK((local_stages & VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT) != 0);

      /* Overflow without a promoting barrier widens stages to UINT64_MAX on
       * non-zero input without promoting; adding a promoting barrier after
       * overflow promotes on any non-zero input (never on zero input). */
      struct hk_pass_merge_chain cov = {0};
      const VkPipelineStageFlags2 distinct_dsts[HK_PASS_MERGE_CHAIN_MAX + 2] = {
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         VK_PIPELINE_STAGE_2_COPY_BIT,
         VK_PIPELINE_STAGE_2_BLIT_BIT,
         VK_PIPELINE_STAGE_2_CLEAR_BIT,
         VK_PIPELINE_STAGE_2_RESOLVE_BIT,
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
      };
      for (unsigned i = 0; i < HK_PASS_MERGE_CHAIN_MAX + 1; ++i) {
         hk_pass_merge_chain_add(&cov, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                 distinct_dsts[i], false);
      }
      CHECK(cov.overflow && !cov.overflow_promotes);

      att_avail = false;
      local_stages = 0;
      hk_pass_merge_chain_replay(&cov, &att_avail, &local_stages);
      CHECK(!att_avail && local_stages == 0);

      local_stages = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      hk_pass_merge_chain_replay(&cov, &att_avail, &local_stages);
      CHECK(!att_avail && local_stages == ~(VkPipelineStageFlags2)0);

      hk_pass_merge_chain_add(&cov, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, true);
      CHECK(cov.overflow_promotes);
      att_avail = false;
      local_stages = 0;
      hk_pass_merge_chain_replay(&cov, &att_avail, &local_stages);
      CHECK(!att_avail);
      local_stages = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      hk_pass_merge_chain_replay(&cov, &att_avail, &local_stages);
      CHECK(att_avail);
   }

   printf("hk_pass_merge policy: %u checks passed\n", checks);
   return 0;
}
