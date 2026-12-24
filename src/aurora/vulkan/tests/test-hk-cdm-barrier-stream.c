/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Stream-level CPU-only test for AGX2 CDM barrier narrowing, sparse-site
 * patching, and stream-open gating through libhk. */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hk_barrier.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_agx3c_acceleration_structure.h"
#include "hk_pack.h"
#include "hk_shader.h"
#include "nir_builder.h"

static bool force_next_chunk_switch;
static uint8_t alt_chunk[0x4000];

void __real_hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd,
                                   struct hk_cs *cs, size_t space);
void __wrap_hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd,
                                   struct hk_cs *cs, size_t space);

void
__wrap_hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                              size_t space)
{
   if (force_next_chunk_switch && space >= 0x2000) {
      force_next_chunk_switch = false;
      cs->current = alt_chunk;
      cs->end = alt_chunk + sizeof(alt_chunk);
      cs->stream_linked = true;
      return;
   }
   __real_hk_ensure_cs_has_space(cmd, cs, space);
}

static uint32_t
barrier_record(uint32_t mask)
{
   return mask | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
}

struct fixture {
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   uint8_t stream[0x8000];
};

static void
fixture_init(struct fixture *f, enum agx_chip chip, uint32_t gpu_gen,
             uint32_t perftest)
{
   memset(f, 0, sizeof(*f));
   force_next_chunk_switch = false;

   f->dev.dev.chip = chip;
   f->dev.dev.params.gpu_generation = gpu_gen;
   f->dev.perftest = perftest;
   f->dev.cdm_barrier_default_mask =
      agx2_cdm_barrier_default_word(chip);
   u_rwlock_init(&f->dev.host_alias.patch_lock);

   f->pool.vk.base.device = &f->dev.vk;
   list_inithead(&f->pool.free_cs);
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.sparse_sites = UTIL_DYNARRAY_INIT;

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_CDM;
   f->cs.start = f->stream;
   f->cs.current = f->stream;
   f->cs.end = f->stream + sizeof(f->stream);
   f->cmd.current_cs.cs = &f->cs;
}

static void
fixture_fini(struct fixture *f)
{
   list_for_each_entry_safe(struct hk_cs, cs, &f->pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&f->cmd.sparse_sites);
   u_rwlock_destroy(&f->dev.host_alias.patch_lock);
}

static bool
sparse_site_recorded(const struct hk_cmd_buffer *cmd, const uint32_t *word)
{
   util_dynarray_foreach(&cmd->sparse_sites, struct hk_sparse_site, site) {
      if (site->word == word)
         return true;
   }
   return false;
}

static VkDependencyInfo
make_ssbo_dep(VkMemoryBarrier2 *mb)
{
   *mb = (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
   };
   return (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = mb,
   };
}

static VkDependencyInfo
make_broad_dep(VkMemoryBarrier2 *mb)
{
   *mb = (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
   };
   return (VkDependencyInfo){
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = mb,
   };
}

static struct agx_shader_info
make_compute_shader_info(bool uses_images)
{
   struct agx_shader_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .texture_state_count = uses_images ? 1 : 0,
   };
   return info;
}

static uint32_t *
emit_launch(struct fixture *f, struct agx_shader_info *info)
{
   hk_dispatch_with_usc(&f->dev, &f->cs, info, 0x1000, agx_1d(64),
                        agx_workgroup(64, 1, 1));
   return (uint32_t *)f->cs.current - 1;
}

static uint32_t *
emit_precomp_launch(struct fixture *f)
{
   struct agx_cdm_launch_word_0_packed launch = {0};
   f->cmd.state.cs.cdm_barrier_full_needed = true;
   f->cmd.state.cs.cdm_stream_has_images = true;
   hk_dispatch_with_usc_launch(&f->dev, &f->cs, launch, 0x1000, agx_1d(64),
                               agx_workgroup(64, 1, 1), false);
   return (uint32_t *)f->cs.current - 1;
}

/* Pure SSBO barrier between two AGX2 launches emits 0x170 between them and
 * defers the second launch's tail until stream close (0x1ff), while late
 * submit-time sparse patching upgrades both records to 0xfffff. */
static void
test_pure_ssbo_narrows_between_launches(enum agx_chip chip, uint32_t gen)
{
   struct fixture f;
   fixture_init(&f, chip, gen, 0);

   struct agx_shader_info pure = make_compute_shader_info(false);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 0);

   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(f.cmd.state.cs.cdm_barrier_pending);
   assert(!f.cmd.state.cs.cdm_barrier_full_needed);

   emit_launch(&f, &pure);
   uint32_t *b1 = (uint32_t *)after_l1;
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
   assert(f.cs.stats.cmds == 2);
   assert(f.cs.stats.flushes == 1);
   assert(!f.cmd.state.cs.cdm_barrier_pending);
   assert(f.cs.cdm_flush_pending);
   assert(sparse_site_recorded(&f.cmd, b1));

   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   uint32_t *b2 = (uint32_t *)f.cs.current - 1;
   assert(*b2 == barrier_record(0x1ffu));
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.stats.flushes == 2);
   assert(sparse_site_recorded(&f.cmd, b2));
   assert((uint8_t *)b2 > (uint8_t *)after_l1);

   /* Late sparse creation upgrades both the narrowed 0x170 record and the
    * trailing 0x1ff record to the full word at submit. */
   struct vk_command_buffer *cmds[] = { &f.cmd.vk };
   hk_submit_patch_sparse_sites(&f.dev, cmds, 1);
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   assert(*b2 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));

   fixture_fini(&f);
}

/* Even if the second launch triggers a chunk switch, the pending pure SSBO
 * barrier still emits 0x170 before launch 2 and 0x1ff on stream close. */
static void
test_pure_ssbo_narrows_before_chunk_switch(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);

   struct agx_shader_info pure = make_compute_shader_info(false);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(f.cs.cdm_flush_pending);

   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));

   force_next_chunk_switch = true;
   emit_launch(&f, &pure);
   assert(f.cs.stream_linked);
   uint32_t *b1 = (uint32_t *)after_l1;
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   uint32_t *b2 = (uint32_t *)f.cs.current - 1;
   assert(*b2 == barrier_record(0x1ffu));

   fixture_fini(&f);
}

/* Broad/image/merged barriers and stream close keep the conservative 0x1ff
 * default word; independent launches defer until stream close. */
static void
test_conservative_cases_keep_default_word(void)
{
   struct fixture f;
   struct agx_shader_info pure = make_compute_shader_info(false);
   struct agx_shader_info img = make_compute_shader_info(true);
   VkMemoryBarrier2 mb_ssbo, mb_broad;
   VkDependencyInfo dep_ssbo = make_ssbo_dep(&mb_ssbo);
   VkDependencyInfo dep_broad = make_broad_dep(&mb_broad);

   /* 1. No barrier between two launches: zero mid-stream barriers, 0x1ff at close. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   emit_launch(&f, &pure);
   assert(f.cs.stats.flushes == 0);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
   assert(f.cs.stats.flushes == 1);
   fixture_fini(&f);

   /* 2. Broad ALL_COMMANDS barrier between two launches. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_broad));
   assert(f.cmd.state.cs.cdm_barrier_full_needed);
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
   fixture_fini(&f);

   /* 3. Pure SSBO barrier merged with a broader barrier before launch 2. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_broad));
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
   fixture_fini(&f);

   /* 4. Image producer -> pure SSBO barrier -> pure consumer. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &img);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
   fixture_fini(&f);

   /* 5. Pure producer -> pure SSBO barrier -> image consumer. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   emit_launch(&f, &img);
   assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
   fixture_fini(&f);

   /* 6. Pure producer -> pure SSBO barrier -> stream close (no launch 2). */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
   assert(f.cs.stats.flushes == 1);
   assert(!f.cmd.state.cs.cdm_barrier_pending);
   assert(!f.cmd.state.cs.cdm_stream_has_images);
   fixture_fini(&f);
}

/* G14G narrowing, sparse devices, and fullcdmbarrier overrides. */
static void
test_full_word_and_overrides(void)
{
   struct fixture f;
   struct agx_shader_info pure = make_compute_shader_info(false);
   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);

   /* G14G uses the reduced 0x1ff AGX2 default word and narrows pure SSBO
    * barriers to 0x170 like G13G/G13X/G14X. */
   fixture_init(&f, AGX_CHIP_G14G, 14, 0);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
   fixture_fini(&f);

   /* Sparse resource created before launch 2 inhibits narrowing. */
   fixture_init(&f, AGX_CHIP_G14X, 14, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   p_atomic_set(&f.dev.sparse_used, 1);
   emit_launch(&f, &pure);
   assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(*((uint32_t *)f.cs.current - 1) == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   fixture_fini(&f);

   /* fullcdmbarrier ends the stream at the barrier and emits 0xfffff. */
   fixture_init(&f, AGX_CHIP_G13X, 13, HK_PERF_FULLCDMBARRIER);
   uint32_t *b1 = emit_launch(&f, &pure);
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(!f.cmd.state.cs.cdm_barrier_pending);
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   fixture_fini(&f);
}

/* Non-M5 HAL300 (G18G) keeps open unsealed compute streams alive across
 * non-host pipeline barriers without AGX2 narrowing state, while sealed/empty
 * streams, pending immediate writes, end timestamps, host barriers,
 * fullcdmbarrier, and open graphics batches still end the compute stream. */
static void
test_stream_open_limits(void)
{
   struct fixture f;
   VkMemoryBarrier2 mb, mb_broad, mb_host;
   VkDependencyInfo dep = make_ssbo_dep(&mb);
   VkDependencyInfo dep_broad = make_broad_dep(&mb_broad);
   mb_host = (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   VkDependencyInfo dep_host = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb_host,
   };

   /* G18G open unsealed stream stays open across compute/general barriers. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   f.cs.stats.cmds = 1;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(!f.cmd.state.cs.cdm_barrier_pending);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_broad));
   assert(!f.cmd.state.cs.cdm_barrier_pending);

   /* Host access, sealed stream, empty stream, imm_writes, end timestamp,
    * open graphics batch, and FULLCDMBARRIER still close the G18G stream. */
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep_host));
   assert(f.cs.cdm_barrier_split);
   f.cs.cdm_barrier_split = false;
   f.cs.g18_dispatch_sealed = true;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(!hk_cdm_visibility_flush_needed(&f.dev, &f.cs, false));
   f.cs.g18_dispatch_sealed = false;

   f.cs.stats.cmds = 0;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   f.cs.stats.cmds = 1;

   f.cs.imm_writes.size = sizeof(uint64_t);
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   f.cs.imm_writes.size = 0;

   f.cs.timestamp.end.handle = 1;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   f.cs.timestamp.end.handle = 0;

   struct hk_cs g18_gfx = {0};
   f.cmd.current_cs.gfx = &g18_gfx;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   f.cmd.current_cs.gfx = NULL;

   f.dev.perftest = HK_PERF_FULLCDMBARRIER;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(f.cs.cdm_barrier_split);
   fixture_fini(&f);

   /* Open graphics batch on AGX2 must also end the compute stream. */
   fixture_init(&f, AGX_CHIP_G13X, 13, 0);
   struct hk_cs gfx_cs = {0};
   f.cs.stats.cmds = 1;
   f.cmd.current_cs.gfx = &gfx_cs;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(f.cmd.state.cs.cdm_barrier_full_needed);
   fixture_fini(&f);
}

static void
test_defer_flush_g13(enum agx_chip chip)
{
   struct fixture f;
   struct agx_shader_info pure = make_compute_shader_info(false);
   VkMemoryBarrier2 mb_ssbo, mb_broad;
   VkDependencyInfo dep_ssbo = make_ssbo_dep(&mb_ssbo);
   VkDependencyInfo dep_broad = make_broad_dep(&mb_broad);

   /* 1. Two independent launches: zero barriers between them, 0x1ff at close. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   assert(f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 0);
   size_t len1 = (uint8_t *)f.cs.current - f.stream;
   emit_launch(&f, &pure);
   assert(f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 0);
   assert((size_t)((uint8_t *)f.cs.current - f.stream) == 2 * len1);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 1);
   uint32_t *end_w = (uint32_t *)f.cs.current - 1;
   assert(*end_w == barrier_record(0x1ffu));
   assert(sparse_site_recorded(&f.cmd, end_w));
   fixture_fini(&f);

   /* 2. Pure SSBO barrier between two launches emits 0x170; stream close emits
    * 0x1ff; late sparse patching upgrades both to 0xfffff. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   void *after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   emit_launch(&f, &pure);
   uint32_t *mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x170u));
   assert(sparse_site_recorded(&f.cmd, mid_w));
   assert(f.cs.cdm_flush_pending);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(!f.cs.cdm_flush_pending);
   uint32_t *tail_w = (uint32_t *)f.cs.current - 1;
   assert(*tail_w == barrier_record(0x1ffu));
   assert(sparse_site_recorded(&f.cmd, tail_w));
   p_atomic_set(&f.dev.sparse_used, 1);
   struct vk_command_buffer *cmds[] = {&f.cmd.vk};
   hk_submit_patch_sparse_sites(&f.dev, cmds, 1);
   assert(*mid_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   assert(*tail_w == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   fixture_fini(&f);

   /* 3. Broad barrier between two launches emits 0x1ff. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_broad));
   emit_launch(&f, &pure);
   mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x1ffu));
   assert(f.cs.cdm_flush_pending);
   fixture_fini(&f);

   /* 4. Deferred launch followed by in_meta launch flushes 0x1ff before meta
    * and meta emits trailing 0x1ff. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   f.cmd.in_meta = true;
   uint32_t *meta_tail = emit_launch(&f, &pure);
   f.cmd.in_meta = false;
   mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x1ffu));
   assert(*meta_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   fixture_fini(&f);

   /* 5. Internal precomp launches (e.g. query reset -> query copy on the same
    * stream) never defer: each emits its own trailing 0x1ff flush. */
   fixture_init(&f, chip, 13, 0);
   uint32_t *p1_tail = emit_precomp_launch(&f);
   assert(*p1_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 1);
   uint32_t *p2_tail = emit_precomp_launch(&f);
   assert(*p2_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 2);
   fixture_fini(&f);

   /* 6. Deferred app dispatch followed by precomp drains 0x1ff before precomp
    * and emits trailing 0x1ff after precomp. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   assert(f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 0);
   after_l1 = f.cs.current;
   p1_tail = emit_precomp_launch(&f);
   mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x1ffu));
   assert(*p1_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 2);
   fixture_fini(&f);

   /* 7. Deferred app dispatch -> pure SSBO barrier -> precomp must upgrade the
    * pending barrier to full 0x1ff (not 0x170) and flush after precomp. */
   fixture_init(&f, chip, 13, 0);
   emit_launch(&f, &pure);
   after_l1 = f.cs.current;
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
   p1_tail = emit_precomp_launch(&f);
   mid_w = (uint32_t *)after_l1;
   assert(*mid_w == barrier_record(0x1ffu));
   assert(*p1_tail == barrier_record(0x1ffu));
   assert(!f.cs.cdm_flush_pending);
   assert(f.cs.stats.flushes == 2);
   fixture_fini(&f);

   /* 8. fullcdmbarrier disables deferral and emits 0xfffff per launch. */
   fixture_init(&f, chip, 13, HK_PERF_FULLCDMBARRIER);
   uint32_t *b1 = emit_launch(&f, &pure);
   assert(*b1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
   assert(!f.cs.cdm_flush_pending);
   fixture_fini(&f);
}

/* hk_cdm_flush_recorded() and hk_cdm_flush_orders_image_writes() describe what
 * the flush does: a chip whose stream gets no record must not claim that the
 * stream orders anything. */
static void
test_flush_capability_matches_stream(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen, clusters;
   } cases[] = {
      {AGX_CHIP_G13G, 13, 1}, {AGX_CHIP_G13X, 13, 2}, {AGX_CHIP_G14G, 14, 1},
      {AGX_CHIP_G14X, 14, 2}, {AGX_CHIP_G15G, 15, 1}, {AGX_CHIP_G15S, 15, 2},
      {AGX_CHIP_G15C, 15, 4}, {AGX_CHIP_G16G, 16, 1}, {AGX_CHIP_G17P, 17, 1},
      {AGX_CHIP_G17G, 17, 1}, {AGX_CHIP_G17S, 17, 2}, {AGX_CHIP_G17C, 17, 4},
      {AGX_CHIP_G17D, 17, 8}, {AGX_CHIP_G18G, 18, 1},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned memory = 0; memory < 2; ++memory) {
         struct fixture f;
         fixture_init(&f, cases[i].chip, cases[i].gen, 0);
         f.dev.dev.params.num_clusters_total = cases[i].clusters;
         f.cs.stats.cmds = 1;
         hk_cdm_visibility_flush(&f.dev, &f.cs, memory);

         const bool recorded = f.cs.current != f.cs.start;
         assert(recorded == (f.cs.strong_flush_end != NULL));
         assert(recorded == hk_cdm_flush_recorded(&f.dev));
         assert(recorded || !hk_cdm_flush_orders_image_writes(&f.dev));
         fixture_fini(&f);
      }
   }
}

static void
agx3_reset_cs_with_weak_barrier(struct fixture *f)
{
   f->cs.current = f->stream + 64;
   f->cs.weak_barrier_end = f->cs.current;
   f->cs.strong_flush_end = NULL;
   f->cs.memory_flush_end = NULL;
   f->cs.pending_ssbo_barrier_end = NULL;
   f->cs.pending_ssbo_image_flush = false;
   f->cs.has_unflushed_xfer_write = false;
   f->cs.pending_xfer_visibility_flush = false;
   f->cs.pending_xfer_requires_global_store = false;
   f->cs.app_dispatch_end = f->cs.current;
   f->cs.stats.cmds = 1;
   f->cs.stats.flushes = 0;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.sync.xfer_write_count = 0;
   f->cmd.sync.xfer_any = NULL;
}

static void
test_agx3_war_and_layout_barrier_flushes(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen;
   } chips[] = {
      {AGX_CHIP_G15G, 15},
      {AGX_CHIP_G15S, 15},
      {AGX_CHIP_G16G, 16},
      {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G17G, 17},
      {AGX_CHIP_G17S, 17},
      {AGX_CHIP_G17C, 17},
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct fixture f;
      fixture_init(&f, chips[ci].chip, chips[ci].gen, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.dev.params.num_clusters_total = 1;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      struct hk_image plain_img;
      memset(&plain_img, 0, sizeof(plain_img));
      plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      plain_img.vk.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_STORAGE_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;

      /* 1. Empty VkDependencyInfo is a complete no-op: preserves suspended
       * pass, sync.epoch, and open weak barrier. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.suspended_pass.valid = true;
      const uint32_t epoch0 = f.cmd.sync.epoch;
      const VkDependencyInfo empty = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      };
      hk_CmdPipelineBarrier2(cb, &empty);
      assert(f.cmd.suspended_pass.valid);
      assert(f.cmd.sync.epoch == epoch0);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == f.cs.current);

      /* 2. TOP_OF_PIPE -> FRAGMENT_SHADER (src_kinds == 0) does not bump
       * sync.epoch or emit a CDM flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      const uint32_t epoch1 = f.cmd.sync.epoch;
      VkImageMemoryBarrier2 init_bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
         .srcAccessMask = 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&plain_img),
      };
      const VkDependencyInfo init_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &init_bar,
      };
      hk_CmdPipelineBarrier2(cb, &init_dep);
      assert(f.cmd.sync.epoch == epoch1);
      assert(f.cs.strong_flush_end == NULL);

      /* 3. WAR image layout transition (SHADER_READ_ONLY -> GENERAL,
       * COMPUTE -> COMPUTE, SHADER_READ -> SHADER_WRITE) keeps the weak
       * ordering record instead of upgrading to a strong flags=5 flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 war_img = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&plain_img),
      };
      const VkDependencyInfo war_img_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &war_img,
      };
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);

      /* 4. Cross-stage WAR (ALL_COMMANDS -> ALL_COMMANDS, SHADER_READ ->
       * SHADER_WRITE) also keeps the weak ordering record. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 all_war = war_img;
      all_war.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      all_war.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      all_war.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      all_war.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      const VkDependencyInfo all_war_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &all_war,
      };
      hk_CmdPipelineBarrier2(cb, &all_war_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);

      /* 5. Safety: RAW image transition MUST emit a strong flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 raw_img = war_img;
      raw_img.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
      raw_img.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      raw_img.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      raw_img.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
      const VkDependencyInfo raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &raw_img,
      };
      hk_CmdPipelineBarrier2(cb, &raw_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 6. Safety: WAW image barrier MUST emit a strong flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 waw_img = war_img;
      waw_img.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      waw_img.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      const VkDependencyInfo waw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &waw_img,
      };
      hk_CmdPipelineBarrier2(cb, &waw_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 7. Safety: visibility-only half (srcAccess = 0, dstAccess = READ)
       * MUST emit a strong flush (Vulkan dependency chain). */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 vis_img = war_img;
      vis_img.srcAccessMask = 0;
      vis_img.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
      const VkDependencyInfo vis_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &vis_img,
      };
      hk_CmdPipelineBarrier2(cb, &vis_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 8. Safety: queue-family ownership transfer MUST emit a strong flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      VkImageMemoryBarrier2 qf_img = war_img;
      qf_img.srcAccessMask = 0;
      qf_img.dstAccessMask = 0;
      qf_img.srcQueueFamilyIndex = 0;
      qf_img.dstQueueFamilyIndex = 1;
      const VkDependencyInfo qf_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &qf_img,
      };
      hk_CmdPipelineBarrier2(cb, &qf_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 9. Safety: pending transfer write forgotten into graphics MUST flush
       * even on a WAR access mask. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.sync.xfer_any = &f.cs;
      VkMemoryBarrier2 xfer_gfx_war = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
         .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      };
      const VkDependencyInfo xfer_gfx_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &xfer_gfx_war,
      };
      hk_CmdPipelineBarrier2(cb, &xfer_gfx_dep);
      assert(f.cs.strong_flush_end != NULL);

      /* 10. Dynamic host-alias tracking: a pure WAR barrier with alias_live==0
       * records no alias patch site (it has no writes to make available even if
       * an alias is imported later), whereas HK_PERF_WEAKBARRIER on a RAW
       * barrier still records one. */
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cmd.alias_sites.size == 0 && f.cs.alias_sites == 0);

      VkMemoryBarrier2 cs_raw = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      };
      const VkDependencyInfo cs_raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_raw,
      };
      f.dev.perftest |= HK_PERF_WEAKBARRIER;
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cmd.alias_sites.size > 0 && f.cs.alias_sites == 1);
      f.dev.perftest &= ~HK_PERF_WEAKBARRIER;
      f.dev.host_alias.dynamic = false;

      /* 11. Active VA aliasing (alias_live > 0): pure WAR/execution barriers
       * still keep the weak ordering tail and never upgrade an existing
       * non-memory-scoped strong flush, while RAW, WAW, visibility-only, QFOT,
       * xfer-to-gfx, and HK_PERF_WEAKBARRIER RAW barriers still take memory
       * scope on VA-tagged chips. */
      const bool expect_mem_scope =
         hk_va_tagged_caches(chips[ci].chip) &&
         hk_cdm_memory_scope_form(&f.dev);
      p_atomic_set(&f.dev.alias_live, 1);

      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.memory_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cs.stats.flushes == 0);

      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &all_war_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.memory_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cs.stats.flushes == 0);

      /* Existing non-memory strong flush is not upgraded by a pure WAR. */
      agx3_reset_cs_with_weak_barrier(&f);
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end == NULL);
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end == NULL);
      assert(f.cs.stats.flushes == 1);

      /* Safety under alias_live > 0: RAW, WAW, visibility-only, QFOT, and
       * pending xfer-to-gfx MUST emit a strong (memory-scoped where applicable)
       * flush. */
      const VkDependencyInfo *must_flush[] = {
         &raw_dep,
         &waw_dep,
         &vis_dep,
         &qf_dep,
      };
      for (unsigned mi = 0; mi < ARRAY_SIZE(must_flush); ++mi) {
         agx3_reset_cs_with_weak_barrier(&f);
         hk_CmdPipelineBarrier2(cb, must_flush[mi]);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert((f.cs.memory_flush_end == f.cs.current) == expect_mem_scope);
      }

      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.sync.xfer_any = &f.cs;
      hk_CmdPipelineBarrier2(cb, &xfer_gfx_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert((f.cs.memory_flush_end == f.cs.current) == expect_mem_scope);

      /* HK_PERF_WEAKBARRIER still obeys !alias_scope on RAW barriers, while
       * pure cross-stage WAR barriers stay weak even with WEAKBARRIER set. */
      f.dev.perftest |= HK_PERF_WEAKBARRIER;
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      if (hk_va_tagged_caches(chips[ci].chip)) {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert((f.cs.memory_flush_end == f.cs.current) == expect_mem_scope);
      } else {
         assert(f.cs.strong_flush_end == NULL);
      }

      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &all_war_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.memory_flush_end == NULL);
      assert(f.cs.stats.flushes == 0);
      f.dev.perftest &= ~HK_PERF_WEAKBARRIER;
      p_atomic_set(&f.dev.alias_live, 0);

      /* 12. Pure compute-stream SSBO barriers on chips with
       * AGX_CAP_CDM_PURE_SSBO_WEAK keep the weak 0x60000160 ordering record
       * when !alias_scope, !cdm_stream_has_images, !gfx_open, and
       * !xfer_pending, while recording pending_ssbo_barrier_end and an alias
       * patch site; other chips, image-stream, fullcdmbarrier, and
       * active-alias cases still emit a strong flush. */
      const bool weak_ssbo_chip =
         agx_chip_cdm_pure_ssbo_weak(chips[ci].chip);
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      f.cmd.state.cs.cdm_stream_has_images = false;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.app_dispatch_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cmd.alias_sites.size > 0 && f.cs.alias_sites == 1);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      /* Broad SHADER_READ (covering UBO/sampled/storage reads) stays weak on
       * weak_ssbo_chip with pending_ssbo_image_flush set when no prior
       * image/ray-query dispatch ran, and upgrades on the next
       * image/texel/ray-query dispatch; other chips emit a strong flush
       * immediately. */
      VkMemoryBarrier2 cs_broad_read = cs_raw;
      cs_broad_read.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
      const VkDependencyInfo cs_broad_read_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_broad_read,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_broad_read_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      /* DRAW_INDIRECT / INDIRECT_COMMAND_READ and COPY / TRANSFER_READ/WRITE
       * stay deferred on weak_ssbo_chip (with pending_ssbo_image_flush set so
       * any actual indirect or transfer dispatch upgrades the barrier in place
       * before executing), while other chips and pending transfers/imm_writes
       * still flush immediately. */
      VkMemoryBarrier2 cs_ind_raw = cs_raw;
      cs_ind_raw.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                VK_PIPELINE_STAGE_2_COPY_BIT;
      cs_ind_raw.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                                 VK_ACCESS_2_TRANSFER_WRITE_BIT;
      cs_ind_raw.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                VK_PIPELINE_STAGE_2_COPY_BIT;
      cs_ind_raw.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                                 VK_ACCESS_2_TRANSFER_READ_BIT;
      const VkDependencyInfo cs_ind_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_ind_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      /* With an unflushed transfer write on the stream, COPY/TRANSFER barrier
       * MUST flush immediately and clear has_unflushed_xfer_write. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      f.cmd.sync.xfer_any = &f.cs;
      f.cs.has_unflushed_xfer_write = true;
      hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.pending_ssbo_barrier_end == NULL);
      assert(!f.cs.pending_ssbo_image_flush);
      assert(!f.cs.has_unflushed_xfer_write);
      f.cmd.sync.xfer_any = NULL;

      /* An unrelated SSBO-only dispatch between a narrowed SSBO barrier and a
       * later storage-texel/image or indirect dispatch MUST retain
       * pending_ssbo_image_flush so the later dispatch still emits a strong
       * flush. A read-only texture or SSBO-only indirect dispatch flushes
       * before running (`needs_flush = true`) without poisoning
       * `cdm_stream_has_images` (`writes_images = false`) for subsequent SSBO
       * barriers. */
      if (weak_ssbo_chip) {
         agx3_reset_cs_with_weak_barrier(&f);
         util_dynarray_clear(&f.cmd.alias_sites);
         f.cs.alias_sites = 0;
         f.cmd.state.cs.cdm_stream_has_images = false;
         hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_image_flush);

         /* Unrelated SSBO-only dispatch runs and appends its own weak tail. */
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(f.cs.pending_ssbo_image_flush);
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;

         /* Read-only texture or indirect SSBO-only dispatch flushes pending
          * SSBO writes before executing, but leaves cdm_stream_has_images false. */
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         assert(f.cs.stats.flushes == 1);

         /* Next SSBO barrier after that read-only/indirect dispatch stays weak. */
         f.cs.current = f.stream + 192;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_CmdPipelineBarrier2(cb, &cs_ind_dep);
         assert(f.cs.strong_flush_end != f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);

         /* Later storage-image-writing dispatch triggers the deferred flush
          * AND sets cdm_stream_has_images so the following barrier flushes. */
         hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         assert(f.cs.stats.flushes == 2);

         /* Closing a stream with an unfulfilled pending_ssbo_image_flush also
          * flushes at stream end so later streams/merges see the writes. */
         agx3_reset_cs_with_weak_barrier(&f);
         f.cmd.state.cs.cdm_stream_has_images = false;
         hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
         hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, false);
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cs.stats.flushes == 1);
      }

      /* Compute + graphics shader stages with storage-only access also stay weak
       * on weak_ssbo_chip when no graphics stream is open. */
      VkMemoryBarrier2 cs_gfx_raw = cs_raw;
      cs_gfx_raw.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
      cs_gfx_raw.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
      const VkDependencyInfo cs_gfx_raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_gfx_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &cs_gfx_raw_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
      }

      /* Stream with prior image dispatch MUST emit a strong flush and clear
       * cdm_stream_has_images. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.pending_ssbo_barrier_end == NULL);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      /* UNIFORM_READ stays weak on weak_ssbo_chip (coherent with prior SSBO
       * writes for both main-program and CProg preamble loads) and strong
       * elsewhere; MEMORY_READ MUST still emit a strong flush on every chip. */
      VkMemoryBarrier2 cs_ubo_raw = cs_raw;
      cs_ubo_raw.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
      const VkDependencyInfo cs_ubo_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_ubo_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_ubo_dep);
      if (weak_ssbo_chip) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
      }

      VkMemoryBarrier2 cs_mem_raw = cs_raw;
      cs_mem_raw.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
      const VkDependencyInfo cs_mem_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_mem_raw,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &cs_mem_dep);
      assert(f.cs.strong_flush_end == f.cs.current);

      /* FULLCDMBARRIER override forces a strong flush. */
      f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      f.dev.perftest &= ~HK_PERF_FULLCDMBARRIER;

      f.dev.host_alias.dynamic = false;

      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }
}

static void
test_m5_indirect_refit_visibility(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G17S, 2},
      {AGX_CHIP_G17C, 4},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct fixture f;
      fixture_init(&f, chips[i].chip, 17, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      f.dev.dev.params.num_clusters_total = chips[i].clusters;
      f.cs.stats.cmds = 1;
      f.cs.current = f.stream + AGX3_CDM_BARRIER_SIZE;
      f.cs.weak_barrier_end = f.cs.current;

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd),
                             hk_m5_update_barrier_info());

      if (agx_chip_cdm_pure_ssbo_weak(chips[i].chip)) {
         /* On M5 chips with AGX_CAP_CDM_PURE_SSBO_WEAK, the pure compute
          * barrier defers the visibility flush until the indirect refit
          * dispatch calls hk_agx3_prepare_cdm_dispatch_ex(...,
          * needs_flush=true, ...), which upgrades the barrier word in place
          * before the indirect grid fetch. */
         assert(f.cs.stats.flushes == 0 && f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         assert(f.cs.pending_ssbo_barrier_end == NULL);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      uint8_t flush[AGX3_CDM_BARRIER_SIZE];
      assert(hk_cdm_pack_visibility_flush(&f.dev, false, flush));
      assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.current == f.stream + sizeof(flush));
      assert(memcmp(f.stream, flush, sizeof(flush)) == 0);
      fixture_fini(&f);
   }
}


static struct hk_cs *
alloc_g18g_cdm_cs(struct hk_cmd_buffer *cmd, uint8_t *buf, size_t cap,
                  size_t used, uint32_t cmds)
{
   struct hk_cs *cs = calloc(1, sizeof(*cs));
   assert(cs != NULL);
   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->start = buf;
   cs->current = buf + used;
   cs->end = buf + cap;
   cs->stats.cmds = cmds;
   cs->stats.calls = cmds;
   cs->sync.kind = HK_SYNC_COMPUTE;
   list_addtail(&cs->node, &cmd->control_streams);
   return cs;
}

static void
destroy_all_control_streams(struct hk_cmd_buffer *cmd)
{
   list_for_each_entry_safe(struct hk_cs, cs, &cmd->control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
}

/* Final stream-list test: hk_cmd_buffer_merge_control_streams() merges
 * ordinary adjacent G18G compute streams up to HK_G18_BATCH_LAUNCHES, while
 * preserving mandatory boundaries from HOST-access barriers and
 * FULLCDMBARRIER (including through an earlier merge into the preceding
 * stream). */
static void
test_g18g_merge_control_streams_preserves_barrier_splits(void)
{
   struct fixture f;
   VkMemoryBarrier2 mb_comp, mb_host;
   VkDependencyInfo dep_comp = make_ssbo_dep(&mb_comp);
   mb_host = (VkMemoryBarrier2){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   VkDependencyInfo dep_host = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb_host,
   };
   uint8_t buf_a[0x1000], buf_b[0x1000], buf_c[0x1000];

   /* 1. Control: two ordinary adjacent G18G streams (63 + 1 launches) merge. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, HK_G18_BATCH_LAUNCHES - 1);
   alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 1);
   struct hk_cs *only = list_first_entry(&f.cmd.control_streams, struct hk_cs, node);
   assert(only->stats.cmds == HK_G18_BATCH_LAUNCHES);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);

   /* 2. HOST-access barrier closes stream 1 and final merge keeps both separate. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   struct hk_cs *s1 = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   f.cmd.current_cs.cs = s1;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep_host));
   assert(s1->cdm_barrier_split);
   alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);

   /* 3. FULLCDMBARRIER closes stream 1 and final merge keeps both separate. */
   fixture_init(&f, AGX_CHIP_G18G, 18, HK_PERF_FULLCDMBARRIER);
   list_inithead(&f.cmd.control_streams);
   s1 = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   f.cmd.current_cs.cs = s1;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep_comp));
   assert(s1->cdm_barrier_split);
   alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);

   /* 4. Three streams [A, B(host-split), C]: A+B merge preserving B's split, C stays separate. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   struct hk_cs *sa = alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, 1);
   struct hk_cs *sb = alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 1);
   f.cmd.current_cs.cs = sb;
   assert(hk_cdm_record_pipeline_barrier(&f.cmd, &dep_host));
   assert(sb->cdm_barrier_split);
   alloc_g18g_cdm_cs(&f.cmd, buf_c, sizeof(buf_c), 64, 1);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   assert(sa->stats.cmds == 2 && sa->cdm_barrier_split);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);

   /* 5. Launch cap still splits 63 + 2 launches. */
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   list_inithead(&f.cmd.control_streams);
   alloc_g18g_cdm_cs(&f.cmd, buf_a, sizeof(buf_a), 64, HK_G18_BATCH_LAUNCHES - 1);
   alloc_g18g_cdm_cs(&f.cmd, buf_b, sizeof(buf_b), 64, 2);
   hk_cmd_buffer_merge_control_streams(&f.cmd);
   assert(list_length(&f.cmd.control_streams) == 2);
   destroy_all_control_streams(&f.cmd);
   fixture_fini(&f);
}


static void
test_hal200_flush_pending_indirect_for_chip(enum agx_chip chip, unsigned arch)
{
   assert(hk_agx3_can_batch_indirect_compute(chip));
   struct agx3_cdm_direct_template_sources sources;
   assert(agx3_cdm_direct_template_sources_compute(true, false, false, &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = chip,
      .program_va = UINT64_C(0x100000b0000),
      .shader_va = UINT64_C(0x10000000100),
      .launch_sources = sources,
   };
   struct agx3_compute_program prog;
   assert(agx3_g17p_native_compute_program_bind(&desc, &prog));

   /* 1. Three overlap-eligible launches elide the two interior weak barriers
    *    (24 + 24 + 28 = 76 bytes) and leave weak_barrier_end / app_dispatch_end
    *    pointing to the final launch's weak barrier. */
   struct fixture f;
   fixture_init(&f, chip, arch, 0);
   f.cs.current = f.stream;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          2 * AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 2. A non-overlap launch in the middle suppresses barrier elision on both
    *    adjacent boundaries (28 + 28 + 28 = 84 bytes). */
   fixture_init(&f, chip, arch, 0);
   f.cs.current = f.stream;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   const bool flags[3] = {true, false, true};
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = flags[i],
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          3 * AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 3. A pipeline barrier flushes pending indirect launches before recording
    *    its barrier flush on the final launch's weak barrier. */
   fixture_init(&f, chip, arch, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 4;
   f.cs.current = f.stream;
   f.cs.stats.cmds = 2;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 2; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert(f.cs.pending_indirect.size == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 4. A batch is not cut at 64 launches: 200 overlap-eligible launches
    *    flush as one run, 199 bare launches and one with its weak barrier. */
   fixture_init(&f, chip, arch, 0);
   f.cs.current = f.stream;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 200; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          199 * AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);
}

static void
test_g17p_flush_pending_indirect(void)
{
   test_hal200_flush_pending_indirect_for_chip(AGX_CHIP_G17P, 17);
   test_hal200_flush_pending_indirect_for_chip(AGX_CHIP_G16G, 16);
}

static void
test_g15s_flush_pending_indirect(void)
{
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G17P));
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G15S));
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G16G));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G13G));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G14X));
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G15G));
   assert(hk_agx3_can_batch_indirect_compute(AGX_CHIP_G15C));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G17G));
   assert(!hk_agx3_can_batch_indirect_compute(AGX_CHIP_G18G));

   struct agx3_cdm_direct_template_sources sources;
   assert(agx3_cdm_direct_template_sources_compute(true, false, false, &sources));
   const struct agx3_g17p_native_compute_program_desc desc = {
      .chip = AGX_CHIP_G15S,
      .program_va = UINT64_C(0x100000b0000),
      .shader_va = UINT64_C(0x10000000100),
      .launch_sources = sources,
   };
   struct agx3_compute_program prog;
   assert(agx3_g17p_native_compute_program_bind(&desc, &prog));

   uint8_t weak_bytes[AGX3_CDM_BARRIER_SIZE];
   const struct agx3_cdm_barrier_info weak_info = {
      .chip = AGX_CHIP_G15S,
      .flags = 0,
      .wide_visibility = false,
   };
   assert(agx3_cdm_barrier_pack(&weak_info, weak_bytes));

   uint8_t wide_bytes[AGX3_CDM_BARRIER_SIZE];
   const struct agx3_cdm_barrier_info wide_info = {
      .chip = AGX_CHIP_G15S,
      .flags = 0x5,
      .wide_visibility = true,
   };
   assert(agx3_cdm_barrier_pack(&wide_info, wide_bytes));

   /* 1. Normal path: K grid helpers end with a trailing weak barrier.
    *    hk_flush_pending_indirect() upgrades that single weak barrier in place
    *    to G15 wide visibility (0x600215fe, 0 extra bytes), then emits 3
    *    overlap-eligible launches (24 + 24 + 28 = 76 bytes). */
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   memcpy(f.stream, weak_bytes, sizeof(weak_bytes));
   f.cs.current = (uint32_t *)(f.stream + sizeof(weak_bytes));
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert(memcmp(f.stream, wide_bytes, sizeof(wide_bytes)) == 0);
   assert(f.cs.stats.flushes == 1);
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_CDM_BARRIER_SIZE +
             2 * AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 2. Chunk-switch path (weak_barrier_end == NULL): appends one 4-byte G15
    *    wide visibility flush before the 3 indirect launches. */
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   f.cs.current = (uint32_t *)f.stream;
   f.cs.weak_barrier_end = NULL;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert(memcmp(f.stream, wide_bytes, sizeof(wide_bytes)) == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_CDM_BARRIER_SIZE +
             2 * AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
             AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 3. Non-overlap middle launch suppresses barrier elision on both adjacent
    *    boundaries (28 + 28 + 28 = 84 bytes after the upgraded wide flush). */
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   memcpy(f.stream, weak_bytes, sizeof(weak_bytes));
   f.cs.current = (uint32_t *)(f.stream + sizeof(weak_bytes));
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   const bool flags[3] = {true, false, true};
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = flags[i],
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   hk_flush_pending_indirect(&f.cmd, &f.cs);
   assert(f.cs.pending_indirect.size == 0);
   assert(memcmp(f.stream, wide_bytes, sizeof(wide_bytes)) == 0);
   assert((uint8_t *)f.cs.current - f.stream ==
          AGX3_CDM_BARRIER_SIZE + 3 * AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == f.cs.current);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);

   /* 4. Pipeline barrier flushes pending indirect launches first (upgrading
    *    the helper tail to G15 wide visibility for the CDM indirect fetch);
    *    a pure compute-stream SSBO barrier then leaves the final indirect
    *    tail weak (0x60000160) on G15S, while a subsequent non-SSBO barrier
    *    upgrades that final tail in place to wide visibility (0x600215fe). */
   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 2;
   memcpy(f.stream, weak_bytes, sizeof(weak_bytes));
   f.cs.current = (uint32_t *)(f.stream + sizeof(weak_bytes));
   f.cs.weak_barrier_end = f.cs.current;
   f.cs.stats.cmds = 2;
   f.cs.pending_indirect = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 2; ++i) {
      struct hk_g17p_pending_indirect e = {
         .launch = prog,
         .geometry_va = UINT64_C(0x100001014c0) + (uint64_t)i * 64,
         .can_overlap = true,
      };
      util_dynarray_append(&f.cs.pending_indirect, e);
   }
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert(f.cs.pending_indirect.size == 0);
   assert(memcmp(f.stream, wide_bytes, sizeof(wide_bytes)) == 0);
   const size_t expected_len = AGX3_CDM_BARRIER_SIZE +
                               AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE +
                               AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE;
   assert((uint8_t *)f.cs.current - f.stream == expected_len);
   assert(memcmp(f.stream + expected_len - sizeof(weak_bytes), weak_bytes,
                 sizeof(weak_bytes)) == 0);

   mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert((uint8_t *)f.cs.current - f.stream == expected_len);
   assert(memcmp(f.stream + expected_len - sizeof(wide_bytes), wide_bytes,
                 sizeof(wide_bytes)) == 0);
   util_dynarray_fini(&f.cs.pending_indirect);
   fixture_fini(&f);
}

/* G18G in-pass barriers use hk_classify_pass_barrier() to keep non-splitting
 * attachment/execution barriers inside the active render pass (splitting only
 * on real split reasons), and outside-pass barriers update render-pack head
 * and tail edges so cross-CB render packing tracks framebuffer-local barriers
 * while refusing non-local ones. */
static void
test_g18g_inpass_and_render_pack_barriers(void)
{
   struct fixture f;
   uint8_t gfx_buf[0x1000];
   struct hk_cs gfx_cs;

   /* 1-2. In-pass barriers on G18G and AGX2 (G13G/G14G):
    *      COLOR_ATTACHMENT_OUTPUT -> COLOR_ATTACHMENT_OUTPUT (BY_REGION) stays
    *      in the active render pass without splitting, while a non-local
    *      sampled read splits the render pass and records pass_req. */
   const VkMemoryBarrier2 local_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
   };
   const VkDependencyInfo local_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &local_mb,
   };
   const VkMemoryBarrier2 split_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   const VkDependencyInfo split_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &split_mb,
   };
   const struct {
      enum agx_chip chip;
      unsigned gen;
      unsigned rev;
   } inpass_chips[] = {
      {AGX_CHIP_G18G, 18, 0},
      {AGX_CHIP_G13G, 13, 0},
      {AGX_CHIP_G14G, 14, 0},
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(inpass_chips); ++ci) {
      uint8_t upload_buf[0x1000];
      fixture_init(&f, inpass_chips[ci].chip, inpass_chips[ci].gen,
                   inpass_chips[ci].rev);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      f.cmd.uploader.main.map = upload_buf;
      f.cmd.uploader.main.base = UINT64_C(0x100000);
      f.cmd.uploader.main.capacity = sizeof(upload_buf);
      f.cmd.current_cs.cs = NULL;
      memset(&gfx_cs, 0, sizeof(gfx_cs));
      memset(gfx_buf, 0, sizeof(gfx_buf));
      gfx_cs.cmd = &f.cmd;
      gfx_cs.type = HK_CS_VDM;
      gfx_cs.start = gfx_buf;
      gfx_cs.current = gfx_buf;
      gfx_cs.end = gfx_buf + sizeof(gfx_buf);
      gfx_cs.stats.cmds = 1;
      gfx_cs.sync.seq = 1;
      gfx_cs.sync.kind = HK_SYNC_GFX;
      list_addtail(&gfx_cs.node, &f.cmd.control_streams);
      f.cmd.current_cs.gfx = &gfx_cs;
      f.cmd.sync.in_pass = true;
      f.cmd.sync.pass_start_seq = 0;
      f.cmd.sync.next_seq = 2;
      f.cmd.sync.last[HK_SYNC_VDM][util_logbase2(HK_SYNC_GFX)] = &gfx_cs;

      const uint32_t epoch_before = f.cmd.sync.epoch;
      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &local_dep);
      assert(f.cmd.current_cs.gfx == &gfx_cs);
      assert(f.cmd.state.barrier_stats.kept == 1);
      assert(f.cmd.state.barrier_stats.splits == 0);
      assert(!f.cmd.state.gfx.render.kept_local_read_barrier);
      assert(f.cmd.sync.epoch == epoch_before + 1);

      struct hk_image att_img = {0};
      att_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      struct hk_image_view att_view = {0};
      att_view.vk.image = &att_img.vk;
      f.cmd.state.gfx.render.color_att_count = 1;
      f.cmd.state.gfx.render.color_att[0].iview = &att_view;
      f.cmd.state.gfx.render.color_att[0].layout =
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      f.cmd.state.gfx.render.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &split_dep);
      assert(f.cmd.current_cs.gfx == NULL);
      assert(f.cmd.state.barrier_stats.splits == 1);
      assert(f.cmd.sync.pass_req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut ==
             &gfx_cs);
      list_del(&gfx_cs.node);
      fixture_fini(&f);
   }

   /* 3. Outside-pass render-pack edge barriers on non-AGX3BC pass-merge chips
    *    (G18G and AGX2 G13G/G14G): framebuffer-local barrier keeps
    *    head_open/tail_open and advances epochs; non-local barrier closes
    *    tail_open and marks head_dep as END. */
   const struct {
      enum agx_chip chip;
      unsigned arch;
   } edge_chips[] = {
      {AGX_CHIP_G18G, 18},
      {AGX_CHIP_G13G, 13},
      {AGX_CHIP_G14G, 14},
   };
   const VkBufferMemoryBarrier2 xfer_bb = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .srcQueueFamilyIndex = 0,
      .dstQueueFamilyIndex = 1,
   };
   const VkDependencyInfo xfer_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &xfer_bb,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(edge_chips); ++i) {
      fixture_init(&f, edge_chips[i].chip, edge_chips[i].arch, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      f.cmd.current_cs.cs = NULL;
      f.cmd.render_pack.head_open = true;
      f.cmd.render_pack.head_epoch = f.cmd.sync.epoch;
      f.cmd.render_pack.tail_open = true;
      f.cmd.render_pack.tail_epoch = f.cmd.sync.epoch;

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &local_dep);
      assert(f.cmd.render_pack.head_open);
      assert(f.cmd.render_pack.tail_open);
      assert(f.cmd.render_pack.head_dep == HK_M5_MERGE_DEP_LOCAL);
      assert(f.cmd.render_pack.tail_dep == HK_M5_MERGE_DEP_LOCAL);
      assert(f.cmd.render_pack.head_epoch == f.cmd.sync.epoch);
      assert(f.cmd.render_pack.tail_epoch == f.cmd.sync.epoch);

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &split_dep);
      assert(f.cmd.render_pack.head_open);
      assert(f.cmd.render_pack.tail_open);
      assert(f.cmd.render_pack.head_dep == HK_M5_MERGE_DEP_ORDERED);
      assert(f.cmd.render_pack.tail_dep == HK_M5_MERGE_DEP_ORDERED);
      assert(f.cmd.render_pack.head_epoch == f.cmd.sync.epoch);
      assert(f.cmd.render_pack.tail_epoch == f.cmd.sync.epoch);

      hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &xfer_dep);
      assert(!f.cmd.render_pack.tail_open);
      assert(f.cmd.render_pack.tail_dep == HK_M5_MERGE_DEP_END);
      assert(f.cmd.render_pack.head_dep == HK_M5_MERGE_DEP_END);
      fixture_fini(&f);
   }
}

static void
test_agx3_defer_xfer_visibility_flush(void)
{
   struct hk_image plain_img = {0};
   plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   plain_img.vk.usage =
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

   VkImageMemoryBarrier2 undef_to_dst = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo undef_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_to_dst,
   };

   VkImageMemoryBarrier2 xfer_to_shader = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo xfer_shader_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &xfer_to_shader,
   };

   VkImageMemoryBarrier2 xfer_to_xfer_raw = xfer_to_shader;
   xfer_to_xfer_raw.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   xfer_to_xfer_raw.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
   xfer_to_xfer_raw.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   const VkDependencyInfo xfer_raw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &xfer_to_xfer_raw,
   };

   const struct {
      enum agx_chip chip;
      unsigned arch;
   } chips[] = {
      { AGX_CHIP_G17P, 16 },
      { AGX_CHIP_G17S, 17 },
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct fixture f;
      fixture_init(&f, chips[ci].chip, chips[ci].arch, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = 2;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      /* 1. 32 batched CopyBufferToImage uploads with per-texture UNDEFINED->DST
       *    and DST->SHADER_READ barriers coalesce to 0 mid-stream flushes and
       *    1 single flush at stream close (with 1 alias patch site). */
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      f.cs.pending_xfer_visibility_flush = false;
      f.cs.has_unflushed_xfer_write = false;

      for (unsigned i = 0; i < 32; ++i) {
         hk_CmdPipelineBarrier2(cb, &undef_dep);
         f.cmd.state.xfer_upload_recording = true;
         hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
         hk_sync_note_xfer_write(&f.cmd, &f.cs);
         f.cs.current = f.stream + 64 + i * 16;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.app_dispatch_end = f.cs.current;
         f.cs.stats.cmds++;
         f.cmd.state.xfer_upload_recording = false;

         hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_xfer_visibility_flush);
         assert(f.cs.has_unflushed_xfer_write);
         assert(f.cs.app_dispatch_end == f.cs.current);
      }

      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.has_unflushed_xfer_write);
      assert(f.cmd.alias_sites.size > 0 && f.cs.alias_sites == 1);

      /* 2. Next non-upload app compute dispatch (even with needs_flush=false)
       *    materializes the deferred transfer flush immediately. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      f.cmd.state.xfer_upload_recording = false;
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.weak_barrier_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.has_unflushed_xfer_write);

      /* 3. Non-upload transfer (e.g. CopyImage/CopyImageToBuffer) flushes. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_xfer_visibility_flush);

      /* 4. TRANSFER -> TRANSFER RAW barrier flushes immediately. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_raw_dep);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cs.pending_xfer_visibility_flush);

      /* 5. Active VA aliasing (alias_live > 0) still coalesces across uploads
       *    and materializes one memory-scoped flush at stream close. */
      p_atomic_set(&f.dev.alias_live, 1);
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      for (unsigned i = 0; i < 8; ++i) {
         f.cmd.state.xfer_upload_recording = true;
         hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
         hk_sync_note_xfer_write(&f.cmd, &f.cs);
         f.cs.current = f.stream + 64 + i * 16;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         f.cmd.state.xfer_upload_recording = false;
         hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_xfer_visibility_flush);
      }
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end == f.cs.current);
      assert(!f.cs.pending_xfer_visibility_flush);
      p_atomic_set(&f.dev.alias_live, 0);

      /* 6. HK_PERF_FULLCDMBARRIER stays conservative and flushes immediately. */
      f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cs.pending_xfer_visibility_flush);
      f.dev.perftest &= ~HK_PERF_FULLCDMBARRIER;

      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }

   /* 7. G15S defers transfer visibility barriers like other single-die AGX3
    *    chips and materializes the wide-visibility flush (0x600215fe) before
    *    the first non-upload consumer. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G15S, 15, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = 2;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cs.pending_xfer_visibility_flush);
      fixture_fini(&f);
   }

   /* 8. G17G (M5) sets has_unflushed_xfer_write through the common transfer
    *    stream-acquisition path (hk_cmd_buffer_get_cs) even without chip-specific
    *    hk_sync_note_xfer_write(), so batched upload barriers defer cleanly. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G17G, 17, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = 2;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.pending_xfer_visibility_flush = false;
      f.cs.has_unflushed_xfer_write = false;

      f.cmd.sync.xfer_depth = 1;
      f.cmd.state.xfer_upload_recording = true;
      struct hk_cs *cs = hk_cmd_buffer_get_cs(&f.cmd, true);
      assert(cs == &f.cs);
      assert(f.cs.has_unflushed_xfer_write);
      hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
      f.cs.current = f.stream + 80;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.app_dispatch_end = f.cs.current;
      f.cs.stats.cmds++;
      f.cmd.state.xfer_upload_recording = false;
      f.cmd.sync.xfer_depth = 0;

      hk_CmdPipelineBarrier2(cb, &xfer_shader_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_xfer_visibility_flush);

      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.has_unflushed_xfer_write);

      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }
}

/* Pure GPU query-reset streams touch only driver-internal query pool and
 * occlusion-query storage, never user-bound or host-aliased memory. On G17P
 * with dynamic host-alias tracking and alias_live == 0, ending such a stream
 * must not record a dynamic alias patch site (which would otherwise disqualify
 * consecutive query-reset command buffers from submit-time packing). Ordinary
 * compute streams and mixed streams keep dynamic alias tracking unchanged. */
static void
test_g17p_query_reset_skips_alias_site(void)
{
   struct fixture f;

   /* 1. Pure query-reset stream on G17P with dynamic aliasing, alias_live == 0. */
   fixture_init(&f, AGX_CHIP_G17P, 17, 0);
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0xdeadbeefu;
   p_atomic_set(&f.dev.alias_live, 0);
   f.cs.type = HK_CS_CDM;
   f.cs.query_access = true;
   f.cs.query_reset_pending = false;
   f.cs.stats.cmds = 1;
   f.cs.stats.calls = 0;
   f.cs.stats.query_reset_dispatches = 1;
   f.cs.stats.query_reset_queries = 4;
   hk_cdm_cache_flush(&f.dev, &f.cs);
   assert(f.cs.strong_flush_end == f.cs.current);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.alias_sites == 0);
   assert(f.cmd.alias_sites.size == 0);
   assert(hk_pack_stream_copy_eligible(&f.cs, hk_cdm_alias_scope(&f.dev)));
   fixture_fini(&f);

   /* 2. Pure query-reset stream with alias_live == 1 still skips memory scope. */
   fixture_init(&f, AGX_CHIP_G17P, 17, 0);
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0xdeadbeefu;
   p_atomic_set(&f.dev.alias_live, 1);
   f.cs.type = HK_CS_CDM;
   f.cs.query_access = true;
   f.cs.query_reset_pending = false;
   f.cs.stats.cmds = 1;
   f.cs.stats.calls = 0;
   f.cs.stats.query_reset_dispatches = 1;
   f.cs.stats.query_reset_queries = 4;
   hk_cdm_cache_flush(&f.dev, &f.cs);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.alias_sites == 0);
   assert(f.cs.memory_flush_end == NULL);
   assert(hk_pack_stream_copy_eligible(&f.cs, hk_cdm_alias_scope(&f.dev)));
   fixture_fini(&f);

   /* 3. Ordinary compute stream on G17P still records an alias patch site. */
   fixture_init(&f, AGX_CHIP_G17P, 17, 0);
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0xdeadbeefu;
   p_atomic_set(&f.dev.alias_live, 0);
   f.cs.type = HK_CS_CDM;
   f.cs.stats.cmds = 1;
   f.cs.stats.calls = 1;
   hk_cdm_cache_flush(&f.dev, &f.cs);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.alias_sites == 1);
   assert(!hk_pack_stream_copy_eligible(&f.cs, hk_cdm_alias_scope(&f.dev)));
   fixture_fini(&f);

   /* 4. Mixed stream (1 query reset + 1 user dispatch) still records alias site. */
   fixture_init(&f, AGX_CHIP_G17P, 17, 0);
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0xdeadbeefu;
   p_atomic_set(&f.dev.alias_live, 0);
   f.cs.type = HK_CS_CDM;
   f.cs.query_access = true;
   f.cs.stats.cmds = 2;
   f.cs.stats.calls = 1;
   f.cs.stats.query_reset_dispatches = 1;
   f.cs.stats.query_reset_queries = 4;
   hk_cdm_cache_flush(&f.dev, &f.cs);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.alias_sites == 1);
   assert(!hk_pack_stream_copy_eligible(&f.cs, hk_cdm_alias_scope(&f.dev)));
   fixture_fini(&f);
}

static void
test_g17p_indirect_ssbo_weak_barrier(void)
{
   /* G17P and G16G elide the strong flush before non-sparse indirect compute
    * launches when prior work is pure SSBO compute, while sparse indirect
    * buffers, G15S (indirect geometry flush + wide vis), and chips without
    * AGX_CAP_CDM_PURE_SSBO_WEAK keep flushing. */
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G17P, 16, 0);
   assert(!hk_g17p_indirect_needs_ssbo_flush(&f.dev, 0));
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, 0x10000));

   /* Simulated pure-SSBO producer -> DRAW_INDIRECT barrier -> non-sparse
    * indirect SSBO consumer keeps the weak barrier and flushes once at
    * stream close. */
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   VkMemoryBarrier2 ind_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkDependencyInfo ind_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &ind_bar,
   };
   agx3_reset_cs_with_weak_barrier(&f);
   for (unsigned i = 0; i < 16; ++i) {
      hk_CmdPipelineBarrier2(cb, &ind_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.pending_ssbo_image_flush);
      const bool needs_flush = hk_g17p_indirect_needs_ssbo_flush(&f.dev, 0);
      assert(!needs_flush);
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, needs_flush, false);
      assert(f.cs.stats.flushes == 0);
      f.cs.current = f.stream + 64 + (i + 1) * 16;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.stats.cmds++;
   }
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.stats.flushes == 1);
   util_dynarray_fini(&f.cmd.alias_sites);
   fixture_fini(&f);

   fixture_init(&f, AGX_CHIP_G16G, 16, 0);
   assert(!hk_g17p_indirect_needs_ssbo_flush(&f.dev, 0));
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, 0x10000));
   fixture_fini(&f);

   fixture_init(&f, AGX_CHIP_G15S, 15, 0);
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, 0));
   fixture_fini(&f);

   fixture_init(&f, AGX_CHIP_G17D, 17, 0);
   assert(hk_g17p_indirect_needs_ssbo_flush(&f.dev, 0));
   fixture_fini(&f);
}

/* Full CDM visibility flushes (including inline strong-tail flushes and AGX2
 * default-word flushes) clear cdm_stream_has_images so subsequent pure-SSBO
 * barriers regain CDM_PURE_SSBO_WEAK / AGX2 0x170 narrowing, without altering
 * cross-stream hk_sync stream kinds or skipping flushes for later image writes. */
static void
test_cdm_stream_has_images_reset_after_full_flush(void)
{
   /* 1. AGX3 (G17P): image_write -> strong flush -> SSBO dispatch -> weak SSBO
    * barrier; and already-strong-flushed stream (inline flags=5 tail) clears
    * cdm_stream_has_images cleanly on visibility flush / barrier. */
   {
      struct fixture f;
      fixture_init(&f, AGX_CHIP_G17P, 16, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      VkMemoryBarrier2 cs_raw = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      };
      VkDependencyInfo cs_raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &cs_raw,
      };

      /* (a) Image write -> barrier emits strong flush & resets
       * cdm_stream_has_images -> subsequent SSBO dispatch + SSBO barrier stays
       * weak while cs->sync.kind stays intact for cross-stream consumers. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.sync.kind = HK_SYNC_COMPUTE;
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.sync.kind == HK_SYNC_COMPUTE);

      /* Next SSBO-only dispatch + SSBO barrier stays weak (0 extra flushes). */
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      f.cs.current = f.stream + 128;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.stats.cmds++;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end != f.cs.current);
      assert(f.cs.pending_ssbo_image_flush);
      assert(f.cs.stats.flushes == 1);

      /* (b) Stream already ending in strong_flush_end (e.g. inline flags=5
       * precomp tail) with sticky cdm_stream_has_images=true: both
       * hk_cdm_visibility_flush() and hk_CmdPipelineBarrier2() reset
       * cdm_stream_has_images=false without emitting a duplicate flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.strong_flush_end = f.cs.current;
      f.cs.weak_barrier_end = NULL;
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.stats.flushes == 0);

      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.stats.flushes == 0);

      /* Subsequent SSBO dispatch + SSBO barrier now takes pure_ssbo_weak. */
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      f.cs.current = f.stream + 128;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.stats.cmds++;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end != f.cs.current);
      assert(f.cs.pending_ssbo_image_flush);
      assert(f.cs.stats.flushes == 0);

      /* (c) Negative control: an unflushed image-writing dispatch after a
       * strong flush sets cdm_stream_has_images=true again, so the next SSBO
       * barrier MUST emit a strong flush. */
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.stats.flushes == 1);
      f.cs.current = f.stream + 192;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.stats.cmds++;
      hk_CmdPipelineBarrier2(cb, &cs_raw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.stats.flushes == 2);

      /* (d) Regression: G17P inline flags=5 tail does NOT advance
       * memory_flush_end, so under active VA aliasing (alias_live > 0 /
       * may_alias_memory) it MUST clear cdm_stream_has_images WITHOUT
       * dropping pending_xfer_visibility_flush or has_unflushed_xfer_write.
       * Stream close then upgrades the tail in place to memory scope. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      p_atomic_set(&f.dev.alias_live, 1);
      f.cmd.state.cs.cdm_stream_has_images = true;
      f.cs.has_unflushed_xfer_write = true;
      f.cs.pending_xfer_visibility_flush = true;
      hk_cdm_note_g17p_inline_strong_tail(&f.cmd, &f.cs);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.memory_flush_end == NULL);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.has_unflushed_xfer_write);
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(f.cs.memory_flush_end == f.cs.current);
      assert(*(uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE) ==
             f.dev.host_alias.flush_word);
      assert(!f.cs.pending_xfer_visibility_flush);
      assert(!f.cs.has_unflushed_xfer_write);
      p_atomic_set(&f.dev.alias_live, 0);

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }

   /* 2. AGX2 (G14X): full 0x1ff flush after image launch clears
    * cdm_stream_has_images so a subsequent pure->pure SSBO barrier narrows to
    * 0x170; negative control: pure -> barrier -> img keeps
    * cdm_stream_has_images=true after img launches so the next barrier emits
    * 0x1ff. */
   {
      struct fixture f;
      struct agx_shader_info pure = make_compute_shader_info(false);
      struct agx_shader_info img = make_compute_shader_info(true);
      VkMemoryBarrier2 mb;
      VkDependencyInfo dep_ssbo = make_ssbo_dep(&mb);

      /* (a) img -> barrier (0x1ff, clears flag) -> pure -> barrier (0x170) -> pure */
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      emit_launch(&f, &img);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      void *after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      assert(f.cmd.state.cs.cdm_barrier_full_needed);

      emit_launch(&f, &pure);
      assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      void *after_l2 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      assert(!f.cmd.state.cs.cdm_barrier_full_needed);
      emit_launch(&f, &pure);
      assert(*(uint32_t *)after_l2 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      fixture_fini(&f);

      /* (b) Negative control: pure -> barrier -> img -> barrier -> pure:
       * both barriers MUST emit 0x1ff (img's writes are not yet flushed until
       * the second barrier!). */
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      emit_launch(&f, &pure);
      after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      emit_launch(&f, &img);
      assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
      assert(f.cmd.state.cs.cdm_stream_has_images);

      after_l2 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      assert(f.cmd.state.cs.cdm_barrier_full_needed);
      emit_launch(&f, &pure);
      assert(*(uint32_t *)after_l2 == barrier_record(0x1ffu));
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      fixture_fini(&f);

      /* (c) Regression: non-deferred image/meta 0x1ff flush followed by a
       * pure-SSBO barrier and pure-SSBO dispatch MUST preserve the already-
       * emitted 0x1ff flush in place (never overwrite it to 0x170), while a
       * subsequent pure-SSBO barrier narrows to 0x170. */
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      uint32_t *precomp_flush = emit_precomp_launch(&f);
      assert(*precomp_flush == barrier_record(0x1ffu));
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
      assert(f.cs.stats.flushes == 1);

      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      assert(f.cmd.state.cs.cdm_barrier_pending);
      assert(f.cmd.state.cs.cdm_barrier_full_needed);

      emit_launch(&f, &pure);
      assert(*precomp_flush == barrier_record(0x1ffu));
      assert(f.cs.stats.flushes == 1);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      void *after_pure1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep_ssbo));
      assert(!f.cmd.state.cs.cdm_barrier_full_needed);
      emit_launch(&f, &pure);
      assert(*(uint32_t *)after_pure1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      assert(*precomp_flush == barrier_record(0x1ffu));
      fixture_fini(&f);
   }
}

static void
test_cdm_war_exec_only_narrowing(void)
{
   struct hk_image plain_img = {0};
   plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   plain_img.vk.usage =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

   const VkImageMemoryBarrier2 war_img = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo war_img_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &war_img,
   };

   const VkMemoryBarrier2 war_zero_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
   };
   const VkDependencyInfo war_zero_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &war_zero_mb,
   };

   const VkMemoryBarrier2 raw_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo raw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &raw_mb,
   };

   const VkMemoryBarrier2 waw_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
   };
   const VkDependencyInfo waw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &waw_mb,
   };

   const VkMemoryBarrier2 vis_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo vis_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &vis_mb,
   };

   /* 1. AGX3 (G17P & M5 G17G): pure-WAR with cdm_stream_has_images == true
    *    keeps weak ordering record, preserves cdm_stream_has_images and
    *    existing strong_flush_end, while subsequent RAW/WAW and
    *    FULLCDMBARRIER emit full flags=5 flushes. */
   const struct {
      enum agx_chip chip;
      unsigned gen;
   } agx3_chips[] = {
      {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G17G, 17},
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(agx3_chips); ++ci) {
      struct fixture f;
      fixture_init(&f, agx3_chips[ci].chip, agx3_chips[ci].gen, 0);
      list_inithead(&f.cmd.control_streams);
      list_addtail(&f.cs.node, &f.cmd.control_streams);
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.dev.dev.params.num_clusters_total = 2;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

      /* Positive: pure WAR preserves cdm_stream_has_images and skips flush. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cmd.state.cs.cdm_stream_has_images);

      /* Subsequent RAW barrier MUST still see cdm_stream_has_images and flush. */
      hk_CmdPipelineBarrier2(cb, &raw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 1);
      assert(!f.cmd.state.cs.cdm_stream_has_images);

      /* Pure 0 -> SHADER_WRITE WAR also skips flush and preserves images. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &war_zero_dep);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.stats.flushes == 0);
      assert(f.cmd.state.cs.cdm_stream_has_images);

      /* Subsequent WAW barrier MUST flush. */
      hk_CmdPipelineBarrier2(cb, &waw_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 1);

      /* Already-emitted strong_flush_end is preserved across pure WAR. */
      agx3_reset_cs_with_weak_barrier(&f);
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 1);
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 1);

      /* FULLCDMBARRIER forces flags=5 flush on WAR. */
      f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &war_img_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 1);
      f.dev.perftest &= ~HK_PERF_FULLCDMBARRIER;

      util_dynarray_fini(&f.cmd.alias_sites);
      fixture_fini(&f);
   }

   /* 2. AGX2 (G14X): pure-WAR narrows to 0x170 even with image launches,
    *    preserves cdm_stream_has_images and existing strong_flush_end, while
    *    RAW/WAW/visibility/merged barriers keep 0x1ff. */
   {
      struct fixture f;
      struct agx_shader_info img = make_compute_shader_info(true);

      /* Positive: image launch -> pure WAR image barrier -> image launch emits
       * 0x170, preserves cdm_stream_has_images, and RAW afterwards emits 0x1ff. */
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      emit_launch(&f, &img);
      void *after_l1 = f.cs.current;
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_img_dep));
      assert(f.cmd.state.cs.cdm_barrier_pending);
      assert(!f.cmd.state.cs.cdm_barrier_full_needed);
      assert(f.cmd.state.cs.cdm_barrier_war_only);
      assert(f.cmd.state.cs.cdm_stream_has_images);

      emit_launch(&f, &img);
      assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cmd.state.cs.cdm_stream_has_images);

      void *after_l2 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &raw_dep));
      assert(f.cmd.state.cs.cdm_barrier_full_needed);
      assert(!f.cmd.state.cs.cdm_barrier_war_only);
      emit_launch(&f, &img);
      assert(*(uint32_t *)after_l2 == barrier_record(0x1ffu));

      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
      fixture_fini(&f);

      /* Positive: 0 -> SHADER_WRITE WAR narrows to 0x170 on image stream. */
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      emit_launch(&f, &img);
      after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_zero_dep));
      emit_launch(&f, &img);
      assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
      fixture_fini(&f);

      /* Negative: WAW, visibility-only, and WAR+RAW merged keep 0x1ff. */
      const VkDependencyInfo *agx2_full[] = {&raw_dep, &waw_dep, &vis_dep};
      for (unsigned i = 0; i < ARRAY_SIZE(agx2_full); ++i) {
         fixture_init(&f, AGX_CHIP_G14X, 14, 0);
         emit_launch(&f, &img);
         after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, agx2_full[i]));
         assert(f.cmd.state.cs.cdm_barrier_full_needed);
         emit_launch(&f, &img);
         assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
         fixture_fini(&f);
      }

      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      emit_launch(&f, &img);
      after_l1 = f.cs.current;
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_img_dep));
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &raw_dep));
      assert(f.cmd.state.cs.cdm_barrier_full_needed);
      assert(!f.cmd.state.cs.cdm_barrier_war_only);
      emit_launch(&f, &img);
      assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
      fixture_fini(&f);

      /* Preservation: already-emitted strong_flush_end (0x1ff) is NEVER
       * downgraded to 0x170 by a following pure-WAR barrier. */
      fixture_init(&f, AGX_CHIP_G14X, 14, 0);
      uint32_t *pre_b = emit_precomp_launch(&f);
      assert(*pre_b == barrier_record(0x1ffu));
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_img_dep));
      emit_launch(&f, &img);
      assert(*pre_b == barrier_record(0x1ffu));
      fixture_fini(&f);
   }
}

static bool
test_replace_image_atomic_addr(nir_builder *b, nir_intrinsic_instr *intr,
                               void *data)
{
   if (intr->intrinsic != nir_intrinsic_image_deref_texel_address)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *addr = nir_imm_int64(b, 0x100000ull);
   nir_def_rewrite_uses(&intr->def, addr);
   nir_instr_remove(&intr->instr);
   return true;
}

static void
test_wave7_cdm_flush_narrowing(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen;
      unsigned clusters;
      bool expect_narrow;
   } agx3_chips[] = {
      {AGX_CHIP_G17P, 16, 2, true},
      {AGX_CHIP_G16G, 16, 1, true},
      {AGX_CHIP_G17G, 17, 1, true},
      {AGX_CHIP_G17S, 17, 2, true},
      {AGX_CHIP_G17C, 17, 4, true},
      /* G15 single-die chips participate in CDM barrier narrowing while
       * emitting the wide-visibility flush word when a strong flush runs. */
      {AGX_CHIP_G15S, 15, 2, true},
   };

   /* 1. NIR texel-buffer & lowered image-atomic detection. */
   {
      glsl_type_singleton_init_or_ref();
      const nir_shader_compiler_options opts = {0};
      nir_builder b =
         nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "ro_tex2d");
      nir_tex_instr *tex2d = nir_tex_instr_create(b.shader, 1);
      tex2d->op = nir_texop_txf;
      tex2d->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex2d->dest_type = nir_type_float32;
      tex2d->coord_components = 2;
      tex2d->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                          nir_imm_ivec2(&b, 0, 0));
      nir_def_init(&tex2d->instr, &tex2d->def, 4, 32);
      nir_builder_instr_insert(&b, &tex2d->instr);
      assert(!hk_shader_reads_texel_buffers(b.shader));
      assert(!hk_shader_writes_images(b.shader));
      ralloc_free(b.shader);

      /* Buffer txs (size query) is not a texel read; buffer txf IS. */
      nir_builder bb =
         nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "txs_buf");
      nir_tex_instr *txs = nir_tex_instr_create(bb.shader, 0);
      txs->op = nir_texop_txs;
      txs->sampler_dim = GLSL_SAMPLER_DIM_BUF;
      txs->dest_type = nir_type_int32;
      nir_def_init(&txs->instr, &txs->def, 1, 32);
      nir_builder_instr_insert(&bb, &txs->instr);
      assert(!hk_shader_reads_texel_buffers(bb.shader));

      nir_tex_instr *txf = nir_tex_instr_create(bb.shader, 1);
      txf->op = nir_texop_txf;
      txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
      txf->dest_type = nir_type_float32;
      txf->coord_components = 1;
      txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_int(&bb, 0));
      nir_def_init(&txf->instr, &txf->def, 4, 32);
      nir_builder_instr_insert(&bb, &txf->instr);
      assert(hk_shader_reads_texel_buffers(bb.shader));
      /* BITSET persistence after lowering removes DIM_BUF tex ops. */
      BITSET_SET(bb.shader->info.texture_buffers, 0);
      nir_instr_remove(&txf->instr);
      assert(hk_shader_reads_texel_buffers(bb.shader));
      ralloc_free(bb.shader);

      /* Real nir_lower_image_atomics_to_global() sets use_lowered_image_to_global
       * and leaves no image intrinsic behind; hk_shader_writes_images() MUST
       * still return true. */
      nir_builder ba =
         nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "img_atom");
      const struct glsl_type *img_type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT);
      nir_variable *var =
         nir_variable_create(ba.shader, nir_var_image, img_type, "img");
      var->data.image.format = PIPE_FORMAT_R32_UINT;
      nir_deref_instr *deref = nir_build_deref_var(&ba, var);
      nir_image_deref_atomic(&ba, 32, &deref->def,
                             nir_imm_ivec4(&ba, 0, 0, 0, 0),
                             nir_imm_int(&ba, 0), nir_imm_int(&ba, 1),
                             .image_dim = GLSL_SAMPLER_DIM_2D,
                             .atomic_op = nir_atomic_op_iadd);
      assert(nir_lower_image_atomics_to_global(ba.shader, NULL, NULL));
      nir_shader_intrinsics_pass(ba.shader, test_replace_image_atomic_addr,
                                 nir_metadata_none, NULL);
      assert(ba.shader->info.use_lowered_image_to_global);
      assert(hk_shader_writes_images(ba.shader));
      ralloc_free(ba.shader);
      glsl_type_singleton_decref();
   }

   /* 2. Per-chip AGX3 narrowing (G17P, G16G, M5 G17G/S/C vs conservative G15S). */
   for (unsigned ci = 0; ci < ARRAY_SIZE(agx3_chips); ++ci) {
      struct fixture f;
      fixture_init(&f, agx3_chips[ci].chip, agx3_chips[ci].gen, 0);
      f.dev.dev.params.num_clusters_total = agx3_chips[ci].clusters;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      f.dev.vk.enabled_extensions.EXT_descriptor_buffer = true;
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      list_inithead(&f.dev.host_alias.cmd_buffers);
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      const bool expect_narrow = agx3_chips[ci].expect_narrow;
      struct hk_image dummy_img = {0};
      dummy_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      dummy_img.vk.image_type = VK_IMAGE_TYPE_2D;
      dummy_img.vk.mip_levels = 1;
      dummy_img.vk.array_layers = 1;
      dummy_img.plane_count = 1;

      /* 2a. Wukong-shape barrier: ALL_COMMANDS + MEMORY_WRITE (no MEMORY_READ)
       * batched with a same-layout GENERAL -> GENERAL VkImageMemoryBarrier2. */
      VkMemoryBarrier2 wukong_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
         .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                          VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_SHADER_WRITE_BIT,
      };
      VkImageMemoryBarrier2 noop_ib = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&dummy_img),
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
         },
      };
      VkDependencyInfo wukong_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &wukong_mb,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &noop_ib,
      };

      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &wukong_dep);
      if (expect_narrow) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 1);
      }

      /* 2b. Optimal read-only texture shader defers flush on narrow chips while
       * texel-buffer shader, image-writing shader, and linear-image device
       * force an immediate flush. */
      struct hk_shader ro_tex = {0};
      ro_tex.info.stage = MESA_SHADER_COMPUTE;
      ro_tex.info.reads_images = true;
      struct hk_shader texel_buf = ro_tex;
      texel_buf.info.reads_texel_buffers = true;
      struct hk_shader img_writer = ro_tex;
      img_writer.info.writes_images = true;

      if (expect_narrow) {
         assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex, NULL));
         assert(f.cmd.linear_img_deferred_ro_tex);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_ssbo_image_flush);

         /* Texel buffer MUST flush pending_ssbo_image_flush immediately. */
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &texel_buf, NULL));
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         assert(f.cs.stats.flushes == 1);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cmd.state.cs.cdm_stream_has_images);

         /* Image writer (including lowered image atomic) MUST flush and set
          * cdm_stream_has_images so the following barrier is strong. */
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &img_writer, NULL));
         agx3_reset_cs_with_weak_barrier(&f);
         hk_CmdPipelineBarrier2(cb, &wukong_dep);
         assert(f.cs.stats.flushes == 0);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
         assert(f.cs.stats.flushes == 1);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_CmdPipelineBarrier2(cb, &wukong_dep);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 2);
         assert(!f.cmd.state.cs.cdm_stream_has_images);

         /* Linear shader image creation flips had_linear_shader_image -> forces
          * flush on ro_tex AND patches only linear_img_deferred_ro_tex CBs. */
         agx3_reset_cs_with_weak_barrier(&f);
         util_dynarray_clear(&f.cmd.alias_sites);
         f.cs.alias_sites = 0;
         f.cmd.linear_img_deferred_ro_tex = false;
         hk_CmdPipelineBarrier2(cb, &wukong_dep);
         assert(f.cmd.alias_sites.size > 0);
         assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex, NULL));
         assert(f.cmd.linear_img_deferred_ro_tex);
         list_addtail(&f.cmd.alias_link, &f.dev.host_alias.cmd_buffers);
         p_atomic_set(&f.cmd.alias_registered, 1);
         p_atomic_set(&f.cmd.alias_patched, 0);
         p_atomic_set(&f.dev.had_linear_shader_image, 1);
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex, NULL));
         assert(hk_device_patch_linear_image_sites(&f.dev) == 1);
         assert(p_atomic_read(&f.cmd.alias_patched) == 1);
         assert(!p_atomic_read(&f.cmd.alias_registered));
         p_atomic_set(&f.dev.had_linear_shader_image, 0);
      } else {
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &ro_tex, NULL));
      }

      /* 2c. Per-stream has_unflushed_xfer_write isolation AND pre-launch
       * re-arm ordering fix. */
      if (expect_narrow) {
         /* Retired earlier-stream transfer (xfer_any != NULL, but this stream
          * has !has_unflushed_xfer_write) must NOT poison pure-SSBO barrier. */
         struct hk_cs earlier_cs = {0};
         agx3_reset_cs_with_weak_barrier(&f);
         f.cmd.sync.xfer_any = &earlier_cs;
         f.cs.has_unflushed_xfer_write = false;
         VkMemoryBarrier2 cs_only = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
         };
         VkDependencyInfo cs_only_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &cs_only,
         };
         hk_CmdPipelineBarrier2(cb, &cs_only_dep);
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.stats.flushes == 0);
         assert(f.cs.pending_ssbo_image_flush);

         /* Pre-launch re-arm ordering fix: a transfer launch entering
          * prepare(true) while pending_ssbo_image_flush is armed flushes the
          * prior SSBO work AND keeps has_unflushed_xfer_write == true so the
          * transfer's own subsequent barrier MUST flush! */
         f.cmd.sync.xfer_depth = 1;
         f.cs.has_unflushed_xfer_write = true;
         hk_agx3_prepare_cdm_dispatch(&f.cmd, &f.cs, true);
         assert(f.cs.stats.flushes == 1);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cs.has_unflushed_xfer_write);
         f.cmd.sync.xfer_depth = 0;

         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         f.cmd.state.cs.cdm_stream_has_images = false;
         hk_CmdPipelineBarrier2(cb, &cs_only_dep);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 2);
         assert(!f.cs.has_unflushed_xfer_write);
         f.cmd.sync.xfer_any = NULL;
      }

      /* 2d. CDM-scoped WAR/VDM-batched barrier: VDM COLOR_ATTACHMENT_WRITE ->
       * COLOR_ATTACHMENT_READ batched with CDM WAR (COMPUTE SHADER_READ ->
       * COPY TRANSFER_WRITE) needs NO CDM cache flush! */
      VkMemoryBarrier2 vdm_plus_cdm_war = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_SHADER_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_2_COPY_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_2_TRANSFER_WRITE_BIT,
      };
      VkDependencyInfo vdm_war_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &vdm_plus_cdm_war,
      };
      assert(hk_dependency_needs_cache_flush(&f.cmd, &vdm_war_dep));
      assert(!hk_dependency_needs_cdm_cache_flush(&f.cmd, &vdm_war_dep));
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &vdm_war_dep);
      if (expect_narrow) {
         assert(f.cs.strong_flush_end == NULL);
         assert(f.cs.stats.flushes == 0);
      } else {
         /* G15 wide-visibility firmware stays conservative for no_cache_flush
          * when a barrier carries VDM/graphics accesses during an open CDM
          * stream. */
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 1);
      }

      /* Graphics-only memory accesses batched with a compute execution scope
       * during an open CDM stream MUST keep the strong flush on G15
       * wide-visibility firmware. */
      if (!expect_narrow) {
         VkMemoryBarrier2 gfx_mem_mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         };
         VkDependencyInfo gfx_mem_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &gfx_mem_mb,
         };
         assert(hk_dependency_needs_cache_flush(&f.cmd, &gfx_mem_dep));
         assert(!hk_dependency_needs_cdm_cache_flush(&f.cmd, &gfx_mem_dep));
         agx3_reset_cs_with_weak_barrier(&f);
         f.cmd.state.cs.cdm_stream_has_images = true;
         hk_CmdPipelineBarrier2(cb, &gfx_mem_dep);
         assert(f.cs.strong_flush_end == f.cs.current);
         assert(f.cs.stats.flushes == 1);
      }

      /* Negative: adding DRAW_INDIRECT + INDIRECT_COMMAND_READ in dst MUST
       * require a CDM cache flush. */
      VkMemoryBarrier2 ind_dst = vdm_plus_cdm_war;
      ind_dst.dstStageMask |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
      ind_dst.dstAccessMask |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
      VkDependencyInfo ind_dst_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &ind_dst,
      };
      assert(hk_dependency_needs_cdm_cache_flush(&f.cmd, &ind_dst_dep));
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = true;
      hk_CmdPipelineBarrier2(cb, &ind_dst_dep);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.stats.flushes == 1);

      /* 2e. Negative guards: MEMORY_READ, HOST, and alias_scope MUST all emit
       * strong flushes. */
      VkMemoryBarrier2 mem_read_mb = wukong_mb;
      mem_read_mb.dstAccessMask |= VK_ACCESS_2_MEMORY_READ_BIT;
      VkDependencyInfo mem_read_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mem_read_mb,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      f.cmd.state.cs.cdm_stream_has_images = false;
      hk_CmdPipelineBarrier2(cb, &mem_read_dep);
      assert(f.cs.strong_flush_end == f.cs.current);

      VkMemoryBarrier2 host_mb = wukong_mb;
      host_mb.dstStageMask |= VK_PIPELINE_STAGE_2_HOST_BIT;
      host_mb.dstAccessMask |= VK_ACCESS_2_HOST_READ_BIT;
      VkDependencyInfo host_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &host_mb,
      };
      agx3_reset_cs_with_weak_barrier(&f);
      hk_CmdPipelineBarrier2(cb, &host_dep);
      assert(f.cs.strong_flush_end == f.cs.current);

      if (hk_va_tagged_caches(agx3_chips[ci].chip)) {
         p_atomic_set(&f.dev.alias_live, 1);
         agx3_reset_cs_with_weak_barrier(&f);
         hk_CmdPipelineBarrier2(cb, &wukong_dep);
         assert(f.cs.strong_flush_end == f.cs.current);
         p_atomic_set(&f.dev.alias_live, 0);
      }

      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }

   /* 3. AGX2 (G13G/G14X): pure WAR & VDM-batched WAR narrowing +
    * preserve_strong_flush negative guard. */
   static const struct {
      enum agx_chip chip;
      unsigned gen;
   } agx2_chips[] = {
      {AGX_CHIP_G13G, 13},
      {AGX_CHIP_G14X, 14},
   };
   for (unsigned ci = 0; ci < ARRAY_SIZE(agx2_chips); ++ci) {
      struct fixture f;
      fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
      const uint32_t ssbo_word =
         agx2_cdm_barrier_ssbo_word(f.dev.cdm_barrier_default_mask) |
         (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
      const uint32_t default_word =
         f.dev.cdm_barrier_default_mask | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
      struct agx_shader_info img_shader = {
         .stage = MESA_SHADER_COMPUTE,
         .texture_state_count = 1,
      };
      struct agx_grid grid = agx_1d(64);
      struct agx_workgroup wg = agx_workgroup(64, 1, 1);

      /* Pure WAR + VDM-batched WAR stays narrowed on AGX2 even after an
       * image-reading compute dispatch, emitting the reduced word. */
      VkMemoryBarrier2 war_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
      };
      VkDependencyInfo war_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &war_mb,
      };
      hk_dispatch_with_usc(&f.dev, &f.cs, &img_shader, 0, grid, wg);
      assert(f.cmd.state.cs.cdm_stream_has_images);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_dep));
      assert(f.cmd.state.cs.cdm_barrier_pending);
      assert(!f.cmd.state.cs.cdm_barrier_full_needed);
      assert(f.cmd.state.cs.cdm_barrier_war_only);

      uint32_t *before = (uint32_t *)f.cs.current;
      hk_dispatch_with_usc(&f.dev, &f.cs, &img_shader, 0, grid, wg);
      assert(*before == ssbo_word);

      /* preserve_strong_flush: if a strong flush ALREADY ended the stream,
       * a subsequent WAR barrier MUST NOT downgrade that word. */
      hk_cdm_cache_flush(&f.dev, &f.cs);
      uint32_t *strong_word = (uint32_t *)f.cs.current - 1;
      assert(*strong_word == default_word);
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_dep));
      assert(f.cmd.state.cs.cdm_barrier_pending &&
             f.cmd.state.cs.cdm_barrier_full_needed);
      hk_dispatch_with_usc(&f.dev, &f.cs, &img_shader, 0, grid, wg);
      assert(*strong_word == default_word);

      /* Negative: RAW barrier on image stream MUST request full word. */
      VkMemoryBarrier2 raw_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      VkDependencyInfo raw_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &raw_mb,
      };
      assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &raw_dep));
      assert(f.cmd.state.cs.cdm_barrier_full_needed);
      assert(!f.cmd.state.cs.cdm_barrier_war_only);

      fixture_fini(&f);
   }
}

static void
test_g17p_scoped_alias_fd(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G17P, 17, 0);
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f.dev.dev.params.num_clusters_total = 2;
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.scoped_fd = true;
   simple_mtx_init(&f.dev.host_alias.lock, mtx_plain);
   simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
   list_inithead(&f.dev.host_alias.cmd_buffers);

   const struct agx3_cdm_barrier_info mem_info = {
      .chip = AGX_CHIP_G17P,
      .flags = 0x5,
      .wide_visibility = agx_chip_cdm_wide_visibility(AGX_CHIP_G17P),
      .flush_memory = true,
   };
   const struct agx3_cdm_barrier_info va_info = {
      .chip = AGX_CHIP_G17P,
      .flags = 0x5,
      .wide_visibility = agx_chip_cdm_wide_visibility(AGX_CHIP_G17P),
      .flush_memory = false,
   };
   uint8_t mem_packed[AGX3_CDM_BARRIER_SIZE];
   uint8_t va_packed[AGX3_CDM_BARRIER_SIZE];
   assert(agx3_cdm_barrier_pack(&mem_info, mem_packed));
   assert(agx3_cdm_barrier_pack(&va_info, va_packed));
   const uint32_t mem_word = agx3_cmdstream_load_le32(mem_packed);
   const uint32_t va_word = agx3_cmdstream_load_le32(va_packed);
   assert(mem_word != va_word);
   f.dev.host_alias.flush_word = mem_word;
   f.cmd.alias_sites = UTIL_DYNARRAY_INIT;

   /* Simulate a live non-BDA DMA-BUF import on the device (alias_live == 0). */
   struct hk_device_memory fd_mem = {
      .alias_fd = true,
      .alias_fd_scoped = true,
   };
   p_atomic_set(&f.dev.host_alias.scoped_fd_live, 1);

   struct hk_buffer fd_buf = {
      .alias_fd = true,
      .alias_fd_mem = &fd_mem,
   };
   vk_object_base_init(&f.dev.vk, &fd_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   VkMemoryBarrier2 ssbo_mb;
   const VkDependencyInfo ssbo_dep = make_ssbo_dep(&ssbo_mb);
   const VkMemoryBarrier2 img_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   const VkDependencyInfo img_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &img_mb,
   };

   /* (a) Unrelated CB does NOT get poisoned: pure_ssbo_weak preserved (0
    *     flushes), image barrier gets VA-local word (not memory-scoped), and
    *     vkCmdBindDescriptorBuffersEXT does not mark touches_alias_fd (any
    *     FD resource reachable via descriptor buffers is promoted via
    *     vkGetDescriptorEXT or DEVICE_ADDRESS). */
   agx3_reset_cs_with_weak_barrier(&f);
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   const VkDescriptorBufferBindingInfoEXT db_bind = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
      .address = 0x100000,
      .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
   };
   hk_CmdBindDescriptorBuffersEXT(cb, 1, &db_bind);
   assert(!f.cmd.state.touches_alias_fd);
   assert(!hk_cmd_alias_scope(&f.cmd));
   uint32_t *weak_word = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   hk_CmdPipelineBarrier2(cb, &ssbo_dep);
   assert(f.cs.stats.flushes == 0);
   assert(*weak_word != mem_word && *weak_word != va_word);
   assert(f.cmd.alias_sites.size == sizeof(struct hk_alias_site));

   f.cmd.state.cs.cdm_stream_has_images = true;
   hk_CmdPipelineBarrier2(cb, &img_dep);
   f.cmd.state.cs.cdm_stream_has_images = false;
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.memory_flush_end == NULL);
   assert(*weak_word == va_word);

   /* (b) Fail-closed device-wide promotion while unrelated CB is registered in
    *     host_alias.cmd_buffers patches its recorded barrier to mem_word! */
   simple_mtx_lock(&f.dev.host_alias.cmd_lock);
   list_addtail(&f.cmd.alias_link, &f.dev.host_alias.cmd_buffers);
   p_atomic_set(&f.cmd.alias_registered, 1);
   simple_mtx_unlock(&f.dev.host_alias.cmd_lock);
   hk_device_memory_promote_alias_fd(&f.dev, &fd_mem);
   assert(p_atomic_read(&f.dev.alias_live) == 1);
   assert(*weak_word == mem_word);
   assert(p_atomic_read(&f.cmd.alias_patched) == 1);
   assert(p_atomic_read(&f.cmd.alias_registered) == 0);

   /* Undo promotion to test per-CB scoping directly. */
   hk_device_alias_put(&f.dev, 1);
   p_atomic_set(&fd_mem.alias_fd_global, 0);
   p_atomic_set(&f.cmd.alias_patched, 0);
   assert(p_atomic_read(&f.dev.alias_live) == 0);

   /* (c) CB touching an alias_fd buffer gets memory-scoped flush even on a
    *     pure SSBO barrier, and sets touches_alias_fd (pack opt-out verified
    *     in test-hk-pack.c). */
   agx3_reset_cs_with_weak_barrier(&f);
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   f.cmd.state.touches_alias_fd = false;
   const VkBufferMemoryBarrier2 fd_bmb = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
      .buffer = hk_buffer_to_handle(&fd_buf),
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   const VkDependencyInfo fd_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &fd_bmb,
   };
   weak_word = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *weak_word = 0;
   hk_CmdPipelineBarrier2(cb, &fd_dep);
   assert(f.cmd.state.touches_alias_fd);
   assert(hk_cmd_alias_scope(&f.cmd));
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.memory_flush_end == f.cs.current);
   assert(*weak_word == mem_word);

   /* (d) Late mid-CB touch upgrades earlier recorded patch sites via
    *     hk_cmd_buffer_patch_alias_sites(). */
   agx3_reset_cs_with_weak_barrier(&f);
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   f.cmd.state.touches_alias_fd = false;
   p_atomic_set(&f.cmd.alias_patched, 0);
   uint32_t *early_word =
      (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *early_word = 0;
   hk_CmdPipelineBarrier2(cb, &ssbo_dep);
   assert(*early_word != mem_word);
   hk_cmd_note_alias_fd(&f.cmd);
   assert(hk_cmd_alias_scope(&f.cmd));
   hk_cmd_buffer_patch_alias_sites(&f.cmd);
   assert(*early_word == mem_word);

   /* (e) HK_SCOPED_ALIAS_FD=0 (device-wide alias_live > 0) restores full
    *     memory-scoped flush on unrelated CBs. */
   agx3_reset_cs_with_weak_barrier(&f);
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   f.cmd.state.touches_alias_fd = false;
   p_atomic_set(&f.dev.alias_live, 1);
   weak_word = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *weak_word = 0;
   hk_CmdPipelineBarrier2(cb, &ssbo_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.memory_flush_end == f.cs.current);
   assert(*weak_word == mem_word);
   p_atomic_set(&f.dev.alias_live, 0);

   vk_object_base_finish(&fd_buf.vk.base);
   util_dynarray_fini(&f.cmd.alias_sites);
   simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
   simple_mtx_destroy(&f.dev.host_alias.lock);
   fixture_fini(&f);
}

static void
test_agx2_cdm_barrier_tracking_regressions(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned gen;
   } agx2_chips[] = {
      {AGX_CHIP_G13G, 13},
      {AGX_CHIP_G14X, 14},
   };

   VkMemoryBarrier2 ssbo_mb;
   const VkDependencyInfo ssbo_dep = make_ssbo_dep(&ssbo_mb);

   const VkMemoryBarrier2 war_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
   };
   const VkDependencyInfo war_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &war_mb,
   };

   const VkMemoryBarrier2 host_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
   };
   const VkDependencyInfo host_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &host_mb,
   };

   const struct agx_grid direct_grid = agx_1d(64);
   const struct agx_grid indirect_grid = {
      .mode = AGX_CDM_MODE_INDIRECT_LOCAL,
      .ptr = UINT64_C(0x100000),
   };
   const struct agx_workgroup wg = agx_workgroup(64, 1, 1);

   /* 1. hk_agx2_shader_uses_images() covers writes_images (lowered image
    *    atomics / MSAA stores), uses_ray_traversal, and linked->b.uses_txf. */
   {
      struct hk_shader s = {0};
      struct hk_linked_shader linked = {0};
      s.info.stage = MESA_SHADER_COMPUTE;
      s.b.info.stage = MESA_SHADER_COMPUTE;
      assert(!hk_agx2_shader_uses_images(&s, &linked));

      s.info.writes_images = true;
      assert(hk_agx2_shader_uses_images(&s, &linked));
      s.info.writes_images = false;

      s.b.info.uses_ray_traversal = true;
      assert(hk_agx2_shader_uses_images(&s, &linked));
      s.b.info.uses_ray_traversal = false;

      linked.b.uses_txf = true;
      assert(hk_agx2_shader_uses_images(&s, &linked));
      linked.b.uses_txf = false;

      s.info.reads_texel_buffers = true;
      assert(hk_agx2_shader_uses_images(&s, &linked));
      s.info.reads_texel_buffers = false;
      assert(!hk_agx2_shader_uses_images(&s, &linked));
   }

   for (unsigned ci = 0; ci < ARRAY_SIZE(agx2_chips); ++ci) {
      struct agx_shader_info pure = make_compute_shader_info(false);
      struct agx_shader_info img = make_compute_shader_info(true);
      struct agx_shader_info ray = make_compute_shader_info(false);
      ray.uses_ray_traversal = true;

      /* 2. hk_cmd_invalidate_compute_state() (called at vkCmdExecuteCommands()
       *    boundary) MUST clear bound compute pipeline/descriptor state while
       *    preserving CDM barrier and image tracking flags. */
      for (unsigned used_cs = 0; used_cs < 2; ++used_cs) {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         f.cmd.used_cs = used_cs != 0;
         f.cmd.state.cs.shader = (struct hk_api_shader *)(uintptr_t)0x1234;
         f.cmd.state.cs.descriptors.generation = 77;
         f.cmd.state.cs.cdm_barrier_pending = true;
         f.cmd.state.cs.cdm_barrier_full_needed = true;
         f.cmd.state.cs.cdm_barrier_war_only = true;
         f.cmd.state.cs.cdm_stream_has_images = true;

         hk_cmd_invalidate_compute_state(&f.cmd);
         assert(f.cmd.state.cs.cdm_barrier_pending);
         assert(f.cmd.state.cs.cdm_barrier_full_needed);
         assert(f.cmd.state.cs.cdm_barrier_war_only);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         if (used_cs) {
            assert(f.cmd.state.cs.shader == NULL);
            assert(f.cmd.state.cs.descriptors.generation == 0);
         }
         fixture_fini(&f);
      }

      /* End-to-end: secondary CB ends with image launch + barrier, then
       * hk_cmd_invalidate_compute_state() runs before primary launch; primary
       * MUST still emit the pending 0x1ff barrier rather than dropping it. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         f.cmd.used_cs = true;
         emit_launch(&f, &img);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         assert(f.cmd.state.cs.cdm_barrier_pending);
         assert(f.cmd.state.cs.cdm_barrier_full_needed);

         hk_cmd_invalidate_compute_state(&f.cmd);
         assert(f.cmd.state.cs.cdm_barrier_pending);
         assert(f.cmd.state.cs.cdm_barrier_full_needed);
         assert(f.cmd.state.cs.cdm_stream_has_images);

         emit_launch(&f, &img);
         assert(*(uint32_t *)after_l1 == barrier_record(0x1ffu));
         assert(f.cs.stats.flushes == 1);
         fixture_fini(&f);
      }

      /* 3. End-to-end hk_dispatch_with_local_size(): writes_images (lowered
       *    image atomic with reads_images==false, texture_state_count==0) and
       *    linked->b.uses_txf MUST force 0x1ff and mark cdm_stream_has_images. */
      {
         struct fixture f;
         uint8_t usc_buf[0x4000] = {0};
         uint8_t root_buf[0x4000] = {0};
         uint8_t main_buf[0x4000] = {0};
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         f.dev.dev.shader_base = UINT64_C(0x10000000);
         f.cmd.uploader.usc.map = usc_buf;
         f.cmd.uploader.usc.base = f.dev.dev.shader_base + 0x1000;
         f.cmd.uploader.usc.capacity = sizeof(usc_buf);
         f.cmd.uploader.root.map = root_buf;
         f.cmd.uploader.root.base = UINT64_C(0x20000000);
         f.cmd.uploader.root.capacity = sizeof(root_buf);
         f.cmd.uploader.main.map = main_buf;
         f.cmd.uploader.main.base = UINT64_C(0x30000000);
         f.cmd.uploader.main.capacity = sizeof(main_buf);

         struct hk_linked_shader pure_linked = {.usc.size = 4};
         struct hk_shader pure_s = {0};
         pure_s.info.stage = MESA_SHADER_COMPUTE;
         pure_s.b.info.stage = MESA_SHADER_COMPUTE;
         pure_s.b.info.stats.instrs = 2;
         pure_s.only_linked = &pure_linked;

         struct hk_linked_shader write_linked = {.usc.size = 4};
         struct hk_shader write_img_s = pure_s;
         write_img_s.info.writes_images = true;
         write_img_s.only_linked = &write_linked;

         struct hk_linked_shader txf_linked = {.usc.size = 4, .b.uses_txf = true};
         struct hk_shader txf_s = pure_s;
         txf_s.only_linked = &txf_linked;

         /* writes_images producer -> SSBO barrier -> pure consumer => 0x1ff */
         hk_dispatch_with_local_size(&f.cmd, &f.cs, &write_img_s, direct_grid,
                                     wg);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         void *after_w = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         assert(f.cmd.state.cs.cdm_barrier_full_needed);
         hk_dispatch_with_local_size(&f.cmd, &f.cs, &pure_s, direct_grid, wg);
         assert(*(uint32_t *)after_w == barrier_record(0x1ffu));
         assert(!f.cmd.state.cs.cdm_stream_has_images);

         /* pure producer -> SSBO barrier -> linked->b.uses_txf consumer => 0x1ff */
         void *after_p = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         assert(!f.cmd.state.cs.cdm_barrier_full_needed);
         hk_dispatch_with_local_size(&f.cmd, &f.cs, &txf_s, direct_grid, wg);
         assert(*(uint32_t *)after_p == barrier_record(0x1ffu));
         assert(f.cmd.state.cs.cdm_stream_has_images);

         fixture_fini(&f);
      }

      /* 4. Transitive visibility after narrowed 0x170 (pending_ssbo_image_flush):
       *    (a) pure -> SSBO RAW (0x170) -> pure -> img (no 2nd barrier) MUST
       *        materialize 0x1ff before img and clear pending_ssbo_image_flush. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         emit_launch(&f, &pure);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cs.stats.flushes == 1);

         void *after_l2 = f.cs.current;
         emit_launch(&f, &img);
         assert(*(uint32_t *)after_l2 == barrier_record(0x1ffu));
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         assert(f.cs.stats.flushes == 2);
         fixture_fini(&f);
      }

      /*    (b) pure -> SSBO RAW (0x170) -> pure -> WAR -> img MUST upgrade the
       *        intervening WAR barrier to 0x1ff so L1's writes become visible. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         emit_launch(&f, &pure);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(f.cs.pending_ssbo_image_flush);

         void *after_l2 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_dep));
         assert(f.cmd.state.cs.cdm_barrier_war_only);
         emit_launch(&f, &img);
         assert(*(uint32_t *)after_l2 == barrier_record(0x1ffu));
         assert(!f.cs.pending_ssbo_image_flush);
         fixture_fini(&f);
      }

      /*    (c) Pure-SSBO chain stays narrowed (0x170 -> 0x170) with no extra
       *        flushes, and ray-traversal consumer flushes 0x1ff. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         emit_launch(&f, &pure);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(f.cs.pending_ssbo_image_flush);

         void *after_l2 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l2 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cs.stats.flushes == 2);

         void *after_l3 = f.cs.current;
         emit_launch(&f, &ray);
         assert(*(uint32_t *)after_l3 == barrier_record(0x1ffu));
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cmd.state.cs.cdm_stream_has_images);
         fixture_fini(&f);
      }

      /*    (d) Pure WAR barrier does NOT arm pending_ssbo_image_flush, so an
       *        unrelated following image launch emits no extra barrier. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         emit_launch(&f, &pure);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(!f.cs.pending_ssbo_image_flush);
         assert(f.cs.stats.flushes == 1);

         emit_launch(&f, &img);
         assert(f.cs.stats.flushes == 1);
         fixture_fini(&f);
      }

      /*    (e) Indirect pure-SSBO dispatch materializes pending_ssbo_image_flush
       *        (0x1ff before indirect) WITHOUT poisoning cdm_stream_has_images. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         emit_launch(&f, &pure);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         assert(f.cs.pending_ssbo_image_flush);

         void *after_l2 = f.cs.current;
         hk_dispatch_with_usc(&f.dev, &f.cs, &pure, 0x1000, indirect_grid, wg);
         assert(*(uint32_t *)after_l2 == barrier_record(0x1ffu));
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cmd.state.cs.cdm_stream_has_images);

         /* Next direct pure-SSBO barrier still narrows to 0x170. */
         void *after_l3 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l3 == barrier_record(AGX_CDM_BARRIER_SSBO_WORD));
         fixture_fini(&f);
      }

      /*    (f) Sparse override upgrades 0x170 -> 0xfffff so pending_ssbo_image_flush
       *        is not set. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         p_atomic_set(&f.dev.sparse_used, 1);
         emit_launch(&f, &pure);
         void *after_l1 = f.cs.current;
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         emit_launch(&f, &pure);
         assert(*(uint32_t *)after_l1 == barrier_record(AGX_CDM_BARRIER_FULL_WORD));
         assert(!f.cs.pending_ssbo_image_flush);
         fixture_fini(&f);
      }

      /*    (g) Non-current stream (e.g. pre_gfx) launch does not clobber
       *        current_cs.cs barrier tracking flags. */
      {
         struct fixture f;
         uint8_t pre_buf[0x4000] = {0};
         struct hk_cs pre_cs = {0};
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         pre_cs.cmd = &f.cmd;
         pre_cs.type = HK_CS_CDM;
         pre_cs.start = pre_buf;
         pre_cs.current = pre_buf;
         pre_cs.end = pre_buf + sizeof(pre_buf);

         emit_launch(&f, &pure);
         assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &war_dep));
         assert(f.cmd.state.cs.cdm_barrier_pending);
         assert(!f.cmd.state.cs.cdm_barrier_full_needed);
         assert(f.cmd.state.cs.cdm_barrier_war_only);

         f.cmd.current_cs.pre_gfx = &pre_cs;
         struct agx_shader_info sw_vs = {.stage = MESA_SHADER_VERTEX};
         hk_dispatch_with_usc(&f.dev, &pre_cs, &sw_vs, 0x1000, direct_grid, wg);
         assert(f.cmd.state.cs.cdm_barrier_pending);
         assert(!f.cmd.state.cs.cdm_barrier_full_needed);
         assert(f.cmd.state.cs.cdm_barrier_war_only);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         fixture_fini(&f);
      }

      /* 5. host_barrier on AGX2 closes the open compute stream, marks
       *    cdm_barrier_split, and prevents stream merging across the split. */
      {
         struct fixture f;
         fixture_init(&f, agx2_chips[ci].chip, agx2_chips[ci].gen, 0);
         list_inithead(&f.cmd.control_streams);
         list_addtail(&f.cs.node, &f.cmd.control_streams);
         emit_launch(&f, &pure);
         assert(hk_cdm_record_pipeline_barrier(&f.cmd, &host_dep));
         assert(f.cmd.state.cs.cdm_barrier_full_needed);
         assert(!f.cmd.state.cs.cdm_barrier_war_only);
         assert(f.cs.cdm_barrier_split);

         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(*((uint32_t *)f.cs.current - 1) == barrier_record(0x1ffu));
         assert(!f.cmd.state.cs.cdm_barrier_pending);

         uint8_t s2_buf[0x1000] = {0};
         struct hk_cs cs2 = {0};
         cs2.cmd = &f.cmd;
         cs2.type = HK_CS_CDM;
         cs2.start = s2_buf;
         cs2.current = s2_buf + 32;
         cs2.end = s2_buf + sizeof(s2_buf);
         cs2.stats.cmds = 1;
         list_addtail(&cs2.node, &f.cmd.control_streams);
         hk_cmd_buffer_merge_control_streams(&f.cmd);
         assert(list_length(&f.cmd.control_streams) == 2);
         list_del(&cs2.node);
         list_del(&f.cs.node);

         /* FULLCDMBARRIER also marks cdm_barrier_split on AGX2. */
         f.cs.cdm_barrier_split = false;
         f.dev.perftest |= HK_PERF_FULLCDMBARRIER;
         assert(hk_cdm_record_pipeline_barrier(&f.cmd, &ssbo_dep));
         assert(f.cs.cdm_barrier_split);
         fixture_fini(&f);
      }
   }
}

static void
test_agx3_coherent_global_store_xfer_barrier_chip(enum agx_chip chip,
                                                 unsigned gen)
{
   struct hk_image plain_img = {0};
   plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   plain_img.vk.usage =
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

   /* Batched COMMON->COPY_DEST + COPY_DEST->SRV upload barrier. */
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                      VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkImageMemoryBarrier2 ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo upload_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ib,
   };

   struct fixture f;
   fixture_init(&f, chip, gen, 0);
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f.dev.dev.params.num_clusters_total = 2;
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0x6000157cu;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   /* 1. 16 global-store uploads separated by ALL_COMMANDS/MEMORY_RW ->
    *    COPY/TRANSFER_WRITE barriers keep weak 0x60000160 ordering (clearing
    *    app_dispatch_end) with 0 mid-stream flushes and 1 flush at close. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   for (unsigned i = 0; i < 16; ++i) {
      f.cmd.state.xfer_upload_recording = true;
      f.cmd.state.xfer_global_store_recording = true;
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
      hk_sync_note_xfer_write(&f.cmd, &f.cs);
      f.cs.current = f.stream + 64 + i * 16;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.app_dispatch_end = f.cs.current;
      f.cs.stats.cmds++;
      f.cmd.state.xfer_global_store_recording = false;
      f.cmd.state.xfer_upload_recording = false;

      hk_CmdPipelineBarrier2(cb, &upload_dep);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.app_dispatch_end == NULL);
      assert(f.cs.overlap_precomp_end == NULL);
      assert(f.cs.pending_xfer_visibility_flush);
      assert(f.cs.pending_xfer_requires_global_store);
      assert(!f.cmd.state.cs.cdm_stream_has_images);
   }
   assert(f.cmd.alias_sites.size > 0);
   hk_cdm_end_stream_flush(&f.cmd, &f.cs);
   assert(f.cs.stats.flushes == 1);
   assert(!f.cs.pending_xfer_visibility_flush);
   assert(!f.cs.pending_xfer_requires_global_store);

   /* 2. A non-global-store transfer (e.g. PBE copy/fill with
    *    xfer_upload_recording=true, xfer_global_store_recording=false) MUST
    *    materialize pending_xfer_requires_global_store immediately. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   hk_CmdPipelineBarrier2(cb, &upload_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_xfer_requires_global_store);

   f.cmd.state.xfer_upload_recording = true;
   f.cmd.state.xfer_global_store_recording = false;
   hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
   f.cmd.state.xfer_upload_recording = false;
   assert(f.cs.stats.flushes == 1);
   assert(!f.cs.pending_xfer_visibility_flush);
   assert(!f.cs.pending_xfer_requires_global_store);
   assert(f.cmd.state.cs.cdm_stream_has_images);

   /* 3. Once cdm_stream_has_images is set (e.g. after a PBE write), the same
    *    upload_dep barrier MUST flush immediately instead of staying weak. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = true;
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   hk_CmdPipelineBarrier2(cb, &upload_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(!f.cs.pending_xfer_requires_global_store);

   /* 4. With active VA aliasing (alias_live > 0), upload_dep MUST flush. */
   p_atomic_set(&f.dev.alias_live, 1);
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   hk_CmdPipelineBarrier2(cb, &upload_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.memory_flush_end == f.cs.current);
   p_atomic_set(&f.dev.alias_live, 0);

   /* 5. A pure transfer-to-transfer barrier while copy_pending stays open
    *    must keep the weak barrier on cs instead of falling through to a
    *    strong CDM flush. */
   const VkMemoryBarrier2 copy_raw_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
   };
   const VkDependencyInfo copy_raw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &copy_raw_mb,
   };
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   f.cmd.copy_pending.batch.count = 1;
   f.cmd.copy_pending.crossed_barrier = false;
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   hk_CmdPipelineBarrier2(cb, &copy_raw_dep);
   assert(f.cmd.copy_pending.batch.count == 1);
   assert(f.cmd.copy_pending.crossed_barrier);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_xfer_visibility_flush);
   assert(f.cs.pending_xfer_requires_global_store);
   f.cmd.copy_pending.batch.count = 0;
   f.cmd.copy_pending.crossed_barrier = false;

   /* 6. MEMORY_READ can stay weak between copies, but extending it to
    * ALL_COMMANDS makes descriptors and indirect arguments visible too. */
   agx3_reset_cs_with_weak_barrier(&f);
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   VkMemoryBarrier2 publish = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
   };
   const VkDependencyInfo publish_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &publish,
   };
   hk_CmdPipelineBarrier2(cb, &publish_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_xfer_requires_global_store);

   publish.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   hk_CmdPipelineBarrier2(cb, &publish_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(!f.cs.pending_xfer_visibility_flush);
   assert(!f.cs.pending_xfer_requires_global_store);

   util_dynarray_fini(&f.cmd.alias_sites);
   fixture_fini(&f);
}

/* The same coherent global-store transfer deferral on G17P and on M5 (G17C),
 * where every strong flush also has memory scope. */
static void
test_agx3_coherent_global_store_xfer_barrier(void)
{
   test_agx3_coherent_global_store_xfer_barrier_chip(AGX_CHIP_G17P, 16);
   test_agx3_coherent_global_store_xfer_barrier_chip(AGX_CHIP_G17C, 17);
}

static void
test_agx3_tiled_upload_pending_barrier_keep_chip(enum agx_chip chip,
                                                 unsigned gen)
{
   /* Empty-source UNDEFINED -> TRANSFER_DST_OPTIMAL image transitions keep
    * tiled_upload_pending open so consecutive per-texture uploads batch into
    * one dispatch; non-empty source stages or memory barriers drain it. */
   struct hk_image plain_img = {0};
   plain_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   plain_img.vk.usage =
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

   VkImageMemoryBarrier2 undef_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      .srcAccessMask = 0,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo undef_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_ib,
   };

   struct fixture f;
   fixture_init(&f, chip, gen, 0);
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   /* 1. Empty-source UNDEFINED -> TRANSFER_DST keeps the batch open without
    *    marking crossed_barrier. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cmd.state.cs.cdm_stream_has_images = false;
   hk_sync_note_xfer_write(&f.cmd, &f.cs);
   f.cmd.tiled_upload_pending.count = 1;
   f.cmd.tiled_upload_pending.groups = 4;
   f.cmd.tiled_upload_pending.block_B = 16;
   f.cmd.tiled_upload_pending.single_address_ok = true;
   hk_CmdPipelineBarrier2(cb, &undef_dep);
   assert(f.cmd.tiled_upload_pending.count == 1);
   assert(!f.cmd.tiled_upload_pending.crossed_barrier);
   assert(f.cs.stats.flushes == 0);

   /* 2. A deferrable TRANSFER_DST -> SHADER_READ_ONLY visibility barrier keeps
    *    a single-VA batch open and records its consumer stages/access without
    *    flushing an open global-store upload stream. */
   VkImageMemoryBarrier2 ro_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = hk_image_to_handle(&plain_img),
   };
   const VkDependencyInfo ro_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ro_ib,
   };
   hk_CmdPipelineBarrier2(cb, &ro_dep);
   assert(f.cmd.tiled_upload_pending.count == 1);
   assert(f.cmd.tiled_upload_pending.crossed_barrier);
   assert(f.cmd.tiled_upload_pending.crossed_dst_stages ==
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
   assert(f.cmd.tiled_upload_pending.crossed_dst_access ==
          VK_ACCESS_2_SHADER_READ_BIT);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_xfer_visibility_flush);

   /* 3. A coherent ALL_COMMANDS|COPY -> COPY|COMPUTE|FRAGMENT barrier also
    *    keeps the single-VA batch open and unions consumer stages/access. */
   const VkMemoryBarrier2 coh_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask =
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask =
         VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo coh_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &coh_mb,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &undef_ib,
   };
   hk_CmdPipelineBarrier2(cb, &coh_dep);
   assert(f.cmd.tiled_upload_pending.count == 1);
   assert(f.cmd.tiled_upload_pending.crossed_barrier);
   assert(f.cmd.tiled_upload_pending.crossed_dst_stages ==
          (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
           VK_PIPELINE_STAGE_2_COPY_BIT |
           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));
   assert(f.cmd.tiled_upload_pending.crossed_dst_access ==
          (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT));
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.pending_xfer_requires_global_store);

   /* Reset fake count cleanly before teardown (avoid flushing NULL table). */
   f.cmd.tiled_upload_pending.count = 0;
   util_dynarray_fini(&f.cmd.alias_sites);
   fixture_fini(&f);
}

/* Batch keeping across barriers on G17P and on M5 (G17C). */
static void
test_agx3_tiled_upload_pending_barrier_keep(void)
{
   test_agx3_tiled_upload_pending_barrier_keep_chip(AGX_CHIP_G17P, 16);
   test_agx3_tiled_upload_pending_barrier_keep_chip(AGX_CHIP_G17C, 17);
}

/* Pure-SSBO acceleration-structure build/update barriers stay weak on single-die
 * AGX_CAP_CDM_PURE_SSBO_WEAK chips (direct-to-direct AS phases), while indirect
 * launches, ray-traversal shaders, transfers, non-AS meta, dual-die chips, and
 * stream end still materialize a strong CDM visibility flush. */
static void
test_as_build_pure_ssbo_weak_barrier(void)
{
   static const struct {
      enum agx_chip chip;
      unsigned arch;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G17P, 16, 1},
      {AGX_CHIP_G16G, 16, 1},
      {AGX_CHIP_G17S, 17, 2},
      {AGX_CHIP_G17C, 17, 4},
      {AGX_CHIP_G17D, 17, 8},
   };

   /* Mirrors real AS_BUILD API barriers (TOP_OF_PIPE | COMPUTE | AS_BUILD |
    * RT | COPY | CLEAR -> DRAW_INDIRECT | COMPUTE | AS_BUILD | RT | COPY). */
   const VkMemoryBarrier2 as_api_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
                      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                      VK_PIPELINE_STAGE_2_COPY_BIT |
                      VK_PIPELINE_STAGE_2_CLEAR_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_TRANSFER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
                      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                      VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_TRANSFER_READ_BIT |
                       VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
   };
   const VkDependencyInfo as_api_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &as_api_mb,
   };

   /* Pure AS_BUILD -> AS_BUILD barrier without COMPUTE_SHADER_BIT. */
   const VkMemoryBarrier2 as_only_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
   };
   const VkDependencyInfo as_only_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &as_only_mb,
   };

   /* Non-empty endpoint stages (BOTTOM_OF_PIPE in src, TOP_OF_PIPE in dst)
    * MUST still be rejected by pure_ssbo_weak. */
   VkMemoryBarrier2 bad_src_mb = as_only_mb;
   bad_src_mb.srcStageMask |= VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
   const VkDependencyInfo bad_src_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &bad_src_mb,
   };
   VkMemoryBarrier2 bad_dst_mb = as_only_mb;
   bad_dst_mb.dstStageMask |= VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   const VkDependencyInfo bad_dst_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &bad_dst_mb,
   };

   struct hk_shader pure_as_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
   };
   struct hk_shader rq_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .b.info.uses_ray_traversal = true,
   };
   struct hk_shader img_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.writes_images = true,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct fixture f;
      fixture_init(&f, chips[i].chip, chips[i].arch, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      util_dynarray_init(&f.cmd.alias_sites, NULL);
      f.dev.dev.params.num_clusters_total = chips[i].clusters;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      const bool weak_chip = agx_chip_cdm_pure_ssbo_weak(chips[i].chip);

      /* 1. Pure-SSBO compute shader inside as_build_recording meta does not
       *    force an SSBO flush; non-AS meta, xfer_depth, ray traversal, and
       *    image writers still force a flush. */
      f.cmd.in_meta = true;
      f.cmd.state.as_build_recording = true;
      f.cmd.sync.xfer_depth = 0;
      assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_as_cs, NULL));
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL));
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &img_cs, NULL));
      f.cmd.sync.xfer_depth = 1;
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_as_cs, NULL));
      f.cmd.sync.xfer_depth = 0;
      f.cmd.state.as_build_recording = false;
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_as_cs, NULL));

      /* 2. Internal and API AS_BUILD barriers stay weak on single-die
       *    pure_ssbo_weak chips and flush on dual-die G17D. */
      agx3_reset_cs_with_weak_barrier(&f);
      util_dynarray_clear(&f.cmd.alias_sites);
      f.cs.alias_sites = 0;
      f.cmd.in_meta = true;
      f.cmd.state.as_build_recording = true;
      f.cs.as_build = true;
      hk_CmdPipelineBarrier2(cb, &as_api_dep);
      if (weak_chip) {
         assert(f.cs.stats.flushes == 0 && f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_barrier_end == f.cs.current);
         assert(f.cs.pending_ssbo_image_flush);
         assert(f.cmd.alias_sites.size > 0 && f.cs.alias_sites == 1);

         /* Follow-up direct pure-SSBO AS dispatch stays weak. */
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.stats.flushes == 0 && f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_image_flush);

         /* Next pure AS_BUILD -> AS_BUILD barrier also stays weak. */
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_CmdPipelineBarrier2(cb, &as_only_dep);
         assert(f.cs.stats.flushes == 0 && f.cs.strong_flush_end == NULL);
         assert(f.cs.pending_ssbo_image_flush);

         /* Stream end materializes the strong visibility flush for consumers. */
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
      } else {
         assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      /* 3. Indirect AS dispatch (needs_flush=true) materializes the flush. */
      if (weak_chip) {
         agx3_reset_cs_with_weak_barrier(&f);
         f.cmd.in_meta = true;
         f.cmd.state.as_build_recording = true;
         f.cs.as_build = true;
         hk_CmdPipelineBarrier2(cb, &as_only_dep);
         assert(f.cs.stats.flushes == 0 && f.cs.pending_ssbo_image_flush);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, false);
         assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
      }

      /* 4. BOTTOM_OF_PIPE in src and TOP_OF_PIPE in dst still flush immediately. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.as_build = true;
      hk_CmdPipelineBarrier2(cb, &bad_src_dep);
      assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);

      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.as_build = true;
      hk_CmdPipelineBarrier2(cb, &bad_dst_dep);
      assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);

      /* 5. Unflushed transfer write in the AS stream still flushes immediately. */
      agx3_reset_cs_with_weak_barrier(&f);
      f.cs.as_build = true;
      f.cs.has_unflushed_xfer_write = true;
      hk_CmdPipelineBarrier2(cb, &as_api_dep);
      assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
      assert(!f.cs.has_unflushed_xfer_write);

      f.dev.host_alias.dynamic = false;
      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }
}

/* FS2CS CDM stream barriers on M5:
 * - Pure WAR / execution-only barriers keep the weak ordering barrier (no
 *   strong cache flush) while clearing app_dispatch_end.
 * - Real RAW (COLOR_ATTACHMENT_WRITE -> SHADER_READ) barriers MUST emit a
 *   strong visibility flush and clear fs2cs_dirty_att_bloom.
 * - Disjoint attachment-only image barriers on a pure FS2CS stream skip the
 *   strong flush while retaining fs2cs_dirty_att_bloom; overlapping attachment
 *   barriers emit the strong flush. */
static void
test_fs2cs_stream_war_and_disjoint_att_barriers_for_chip(enum agx_chip chip,
                                                         unsigned arch_gen)
{
   struct fixture f;
   fixture_init(&f, chip, arch_gen, 0);
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   f.dev.dev.params.num_clusters_total = 2;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);

   struct hk_image img_a = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_IMAGE},
         .tiling = VK_IMAGE_TILING_OPTIMAL,
      },
      .plane_count = 1,
      .planes = {{.addr = 0x1000000}},
   };
   struct hk_image img_b = {
      .vk = {
         .base = {.type = VK_OBJECT_TYPE_IMAGE},
         .tiling = VK_IMAGE_TILING_OPTIMAL,
      },
      .plane_count = 1,
      .planes = {{.addr = 0x2000000}},
   };
   const uint64_t bloom_a = hk_image_att_bloom_cmd(&f.cmd, &img_a.vk);
   const uint64_t bloom_b = hk_image_att_bloom_cmd(&f.cmd, &img_b.vk);
   assert(bloom_a && bloom_b && bloom_a != bloom_b);

   /* 1. Pure WAR barrier (FRAGMENT_SHADER/SHADER_READ -> COLOR_ATTACHMENT_WRITE):
    *    keeps weak barrier, clears app_dispatch_end, zero strong flushes. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_GFX;
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.fs2cs_dirty_att_bloom = bloom_a;
   const VkImageMemoryBarrier2 war_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .image = hk_image_to_handle(&img_b),
   };
   const VkDependencyInfo war_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &war_ib,
   };
   hk_CmdPipelineBarrier2(cb, &war_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.strong_flush_end == NULL);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.fs2cs_dirty_att_bloom == bloom_a);

   /* 2. RAW barrier (COLOR_ATTACHMENT_WRITE -> SHADER_READ): MUST emit strong
    *    visibility flush and clear fs2cs_dirty_att_bloom (must NOT be ignored
    *    as a VDM-only stage). */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_GFX;
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.fs2cs_dirty_att_bloom = bloom_a;
   const VkImageMemoryBarrier2 raw_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .image = hk_image_to_handle(&img_a),
   };
   const VkDependencyInfo raw_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &raw_ib,
   };
   hk_CmdPipelineBarrier2(cb, &raw_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.fs2cs_dirty_att_bloom == 0);

   /* 3. Disjoint attachment-only WAW barrier on img_b while only img_a is
    *    dirty in the pure FS2CS stream skips the strong flush; matching img_a
    *    emits the strong flush. */
   agx3_reset_cs_with_weak_barrier(&f);
   f.cs.sync.kind = HK_SYNC_GFX;
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.fs2cs_dirty_att_bloom = bloom_a;
   const VkImageMemoryBarrier2 disj_att_ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .image = hk_image_to_handle(&img_b),
   };
   const VkDependencyInfo disj_att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &disj_att_ib,
   };
   hk_CmdPipelineBarrier2(cb, &disj_att_dep);
   assert(f.cs.stats.flushes == 0);
   assert(f.cs.weak_barrier_end == f.cs.current);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.fs2cs_dirty_att_bloom == bloom_a);

   VkImageMemoryBarrier2 match_att_ib = disj_att_ib;
   match_att_ib.image = hk_image_to_handle(&img_a);
   const VkDependencyInfo match_att_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &match_att_ib,
   };
   hk_CmdPipelineBarrier2(cb, &match_att_dep);
   assert(f.cs.stats.flushes == 1);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.fs2cs_dirty_att_bloom == 0);

   fixture_fini(&f);
}

static void
test_fs2cs_stream_war_and_disjoint_att_barriers(void)
{
   test_fs2cs_stream_war_and_disjoint_att_barriers_for_chip(AGX_CHIP_G17S, 17);
   test_fs2cs_stream_war_and_disjoint_att_barriers_for_chip(AGX_CHIP_G17P, 16);
}

/* Ray-traversal compute dispatches only read the BVH through the RT unit and
 * write coherent SSBO/global stores (unless the shader itself writes images):
 * - When no AS build/update ran since the last strong visibility flush, a
 *   ray-query dispatch neither forces a pre-dispatch SSBO flush nor marks
 *   cdm_stream_has_images, so SSBO <-> ray-query <-> SSBO chains stay on weak
 *   0x60000160 ordering on pure_ssbo_weak chips.
 * - After an AS build dispatch in the open stream sets cdm_stream_has_as_build,
 *   the first ray-traversal dispatch materializes the deferred strong flush and
 *   clears cdm_stream_has_as_build so subsequent ray-traversal dispatches stay
 *   weak.
 * - Dual-die chips (G17D) and ray-query shaders that also write images or
 *   read texel buffers/linear images still flush conservatively. */
static void
test_agx3_ray_traversal_ssbo_weak_barrier(void)
{
   const struct {
      enum agx_chip chip;
      unsigned arch;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G17S, 17, 2},
      {AGX_CHIP_G17P, 17, 1},
      {AGX_CHIP_G16G, 16, 1},
      {AGX_CHIP_G15S, 15, 2},
      {AGX_CHIP_G17D, 17, 4},
   };

   struct hk_shader pure_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
   };
   struct hk_shader rq_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .b.info.uses_ray_traversal = true,
   };
   struct hk_shader rq_img_write_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.writes_images = true,
      .b.info.uses_ray_traversal = true,
   };
   struct hk_shader rq_texel_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.reads_texel_buffers = true,
      .b.info.uses_ray_traversal = true,
   };
   struct hk_shader rq_ro_tex_cs = {
      .info.stage = MESA_SHADER_COMPUTE,
      .info.reads_images = true,
      .b.info.uses_ray_traversal = true,
   };

   VkMemoryBarrier2 ssbo_mb;
   const VkDependencyInfo ssbo_dep = make_ssbo_dep(&ssbo_mb);

   const VkMemoryBarrier2 as_to_cs_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
   };
   const VkDependencyInfo as_to_cs_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &as_to_cs_mb,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct fixture f;
      fixture_init(&f, chips[i].chip, chips[i].arch, 0);
      f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
      list_inithead(&f.cmd.control_streams);
      simple_mtx_init(&f.dev.host_alias.cmd_lock, mtx_plain);
      util_dynarray_init(&f.cmd.alias_sites, NULL);
      f.dev.dev.params.num_clusters_total = chips[i].clusters;
      f.dev.host_alias.dynamic = true;
      f.dev.host_alias.flush_word = 0x6000157cu;
      const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
      const bool weak_chip = agx_chip_cdm_pure_ssbo_weak(chips[i].chip);

      /* 1. Pure SSBO -> barrier -> rq_cs -> barrier -> pure_cs with no AS
       *    build in this stream: zero strong flushes on single-die
       *    pure_ssbo_weak chips (including G15S), conservative flush on
       *    dual-die G17D. */
      agx3_reset_cs_with_weak_barrier(&f);
      assert(!hk_agx3_shader_writes_images_for_cdm(&f.cmd, &rq_cs));
      assert(hk_agx3_shader_writes_images_for_cdm(&f.cmd, &rq_img_write_cs));
      assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL));
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_img_write_cs,
                                                     NULL));
      assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_texel_cs,
                                                     NULL));
      assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_ro_tex_cs,
                                                     NULL));

      hk_CmdPipelineBarrier2(cb, &ssbo_dep);
      if (weak_chip) {
         assert(f.cs.stats.flushes == 0 && f.cs.pending_ssbo_image_flush);
         const bool rq_needs_flush =
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL);
         const bool rq_writes_img =
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &rq_cs);
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, rq_needs_flush,
                                         rq_writes_img);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         assert(!f.cmd.state.cs.cdm_stream_has_as_build);
         assert(f.cs.stats.flushes == 0 && f.cs.pending_ssbo_image_flush);

         /* Subsequent rq_cs -> pure_cs SSBO barrier stays weak too. */
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_CmdPipelineBarrier2(cb, &ssbo_dep);
         assert(f.cs.stats.flushes == 0u);
         assert(f.cs.pending_ssbo_image_flush);
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs,
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs, NULL),
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &pure_cs));
         assert(f.cs.stats.flushes == 0u);
      } else {
         assert(f.cs.stats.flushes == 1 && !f.cs.pending_ssbo_image_flush);
      }

      /* 2. Ray-query shader that also samples textures respects
       *    had_linear_shader_image (does not bypass texture checks). */
      if (weak_chip) {
         p_atomic_set(&f.dev.had_linear_shader_image, 1);
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_ro_tex_cs,
                                                        NULL));
         assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL));
         p_atomic_set(&f.dev.had_linear_shader_image, 0);
      }

      /* 3. AS build -> barrier -> rq_cs MUST materialize the strong flush and
       *    clear cdm_stream_has_as_build so later rq_cs dispatches stay weak. */
      if (weak_chip) {
         agx3_reset_cs_with_weak_barrier(&f);
         f.cmd.in_meta = true;
         f.cmd.state.as_build_recording = true;
         f.cs.as_build = true;
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs,
            hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs, NULL),
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &pure_cs));
         assert(f.cmd.state.cs.cdm_stream_has_as_build);
         assert(!f.cmd.state.cs.cdm_stream_has_images);
         f.cmd.state.as_build_recording = false;
         f.cmd.in_meta = false;

         hk_CmdPipelineBarrier2(cb, &as_to_cs_dep);
         assert(f.cs.stats.flushes == 0 && f.cs.pending_ssbo_image_flush);
         assert(f.cmd.state.cs.cdm_stream_has_as_build);

         /* Unrelated pure SSBO dispatch keeps cdm_stream_has_as_build armed. */
         assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &pure_cs,
                                                         NULL));
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.stats.flushes == 0 && f.cs.pending_ssbo_image_flush);
         assert(f.cmd.state.cs.cdm_stream_has_as_build);

         /* First rq_cs after AS build sees cdm_stream_has_as_build and flushes
          * strongly, clearing cdm_stream_has_as_build. */
         assert(hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL));
         hk_agx3_prepare_cdm_dispatch_ex(
            &f.cmd, &f.cs, true,
            hk_agx3_shader_writes_images_for_cdm(&f.cmd, &rq_cs));
         assert(f.cs.stats.flushes == 1 && f.cs.strong_flush_end == f.cs.current);
         assert(!f.cs.pending_ssbo_image_flush);
         assert(!f.cmd.state.cs.cdm_stream_has_as_build);
         assert(!f.cmd.state.cs.cdm_stream_has_images);

         /* Next barrier + rq_cs in the same stream stays weak (no 2nd flush). */
         f.cs.current = f.stream + 128;
         f.cs.weak_barrier_end = f.cs.current;
         f.cs.stats.cmds++;
         hk_CmdPipelineBarrier2(cb, &ssbo_dep);
         assert(f.cs.stats.flushes == 1 && f.cs.pending_ssbo_image_flush);
         assert(!hk_agx3_shader_needs_ssbo_flush_for_cdm(&f.cmd, &rq_cs, NULL));
         hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
         assert(f.cs.stats.flushes == 1 && f.cs.pending_ssbo_image_flush);

         /* Stream close flushes the deferred tail. */
         hk_cdm_end_stream_flush(&f.cmd, &f.cs);
         assert(f.cs.stats.flushes == 2 && !f.cs.pending_ssbo_image_flush);
      }

      f.dev.host_alias.dynamic = false;
      util_dynarray_fini(&f.cmd.alias_sites);
      simple_mtx_destroy(&f.dev.host_alias.cmd_lock);
      fixture_fini(&f);
   }
}

static void
test_agx3_indirect_vdm_deferred_flush(void)
{
   const struct {
      enum agx_chip chip;
      unsigned arch;
   } chips[] = {
      {AGX_CHIP_G15S, 15},
      {AGX_CHIP_G16G, 16},
      {AGX_CHIP_G17P, 17},
      {AGX_CHIP_G17G, 17},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      const enum agx_chip chip = chips[i].chip;
      struct fixture f;
      fixture_init(&f, chip, chips[i].arch, 0);
      assert(agx_chip_elide_app_dispatch_barrier(chip));

      uint8_t strong_dev[AGX3_CDM_BARRIER_SIZE];
      uint8_t strong_mem[AGX3_CDM_BARRIER_SIZE];
      assert(hk_cdm_pack_visibility_flush(&f.dev, false, strong_dev));
      assert(hk_cdm_pack_visibility_flush(&f.dev, true, strong_mem));
      const bool expect_mem = hk_cdm_visible_completion(&f.dev);

      /* 1. Adjacent indirect VDM launches stay weak while indirect_vdm_recording
       *    is set, then upgrade in place on stream close with device/memory scope. */
      f.cs.current = f.stream + 64;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.strong_flush_end = NULL;
      f.cs.memory_flush_end = NULL;
      f.cs.stats.cmds = 2;
      f.cs.stats.flushes = 0;
      f.cs.pending_indirect_vdm_flush = true;
      f.cmd.state.indirect_vdm_recording = true;

      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, true, true);
      assert(f.cs.pending_indirect_vdm_flush);
      assert(f.cs.stats.flushes == 0);
      assert(f.cs.strong_flush_end == NULL);
      assert(f.cs.weak_barrier_end == f.cs.current);

      f.cmd.state.indirect_vdm_recording = false;
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      assert(!f.cs.pending_indirect_vdm_flush);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.weak_barrier_end == NULL);
      assert((f.cs.memory_flush_end == f.cs.current) == expect_mem);
      assert(memcmp((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE,
                    expect_mem ? strong_mem : strong_dev,
                    AGX3_CDM_BARRIER_SIZE) == 0);

      /* 2. A non-indirect pre_gfx dispatch materializes the deferred flush
       *    immediately before launching. */
      f.cs.current = f.stream + 128;
      f.cs.weak_barrier_end = f.cs.current;
      f.cs.strong_flush_end = NULL;
      f.cs.memory_flush_end = NULL;
      f.cs.stats.cmds = 3;
      f.cs.stats.flushes = 0;
      f.cs.pending_indirect_vdm_flush = true;
      f.cmd.state.indirect_vdm_recording = false;

      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      assert(!f.cs.pending_indirect_vdm_flush);
      assert(f.cs.stats.flushes == 1);
      assert(f.cs.strong_flush_end == f.cs.current);
      assert(f.cs.weak_barrier_end == NULL);
      assert((f.cs.memory_flush_end == f.cs.current) == expect_mem);

      fixture_fini(&f);
   }
}

static void
test_g18g_app_dispatch_barrier_elision_guards(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   assert(agx_chip_elide_app_dispatch_barrier(AGX_CHIP_G18G));

   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.cs.current = f.stream + 64;
   f.cs.stats.cmds = 1;
   f.cs.strong_flush_end = f.cs.current;
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.overlap_precomp_end = f.cs.current;

   /* 1. Pipeline barrier keeps an unsealed G18G compute stream open while
    *    preserving the trailing strong flush and preventing the next
    *    application dispatch from eliding it. */
   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);
   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(f.cmd.current_cs.cs == &f.cs);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.overlap_precomp_end == NULL);

   /* 2. hk_cdm_cache_flush() likewise keeps the existing strong flush in place
    *    and clears app_dispatch_end so a following independent dispatch cannot
    *    rewind across the flush. */
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.overlap_precomp_end = f.cs.current;
   hk_cdm_cache_flush(&f.dev, &f.cs);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.overlap_precomp_end == NULL);

   /* 3. Full vkCmdPipelineBarrier2 outside a render pass clears
    *    app_dispatch_end on an open unsealed G18G stream. */
   f.cs.app_dispatch_end = f.cs.current;
   f.cs.overlap_precomp_end = f.cs.current;
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f.cmd), &dep);
   assert(f.cmd.current_cs.cs == &f.cs);
   assert(f.cs.strong_flush_end == f.cs.current);
   assert(f.cs.app_dispatch_end == NULL);
   assert(f.cs.overlap_precomp_end == NULL);

   fixture_fini(&f);
}

static void
test_g18g_cdm_barrier_alias_scope_upgrade(void)
{
   struct fixture f;
   fixture_init(&f, AGX_CHIP_G18G, 18, 0);
   f.cmd.alias_sites = UTIL_DYNARRAY_INIT;
   f.dev.host_alias.dynamic = true;
   f.dev.host_alias.flush_word = 0x6000157cu;
   f.cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f.cmd.control_streams);
   list_addtail(&f.cs.node, &f.cmd.control_streams);

   VkMemoryBarrier2 mb;
   VkDependencyInfo dep = make_ssbo_dep(&mb);

   /* 1. No active VA alias: keep 0x60001560 in place and record a patch site
    *    that upgrades to 0x6000157c if an alias becomes live before submit. */
   f.cs.current = f.stream + 64;
   f.cs.stats.cmds = 1;
   f.cs.strong_flush_end = f.cs.current;
   f.cs.memory_flush_end = NULL;
   uint32_t *word = (uint32_t *)((uint8_t *)f.cs.current - AGX3_CDM_BARRIER_SIZE);
   *word = 0x60001560u;

   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(*word == 0x60001560u);
   assert(f.cs.memory_flush_end == NULL);
   assert(f.cs.alias_sites == 1);
   assert(f.cmd.alias_sites.size == sizeof(struct hk_alias_site));

   hk_cmd_buffer_patch_alias_sites(&f.cmd);
   assert(*word == 0x6000157cu);

   /* 2. Active VA alias (alias_live > 0): immediately upgrade trailing
    *    0x60001560 to 0x6000157c and mark memory_flush_end. */
   util_dynarray_clear(&f.cmd.alias_sites);
   f.cs.alias_sites = 0;
   f.cs.memory_flush_end = NULL;
   *word = 0x60001560u;
   p_atomic_set(&f.dev.alias_live, 1);

   assert(!hk_cdm_record_pipeline_barrier(&f.cmd, &dep));
   assert(*word == 0x6000157cu);
   assert(f.cs.memory_flush_end == f.cs.current);
   assert(f.cs.alias_sites == 0);
   assert(f.cmd.alias_sites.size == 0);

   util_dynarray_fini(&f.cmd.alias_sites);
   fixture_fini(&f);
}

int
main(void)
{
   test_flush_capability_matches_stream();
   test_m5_indirect_refit_visibility();
   test_g17p_flush_pending_indirect();
   test_g15s_flush_pending_indirect();
   test_pure_ssbo_narrows_between_launches(AGX_CHIP_G14X, 14);
   test_pure_ssbo_narrows_before_chunk_switch();
   test_conservative_cases_keep_default_word();
   test_full_word_and_overrides();
   test_stream_open_limits();
   test_g18g_merge_control_streams_preserves_barrier_splits();
   test_g18g_inpass_and_render_pack_barriers();
   test_g18g_app_dispatch_barrier_elision_guards();
   test_g18g_cdm_barrier_alias_scope_upgrade();
   test_g17p_query_reset_skips_alias_site();
   test_defer_flush_g13(AGX_CHIP_G13G);
   test_defer_flush_g13(AGX_CHIP_G13X);
   test_defer_flush_g13(AGX_CHIP_G14G);
   test_defer_flush_g13(AGX_CHIP_G14X);
   test_agx3_war_and_layout_barrier_flushes();
   test_agx3_defer_xfer_visibility_flush();
   test_g17p_indirect_ssbo_weak_barrier();
   test_cdm_stream_has_images_reset_after_full_flush();
   test_cdm_war_exec_only_narrowing();
   test_wave7_cdm_flush_narrowing();
   test_g17p_scoped_alias_fd();
   test_agx2_cdm_barrier_tracking_regressions();
   test_agx3_coherent_global_store_xfer_barrier();
   test_agx3_tiled_upload_pending_barrier_keep();
   test_as_build_pure_ssbo_weak_barrier();
   test_fs2cs_stream_war_and_disjoint_att_barriers();
   test_agx3_ray_traversal_ssbo_weak_barrier();
   test_agx3_indirect_vdm_deferred_flush();
   printf("hk_cdm_barrier_stream: all checks passed\n");
   return 0;
}
