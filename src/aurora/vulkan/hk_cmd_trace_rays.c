/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * vkCmdTraceRaysKHR and its indirect forms.
 *
 * Every form publishes the same record, VkTraceRaysIndirectCommand2KHR, and
 * dispatches the pipeline's kernels with the record's address in the compute
 * root descriptor table.  The direct form fills the record on the host; the
 * indirect forms let one GPU invocation fill in the launch size, because that
 * is the only part that is not known until the command executes.
 *
 * Elsewhere a pipeline is one megakernel; on G17P and M5 it has one kernel per
 * ray-generation group.  Which group a trace runs
 * is named by the raygen shader binding table record, and that record is
 * application memory whose contents are only required to be valid when the
 * command executes -- not when it is recorded.  So for a pipeline with several
 * raygen groups the selection is made on the GPU: a setup kernel reads the
 * record's group handle and publishes one VkDispatchIndirectCommand per kernel
 * (the real threadgroup count for the matching kernel, zero for the others),
 * and one indirect dispatch is recorded per kernel.  A single-raygen pipeline
 * needs no selection and keeps the previous direct dispatch.
 */

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_frame_anatomy.h"
#include "hk_ray_tracing_pipeline.h"
#include "hk_shader.h"

#include "aurora/lib/agx_bo.h"
#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx3_compute_program_core.h"
#include "util/u_debug.h"
#include <inttypes.h>
#include <stdio.h>
#include "libagx_shaders.h"

static VkTraceRaysIndirectCommand2KHR
hk_trace_rays_record(const VkStridedDeviceAddressRegionKHR *raygen,
                     const VkStridedDeviceAddressRegionKHR *miss,
                     const VkStridedDeviceAddressRegionKHR *hit,
                     const VkStridedDeviceAddressRegionKHR *callable,
                     uint32_t width, uint32_t height, uint32_t depth)
{
   return (VkTraceRaysIndirectCommand2KHR){
      .raygenShaderRecordAddress = raygen->deviceAddress,
      .raygenShaderRecordSize = raygen->size,

      .missShaderBindingTableAddress = miss->deviceAddress,
      .missShaderBindingTableSize = miss->size,
      .missShaderBindingTableStride = miss->stride,

      .hitShaderBindingTableAddress = hit->deviceAddress,
      .hitShaderBindingTableSize = hit->size,
      .hitShaderBindingTableStride = hit->stride,

      .callableShaderBindingTableAddress = callable->deviceAddress,
      .callableShaderBindingTableSize = callable->size,
      .callableShaderBindingTableStride = callable->stride,

      .width = width,
      .height = height,
      .depth = depth,
   };
}

static struct hk_ray_tracing_pipeline *
hk_bound_rt_pipeline(struct hk_cmd_buffer *cmd)
{
   /* Ray kernels bypass the graphics/compute shader bind hook. */
   p_atomic_set(&hk_cmd_buffer_device(cmd)->cover_physical_writes, true);
   struct hk_ray_tracing_pipeline *pipeline = cmd->rt.pipeline;

   if (pipeline == NULL ||
       (pipeline->shader == NULL && pipeline->kernel_count == 0)) {
      /* A pipeline library is never executable and a failed create returns
       * VK_NULL_HANDLE.  Recording a trace against either is application
       * error; report it rather than dispatching nothing silently. */
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return NULL;
   }

   return pipeline;
}

static size_t
hk_rt_global_stack_bytes(const struct hk_ray_tracing_pipeline *pipeline)
{
   if (!pipeline->global_stack_stride)
      return 0;

   const size_t slots = (size_t)HK_G18G_RT_GLOBAL_STACK_SLOTS;
   return ALIGN_POT(slots * pipeline->global_stack_stride, AIL_PAGESIZE);
}

static bool
hk_rt_prepare_global_stack(struct hk_cmd_buffer *cmd,
                           const struct hk_ray_tracing_pipeline *pipeline,
                           uint64_t *rt_stack_addr_out,
                           uint32_t *replay_bytes_out)
{
   *rt_stack_addr_out = 0;
   *replay_bytes_out = 0;

   const size_t needed = hk_rt_global_stack_bytes(pipeline);
   if (!needed)
      return true;

   /* Simultaneous-use recordings may execute concurrently with themselves on
    * separate queues or across overlapping submissions.  Isolate each launch
    * into its own sealed control stream and materialize a fresh submission-
    * owned stack BO at vkQueueSubmit() time. */
   if (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) {
      if (needed > UINT32_MAX) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.cs);
      if (vk_command_buffer_has_error(&cmd->vk))
         return false;
      *replay_bytes_out = (uint32_t)needed;
      return true;
   }

   /* Non-simultaneous recordings cannot execute concurrently with themselves,
    * and launches within one G18G CDM stream are serialized by each launch's
    * inline strong barrier.  Allocate per control stream so neither separate
    * queues nor separate CDM streams within one command buffer share a stack. */
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true /* compute */);
   if (!cs)
      return false;

   if (!cs->rt_global_stack_bo || cs->rt_global_stack_bo->size < needed) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      struct agx_bo *bo = agx_bo_create(
         &dev->dev, needed, AIL_PAGESIZE, 0, "RT global stack");
      if (!bo) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      hk_cmd_buffer_retain_bo(cmd, bo);
      agx_bo_unreference(&dev->dev, bo);
      if (vk_command_buffer_has_error(&cmd->vk))
         return false;
      cs->rt_global_stack_bo = bo;
   }

   *rt_stack_addr_out = cs->rt_global_stack_bo->va->addr;
   return true;
}

/* The one kernel a trace dispatches without a GPU-side selection: the
 * megakernel, or the only per-raygen kernel of a G17P/M5 pipeline. */
static struct hk_api_shader *
hk_rt_single_kernel(const struct hk_ray_tracing_pipeline *pipeline)
{
   return pipeline->shader ? pipeline->shader : pipeline->kernels[0].shader;
}

enum hk_rt_rq_profile
hk_rt_pipeline_agx3b_rq_profile(const struct hk_ray_tracing_pipeline *pipeline,
                                bool gen1_rq_instances)
{
   bool saw_compact = false;
   bool saw_candidate = false;
   for (uint32_t k = 0; k < pipeline->kernel_count; ++k) {
      const struct hk_api_shader *api = pipeline->kernels[k].shader;
      if (!api)
         continue;
      const unsigned num_variants = hk_api_num_variants(api);
      for (unsigned v = 0; v < num_variants; ++v) {
         const struct hk_shader *s = &api->variants[v];
         if (!s->b.info.uses_ray_traversal)
            continue;
         if (s->info.agx3b_gen1_rq_compact && gen1_rq_instances)
            saw_compact = true;
         else
            saw_candidate = true;
         if (saw_compact && saw_candidate)
            return HK_RT_RQ_PROFILE_MIXED;
      }
   }
   if (saw_compact)
      return HK_RT_RQ_PROFILE_COMPACT;
   if (saw_candidate)
      return HK_RT_RQ_PROFILE_CANDIDATE;
   return HK_RT_RQ_PROFILE_NONE;
}

static inline bool
hk_trace_rays_single_kick_supported(enum agx_chip chip)
{
   if (!agx_chip_has_record(chip, AGX_RECORD_CDM_STREAM_LINK))
      return false;
   if (agx_chip_g17_m5(chip))
      return true;
   return agx_chip_native_hal200(chip) &&
          agx3_cdm_barrier_flags_grounded(chip, 5);
}

/*
 * Single-kick form of the per-raygen selection, used on M5 and HAL200/G16G.
 * It is shaped like Metal's indirect command buffers: the host encodes each
 * kernel's direct launch as a template, one select invocation writes the chosen
 * launch into a slot, and the control stream reaches the slot through a
 * grounded CDM barrier (flags 2 / 0x60000960 on M5, flags 5 / 0x60001560 on
 * HAL200/G16G) and a Stream Link with return, so the CDM sees exactly one
 * launch instead of K indirect ones. Returns false (and records nothing) if a
 * kernel could not be templated.
 */
static bool
hk_trace_rays_single_kick(struct hk_cmd_buffer *cmd,
                          struct hk_ray_tracing_pipeline *pipeline,
                          uint64_t record_addr, uint64_t record_dims_addr,
                          uint64_t dims_addr, uint64_t handles_addr)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint32_t count = pipeline->kernel_count;
   const unsigned T = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE;
   if (T != 44)
      return false;

   enum hk_rt_rq_profile rq_profile = HK_RT_RQ_PROFILE_NONE;
   if (dev->gen1_native_rq) {
      rq_profile =
         hk_rt_pipeline_agx3b_rq_profile(pipeline, dev->gen1_rq_instances);
      if (rq_profile == HK_RT_RQ_PROFILE_MIXED)
         return false;
   }

   struct agx_ptr templates = hk_pool_alloc(cmd, count * T, 64);
   struct agx_ptr slot = hk_pool_alloc_rt_launch(cmd);
   struct agx_ptr groups =
      hk_pool_alloc(cmd, sizeof(VkDispatchIndirectCommand), 8);
   if (!templates.cpu || !slot.cpu || !groups.cpu)
      return false;
   memset(templates.cpu, 0, count * T);
   memset(groups.cpu, 0, sizeof(VkDispatchIndirectCommand));

   /* On HAL200/G16G, switch to a compatible ray-query SCS profile stream once
    * before capturing any kernel so the capture loop can never split
    * cmd->current_cs.cs mid-way across kernels. */
   if (rq_profile != HK_RT_RQ_PROFILE_NONE) {
      struct hk_cs *rq_cs = hk_cmd_buffer_get_cs(cmd, true /* compute */);
      if (!rq_cs)
         return false;
      rq_cs = hk_cmd_buffer_agx3b_rq_profile_cs(
         cmd, &cmd->current_cs.cs, rq_cs, true,
         rq_profile == HK_RT_RQ_PROFILE_COMPACT);
      if (!rq_cs)
         return false;
   }

   /* Template every kernel first: this records no stream words, only each
    * kernel's IOTO program and resource profile. */
   bool ok = true;
   for (uint32_t k = 0; k < count && ok; ++k) {
      cmd->m5_rt_capture = (uint8_t *)templates.cpu + T * k;
      cmd->m5_rt_captured = false;
      hk_cmd_dispatch_rays(cmd, pipeline->kernels[k].shader, record_addr, 0,
                           groups.gpu, agx_3d(1, 1, 1));
      ok = cmd->m5_rt_captured;
   }
   cmd->m5_rt_capture = NULL;
   cmd->m5_rt_captured = false;
   if (!ok)
      return false;

   uint32_t *words = slot.cpu;
   memset(words, 0, HK_RT_LAUNCH_SLOT_B);
   words[0] = 0x60000000; /* the empty barrier slot Metal leads a record with */
   words[12] = 0x80000000; /* Stream Return */

   libagx_trace_rays_select_launch(cmd, agx_1d(1), AGX_BARRIER_ALL,
                                   record_addr, record_dims_addr, groups.gpu,
                                   dims_addr, handles_addr, templates.gpu,
                                   slot.gpu, count);

   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true /* compute */);
   if (!cs)
      return true;
   hk_ensure_cs_has_space(cmd, cs, 0x40);
   const struct agx3_cdm_stream_link_info link = {
      .chip = dev->dev.chip, .target = slot.gpu, .with_return = true,
   };
   /* On HAL200/G16G, the select precomp with AGX_BARRIER_ALL already terminates
    * with an inline flags=5 strong tail (0x60001560, tracked by
    * cs->strong_flush_end == cs->current); avoid emitting two strong barriers
    * back to back before the Stream Link. */
   const bool need_barrier =
      agx_chip_g17_m5(dev->dev.chip) || cs->strong_flush_end != cs->current;
   uint8_t *out = (uint8_t *)cs->current;
   size_t written = 0;
   if (need_barrier) {
      const struct agx3_cdm_barrier_info barrier = {
         .chip = dev->dev.chip,
         /* 0x60000960 on M5; grounded strong barrier 0x60001560 on HAL200/G16G. */
         .flags = agx_chip_g17_m5(dev->dev.chip) ? 2 : 5,
      };
      if (!agx3_cdm_barrier_pack(&barrier, out)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return true;
      }
      written += AGX3_CDM_BARRIER_SIZE;
   }
   if (!agx3_cdm_stream_link_pack(&link, out + written)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return true;
   }
   written += AGX3_CDM_STREAM_LINK_SIZE;
   cs->current = (uint32_t *)(out + written);
   cs->strong_flush_end = NULL;
   /* The select launch's strong tail cleared cdm_stream_has_images before the
    * returning Stream Link executes the raygen kernel; restore it so a later
    * SSBO-only barrier still flushes raygen image writes. */
   if (cs == cmd->current_cs.cs)
      cmd->state.cs.cdm_stream_has_images = true;
   cs->calls_stream = true;
   cs->stats.cmds++;
   if (unlikely(dev->frame_anatomy))
      hk_frame_anatomy_note_m5_rt(cs, true, false, 0);
   return true;
}

/*
 * Publish the per-kernel threadgroup counts from the GPU and record one
 * indirect dispatch per kernel.  `record_addr` is the record the kernels will
 * read; `dims_addr` is where the three launch dimensions live right now;
 * `record_dims_addr` is where they must be copied to, or zero when the record
 * already contains them.
 *
 * On M5 and HAL200/G16G this is done in a single kick
 * (hk_trace_rays_single_kick()); the indirect dispatches remain for the other
 * chips and for a pipeline whose kernels could not be templated.
 */
static void
hk_trace_rays_select_and_dispatch(struct hk_cmd_buffer *cmd,
                                  struct hk_ray_tracing_pipeline *pipeline,
                                  uint64_t record_addr,
                                  uint64_t record_dims_addr,
                                  uint64_t dims_addr)
{
   const uint32_t count = pipeline->kernel_count;

   uint32_t handles[count];
   for (uint32_t k = 0; k < count; ++k)
      handles[k] = pipeline->kernels[k].raygen_handle_index;

   const uint64_t handles_addr =
      hk_pool_upload(cmd, handles, sizeof(handles), 4);
   if (!handles_addr)
      return;

   if (hk_trace_rays_single_kick_supported(
          hk_cmd_buffer_device(cmd)->dev.chip) &&
       hk_trace_rays_single_kick(cmd, pipeline, record_addr, record_dims_addr,
                                 dims_addr, handles_addr))
      return;

   const uint64_t groups_addr =
      hk_pool_alloc(cmd, count * sizeof(VkDispatchIndirectCommand), 8).gpu;
   if (!groups_addr)
      return;

   libagx_trace_rays_select_setup(cmd, agx_1d(1), AGX_BARRIER_ALL, record_addr,
                                  record_dims_addr, groups_addr, dims_addr,
                                  handles_addr, count);

   /* Exactly one kernel gets threadgroups; the others are empty dispatches. */
   for (uint32_t k = 0; k < count; ++k) {
      const uint64_t group_count_addr =
         groups_addr + k * sizeof(VkDispatchIndirectCommand);

      hk_cmd_dispatch_rays(cmd, pipeline->kernels[k].shader, record_addr, 0,
                           group_count_addr,
                           agx_grid_indirect(group_count_addr));
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdTraceRaysKHR(VkCommandBuffer commandBuffer,
                   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
                   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
                   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
                   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
                   uint32_t width, uint32_t height, uint32_t depth)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   struct hk_ray_tracing_pipeline *pipeline = hk_bound_rt_pipeline(cmd);
   if (!pipeline)
      return;

   if (width == 0 || height == 0 || depth == 0)
      return;

   const VkTraceRaysIndirectCommand2KHR record = hk_trace_rays_record(
      pRaygenShaderBindingTable, pMissShaderBindingTable,
      pHitShaderBindingTable, pCallableShaderBindingTable, width, height,
      depth);

   const uint64_t record_addr =
      hk_pool_upload(cmd, &record, sizeof(record), 8);
   if (!record_addr)
      return;

   if (pipeline->kernel_count > 1) {
      /* The record already holds the dimensions; only the selection is
       * execution-time work. */
      hk_trace_rays_select_and_dispatch(cmd, pipeline, record_addr, 0,
                                        record_addr + HK_RT_CMD_WIDTH);
      return;
   }

   uint64_t rt_stack_addr = 0;
   uint32_t replay_bytes = 0;
   if (!hk_rt_prepare_global_stack(cmd, pipeline, &rt_stack_addr,
                                   &replay_bytes))
      return;

   uint32_t groups[3];
   if (pipeline->global_stack_stride) {
      const uint64_t total_rays = (uint64_t)width * height * depth;
      const uint64_t needed_groups =
         DIV_ROUND_UP(total_rays, HK_RT_WORKGROUP_SIZE_X);
      groups[0] = (uint32_t)MIN2(needed_groups, HK_G18G_RT_GLOBAL_STACK_GROUPS);
      groups[1] = 1;
      groups[2] = 1;
   } else {
      hk_rt_launch_group_count(width, height, depth, groups);
   }

   const VkDispatchIndirectCommand group_count = {
      .x = groups[0],
      .y = groups[1],
      .z = groups[2],
   };
   const uint64_t group_count_addr =
      hk_pool_upload(cmd, &group_count, sizeof(group_count), 8);
   if (!group_count_addr)
      return;

   /* hk_cmd_dispatch_rays() takes the same grid every API dispatch takes:
    * threadgroups, which the compute path multiplies by the workgroup size. */
   cmd->rt_stack_replay_size = replay_bytes;
   hk_cmd_dispatch_rays(cmd, hk_rt_single_kernel(pipeline), record_addr,
                        rt_stack_addr, group_count_addr,
                        agx_3d(groups[0], groups[1], groups[2]));
   cmd->rt_stack_replay_size = 0;
}

/*
 * The shared tail of both indirect forms.  `record_addr` is the record the
 * kernels will read; `dims_addr` is where the three launch dimensions live
 * right now; `record_dims_addr` is where they must be copied to, or zero when
 * the record already contains them.
 */
static void
hk_trace_rays_indirect(struct hk_cmd_buffer *cmd,
                       struct hk_ray_tracing_pipeline *pipeline,
                       uint64_t record_addr, uint64_t record_dims_addr,
                       uint64_t dims_addr)
{
   if (pipeline->kernel_count > 1) {
      hk_trace_rays_select_and_dispatch(cmd, pipeline, record_addr,
                                        record_dims_addr, dims_addr);
      return;
   }

   const uint64_t group_count_addr =
      hk_pool_alloc(cmd, sizeof(VkDispatchIndirectCommand), 8).gpu;
   if (!group_count_addr)
      return;

   libagx_trace_rays_indirect_setup(cmd, agx_1d(1), AGX_BARRIER_ALL,
                                    record_dims_addr, group_count_addr,
                                    dims_addr);

   if (pipeline->global_stack_stride) {
      /* When simultaneous use isolates the megakernel launch into its own
       * stream, order it after the indirect setup launch that writes
       * record_dims_addr. */
      if (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)
         hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      uint64_t rt_stack_addr = 0;
      uint32_t replay_bytes = 0;
      if (!hk_rt_prepare_global_stack(cmd, pipeline, &rt_stack_addr,
                                      &replay_bytes))
         return;

      const VkDispatchIndirectCommand fixed_groups = {
         .x = HK_G18G_RT_GLOBAL_STACK_GROUPS,
         .y = 1,
         .z = 1,
      };
      const uint64_t fixed_group_count_addr =
         hk_pool_upload(cmd, &fixed_groups, sizeof(fixed_groups), 8);
      if (!fixed_group_count_addr)
         return;
      cmd->rt_stack_replay_size = replay_bytes;
      hk_cmd_dispatch_rays(cmd, hk_rt_single_kernel(pipeline), record_addr,
                           rt_stack_addr, fixed_group_count_addr,
                           agx_3d(HK_G18G_RT_GLOBAL_STACK_GROUPS, 1, 1));
      cmd->rt_stack_replay_size = 0;
      return;
   }

   hk_cmd_dispatch_rays(cmd, hk_rt_single_kernel(pipeline), record_addr, 0,
                        group_count_addr, agx_grid_indirect(group_count_addr));
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdTraceRaysIndirectKHR(
   VkCommandBuffer commandBuffer,
   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
   VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   struct hk_ray_tracing_pipeline *pipeline = hk_bound_rt_pipeline(cmd);
   if (!pipeline)
      return;

   /* The application's buffer holds only a VkTraceRaysIndirectCommandKHR, so
    * the shader binding tables are assembled here and the three dimensions are
    * copied in by the setup kernel. */
   const VkTraceRaysIndirectCommand2KHR record = hk_trace_rays_record(
      pRaygenShaderBindingTable, pMissShaderBindingTable,
      pHitShaderBindingTable, pCallableShaderBindingTable, 0, 0, 0);

   const uint64_t record_addr =
      hk_pool_upload(cmd, &record, sizeof(record), 8);
   if (!record_addr)
      return;

   hk_trace_rays_indirect(cmd, pipeline, record_addr,
                          record_addr + HK_RT_CMD_WIDTH, indirectDeviceAddress);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdTraceRaysIndirect2KHR(VkCommandBuffer commandBuffer,
                            VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);

   struct hk_ray_tracing_pipeline *pipeline = hk_bound_rt_pipeline(cmd);
   if (!pipeline)
      return;

   /* The application supplied the whole record, so the kernels can read it
    * where it is; only the threadgroup counts still have to be derived. */
   hk_trace_rays_indirect(cmd, pipeline, indirectDeviceAddress, 0,
                          indirectDeviceAddress + HK_RT_CMD_WIDTH);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer commandBuffer,
                                        uint32_t pipelineStackSize)
{
   /* Each kernel's stack is static scratch inside its compiled binary, sized
    * at pipeline creation for maxPipelineRayRecursionDepth.  A dynamic size
    * cannot shrink it and must not grow it, so this is deliberately a no-op
    * rather than a partial implementation. */
}
