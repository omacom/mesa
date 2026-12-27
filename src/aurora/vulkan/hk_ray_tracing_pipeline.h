/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * VK_KHR_ray_tracing_pipeline for Borealis.
 *
 * Stages compile into compute shader(s) with SBT dispatch lowered to group
 * index switches (AGX3 has no command-stream indirect branch). Pipelines up to
 * HK_RT_INLINE_MAX_RAY_RECURSION_DEPTH inline and unroll recursion; deeper
 * pipelines, and shallower ones whose inlining would copy 64-bit float code,
 * split stages into continuations driven by a scheduler loop with return
 * records on the invocation's scratch stack.
 */

#ifndef HK_RAY_TRACING_PIPELINE_H
#define HK_RAY_TRACING_PIPELINE_H

#include "hk_private.h"
#include "hk_ray_tracing_core.h"

#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"

extern const struct vk_pipeline_ops hk_ray_tracing_pipeline_ops;

struct hk_api_shader;
struct vk_pipeline_cache_object;
struct hk_device;
struct nir_shader;

/*
 * A stage's NIR, reference counted so a pipeline library's stages can be shared
 * with every pipeline that imports the library without being recompiled from
 * SPIR-V.
 */
struct hk_rt_stage_nir {
   uint32_t ref_cnt;
   struct nir_shader *nir;
   mesa_shader_stage stage;
   uint32_t bcsel_exp;
   uint32_t used_hit_fields;
   bool used_hit_fields_valid;
};

struct hk_ray_tracing_pipeline {
   struct vk_pipeline base;

   struct vk_pipeline_layout *layout;

   uint8_t binary_key[32];
   /* This pipeline's pipeline cache entry. The device's memory cache holds
    * entries only while something references them. */
   struct vk_pipeline_cache_object *cache_object;

   uint32_t stage_count;
   uint32_t group_count;

   struct hk_rt_stage_nir **stages;
   struct hk_ray_tracing_group *groups;

   /* The compiled megakernel.  NULL on G17P and M5, which compile per-raygen
    * kernels instead, and for a pipeline library, which is never executable. */
   struct hk_api_shader *shader;

   /*
    * On G17P and M5, one compute kernel per ray-generation group.  Each kernel
    * inlines only its own raygen plus every hit/miss/intersection/callable
    * stage reachable through the shader binding table; vkCmdTraceRays selects
    * the kernel on the GPU from the raygen record's group handle
    * (hk_cmd_trace_rays.c), because the record's contents are only required to
    * be valid at execution time.  Empty elsewhere and for a pipeline library,
    * which is never executable.
    */
   uint32_t kernel_count;
   struct hk_rt_kernel {
      struct hk_api_shader *shader;
      /* The hk_ray_tracing_group_handle::index this kernel's raygen answers to. */
      uint32_t raygen_handle_index;
   } *kernels;

   /* What the kernels reserve above their own frame (maximum over kernels),
    * reported through vkGetRayTracingShaderGroupStackSizeKHR and used by
    * nothing else: the stack is static scratch inside each compiled binary,
    * so the dynamic stack-size state cannot change it. */
   struct hk_rt_stack_sizes stack_sizes;
   uint32_t stack_size;

   /* Non-zero on G18G when the pipeline's RT call stack is backed by a
    * device-global buffer (stride bytes per concurrent thread slot) rather
    * than compute TPS scratch. */
   uint32_t global_stack_stride;
};

/* G18G compute TPS scratch pool is bounded by the kernel's dynamic-high VA
 * window; keep RT stacks above this threshold in a global per-slot BO with a
 * bounded grid-stride launch. */
#define HK_G18G_RT_TPS_STACK_LIMIT       2048u
#define HK_G18G_RT_GLOBAL_STACK_GROUPS   8u
#define HK_G18G_RT_GLOBAL_STACK_SLOTS    \
   (HK_G18G_RT_GLOBAL_STACK_GROUPS * HK_RT_WORKGROUP_SIZE_X)

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_ray_tracing_pipeline, base.base, VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE);

enum hk_rt_rq_profile {
   HK_RT_RQ_PROFILE_NONE,
   HK_RT_RQ_PROFILE_COMPACT,
   HK_RT_RQ_PROFILE_CANDIDATE,
   HK_RT_RQ_PROFILE_MIXED,
};

enum hk_rt_rq_profile
hk_rt_pipeline_agx3b_rq_profile(const struct hk_ray_tracing_pipeline *pipeline,
                                bool gen1_rq_instances);

void hk_rt_device_finish(struct hk_device *dev);

static inline struct hk_ray_tracing_pipeline *
hk_pipeline_to_ray_tracing(struct vk_pipeline *pipeline)
{
   assert(pipeline->bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
   return container_of(pipeline, struct hk_ray_tracing_pipeline, base);
}

#endif /* HK_RAY_TRACING_PIPELINE_H */
