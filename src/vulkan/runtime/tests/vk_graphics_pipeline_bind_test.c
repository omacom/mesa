/* SPDX-License-Identifier: MIT */

/* Verify vk_graphics_pipeline_cmd_bind() partial-stage shader diffing,
 * cached supported_gfx_stages, canonical dynamic_state_id equality, and
 * invalidation across CmdBindShadersEXT / static dynamic-state mutations.
 */
#undef NDEBUG

#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_graphics_state.h"
#include "vk_physical_device.h"
#include "vk_pipeline.h"
#include "vk_shader.h"

#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/blob.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct test_shader {
   struct vk_shader vk;
};

static nir_shader_compiler_options nir_options;

static uint32_t bind_calls;
static uint32_t last_bind_stage_count;
static mesa_shader_stage last_bind_stages[MESA_SHADER_MESH_STAGES];
static struct vk_shader *last_bind_shaders[MESA_SHADER_MESH_STAGES];
static struct vk_shader *bound_shaders[MESA_SHADER_MESH_STAGES];

static void
reset_bind_log(void)
{
   bind_calls = 0;
   last_bind_stage_count = 0;
   memset(last_bind_stages, 0, sizeof(last_bind_stages));
   memset(last_bind_shaders, 0, sizeof(last_bind_shaders));
}

static void
test_shader_destroy(struct vk_device *device, struct vk_shader *shader,
                    const VkAllocationCallbacks *alloc)
{
   vk_shader_free(device, alloc, shader);
}

static bool
test_shader_serialize(struct vk_device *device, const struct vk_shader *shader,
                      struct blob *blob)
{
   uint8_t stage = shader->stage;
   blob_write_bytes(blob, &stage, sizeof(stage));
   return !blob->out_of_memory;
}

static const struct vk_shader_ops test_shader_ops = {
   .destroy = test_shader_destroy,
   .serialize = test_shader_serialize,
};

static const nir_shader_compiler_options *
get_nir_options(struct vk_physical_device *pdev, mesa_shader_stage stage,
                const struct vk_pipeline_robustness_state *rs)
{
   return &nir_options;
}

static struct spirv_to_nir_options
get_spirv_options(struct vk_physical_device *pdev, mesa_shader_stage stage,
                  const struct vk_pipeline_robustness_state *rs)
{
   return (struct spirv_to_nir_options) { 0 };
}

static void
hash_state(struct vk_physical_device *pdev,
           const struct vk_graphics_pipeline_state *state,
           const struct vk_features *enabled_features,
           VkShaderStageFlags stages, blake3_hash blake3_out)
{
   memset(blake3_out, 0, sizeof(blake3_hash));
}

static struct vk_shader *
create_shader(struct vk_device *device, mesa_shader_stage stage,
              const VkAllocationCallbacks *alloc)
{
   struct test_shader *s =
      vk_shader_zalloc(device, &test_shader_ops, stage, alloc, sizeof(*s));
   assert(s != NULL);
   return &s->vk;
}

static VkResult
deserialize(struct vk_device *device, struct blob_reader *blob, uint32_t version,
            const VkAllocationCallbacks *alloc, struct vk_shader **out)
{
   const uint8_t *stage = blob_read_bytes(blob, 1);
   assert(stage != NULL);
   *out = create_shader(device, *stage, alloc);
   return VK_SUCCESS;
}

static VkResult
compile(struct vk_device *device, uint32_t shader_count,
        struct vk_shader_compile_info *infos,
        const struct vk_graphics_pipeline_state *state,
        const struct vk_features *enabled_features,
        const VkAllocationCallbacks *alloc, struct vk_shader **shaders_out)
{
   for (uint32_t i = 0; i < shader_count; i++) {
      shaders_out[i] = create_shader(device, infos[i].stage, alloc);
      ralloc_free(infos[i].nir);
   }
   return VK_SUCCESS;
}

static void
test_cmd_bind_shaders(struct vk_command_buffer *cmd_buffer,
                      uint32_t stage_count,
                      const mesa_shader_stage *stages,
                      struct vk_shader **const shaders)
{
   bind_calls++;
   last_bind_stage_count = stage_count;
   for (uint32_t i = 0; i < stage_count; i++) {
      assert(i < ARRAY_SIZE(last_bind_stages));
      last_bind_stages[i] = stages[i];
      last_bind_shaders[i] = shaders[i];
      bound_shaders[stages[i]] = shaders[i];
   }
}

static const struct vk_device_shader_ops test_device_shader_ops = {
   .get_nir_options = get_nir_options,
   .get_spirv_options = get_spirv_options,
   .hash_state = hash_state,
   .compile = compile,
   .deserialize = deserialize,
   .cmd_bind_shaders = test_cmd_bind_shaders,
   .cmd_set_dynamic_graphics_state = vk_cmd_set_dynamic_graphics_state,
};

static void
get_physical_device_properties(VkPhysicalDevice pdev,
                               VkPhysicalDeviceProperties *props)
{
   memset(props, 0, sizeof(*props));
   memset(props->pipelineCacheUUID, 0x33, VK_UUID_SIZE);
}

static nir_shader *
make_nir(mesa_shader_stage stage, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &nir_options, "%s",
                                                  name);
   return b.shader;
}

static VkPipeline
create_gfx_pipeline(VkDevice dev_h, VkPipelineCache cache,
                    uint32_t stage_count, const mesa_shader_stage *stages,
                    const char *const *names, VkCullModeFlags cull_mode,
                    bool dynamic_cull_mode)
{
   VkPipelineShaderStageNirCreateInfoMESA nir_infos[5] = { 0 };
   VkPipelineShaderStageCreateInfo stage_infos[5] = { 0 };
   assert(stage_count <= ARRAY_SIZE(nir_infos));
   for (uint32_t i = 0; i < stage_count; i++) {
      nir_infos[i] = (VkPipelineShaderStageNirCreateInfoMESA) {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
         .nir = make_nir(stages[i], names[i]),
      };
      stage_infos[i] = (VkPipelineShaderStageCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_infos[i],
         .stage = mesa_to_vk_shader_stage(stages[i]),
         .pName = "main",
      };
   }

   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport vp = { .width = 64, .height = 64, .maxDepth = 1.0f };
   const VkRect2D scissor = { .extent = { 64, 64 } };
   const VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &vp,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = cull_mode,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
   };
   const VkDynamicState dyn_states[1] = { VK_DYNAMIC_STATE_CULL_MODE };
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = dynamic_cull_mode ? 1 : 0,
      .pDynamicStates = dyn_states,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = stage_count,
      .pStages = stage_infos,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vps,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
   };

   VkPipeline pipeline = VK_NULL_HANDLE;
   VkResult res =
      vk_common_CreateGraphicsPipelines(dev_h, cache, 1, &info, NULL, &pipeline);
   assert(res == VK_SUCCESS && pipeline != VK_NULL_HANDLE);
   for (uint32_t i = 0; i < stage_count; i++)
      ralloc_free(nir_infos[i].nir);
   return pipeline;
}

static void
init_cmd(struct vk_command_buffer *cmd, struct vk_device *dev,
         struct vk_vertex_input_state *vi,
         struct vk_sample_locations_state *sl)
{
   memset(cmd, 0, sizeof(*cmd));
   memset(vi, 0, sizeof(*vi));
   memset(sl, 0, sizeof(*sl));
   vk_object_base_init(dev, &cmd->base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   vk_dynamic_graphics_state_init(&cmd->dynamic_graphics_state);
   cmd->dynamic_graphics_state.vi = vi;
   cmd->dynamic_graphics_state.ms.sample_locations = sl;
   memset(bound_shaders, 0, sizeof(bound_shaders));
   reset_bind_log();
}

int
main(void)
{
   struct vk_instance inst = { 0 };
   vk_object_base_init(NULL, &inst.base, VK_OBJECT_TYPE_INSTANCE);
   inst.alloc = *vk_default_allocator();

   struct vk_physical_device pdev = { 0 };
   struct vk_features supported_features = {
      .geometryShader = true,
      .meshShader = true,
   };
   struct vk_properties pdev_props = { 0 };
   memset(pdev_props.pipelineCacheUUID, 0x33, VK_UUID_SIZE);
   struct vk_physical_device_dispatch_table pdev_dt = { 0 };
   /* Intentionally leave tessellationShader and taskShader false to verify
    * cached supported_gfx_stages filters unsupported stages cleanly. */
   assert(vk_physical_device_init(&pdev, &inst, NULL, &supported_features,
                                  &pdev_props, &pdev_dt) == VK_SUCCESS);
   pdev.dispatch_table.GetPhysicalDeviceProperties =
      get_physical_device_properties;

   const VkDeviceCreateInfo dev_ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
   };
   struct vk_device dev = { 0 };
   VkResult res = vk_device_init(&dev, &pdev, NULL, &dev_ci, NULL);
   assert(res == VK_SUCCESS);
   assert(dev.supported_gfx_stages ==
          (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_GEOMETRY_BIT |
           VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_MESH_BIT_EXT));

   dev.shader_ops = &test_device_shader_ops;
   /* Match drivers that compile pre-rasterization and fragment partitions
    * independently so pipelines with the same VS or FS share vk_shader*. */
   dev.disable_lto = true;
   const struct vk_pipeline_cache_create_info mem_cache_info = {
      .weak_ref = true,
   };
   dev.mem_cache = vk_pipeline_cache_create(&dev, &mem_cache_info, NULL);
   assert(dev.mem_cache != NULL);

   VkDevice dev_h = vk_device_to_handle(&dev);
   const VkPipelineCacheCreateInfo cache_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   VkPipelineCache cache = VK_NULL_HANDLE;
   assert(vk_common_CreatePipelineCache(dev_h, &cache_ci, NULL, &cache) ==
          VK_SUCCESS);

   /* Build pipelines sharing shaders via cache so identical stages share the
    * same struct vk_shader * pointer. */
   const mesa_shader_stage vs_fs[] = { MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT };
   const mesa_shader_stage vs_gs_fs[] = {
      MESA_SHADER_VERTEX, MESA_SHADER_GEOMETRY, MESA_SHADER_FRAGMENT
   };
   const mesa_shader_stage mesh_fs[] = { MESA_SHADER_MESH, MESA_SHADER_FRAGMENT };
   const mesa_shader_stage vs_only[] = { MESA_SHADER_VERTEX };

   const char *n_p1[] = { "vs_shared", "fs_1" };
   const char *n_p2[] = { "vs_shared", "fs_2" };
   const char *n_p3[] = { "vs_shared", "fs_3" };
   const char *n_gs[] = { "vs_shared", "gs_1", "fs_2" };
   const char *n_mesh[] = { "mesh_1", "fs_2" };
   const char *n_vso1[] = { "vs_shared" };
   const char *n_vso2[] = { "vs_other" };

   VkPipeline p1 = create_gfx_pipeline(dev_h, cache, 2, vs_fs, n_p1,
                                       VK_CULL_MODE_BACK_BIT, false);
   VkPipeline p2 = create_gfx_pipeline(dev_h, cache, 2, vs_fs, n_p2,
                                       VK_CULL_MODE_BACK_BIT, false);
   VkPipeline p3 = create_gfx_pipeline(dev_h, cache, 2, vs_fs, n_p3,
                                       VK_CULL_MODE_BACK_BIT, false);
   VkPipeline p_diff = create_gfx_pipeline(dev_h, cache, 2, vs_fs, n_p2,
                                           VK_CULL_MODE_FRONT_BIT, false);
   VkPipeline p_gs = create_gfx_pipeline(dev_h, cache, 3, vs_gs_fs, n_gs,
                                         VK_CULL_MODE_BACK_BIT, false);
   VkPipeline p_mesh = create_gfx_pipeline(dev_h, cache, 2, mesh_fs, n_mesh,
                                           VK_CULL_MODE_BACK_BIT, false);
   VkPipeline p_vso1 = create_gfx_pipeline(dev_h, cache, 1, vs_only, n_vso1,
                                           VK_CULL_MODE_BACK_BIT, false);
   VkPipeline p_vso2 = create_gfx_pipeline(dev_h, cache, 1, vs_only, n_vso2,
                                           VK_CULL_MODE_BACK_BIT, false);

   struct vk_pipeline *vp1 = vk_pipeline_from_handle(p1);
   struct vk_pipeline *vp2 = vk_pipeline_from_handle(p2);
   struct vk_pipeline *vp3 = vk_pipeline_from_handle(p3);
   struct vk_pipeline *vpgs = vk_pipeline_from_handle(p_gs);
   struct vk_pipeline *vpmesh = vk_pipeline_from_handle(p_mesh);
   struct vk_pipeline *vpvso2 = vk_pipeline_from_handle(p_vso2);

   /* Verify shared VS / FS shader pointers actually deduplicated through cache. */
   struct vk_shader *vs_shared = vp1->ops->get_shader(vp1, MESA_SHADER_VERTEX);
   struct vk_shader *fs2_shared = vp2->ops->get_shader(vp2, MESA_SHADER_FRAGMENT);
   assert(vs_shared != NULL && fs2_shared != NULL);
   assert(vp2->ops->get_shader(vp2, MESA_SHADER_VERTEX) == vs_shared);
   assert(vp3->ops->get_shader(vp3, MESA_SHADER_VERTEX) == vs_shared);
   assert(vpgs->ops->get_shader(vpgs, MESA_SHADER_FRAGMENT) == fs2_shared);
   assert(vpmesh->ops->get_shader(vpmesh, MESA_SHADER_FRAGMENT) == fs2_shared);

   struct vk_command_buffer cmd;
   struct vk_vertex_input_state vi;
   struct vk_sample_locations_state sl;
   init_cmd(&cmd, &dev, &vi, &sl);
   VkCommandBuffer cmd_h = vk_command_buffer_to_handle(&cmd);

   /* 1. First bind passes all 4 supported graphics stages (VS, GS, FS, MESH). */
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p1);
   assert(bind_calls == 1);
   assert(last_bind_stage_count == 4);
   assert(bound_shaders[MESA_SHADER_VERTEX] == vs_shared);
   assert(bound_shaders[MESA_SHADER_FRAGMENT] ==
          vp1->ops->get_shader(vp1, MESA_SHADER_FRAGMENT));
   assert(bound_shaders[MESA_SHADER_GEOMETRY] == NULL);
   assert(bound_shaders[MESA_SHADER_MESH] == NULL);
   uint64_t gen_after_p1 = cmd.dynamic_graphics_state.generation;
   assert(cmd.dynamic_graphics_state.rs.cull_mode == VK_CULL_MODE_BACK_BIT);

   /* 2. Switching P1 -> P2 (same VS, different FS, identical dynamic state):
    * passes ONLY FS and skips dynamic-state copy via canonical ID. */
   reset_bind_log();
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p2);
   assert(bind_calls == 1);
   assert(last_bind_stage_count == 1);
   assert(last_bind_stages[0] == MESA_SHADER_FRAGMENT);
   assert(last_bind_shaders[0] ==
          vp2->ops->get_shader(vp2, MESA_SHADER_FRAGMENT));
   assert(cmd.dynamic_graphics_state.generation == gen_after_p1);

   /* 3. Multi-pipeline cycling P2 -> P3 -> P2 -> P1 with identical dynamic
    * state skips dynamic-state copy on every transition. */
   reset_bind_log();
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p3);
   assert(bind_calls == 1 && last_bind_stage_count == 1 &&
          last_bind_stages[0] == MESA_SHADER_FRAGMENT);
   assert(cmd.dynamic_graphics_state.generation == gen_after_p1);

   reset_bind_log();
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p2);
   assert(bind_calls == 1 && last_bind_stage_count == 1 &&
          last_bind_stages[0] == MESA_SHADER_FRAGMENT);
   assert(cmd.dynamic_graphics_state.generation == gen_after_p1);

   /* 4. Adding GS (P2 -> P_gs sharing FS): passes VS (linked with GS) and GS,
    * without touching unchanged FS. */
   reset_bind_log();
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p_gs);
   assert(bind_calls == 1 && last_bind_stage_count == 2);
   assert(last_bind_stages[0] == MESA_SHADER_VERTEX);
   assert(last_bind_stages[1] == MESA_SHADER_GEOMETRY);
   assert(last_bind_shaders[1] ==
          vpgs->ops->get_shader(vpgs, MESA_SHADER_GEOMETRY));
   assert(bound_shaders[MESA_SHADER_GEOMETRY] != NULL);
   assert(bound_shaders[MESA_SHADER_FRAGMENT] == fs2_shared);
   assert(cmd.dynamic_graphics_state.generation == gen_after_p1);

   /* 5. Removing GS (P_gs -> P2): restores VS and unbinds GS, skipping FS. */
   reset_bind_log();
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p2);
   assert(bind_calls == 1 && last_bind_stage_count == 2);
   assert(last_bind_stages[0] == MESA_SHADER_VERTEX &&
          last_bind_shaders[0] == vs_shared);
   assert(last_bind_stages[1] == MESA_SHADER_GEOMETRY &&
          last_bind_shaders[1] == NULL);
   assert(bound_shaders[MESA_SHADER_GEOMETRY] == NULL);
   assert(bound_shaders[MESA_SHADER_FRAGMENT] == fs2_shared);

   /* 6. Switching VS+FS -> MESH+FS (sharing FS): unbinds VS and binds MESH,
    * without touching unchanged FS. */
   reset_bind_log();
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p_mesh);
   assert(bind_calls == 1 && last_bind_stage_count == 2);
   assert(last_bind_stages[0] == MESA_SHADER_VERTEX &&
          last_bind_shaders[0] == NULL);
   assert(last_bind_stages[1] == MESA_SHADER_MESH &&
          last_bind_shaders[1] ==
             vpmesh->ops->get_shader(vpmesh, MESA_SHADER_MESH));
   assert(bound_shaders[MESA_SHADER_VERTEX] == NULL);
   assert(bound_shaders[MESA_SHADER_MESH] != NULL);

   /* 7. Switching MESH+FS -> VS-only -> VS2-only:
    * first switch binds VS, unbinds FS and MESH (3 stages);
    * second switch changes only VS (null-to-null FS skipped, 1 stage). */
   reset_bind_log();
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p_vso1);
   assert(bind_calls == 1 && last_bind_stage_count == 3);
   assert(bound_shaders[MESA_SHADER_VERTEX] == vs_shared);
   assert(bound_shaders[MESA_SHADER_FRAGMENT] == NULL);
   assert(bound_shaders[MESA_SHADER_MESH] == NULL);

   reset_bind_log();
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p_vso2);
   assert(bind_calls == 1 && last_bind_stage_count == 1);
   assert(last_bind_stages[0] == MESA_SHADER_VERTEX);
   assert(last_bind_shaders[0] ==
          vpvso2->ops->get_shader(vpvso2, MESA_SHADER_VERTEX));
   assert(bound_shaders[MESA_SHADER_FRAGMENT] == NULL);

   /* 8. Different dynamic state updates dynamic_graphics_state. */
   reset_bind_log();
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p_diff);
   assert(cmd.dynamic_graphics_state.generation > gen_after_p1);
   assert(cmd.dynamic_graphics_state.rs.cull_mode == VK_CULL_MODE_FRONT_BIT);
   uint64_t gen_diff = cmd.dynamic_graphics_state.generation;

   /* 9. Static dynamic-state mutation forces restore on identical rebind while
    * skipping cmd_bind_shaders completely. */
   vk_common_CmdSetCullMode(cmd_h, VK_CULL_MODE_NONE);
   assert(cmd.dynamic_graphics_state.rs.cull_mode == VK_CULL_MODE_NONE);
   uint64_t gen_mutated = cmd.dynamic_graphics_state.generation;
   assert(gen_mutated > gen_diff);
   reset_bind_log();
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p_diff);
   assert(bind_calls == 0);
   assert(cmd.dynamic_graphics_state.rs.cull_mode == VK_CULL_MODE_FRONT_BIT);
   assert(cmd.dynamic_graphics_state.generation > gen_mutated);

   /* 10. Intervening CmdBindShadersEXT invalidates last_graphics_pipeline so
    * the next pipeline bind passes all 4 supported stages cleanly. */
   reset_bind_log();
   const VkShaderStageFlagBits ext_stage = VK_SHADER_STAGE_FRAGMENT_BIT;
   vk_common_CmdBindShadersEXT(cmd_h, 1, &ext_stage, NULL);
   assert(cmd.last_graphics_pipeline == NULL);

   reset_bind_log();
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p2);
   assert(bind_calls == 1 && last_bind_stage_count == 4);
   assert(bound_shaders[MESA_SHADER_VERTEX] == vs_shared);
   assert(bound_shaders[MESA_SHADER_FRAGMENT] ==
          vp2->ops->get_shader(vp2, MESA_SHADER_FRAGMENT));

   /* 11. Destroying the original representative P1 unregisters it safely;
    * creating a fresh pipeline P4 with identical dynamic state still skips
    * copy when switching P2 -> P4 (via hash + exact-equality fallback). */
   vk_common_DestroyPipeline(dev_h, p1, NULL);
   p1 = VK_NULL_HANDLE;
   const char *n_p4[] = { "vs_shared", "fs_4" };
   VkPipeline p4 = create_gfx_pipeline(dev_h, cache, 2, vs_fs, n_p4,
                                       VK_CULL_MODE_BACK_BIT, false);
   uint64_t gen_before_p4 = cmd.dynamic_graphics_state.generation;
   reset_bind_log();
   vk_common_CmdBindPipeline(cmd_h, VK_PIPELINE_BIND_POINT_GRAPHICS, p4);
   assert(bind_calls == 1 && last_bind_stage_count == 1 &&
          last_bind_stages[0] == MESA_SHADER_FRAGMENT);
   assert(cmd.dynamic_graphics_state.generation == gen_before_p4);

   vk_common_DestroyPipeline(dev_h, p4, NULL);
   vk_common_DestroyPipeline(dev_h, p_vso2, NULL);
   vk_common_DestroyPipeline(dev_h, p_vso1, NULL);
   vk_common_DestroyPipeline(dev_h, p_mesh, NULL);
   vk_common_DestroyPipeline(dev_h, p_gs, NULL);
   vk_common_DestroyPipeline(dev_h, p_diff, NULL);
   vk_common_DestroyPipeline(dev_h, p3, NULL);
   vk_common_DestroyPipeline(dev_h, p2, NULL);
   vk_common_DestroyPipelineCache(dev_h, cache, NULL);
   vk_object_base_finish(&cmd.base);
   vk_pipeline_cache_destroy(dev.mem_cache, NULL);
   vk_device_finish(&dev);
   vk_physical_device_finish(&pdev);
   vk_object_base_finish(&inst.base);

   printf("vk_graphics_pipeline_bind: ok\n");
   return 0;
}
