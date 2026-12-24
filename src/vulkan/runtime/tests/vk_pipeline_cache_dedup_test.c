/* SPDX-License-Identifier: MIT */

/* Pipelines created with different VkPipelineCaches share their shaders
 * through vk_device::mem_cache: one compile for threads that need the same
 * shaders at once, the application's cache still gets every shader it used,
 * and the feedback only reports hits in the application's cache.
 */
#undef NDEBUG

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_pipeline_cache.h"
#include "vk_shader.h"

#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/blob.h"
#include "util/os_time.h"
#include "util/set.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PAYLOAD_SIZE 1000
#define LRU_SHADERS 8

struct test_shader {
   struct vk_shader vk;
   uint8_t payload[PAYLOAD_SIZE];
   uint32_t extra;
   struct vk_pipeline_cache *insert_on_size;
};

static int compiles, live_shaders;
static bool variable_binary_size;
static int entered;               /* threads that called vkCreate */
static int wait_for_entered;      /* gated compiles wait for this many */
static int in_gated_compile;
static int release_gate;
static const char *gate_name;     /* last shader name of gated compiles */
static const char *fail_name;     /* last shader name of failing compiles */

static nir_shader_compiler_options nir_options;

static void
test_shader_destroy(struct vk_device *device, struct vk_shader *shader,
                    const VkAllocationCallbacks *alloc)
{
   p_atomic_dec(&live_shaders);
   vk_shader_free(device, alloc, shader);
}

static bool
test_shader_serialize(struct vk_device *device, const struct vk_shader *shader,
                      struct blob *blob)
{
   const struct test_shader *s = container_of(shader, struct test_shader, vk);
   if (s->insert_on_size) {
      /* Simulate an application cache insertion between the shared lookup
       * and insertion, while the LRU measures the shared object. */
      const struct vk_pipeline_cache_object *obj = &shader->pipeline.cache_obj;
      struct vk_pipeline_cache_object *other =
         vk_pipeline_cache_create_and_insert_object(
            s->insert_on_size, obj->key_data, obj->key_size,
            s->payload, sizeof(s->payload), obj->ops);
      assert(other && other != obj);
      vk_pipeline_cache_object_unref(device, other);
   }
   blob_write_bytes(blob, s->payload, sizeof(s->payload));
   if (s->extra)
      blob_write_uint32(blob, s->extra);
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
   s->vk.variable_binary_size = variable_binary_size;
   memset(s->payload, stage, sizeof(s->payload));
   p_atomic_inc(&live_shaders);
   return &s->vk;
}

static VkResult
deserialize(struct vk_device *device, struct blob_reader *blob, uint32_t version,
            const VkAllocationCallbacks *alloc, struct vk_shader **out)
{
   const uint8_t *data = blob_read_bytes(blob, PAYLOAD_SIZE);
   assert(data);
   *out = create_shader(device, data[0], alloc);
   return VK_SUCCESS;
}

static VkResult
compile(struct vk_device *device, uint32_t shader_count,
        struct vk_shader_compile_info *infos,
        const struct vk_graphics_pipeline_state *state,
        const struct vk_features *enabled_features,
        const VkAllocationCallbacks *alloc, struct vk_shader **shaders_out)
{
   const char *fs_name = infos[shader_count - 1].nir->info.name;
   p_atomic_inc(&compiles);

   if (gate_name != NULL && strcmp(fs_name, gate_name) == 0) {
      p_atomic_set(&in_gated_compile, 1);
      while (p_atomic_read(&entered) < p_atomic_read(&wait_for_entered) ||
             !p_atomic_read(&release_gate))
         os_time_sleep(1000);
      /* Let the other threads reach their lookup and claim */
      os_time_sleep(50000);
   }

   VkResult result = VK_SUCCESS;
   if (fail_name != NULL && strcmp(fs_name, fail_name) == 0)
      result = VK_ERROR_OUT_OF_HOST_MEMORY;

   for (uint32_t i = 0; i < shader_count; i++) {
      if (result == VK_SUCCESS)
         shaders_out[i] = create_shader(device, infos[i].stage, alloc);
      ralloc_free(infos[i].nir);
   }

   return result;
}

static const struct vk_device_shader_ops test_device_shader_ops = {
   .get_nir_options = get_nir_options,
   .get_spirv_options = get_spirv_options,
   .hash_state = hash_state,
   .compile = compile,
   .deserialize = deserialize,
};

static void
get_physical_device_properties(VkPhysicalDevice pdev,
                               VkPhysicalDeviceProperties *props)
{
   memset(props, 0, sizeof(*props));
   memset(props->pipelineCacheUUID, 0x42, VK_UUID_SIZE);
}

static struct vk_physical_device pdev;
static struct vk_device dev;
static VkDevice dev_h;

static nir_shader *
make_nir(mesa_shader_stage stage, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &nir_options, "%s",
                                                  name);
   return b.shader;
}

static VkPipelineCache
create_cache(void)
{
   const VkPipelineCacheCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   VkPipelineCache cache;
   VkResult result = vk_common_CreatePipelineCache(dev_h, &info, NULL, &cache);
   assert(result == VK_SUCCESS);
   return cache;
}

/* Object count of vkGetPipelineCacheData() */
static uint32_t
cache_data_count(VkPipelineCache cache)
{
   size_t size = 0;
   VkResult result = vk_common_GetPipelineCacheData(dev_h, cache, &size, NULL);
   assert(result == VK_SUCCESS);
   void *data = malloc(size);
   result = vk_common_GetPipelineCacheData(dev_h, cache, &size, data);
   assert(result == VK_SUCCESS);

   uint32_t count;
   memcpy(&count, (char *)data + sizeof(struct vk_pipeline_cache_header),
          sizeof(count));
   free(data);
   return count;
}

struct create_result {
   VkResult result;
   VkPipeline pipeline;
   VkPipelineCreationFeedback feedback;
   VkPipelineCreationFeedback stage_feedback[2];
};

static void
create_pipeline(VkPipelineCache cache, const char *fs_name,
                VkPipelineCreateFlags flags, struct create_result *out)
{
   VkPipelineShaderStageNirCreateInfoMESA nir_infos[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
         .nir = make_nir(MESA_SHADER_VERTEX, "vs"),
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
         .nir = make_nir(MESA_SHADER_FRAGMENT, fs_name),
      },
   };
   const VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_infos[0],
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir_infos[1],
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
   };
   const VkDynamicState dyn_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
   };
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2,
      .pDynamicStates = dyn_states,
   };
   VkPipelineCreationFeedbackCreateInfo feedback_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
      .pPipelineCreationFeedback = &out->feedback,
      .pipelineStageCreationFeedbackCount = 2,
      .pPipelineStageCreationFeedbacks = out->stage_feedback,
   };
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .pNext = &feedback_info,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .flags = flags,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
   };

   p_atomic_inc(&entered);
   out->result = vk_common_CreateGraphicsPipelines(dev_h, cache, 1, &info,
                                                   NULL, &out->pipeline);
   ralloc_free(nir_infos[0].nir);
   ralloc_free(nir_infos[1].nir);
}

static void
create_compute_pipeline(VkPipelineCache cache, const char *name,
                        VkPipelineCreateFlags flags, struct create_result *out)
{
   VkPipelineShaderStageNirCreateInfoMESA nir = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = make_nir(MESA_SHADER_COMPUTE, name),
   };
   VkPipelineCreationFeedbackCreateInfo feedback_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
      .pPipelineCreationFeedback = &out->feedback,
      .pipelineStageCreationFeedbackCount = 1,
      .pPipelineStageCreationFeedbacks = out->stage_feedback,
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .pNext = &feedback_info,
      .flags = flags,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &nir,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
   };
   p_atomic_inc(&entered);
   out->result = vk_common_CreateComputePipelines(dev_h, cache, 1, &info,
                                                  NULL, &out->pipeline);
   ralloc_free(nir.nir);
}

static bool
cache_hit(const struct create_result *r)
{
   const VkPipelineCreationFeedbackFlags hit =
      VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT;
   return (r->feedback.flags & hit) || (r->stage_feedback[0].flags & hit) ||
          (r->stage_feedback[1].flags & hit);
}

struct thread_arg {
   bool compute;
   VkPipelineCache cache;
   const char *fs_name;
   VkPipelineCreateFlags flags;
   struct create_result r;
};

static int
create_thread(void *data)
{
   struct thread_arg *arg = data;
   if (arg->compute)
      create_compute_pipeline(arg->cache, arg->fs_name, arg->flags, &arg->r);
   else
      create_pipeline(arg->cache, arg->fs_name, arg->flags, &arg->r);
   return 0;
}

static void
reset_counters(void)
{
   compiles = 0;
   entered = 0;
   wait_for_entered = 0;
   in_gated_compile = 0;
   release_gate = 1;
   gate_name = NULL;
   fail_name = NULL;
}

/* Threads with their own empty caches need the same pipeline at once: one
 * compile, and every cache returns all shaders in vkGetPipelineCacheData.
 */
static void
test_single_flight(bool compute)
{
   enum { N = 8 };
   struct thread_arg args[N];
   thrd_t threads[N];

   reset_counters();
   gate_name = "single";
   wait_for_entered = N;

   for (int i = 0; i < N; i++) {
      args[i] = (struct thread_arg) {
         .compute = compute, .cache = create_cache(), .fs_name = "single",
      };
      thrd_create(&threads[i], create_thread, &args[i]);
   }
   for (int i = 0; i < N; i++)
      thrd_join(threads[i], NULL);

   assert(compiles == 1);
   for (int i = 0; i < N; i++) {
      assert(args[i].r.result == VK_SUCCESS);
      assert(!cache_hit(&args[i].r));
      assert(cache_data_count(args[i].cache) == (compute ? 1 : 2));
      vk_common_DestroyPipeline(dev_h, args[i].r.pipeline, NULL);
      vk_common_DestroyPipelineCache(dev_h, args[i].cache, NULL);
   }
}

/* A hit in the application's cache is reported, one in mem_cache is not. */
static void
test_feedback(void)
{
   struct create_result first, again, other;
   VkPipelineCache cache = create_cache(), other_cache = create_cache();

   reset_counters();
   create_pipeline(cache, "feedback", 0, &first);
   assert(first.result == VK_SUCCESS && compiles == 1 && !cache_hit(&first));

   create_pipeline(cache, "feedback", 0, &again);
   assert(again.result == VK_SUCCESS && compiles == 1);
   assert(again.feedback.flags &
          VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);

   create_pipeline(other_cache, "feedback", 0, &other);
   assert(other.result == VK_SUCCESS && compiles == 1 && !cache_hit(&other));
   assert(cache_data_count(other_cache) == 2);

   vk_common_DestroyPipeline(dev_h, first.pipeline, NULL);
   vk_common_DestroyPipeline(dev_h, again.pipeline, NULL);
   vk_common_DestroyPipeline(dev_h, other.pipeline, NULL);
   vk_common_DestroyPipelineCache(dev_h, cache, NULL);
   vk_common_DestroyPipelineCache(dev_h, other_cache, NULL);
}

/* The waiter gets a shared VS on the first pass. The compiler publishes
 * the FS in the same application cache before the waiter retries. */
static void
test_retry_feedback(void)
{
   reset_counters();
   struct vk_pipeline_cache *shared = dev.mem_cache;
   dev.mem_cache = NULL;
   VkPipelineCache seed = create_cache();
   struct create_result r;
   create_pipeline(seed, "retry", 0, &r);
   assert(r.result == VK_SUCCESS);
   dev.mem_cache = shared;

   struct thread_arg writer = { .cache = create_cache(), .fs_name = "retry" };
   struct thread_arg waiter = writer;
   gate_name = "retry";
   release_gate = 0;
   thrd_t thread;
   assert(thrd_create(&thread, create_thread, &writer) == thrd_success);
   while (!p_atomic_read(&in_gated_compile))
      os_time_sleep(1000);

   set_foreach(vk_pipeline_cache_from_handle(seed)->object_cache, entry) {
      struct vk_pipeline_cache_object *obj = (void *)entry->key;
      struct vk_shader *shader =
         container_of(obj, struct vk_shader, pipeline.cache_obj);
      if (shader->stage == MESA_SHADER_VERTEX) {
         struct vk_pipeline_cache_object *inserted =
            vk_pipeline_cache_add_object(shared, vk_pipeline_cache_object_ref(obj));
         assert(inserted == obj);
         vk_pipeline_cache_object_unref(&dev, obj);
      }
   }

   thrd_t waiting;
   assert(thrd_create(&waiting, create_thread, &waiter) == thrd_success);
   struct vk_pipeline_cache *app = vk_pipeline_cache_from_handle(waiter.cache);
   for (;;) {
      simple_mtx_lock(&app->lock);
      bool has_vs = app->object_cache->entries != 0;
      simple_mtx_unlock(&app->lock);
      if (has_vs)
         break;
      os_time_sleep(1000);
   }
   p_atomic_set(&release_gate, 1);
   thrd_join(thread, NULL);
   thrd_join(waiting, NULL);
   assert(writer.r.result == VK_SUCCESS && waiter.r.result == VK_SUCCESS);
   assert(compiles == 2 && !cache_hit(&waiter.r));

   vk_common_DestroyPipeline(dev_h, writer.r.pipeline, NULL);
   vk_common_DestroyPipeline(dev_h, waiter.r.pipeline, NULL);
   vk_common_DestroyPipeline(dev_h, r.pipeline, NULL);
   vk_common_DestroyPipelineCache(dev_h, writer.cache, NULL);
   vk_common_DestroyPipelineCache(dev_h, seed, NULL);
}

static VkPipeline
create_compute(VkPipelineCache cache)
{
   struct create_result r;
   create_compute_pipeline(cache, "compute", 0, &r);
   assert(r.result == VK_SUCCESS);
   return r.pipeline;
}

static struct vk_pipeline_cache_object *
only_object(VkPipelineCache cache)
{
   struct set *set = vk_pipeline_cache_from_handle(cache)->object_cache;
   assert(set->entries == 1);
   return (void *)_mesa_set_next_entry(set, NULL)->key;
}

/* The LRU or disk-cache insertion may have measured the first binary
 * before a larger replacement became available.
 */
static void
test_variable_binary_size(void)
{
   reset_counters();
   VkPipelineCache cache = create_cache();
   variable_binary_size = true;
   VkPipeline pipeline = create_compute(cache);
   variable_binary_size = false;
   struct vk_pipeline_cache_object *obj = only_object(cache);
   struct test_shader *s =
      container_of(obj, struct test_shader, vk.pipeline.cache_obj);

   size_t before, after;
   assert(vk_common_GetPipelineCacheData(dev_h, cache, &before, NULL) == VK_SUCCESS);
   assert(obj->data_size == PAYLOAD_SIZE);
   s->extra = 42;

   void *data = malloc(before);
   assert(data);
   size_t size = before;
   assert(vk_common_GetPipelineCacheData(dev_h, cache, &size, data) == VK_INCOMPLETE);
   free(data);
   assert(vk_common_GetPipelineCacheData(dev_h, cache, &after, NULL) == VK_SUCCESS);
   assert(after == before + sizeof(s->extra));
   assert(cache_data_count(cache) == 1);

   VkShaderEXT shader = vk_shader_to_handle(&s->vk);
   assert(vk_common_GetShaderBinaryDataEXT(dev_h, shader, &size, NULL) == VK_SUCCESS);
   uint8_t *binary = malloc(size);
   assert(binary);
   memset(binary, 0xcd, size);
   size_t short_size = size - 1;
   assert(vk_common_GetShaderBinaryDataEXT(dev_h, shader, &short_size, binary) ==
          VK_INCOMPLETE);
   assert(short_size == 0);
   for (size_t i = 0; i < size; i++)
      assert(binary[i] == 0xcd);
   assert(vk_common_GetShaderBinaryDataEXT(dev_h, shader, &size, binary) == VK_SUCCESS);
   assert(memcmp(binary + size - sizeof(s->extra), &s->extra, sizeof(s->extra)) == 0);
   free(binary);

   s->extra = 0;
   assert(vk_common_GetPipelineCacheData(dev_h, cache, &size, NULL) == VK_SUCCESS);
   assert(size == before);
   vk_common_DestroyPipeline(dev_h, pipeline, NULL);
   vk_common_DestroyPipelineCache(dev_h, cache, NULL);
   vk_pipeline_cache_trim(dev.mem_cache);
}

static int
release_object(void *data)
{
   vk_pipeline_cache_object_unref(&dev, data);
   return 0;
}

/* A typed object loaded from initial data is already published when its
 * first application hit installs a weak owner. */
static void
test_loaded_compute(void)
{
   reset_counters();
   VkPipelineCache cache = create_cache();
   VkPipeline pipeline = create_compute(cache);
   const struct vk_pipeline_cache_object_ops *ops[] = {
      only_object(cache)->ops, NULL,
   };
   pdev.pipeline_cache_import_ops = ops;
   size_t size = 0;
   assert(vk_common_GetPipelineCacheData(dev_h, cache, &size, NULL) == VK_SUCCESS);
   void *data = malloc(size);
   assert(vk_common_GetPipelineCacheData(dev_h, cache, &size, data) == VK_SUCCESS);
   vk_common_DestroyPipeline(dev_h, pipeline, NULL);
   vk_common_DestroyPipelineCache(dev_h, cache, NULL);
   vk_pipeline_cache_trim(dev.mem_cache);

   const VkPipelineCacheCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      .initialDataSize = size,
      .pInitialData = data,
   };
   assert(vk_common_CreatePipelineCache(dev_h, &info, NULL, &cache) == VK_SUCCESS);
   free(data);
   pdev.pipeline_cache_import_ops = NULL;
   struct vk_pipeline_cache_object *obj = only_object(cache);
   assert(obj->ops == ops[0] && !obj->weak_owner);

   /* Race a pre-existing reference against sharing and teardown. */
   thrd_t thread;
   assert(thrd_create(&thread, release_object,
                      vk_pipeline_cache_object_ref(obj)) == thrd_success);
   pipeline = create_compute(cache);
   assert(compiles == 1 && obj->weak_owner == dev.mem_cache);
   vk_common_DestroyPipelineCache(dev_h, cache, NULL);
   vk_pipeline_cache_trim(dev.mem_cache);
   assert(dev.mem_cache->object_cache->entries == 1);
   vk_common_DestroyPipeline(dev_h, pipeline, NULL);
   thrd_join(thread, NULL);
   assert(dev.mem_cache->object_cache->entries == 0 && live_shaders == 0);
}

static void
test_lru_collision(void)
{
   reset_counters();
   VkPipelineCache source = create_cache(), other = create_cache();
   VkPipeline first = create_compute(source);
   vk_pipeline_cache_trim(dev.mem_cache);
   struct vk_pipeline_cache_object *obj = only_object(source);
   struct test_shader *s =
      container_of(obj, struct test_shader, vk.pipeline.cache_obj);
   obj->data_size = 0;
   s->insert_on_size = vk_pipeline_cache_from_handle(other);
   VkPipeline second = create_compute(other);
   s->insert_on_size = NULL;
   assert(compiles == 1 && only_object(other) != obj);
   assert(obj->lru_link.next && !only_object(other)->lru_link.next);

   vk_common_DestroyPipeline(dev_h, first, NULL);
   vk_common_DestroyPipeline(dev_h, second, NULL);
   vk_common_DestroyPipelineCache(dev_h, source, NULL);
   vk_common_DestroyPipelineCache(dev_h, other, NULL);
   vk_pipeline_cache_trim(dev.mem_cache);
   assert(dev.mem_cache->object_cache->entries == 0 && live_shaders == 0);
}

/* FAIL_ON_PIPELINE_COMPILE_REQUIRED neither compiles nor waits for another
 * thread's compile of the same shaders, and hits once that is done.
 */
static void
test_fail_on_compile_required(bool compute)
{
   const VkPipelineCreateFlags fail_on =
      VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
   struct create_result r = {0};
   void (*create)(VkPipelineCache, const char *, VkPipelineCreateFlags,
                  struct create_result *) =
      compute ? create_compute_pipeline : create_pipeline;

   reset_counters();
   VkPipelineCache cache = create_cache();
   create(cache, "fail-on", fail_on, &r);
   assert(r.result == VK_PIPELINE_COMPILE_REQUIRED);
   assert(r.pipeline == VK_NULL_HANDLE && compiles == 0);

   gate_name = "fail-on";
   release_gate = 0;
   struct thread_arg arg = {
      .compute = compute, .cache = create_cache(), .fs_name = "fail-on",
   };
   thrd_t thread;
   thrd_create(&thread, create_thread, &arg);
   while (!p_atomic_read(&in_gated_compile))
      os_time_sleep(1000);

   /* Would never return if it waited for the gated compile */
   create(cache, "fail-on", fail_on, &r);
   assert(r.result == VK_PIPELINE_COMPILE_REQUIRED && compiles == 1);

   p_atomic_set(&release_gate, 1);
   thrd_join(thread, NULL);
   assert(arg.r.result == VK_SUCCESS);

   create(cache, "fail-on", fail_on, &r);
   assert(r.result == VK_SUCCESS && compiles == 1 && !cache_hit(&r));

   vk_common_DestroyPipeline(dev_h, r.pipeline, NULL);
   vk_common_DestroyPipeline(dev_h, arg.r.pipeline, NULL);
   vk_common_DestroyPipelineCache(dev_h, cache, NULL);
   vk_common_DestroyPipelineCache(dev_h, arg.cache, NULL);
}

/* A failed compile wakes the waiting threads, which get the error too. */
static void
test_compile_failure(bool compute)
{
   enum { N = 4 };
   struct thread_arg args[N];
   thrd_t threads[N];

   reset_counters();
   gate_name = "failure";
   fail_name = "failure";
   wait_for_entered = N;

   for (int i = 0; i < N; i++) {
      args[i] = (struct thread_arg) {
         .compute = compute, .cache = create_cache(), .fs_name = "failure",
      };
      thrd_create(&threads[i], create_thread, &args[i]);
   }
   for (int i = 0; i < N; i++)
      thrd_join(threads[i], NULL);

   assert(compiles == N);
   for (int i = 0; i < N; i++) {
      assert(args[i].r.result == VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(args[i].r.pipeline == VK_NULL_HANDLE);
      vk_common_DestroyPipelineCache(dev_h, args[i].cache, NULL);
   }
}

/* Shaders of destroyed pipelines stay for the next pipeline, within the
 * LRU's byte budget.
 */
static void
test_bounded_lru(void)
{
   char name[32];
   struct create_result r;

   reset_counters();
   for (int i = 0; i < 4 * LRU_SHADERS; i++) {
      VkPipelineCache cache = create_cache();
      snprintf(name, sizeof(name), "lru%d", i);
      create_pipeline(cache, name, 0, &r);
      assert(r.result == VK_SUCCESS);
      vk_common_DestroyPipeline(dev_h, r.pipeline, NULL);
      vk_common_DestroyPipelineCache(dev_h, cache, NULL);

      assert(dev.mem_cache->lru_bytes <= dev.mem_cache->lru_budget);
      assert(live_shaders <= LRU_SHADERS);
   }
   assert(compiles == 4 * LRU_SHADERS);

   /* The newest pipeline's shaders are still there, the oldest are gone */
   VkPipelineCache cache = create_cache();
   create_pipeline(cache, name, 0, &r);
   assert(r.result == VK_SUCCESS && compiles == 4 * LRU_SHADERS);
   vk_common_DestroyPipeline(dev_h, r.pipeline, NULL);

   create_pipeline(cache, "lru0", 0, &r);
   assert(r.result == VK_SUCCESS && compiles == 4 * LRU_SHADERS + 1);
   vk_common_DestroyPipeline(dev_h, r.pipeline, NULL);
   vk_common_DestroyPipelineCache(dev_h, cache, NULL);

   vk_pipeline_cache_trim(dev.mem_cache);
   assert(live_shaders == 0);
   assert(dev.mem_cache->object_cache->entries == 0);
}

int
main(void)
{
   /* An undersized pipeline cache export logs through the instance. */
   static struct vk_instance instance;
   vk_object_base_instance_init(&instance, &instance.base, VK_OBJECT_TYPE_INSTANCE);
   instance.base.client_visible = true;
   list_inithead(&instance.debug_utils.instance_callbacks);
   list_inithead(&instance.debug_utils.callbacks);
   list_inithead(&instance.debug_report.callbacks);
   vk_object_base_instance_init(&instance, &pdev.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev.instance = &instance;
   pdev.dispatch_table.GetPhysicalDeviceProperties =
      get_physical_device_properties;

   vk_object_base_init(NULL, &dev.base, VK_OBJECT_TYPE_DEVICE);
   dev.alloc = *vk_default_allocator();
   dev.physical = &pdev;
   dev.shader_ops = &test_device_shader_ops;
   dev_h = vk_device_to_handle(&dev);

   const struct vk_pipeline_cache_create_info mem_cache_info = {
      .weak_ref = true,
      .lru_bytes = LRU_SHADERS * PAYLOAD_SIZE,
   };
   dev.mem_cache = vk_pipeline_cache_create(&dev, &mem_cache_info, NULL);
   assert(dev.mem_cache != NULL);

   test_single_flight(false);
   test_single_flight(true);
   test_feedback();
   test_retry_feedback();
   test_variable_binary_size();
   test_loaded_compute();
   test_lru_collision();
   test_fail_on_compile_required(false);
   test_fail_on_compile_required(true);
   test_compile_failure(false);
   test_compile_failure(true);
   test_bounded_lru();

   vk_pipeline_cache_destroy(dev.mem_cache, NULL);
   vk_object_base_finish(&dev.base);
   vk_object_base_finish(&pdev.base);
   vk_object_base_finish(&instance.base);
   printf("vk_pipeline_cache_dedup: ok\n");
   return 0;
}
