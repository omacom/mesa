/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Creating a compute pipeline must return for a loop with an Unroll hint whose
 * body ends in its only exit, the do-while form a SPIR-V translator emits:
 *
 *    loop Unroll { acc ^= src[gid + k] << (k & 15); k++; if (k == N) break; }
 *
 * nir_opt_loop peels such a loop one iteration per round of
 * hk_preprocess_nir_internal's optimization loop while its exit condition
 * folds. The peel that takes the exit leaves the rest of the loop under an if
 * that folds the other way, with its counter already past N. Unless something
 * removes that dead branch before the next round, the next round peels it
 * again, and so on until the counter wraps: pipeline creation never returned.
 * hk_preprocess_nir_internal runs nir_opt_dead_cf in that loop for this.
 *
 * The shader is hk_vulkan_unroll_peel.spvasm, with N as specialization
 * constant 0. The test creates the pipeline for several N and fails if any
 * creation takes longer than TIMEOUT_S seconds. Nothing is submitted.
 *
 * Usage: hk-vulkan-unroll-peel   Exit status 0 = pass.
 */
#define _POSIX_C_SOURCE 200809L
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_unroll_peel_shaders.h"

#define CHECK(call)                                                            \
  do {                                                                         \
    VkResult r = (call);                                                       \
    if (r != VK_SUCCESS) {                                                     \
      fprintf(stderr, "%s: %d\n", #call, r);                                   \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

#define TIMEOUT_S 20

static void timed_out(int sig) {
  static const char msg[] =
      "hk-vulkan-unroll-peel: vkCreateComputePipelines did not return\n";
  (void)sig;
  (void)!write(STDERR_FILENO, msg, sizeof(msg) - 1);
  _exit(1);
}

int main(void) {
  const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk-vulkan-unroll-peel",
      .apiVersion = VK_API_VERSION_1_1,
  };
  const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
  };
  VkInstance instance;
  CHECK(vkCreateInstance(&ici, NULL, &instance));

  uint32_t count = 1;
  VkPhysicalDevice pdev;
  VkResult r = vkEnumeratePhysicalDevices(instance, &count, &pdev);
  if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0) {
    fprintf(stderr, "no Vulkan device\n");
    return 2;
  }

  const float priority = 1.0f;
  const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &priority,
  };
  const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
  };
  VkDevice dev;
  CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));

  const VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(unroll_peel_comp),
      .pCode = unroll_peel_comp,
  };
  VkShaderModule module;
  CHECK(vkCreateShaderModule(dev, &smci, NULL, &module));

  const VkDescriptorSetLayoutBinding bindings[2] = {
      {.binding = 0,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 1,
       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
  };
  const VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2,
      .pBindings = bindings,
  };
  VkDescriptorSetLayout set_layout;
  CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &set_layout));
  const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
  };
  VkPipelineLayout layout;
  CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &layout));

  /* The exit is taken by the first peel, by one of the first few, and by the
   * 120th, the count of the kernel that found the hang. */
  static const uint32_t trip_counts[] = {1, 2, 3, 8, 120};
  signal(SIGALRM, timed_out);
  for (unsigned i = 0; i < sizeof(trip_counts) / sizeof(trip_counts[0]); i++) {
    const VkSpecializationMapEntry entry = {
        .constantID = 0,
        .offset = 0,
        .size = sizeof(uint32_t),
    };
    const VkSpecializationInfo spec = {
        .mapEntryCount = 1,
        .pMapEntries = &entry,
        .dataSize = sizeof(uint32_t),
        .pData = &trip_counts[i],
    };
    const VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage =
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = module,
                .pName = "main",
                .pSpecializationInfo = &spec,
            },
        .layout = layout,
    };
    printf("N = %u: ", trip_counts[i]);
    fflush(stdout);
    VkPipeline pipeline;
    alarm(TIMEOUT_S);
    CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL,
                                   &pipeline));
    alarm(0);
    printf("created\n");
    vkDestroyPipeline(dev, pipeline, NULL);
  }

  vkDestroyPipelineLayout(dev, layout, NULL);
  vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
  vkDestroyShaderModule(dev, module, NULL);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(instance, NULL);
  printf("pass\n");
  return 0;
}
