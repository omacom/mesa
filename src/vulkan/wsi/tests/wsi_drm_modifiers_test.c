/* SPDX-License-Identifier: MIT */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "drm-uapi/drm_fourcc.h"
#include "vk_alloc.h"
#include "wsi_common_private.h"
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
#include "wsi_common_wayland.h"
#include "util/u_endian.h"
#endif

#define MOD_UNSUPPORTED  0x0600000000000001ull
#define MOD_TILED_COMP   0x0600000000000002ull
#define MOD_TILED        0x0600000000000003ull

struct mock_gpu {
   uint32_t num_modifiers;
   const uint64_t *modifiers;
};

static struct mock_gpu g_mock_gpu;

static void
require(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "FAIL: %s\n", message);
      abort();
   }
}

static VKAPI_ATTR void VKAPI_CALL
mock_get_format_properties2(VkPhysicalDevice physicalDevice,
                            VkFormat format,
                            VkFormatProperties2 *pFormatProperties)
{
   (void)physicalDevice;
   (void)format;
   for (VkBaseOutStructure *s = (VkBaseOutStructure *)pFormatProperties->pNext;
        s != NULL; s = s->pNext) {
      if (s->sType == VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT) {
         VkDrmFormatModifierPropertiesListEXT *list =
            (VkDrmFormatModifierPropertiesListEXT *)s;
         if (!list->pDrmFormatModifierProperties) {
            list->drmFormatModifierCount = g_mock_gpu.num_modifiers;
         } else {
            uint32_t count = list->drmFormatModifierCount;
            if (count > g_mock_gpu.num_modifiers)
               count = g_mock_gpu.num_modifiers;
            for (uint32_t i = 0; i < count; i++) {
               list->pDrmFormatModifierProperties[i] = (VkDrmFormatModifierPropertiesEXT) {
                  .drmFormatModifier = g_mock_gpu.modifiers[i],
                  .drmFormatModifierPlaneCount = 1,
                  .drmFormatModifierTilingFeatures = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT,
               };
            }
            list->drmFormatModifierCount = count;
         }
      }
   }
}

static VKAPI_ATTR VkResult VKAPI_CALL
mock_get_image_format_properties2(VkPhysicalDevice physicalDevice,
                                  const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
                                  VkImageFormatProperties2 *pImageFormatProperties)
{
   (void)physicalDevice;
   (void)pImageFormatInfo;
   pImageFormatProperties->imageFormatProperties = (VkImageFormatProperties) {
      .maxExtent = { 8192, 8192, 1 },
      .maxMipLevels = 1,
      .maxArrayLayers = 1,
      .sampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxResourceSize = 1ull << 30,
   };
   return VK_SUCCESS;
}

static void
configure_native_swapchain(const uint64_t *gpu_mods, uint32_t num_gpu_mods,
                           const struct wsi_drm_image_params *params,
                           struct wsi_swapchain *chain_out,
                           struct wsi_device *wsi_out)
{
   g_mock_gpu.modifiers = gpu_mods;
   g_mock_gpu.num_modifiers = num_gpu_mods;

   *wsi_out = (struct wsi_device) {
      .supports_modifiers = true,
      .GetPhysicalDeviceFormatProperties2 = mock_get_format_properties2,
      .GetPhysicalDeviceImageFormatProperties2 = mock_get_image_format_properties2,
   };

   *chain_out = (struct wsi_swapchain) {
      .wsi = wsi_out,
      .alloc = *vk_default_allocator(),
      .blit.type = WSI_SWAPCHAIN_NO_BLIT,
   };

   VkSwapchainCreateInfoKHR create_info = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .imageFormat = VK_FORMAT_B8G8R8A8_UNORM,
      .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      .imageExtent = { 2560, 1600 },
      .imageArrayLayers = 1,
      .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };

   VkResult result = wsi_drm_configure_image(chain_out, &create_info,
                                             params, &chain_out->image_info);
   require(result == VK_SUCCESS, "wsi_drm_configure_image failed");
}

static bool
feedback_triggers_suboptimal(const struct wsi_image_info *info,
                             const struct wsi_drm_image_params *feedback_params)
{
   uint32_t num_candidates = 0;
   const uint64_t *candidates = NULL;
   if (!wsi_drm_select_modifier_list(feedback_params, info,
                                     &num_candidates, &candidates))
      return false;

   return !wsi_drm_supported_modifiers_match(
      info, num_candidates, candidates,
      info->drm_mod_list.drmFormatModifierCount,
      info->drm_mod_list.pDrmFormatModifiers);
}

static void
test_xwayland_importable_modifiers(void)
{
   const uint64_t window[] = { MOD_UNSUPPORTED, MOD_TILED_COMP, MOD_TILED };
   const uint64_t screen[] = { MOD_TILED, MOD_TILED_COMP, DRM_FORMAT_MOD_LINEAR };
   const uint64_t gpu[] = { MOD_UNSUPPORTED, MOD_TILED, MOD_TILED_COMP,
                            DRM_FORMAT_MOD_LINEAR };
   const uint64_t *lists[] = { window, screen };
   uint32_t counts[] = { ARRAY_SIZE(window), ARRAY_SIZE(screen) };
   const struct wsi_drm_image_params params = {
      .base.image_type = WSI_IMAGE_TYPE_DRM,
      .same_gpu = true,
      .num_modifier_lists = 2,
      .num_modifiers = counts,
      .modifiers = lists,
      .linear_scanout_fallback = true,
      .xwayland = true,
   };
   struct wsi_swapchain chain;
   struct wsi_device wsi;
   const VkImageDrmFormatModifierListCreateInfoEXT *list =
      &chain.image_info.drm_mod_list;

   configure_native_swapchain(gpu, ARRAY_SIZE(gpu), &params, &chain, &wsi);
   require(list->drmFormatModifierCount == 2 &&
           list->pDrmFormatModifiers[0] == MOD_TILED_COMP &&
           list->pDrmFormatModifiers[1] == MOD_TILED,
           "keep the window order among importable modifiers");
   wsi_destroy_image_info(&chain, &chain.image_info);

   counts[0] = 1;
   configure_native_swapchain(gpu, ARRAY_SIZE(gpu), &params, &chain, &wsi);
   require(list->drmFormatModifierCount == 1 &&
           list->pDrmFormatModifiers[0] == DRM_FORMAT_MOD_LINEAR,
           "prefer screen LINEAR for a scanout-only window layout");
   wsi_destroy_image_info(&chain, &chain.image_info);

   configure_native_swapchain(gpu, 3, &params, &chain, &wsi);
   require(list->drmFormatModifierCount == 2 &&
           list->pDrmFormatModifiers[0] == MOD_TILED &&
           list->pDrmFormatModifiers[1] == MOD_TILED_COMP,
           "try screen layouts when the device cannot use LINEAR");
   wsi_destroy_image_info(&chain, &chain.image_info);

   configure_native_swapchain(gpu, 1, &params, &chain, &wsi);
   require(list->drmFormatModifierCount == 1 &&
           list->pDrmFormatModifiers[0] == MOD_UNSUPPORTED,
           "keep the window layout when no screen layout is usable");
   wsi_destroy_image_info(&chain, &chain.image_info);
}

static void
test_scanout_fallback_lifecycle(void)
{
   const uint64_t gpu_mods[] = { MOD_TILED_COMP, MOD_TILED, DRM_FORMAT_MOD_LINEAR };
   const uint64_t scanout_mods[] = { MOD_UNSUPPORTED };
   const uint64_t main_mods[] = { MOD_TILED_COMP, MOD_TILED, DRM_FORMAT_MOD_LINEAR };

   const uint32_t win_counts[] = { ARRAY_SIZE(main_mods) };
   const uint64_t *win_lists[] = { main_mods };
   const struct wsi_drm_image_params windowed_params = {
      .base.image_type = WSI_IMAGE_TYPE_DRM,
      .same_gpu = true,
      .num_modifier_lists = 1,
      .num_modifiers = win_counts,
      .modifiers = win_lists,
      .linear_scanout_fallback = false,
   };

   const uint32_t fs_counts[] = { ARRAY_SIZE(scanout_mods), ARRAY_SIZE(main_mods) };
   const uint64_t *fs_lists[] = { scanout_mods, main_mods };
   const struct wsi_drm_image_params fullscreen_params = {
      .base.image_type = WSI_IMAGE_TYPE_DRM,
      .same_gpu = true,
      .num_modifier_lists = 2,
      .num_modifiers = fs_counts,
      .modifiers = fs_lists,
      .linear_scanout_fallback = true,
   };

   struct wsi_swapchain chain;
   struct wsi_device wsi;

   /* Start windowed: gets all supported main-tranche modifiers. */
   configure_native_swapchain(gpu_mods, ARRAY_SIZE(gpu_mods),
                              &windowed_params, &chain, &wsi);
   require(chain.image_info.drm_mod_list.drmFormatModifierCount == 3,
           "windowed swapchain should keep all 3 supported modifiers");
   require(!feedback_triggers_suboptimal(&chain.image_info, &windowed_params),
           "steady-state windowed feedback must not trigger suboptimal");

   /* Enter fullscreen: unsupported scanout tranche + LINEAR in main tranche
    * must trigger suboptimal so the swapchain reallocates to LINEAR. */
   require(feedback_triggers_suboptimal(&chain.image_info, &fullscreen_params),
           "entering fullscreen must trigger suboptimal for LINEAR scanout fallback");
   wsi_destroy_image_info(&chain, &chain.image_info);

   /* Reallocate fullscreen: must select only DRM_FORMAT_MOD_LINEAR. */
   configure_native_swapchain(gpu_mods, ARRAY_SIZE(gpu_mods),
                              &fullscreen_params, &chain, &wsi);
   require(chain.image_info.drm_mod_list.drmFormatModifierCount == 1 &&
           chain.image_info.drm_mod_list.pDrmFormatModifiers[0] == DRM_FORMAT_MOD_LINEAR,
           "fullscreen swapchain must fall back to DRM_FORMAT_MOD_LINEAR");

   /* Steady-state fullscreen feedback must NOT cause a suboptimal loop. */
   require(!feedback_triggers_suboptimal(&chain.image_info, &fullscreen_params),
           "steady-state fullscreen feedback must not loop suboptimal");

   /* Leave fullscreen: must trigger suboptimal to return to tiled/compressed. */
   require(feedback_triggers_suboptimal(&chain.image_info, &windowed_params),
           "leaving fullscreen must trigger suboptimal to restore main-tranche modifiers");
   wsi_destroy_image_info(&chain, &chain.image_info);
}

static void
test_supported_scanout_modifier_unaffected(void)
{
   const uint64_t gpu_mods[] = {
      MOD_UNSUPPORTED, MOD_TILED_COMP, MOD_TILED, DRM_FORMAT_MOD_LINEAR,
   };
   const uint64_t scanout_mods[] = { MOD_UNSUPPORTED };
   const uint64_t main_mods[] = { MOD_TILED_COMP, MOD_TILED, DRM_FORMAT_MOD_LINEAR };

   const uint32_t fs_counts[] = { ARRAY_SIZE(scanout_mods), ARRAY_SIZE(main_mods) };
   const uint64_t *fs_lists[] = { scanout_mods, main_mods };
   const struct wsi_drm_image_params fullscreen_params = {
      .base.image_type = WSI_IMAGE_TYPE_DRM,
      .same_gpu = true,
      .num_modifier_lists = 2,
      .num_modifiers = fs_counts,
      .modifiers = fs_lists,
      .linear_scanout_fallback = true,
   };

   struct wsi_swapchain chain;
   struct wsi_device wsi;
   configure_native_swapchain(gpu_mods, ARRAY_SIZE(gpu_mods),
                              &fullscreen_params, &chain, &wsi);
   require(chain.image_info.drm_mod_list.drmFormatModifierCount == 1 &&
           chain.image_info.drm_mod_list.pDrmFormatModifiers[0] == MOD_UNSUPPORTED,
           "supported scanout modifier must be preferred over LINEAR fallback");
   require(!feedback_triggers_suboptimal(&chain.image_info, &fullscreen_params),
           "steady-state supported scanout tranche must not trigger suboptimal");
   wsi_destroy_image_info(&chain, &chain.image_info);
}

static void
test_non_scanout_tranche_does_not_force_linear(void)
{
   const uint64_t gpu_mods[] = { MOD_TILED_COMP, MOD_TILED, DRM_FORMAT_MOD_LINEAR };
   const uint64_t list0[] = { MOD_UNSUPPORTED };
   const uint64_t list1[] = { MOD_TILED_COMP, MOD_TILED, DRM_FORMAT_MOD_LINEAR };

   const uint32_t counts[] = { ARRAY_SIZE(list0), ARRAY_SIZE(list1) };
   const uint64_t *lists[] = { list0, list1 };
   const struct wsi_drm_image_params params = {
      .base.image_type = WSI_IMAGE_TYPE_DRM,
      .same_gpu = true,
      .num_modifier_lists = 2,
      .num_modifiers = counts,
      .modifiers = lists,
      .linear_scanout_fallback = false,
   };

   struct wsi_swapchain chain;
   struct wsi_device wsi;
   configure_native_swapchain(gpu_mods, ARRAY_SIZE(gpu_mods),
                              &params, &chain, &wsi);
   require(chain.image_info.drm_mod_list.drmFormatModifierCount == 3,
           "non-scanout unsupported list 0 must fall through to full list 1");
   require(!feedback_triggers_suboptimal(&chain.image_info, &params),
           "non-scanout fallthrough must match without suboptimal");
   wsi_destroy_image_info(&chain, &chain.image_info);
}

static void
test_linear_unavailable_falls_through(void)
{
   const uint64_t gpu_with_linear[] = { MOD_TILED_COMP, MOD_TILED, DRM_FORMAT_MOD_LINEAR };
   const uint64_t gpu_no_linear[] = { MOD_TILED_COMP, MOD_TILED };
   const uint64_t scanout_mods[] = { MOD_UNSUPPORTED };
   const uint64_t main_no_linear[] = { MOD_TILED_COMP, MOD_TILED };
   const uint64_t main_with_linear[] = { MOD_TILED_COMP, MOD_TILED, DRM_FORMAT_MOD_LINEAR };

   /* Case A: later tranches omit LINEAR -> fall through to tiled modifiers. */
   const uint32_t counts_a[] = { ARRAY_SIZE(scanout_mods), ARRAY_SIZE(main_no_linear) };
   const uint64_t *lists_a[] = { scanout_mods, main_no_linear };
   const struct wsi_drm_image_params params_a = {
      .base.image_type = WSI_IMAGE_TYPE_DRM,
      .same_gpu = true,
      .num_modifier_lists = 2,
      .num_modifiers = counts_a,
      .modifiers = lists_a,
      .linear_scanout_fallback = true,
   };

   struct wsi_swapchain chain;
   struct wsi_device wsi;
   configure_native_swapchain(gpu_with_linear, ARRAY_SIZE(gpu_with_linear),
                              &params_a, &chain, &wsi);
   require(chain.image_info.drm_mod_list.drmFormatModifierCount == 2 &&
           chain.image_info.drm_mod_list.pDrmFormatModifiers[0] == MOD_TILED_COMP &&
           chain.image_info.drm_mod_list.pDrmFormatModifiers[1] == MOD_TILED,
           "missing LINEAR in later tranches must fall through to tiled modifiers");
   require(!feedback_triggers_suboptimal(&chain.image_info, &params_a),
           "missing LINEAR fallthrough must not trigger suboptimal");
   wsi_destroy_image_info(&chain, &chain.image_info);

   /* Case B: device does not support LINEAR -> fall through to tiled modifiers. */
   const uint32_t counts_b[] = { ARRAY_SIZE(scanout_mods), ARRAY_SIZE(main_with_linear) };
   const uint64_t *lists_b[] = { scanout_mods, main_with_linear };
   const struct wsi_drm_image_params params_b = {
      .base.image_type = WSI_IMAGE_TYPE_DRM,
      .same_gpu = true,
      .num_modifier_lists = 2,
      .num_modifiers = counts_b,
      .modifiers = lists_b,
      .linear_scanout_fallback = true,
   };

   configure_native_swapchain(gpu_no_linear, ARRAY_SIZE(gpu_no_linear),
                              &params_b, &chain, &wsi);
   require(chain.image_info.drm_mod_list.drmFormatModifierCount == 2 &&
           chain.image_info.drm_mod_list.pDrmFormatModifiers[0] == MOD_TILED_COMP &&
           chain.image_info.drm_mod_list.pDrmFormatModifiers[1] == MOD_TILED,
           "device lacking LINEAR must fall through to tiled modifiers");
   require(!feedback_triggers_suboptimal(&chain.image_info, &params_b),
           "device lacking LINEAR fallthrough must not trigger suboptimal");
   wsi_destroy_image_info(&chain, &chain.image_info);
}

static void
test_linear_in_third_list_and_mixed_scanout(void)
{
   const uint64_t gpu_mods[] = { MOD_TILED_COMP, DRM_FORMAT_MOD_LINEAR };
   const uint64_t scanout_mods[] = { MOD_UNSUPPORTED };
   const uint64_t main_no_linear[] = { MOD_TILED_COMP };
   const uint64_t display_mods[] = { MOD_TILED_COMP, DRM_FORMAT_MOD_LINEAR };

   /* LINEAR appears only in list 2 (display format list fallback). */
   const uint32_t counts[] = {
      ARRAY_SIZE(scanout_mods),
      ARRAY_SIZE(main_no_linear),
      ARRAY_SIZE(display_mods),
   };
   const uint64_t *lists[] = { scanout_mods, main_no_linear, display_mods };
   const struct wsi_drm_image_params params = {
      .base.image_type = WSI_IMAGE_TYPE_DRM,
      .same_gpu = true,
      .num_modifier_lists = 3,
      .num_modifiers = counts,
      .modifiers = lists,
      .linear_scanout_fallback = true,
   };

   struct wsi_swapchain chain;
   struct wsi_device wsi;
   configure_native_swapchain(gpu_mods, ARRAY_SIZE(gpu_mods),
                              &params, &chain, &wsi);
   require(chain.image_info.drm_mod_list.drmFormatModifierCount == 1 &&
           chain.image_info.drm_mod_list.pDrmFormatModifiers[0] == DRM_FORMAT_MOD_LINEAR,
           "LINEAR in list 2 (display fallback) must satisfy scanout fallback");
   require(!feedback_triggers_suboptimal(&chain.image_info, &params),
           "LINEAR in list 2 must not trigger suboptimal");
   wsi_destroy_image_info(&chain, &chain.image_info);

   /* Mixed scanout tranche (unsupported + LINEAR directly in list 0). */
   const uint64_t mixed_scanout[] = { MOD_UNSUPPORTED, DRM_FORMAT_MOD_LINEAR };
   const uint32_t mixed_counts[] = { ARRAY_SIZE(mixed_scanout), ARRAY_SIZE(display_mods) };
   const uint64_t *mixed_lists[] = { mixed_scanout, display_mods };
   const struct wsi_drm_image_params mixed_params = {
      .base.image_type = WSI_IMAGE_TYPE_DRM,
      .same_gpu = true,
      .num_modifier_lists = 2,
      .num_modifiers = mixed_counts,
      .modifiers = mixed_lists,
      .linear_scanout_fallback = true,
   };

   configure_native_swapchain(gpu_mods, ARRAY_SIZE(gpu_mods),
                              &mixed_params, &chain, &wsi);
   require(chain.image_info.drm_mod_list.drmFormatModifierCount == 1 &&
           chain.image_info.drm_mod_list.pDrmFormatModifiers[0] == DRM_FORMAT_MOD_LINEAR,
           "mixed scanout tranche must pick supported LINEAR from list 0");
   require(!feedback_triggers_suboptimal(&chain.image_info, &mixed_params),
           "mixed scanout tranche must not trigger suboptimal");
   wsi_destroy_image_info(&chain, &chain.image_info);
}

#ifdef VK_USE_PLATFORM_WAYLAND_KHR
static void
test_wayland_fourcc_modifiers(void)
{
   struct wsi_device wsi = {0};
   const struct {
      VkFormat format;
      uint32_t opaque, alpha;
   } cases[] = {
      { VK_FORMAT_B8G8R8A8_SRGB, DRM_FORMAT_XRGB8888, DRM_FORMAT_ARGB8888 },
#if UTIL_ARCH_LITTLE_ENDIAN
      { VK_FORMAT_A2R10G10B10_UNORM_PACK32, DRM_FORMAT_XRGB2101010, DRM_FORMAT_ARGB2101010 },
      { VK_FORMAT_A2B10G10R10_UNORM_PACK32, DRM_FORMAT_XBGR2101010, DRM_FORMAT_ABGR2101010 },
      { VK_FORMAT_R16G16B16A16_SFLOAT, DRM_FORMAT_XBGR16161616F, DRM_FORMAT_ABGR16161616F },
#endif
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct wsi_wl_format f = { .vk_format = cases[i].format };
      wsi_wl_format_add_modifier(&f, WSI_WL_FMT_ALPHA, MOD_TILED);
      require(!wsi_wl_format_modifiers(&f, false),
              "alpha-only tranche must be skipped for opaque swapchains");
      wsi_wl_format_add_modifier(&f, WSI_WL_FMT_OPAQUE, DRM_FORMAT_MOD_INVALID);
      struct u_vector *opaque = wsi_wl_format_modifiers(&f, false);
      require(opaque && !u_vector_length(opaque),
              "implicit fourcc must not inherit explicit modifiers");
      wsi_wl_format_add_modifier(&f, WSI_WL_FMT_OPAQUE, DRM_FORMAT_MOD_LINEAR);
      wsi_wl_format_add_modifier(&f, WSI_WL_FMT_ALPHA, MOD_TILED);
      struct u_vector *alpha = wsi_wl_format_modifiers(&f, true);
      require(wsi_wl_drm_format_for_vk_format(&wsi, f.vk_format, false) == cases[i].opaque &&
              u_vector_length(opaque) == 1 &&
              *(uint64_t *)u_vector_tail(opaque) == DRM_FORMAT_MOD_LINEAR,
              "opaque fourcc must use only its linear modifier");
      require(wsi_wl_drm_format_for_vk_format(&wsi, f.vk_format, true) == cases[i].alpha &&
              alpha && u_vector_length(alpha) == 1 &&
              *(uint64_t *)u_vector_tail(alpha) == MOD_TILED,
              "alpha fourcc must use only its deduplicated tiled modifier");
      wsi_wl_format_finish(&f);
   }

   struct wsi_wl_format rgb = { .vk_format = VK_FORMAT_R8G8B8_UNORM };
   wsi_wl_format_add_modifier(&rgb, WSI_WL_FMT_ALPHA | WSI_WL_FMT_OPAQUE, MOD_TILED);
   require(u_vector_length(wsi_wl_format_modifiers(&rgb, true)) == 1 &&
           u_vector_length(wsi_wl_format_modifiers(&rgb, false)) == 1,
           "RGB without alpha shares one fourcc across both modes");
   wsi_wl_format_finish(&rgb);
}
#endif

int
main(void)
{
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
   test_wayland_fourcc_modifiers();
#endif
   test_scanout_fallback_lifecycle();
   test_supported_scanout_modifier_unaffected();
   test_non_scanout_tranche_does_not_force_linear();
   test_linear_unavailable_falls_through();
   test_linear_in_third_list_and_mixed_scanout();
   test_xwayland_importable_modifiers();
   return 0;
}
