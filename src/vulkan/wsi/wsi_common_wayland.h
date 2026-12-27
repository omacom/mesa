/* SPDX-License-Identifier: MIT */

#ifndef WSI_COMMON_WAYLAND_H
#define WSI_COMMON_WAYLAND_H

#include "wsi_common.h"
#include "util/u_vector.h"

enum wsi_wl_fmt_flag {
   WSI_WL_FMT_ALPHA = 1 << 0,
   WSI_WL_FMT_OPAQUE = 1 << 1,
};

/* Each VkFormat may have separate opaque and alpha fourccs. An initialized
 * but empty vector means the compositor advertised only implicit modifiers.
 */
struct wsi_wl_format {
   VkFormat vk_format;
   struct u_vector opaque_modifiers;
   struct u_vector alpha_modifiers;
};

static inline struct u_vector *
wsi_wl_format_modifiers(struct wsi_wl_format *format, bool alpha)
{
   struct u_vector *mods = alpha ? &format->alpha_modifiers : &format->opaque_modifiers;
   return mods->data ? mods : NULL;
}

static inline void
wsi_wl_format_finish(struct wsi_wl_format *format)
{
   u_vector_finish(&format->opaque_modifiers);
   u_vector_finish(&format->alpha_modifiers);
}

void
wsi_wl_format_add_modifier(struct wsi_wl_format *format, uint32_t flags,
                           uint64_t modifier);

uint32_t
wsi_wl_drm_format_for_vk_format(struct wsi_device *wsi_device,
                                VkFormat vk_format, bool alpha);

#endif
