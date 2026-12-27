/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_NIR_LOWER_IMAGE_VIEW_MIN_LOD_H
#define HK_NIR_LOWER_IMAGE_VIEW_MIN_LOD_H

#include <stdint.h>
#include "compiler/nir/nir.h"

/* Per-(dimension, sampled-type) classes for scoped VK_EXT_image_view_min_lod
 * emulation. Each bit corresponds to one (dim, type) pair that Vulkan allows
 * to match between a VkImageView and a SPIR-V OpTypeImage, so creating a 2D
 * float image view with minLod > baseMipLevel only lowers 2D float texture
 * ops instead of every cube, 3D, array, integer, or shadow op on the device. */
enum hk_min_lod_dim {
   HK_MIN_LOD_DIM_1D = 0,
   HK_MIN_LOD_DIM_1D_ARRAY,
   HK_MIN_LOD_DIM_2D,
   HK_MIN_LOD_DIM_2D_ARRAY,
   HK_MIN_LOD_DIM_3D,
   HK_MIN_LOD_DIM_CUBE,
   HK_MIN_LOD_DIM_CUBE_ARRAY,
   HK_MIN_LOD_DIM_MS,
   HK_MIN_LOD_DIM_COUNT,
};

enum hk_min_lod_type {
   HK_MIN_LOD_TYPE_FLOAT = 0,
   HK_MIN_LOD_TYPE_INT,
   HK_MIN_LOD_TYPE_SHADOW,
   HK_MIN_LOD_TYPE_COUNT,
};

#define HK_MIN_LOD_CLASS_BIT(dim, type) \
   (1u << ((unsigned)(dim) * HK_MIN_LOD_TYPE_COUNT + (unsigned)(type)))

#define HK_MIN_LOD_ALL_MASK \
   ((1u << (HK_MIN_LOD_DIM_COUNT * HK_MIN_LOD_TYPE_COUNT)) - 1u)

uint32_t hk_nir_tex_min_lod_class_mask(const nir_tex_instr *tex);
uint32_t hk_nir_min_lod_candidate_mask(const nir_shader *nir);
bool hk_nir_needs_image_view_min_lod(const nir_shader *nir);
bool hk_nir_lower_image_view_min_lod_masked(nir_shader *nir,
                                            uint32_t class_mask);
bool hk_nir_lower_image_view_min_lod(nir_shader *nir);
bool hk_nir_lower_image_view_min_lod_post_desc_masked(
   nir_shader *nir, unsigned descriptor_generation, uint32_t class_mask);
bool hk_nir_lower_image_view_min_lod_post_desc(nir_shader *nir,
                                               unsigned descriptor_generation);

struct hk_sampler_bias_lookup;

bool hk_nir_tex_needs_lod_bias(const nir_tex_instr *tex);
bool hk_nir_has_lod_bias_ops(const nir_shader *nir);
uint8_t hk_nir_g17p_lod_bias_trigger_mask(
   const nir_shader *nir, const struct hk_sampler_bias_lookup *lookup);
bool hk_nir_lower_lod_bias_post_desc(nir_shader *nir,
                                     unsigned descriptor_generation);
bool hk_nir_lower_g17p_sampler_bias_post_desc(nir_shader *nir,
                                              unsigned descriptor_generation,
                                              bool gen10_alt_border);
bool hk_nir_clear_combined_bias_flags(nir_shader *nir);

#endif
