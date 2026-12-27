/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_NIR_LOWER_SAMPLER_MINMAX_H
#define HK_NIR_LOWER_SAMPLER_MINMAX_H

#include <stdbool.h>
#include <stdint.h>

#include "aurora/lib/agx_chip.h"
#include "compiler/nir/nir.h"

struct vk_descriptor_set_layout;

static inline bool
hk_chip_has_native_sampler_minmax(enum agx_chip chip)
{
   return agx_chip_sampler_generation(chip) == AGX_SAMPLER_GENERATION_GEN5;
}

bool hk_nir_tex_is_minmax_op(const nir_tex_instr *tex);
bool hk_nir_has_minmax_candidates(const nir_shader *nir);
uint16_t hk_nir_minmax_candidate_set_mask(const nir_shader *nir);
bool hk_nir_mark_weighted_average_samplers(
   nir_shader *nir, uint32_t set_layout_count,
   struct vk_descriptor_set_layout *const *set_layouts);
bool hk_nir_clear_minmax_flags(nir_shader *nir);
bool hk_nir_lower_sampler_minmax(nir_shader *nir, enum agx_chip chip,
                                 bool border_active);

#endif
