/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "agx_compiler.h"

/* Compiler policy for a finite set of Cyberpunk 2077 SPIR-V modules.
 * Zero selects the ordinary path. Never use a debug name to select policy.
 */
enum agx_profile_kind {
   AGX_PROFILE_DEFAULT,
   AGX_PROFILE_VERTEX,
   AGX_PROFILE_FRAGMENT,
   AGX_PROFILE_FACES,
   AGX_PROFILE_TRANSPARENT,
   AGX_PROFILE_LIGHT,
   AGX_PROFILE_FOG,
   AGX_PROFILE_RAY3,
   AGX_PROFILE_RAY4,
   AGX_PROFILE_SHADOW,
};

enum agx_profile_remat {
   AGX_REMAT_NONE,
   AGX_REMAT_OPAQUE,
   AGX_REMAT_COMPOSITE,
   AGX_REMAT_LIGHTS_A,
   AGX_REMAT_LIGHTS_B,
   AGX_REMAT_LIGHTS_C,
   AGX_REMAT_RAY3,
   AGX_REMAT_RAY4,
};

struct agx_shader_profile {
   enum agx_profile_kind kind;
   enum agx_profile_remat remat;
   /* Range expressions and 16-byte sectors of a 128-byte light record. */
   uint8_t ranges, sectors;
   /* Scheduling weights in issue slots, and the weight of the critical path. */
   uint8_t special, simple, priority;
   uint8_t pair_limit, sample_fill;
   bool pairs_only;
   bool volume_shadow, skin_shadow;
   bool keep_order, guard_descriptor;
   bool keep_light_phi;
};

const struct agx_shader_profile *agx_shader_profile(const nir_shader *nir);

static inline bool
agx_profile_ray(const nir_shader *nir)
{
   enum agx_profile_kind k = agx_shader_profile(nir)->kind;
   return k == AGX_PROFILE_RAY3 || k == AGX_PROFILE_RAY4;
}

/* Nested unrolling is irreversible once indirects are lowered. Keep
 * the compact loop when even a successful trial would consume more
 * than half of the register file, as for wide compute unrolling.
 */
#define AGX_RAY_TARGET_HALVES 104

static inline bool
agx_ray_unroll_fits(const struct agx_device_key *dev)
{
   return agx_register_file_halves(dev) / 2 >= AGX_RAY_TARGET_HALVES;
}

bool agx_pair_fog_loads(nir_shader *nir);
void agx_opt_profile_nir(nir_shader *nir);
void agx_schedule_profile(agx_context *ctx,
                          const struct agx_shader_profile *profile);
bool agx_remat_profile(agx_context *ctx, enum agx_profile_remat group);
bool agx_interleave_ray_checks(agx_block *block, agx_instr *first);
bool agx_fill_ray_step(agx_context *ctx, unsigned rays);
