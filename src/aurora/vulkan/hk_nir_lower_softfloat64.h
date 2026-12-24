/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>

struct hk_device;
struct nir_instr;
struct nir_shader;

/* Whether the instruction is 64-bit float math that this file lowers to
 * software. */
bool hk_nir_instr_uses_float64(const struct nir_instr *instr);
bool hk_nir_uses_float64(const struct nir_shader *nir);
bool hk_nir_lower_fp64_subgroups(struct nir_shader *nir);
struct nir_shader *hk_create_softfloat64_shader(void);
bool hk_nir_lower_softfloat64_with_lib(struct nir_shader *nir,
                                       const struct nir_shader *softfp64);
bool hk_nir_lower_softfloat64(struct hk_device *dev, struct nir_shader *nir);
