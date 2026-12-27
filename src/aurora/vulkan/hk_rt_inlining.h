/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include <stdbool.h>
#include <stdint.h>
struct nir_shader;

/* Count instructions in the expanded entrypoint, charging every call site
 * even when callees share an implementation. Saturate before allocating IR. */
bool hk_rt_inlining_fits(struct nir_shader *shader, uint32_t limit);

/* Whether inlining the entrypoint would emit some 64-bit float instruction
 * more than once, i.e. a function that uses doubles is reached from two call
 * sites.  Each such instruction later becomes a soft-float64 routine of
 * hundreds of instructions. */
bool hk_rt_inlining_copies_float64(struct nir_shader *shader);
