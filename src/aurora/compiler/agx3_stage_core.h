/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * AGX3 staging-register file writers (`ldimm.ep2`, staging/general `clr`).
 *
 * Destination classes: f9=2 GPR (f2), f9=3 uniform (f3), f9=4 TPS spill (f4),
 * f9=5 staging register (f5, kill f13, scoreboard slot f12). Staging writes
 * are asynchronous and signal f12 for consuming writeout instructions.
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "aurora/lib/agx_chip.h"

#ifdef __cplusplus
extern "C" {
#endif

/* copy is 10 bytes, ldimm.ep2 is 10 bytes, clr.ep0 is 4. */
#define AGX3_STAGE_MAX_LENGTH 10u

/* Scalar vertex export producers witnessed in native G17P terrain. FMA
 * allows a uniform in source zero; all other operands are general registers.
 * Indices are 16-bit halves. Live/discard hints belong to general sources. */
bool agx3_stage_vertex_alu(enum agx_isa_encoding enc, bool fma,
                           uint16_t dest, uint8_t slot,
                           const uint16_t src[3], bool uniform0,
                           const bool live[3], const bool discard[3],
                           uint16_t wait_mask, uint8_t out[16], uint8_t *len);

enum agx3_stage_fma_source {
   AGX3_STAGE_FMA_REGISTER,
   AGX3_STAGE_FMA_UNIFORM,
   AGX3_STAGE_FMA_IMMEDIATE,
};

bool agx3_stage_fma(enum agx_isa_encoding enc, uint16_t dest, uint8_t slot,
                    const uint16_t src[3], enum agx3_stage_fma_source source0,
                    const bool live[3], const bool discard[3],
                    uint16_t wait_mask, uint8_t out[16], uint8_t *len);

bool agx3_stage_mul(enum agx_isa_encoding enc, uint16_t dest, uint8_t slot,
                    const uint16_t src[2], enum agx3_stage_fma_source source0,
                    const bool live[2], const bool discard[2],
                    uint16_t wait_mask, uint8_t out[16], uint8_t *len);

struct agx3_stage_float_src {
   enum agx3_stage_fma_source kind;
   uint16_t value;
   bool abs;
   bool neg;
   bool live;
   bool discard;
};

/* Full AGX3B staged f32mul / f32fma into the sampler-staging file (f9=5).
 * Admits 32-bit registers (0..254 even, optional abs/neg/live/discard),
 * 9-bit aligned 32-bit uniforms (0..510 even; neg only on FMA addend), and
 * 8-bit minifloat immediates (0..255, unmodified). Commutes multiplicands to
 * select the shortest valid encoding. AGX3B only; other encodings fail closed. */
bool agx3_stage_mul_full(enum agx_isa_encoding enc, uint16_t dest, uint8_t slot,
                         const struct agx3_stage_float_src src[2],
                         uint16_t wait_mask, uint8_t out[16], uint8_t *len);

bool agx3_stage_fma_full(enum agx_isa_encoding enc, uint16_t dest, uint8_t slot,
                         const struct agx3_stage_float_src src[3],
                         uint16_t wait_mask, uint8_t out[16], uint8_t *len);

bool agx3_stage_mul_full_sat(enum agx_isa_encoding enc, uint16_t dest,
                             uint8_t slot,
                             const struct agx3_stage_float_src src[2],
                             bool saturate, uint16_t wait_mask, uint8_t out[16],
                             uint8_t *len);

bool agx3_stage_fma_full_sat(enum agx_isa_encoding enc, uint16_t dest,
                             uint8_t slot,
                             const struct agx3_stage_float_src src[3],
                             bool saturate, uint16_t wait_mask, uint8_t out[16],
                             uint8_t *len);

/* General-register source liveness is independent of staging liveness.
 * Vertex outputs may export the same GPR more than once; do not kill that
 * source merely because each staging value has a single UVSW consumer. */
bool agx3_stage_copy_source(enum agx_isa_encoding enc, uint16_t dest,
                            uint16_t src, bool src_kill, uint8_t slot,
                            uint16_t wait_mask,
                            uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len);

/* Stage an aligned 32-bit uniform directly into the staging file on AGX3B
 * (4 bytes without waits, 10 bytes with waits), avoiding a GPR materialization
 * copy for uniform vertex outputs and scalar texture publications. */
bool agx3_stage_copy_uniform(enum agx_isa_encoding enc, uint16_t dest,
                             uint16_t uniform_half, uint8_t slot,
                             uint16_t wait_mask,
                             uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len);

/* Stage 32-bit zero (0x00000000) directly into the staging file on AGX3B
 * (`clr.ep0` 4 bytes when dest < 128, slot == 1, !kill, and wait_mask fits
 * g57; `clr.ep1` 10 bytes for dest 0..8190 even, slot 0..6, kill 0..1, and
 * full 6-bit wait_mask 0x00..0x3f). AGX3B only; other encodings fail closed. */
bool agx3_stage_clr(enum agx_isa_encoding enc, uint16_t dest, bool kill,
                    uint8_t slot, uint16_t wait_mask,
                    uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len);

/* AGX3C standalone 32-bit zero publication, no incoming dependencies. */
bool agx3_stage_clr_m5(uint16_t dest, uint8_t slot,
                       uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len);

/* Stage an arbitrary 32-bit immediate directly into the staging file on AGX3B
 * (`ldimm.ep2` 10 bytes for dest 0..8190 even, slot 0..6, kill 0..1, and full
 * 6-bit wait_mask 0x00..0x3f). AGX3B only; other encodings fail closed. */
bool agx3_stage_ldimm(enum agx_isa_encoding enc, uint16_t dest, uint32_t value,
                      bool kill, uint8_t slot, uint16_t wait_mask,
                      uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len);

/* Set staging publication f13 independently of GPR last-use f27. Native
 * G17P DEPTHF producers set f13 on both coverage and depth staging words.
 * This must not force the GPR source dead if another instruction uses it. */
bool agx3_stage_copy_liveness(enum agx_isa_encoding enc, uint16_t dest,
                              uint16_t src, bool stage_kill, bool src_kill,
                              uint8_t slot, uint16_t wait_mask,
                              uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len);

/* staging[dest] <- reg[src] with the operand's last-use bit f13 set. Apple
 * escalates to the ten-byte `copy.ep1` for this; the four-byte compact form
 * cannot carry the bit. */
bool agx3_stage_copy_kill(enum agx_isa_encoding enc, uint16_t dest,
                          uint16_t src, bool kill, uint8_t slot,
                          uint16_t wait_mask,
                          uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len);

/* reg[dest] <- 0. `half` selects the 16-bit form (f10 = 1), which cbits uses;
 * `hint` is the one-bit destination flag f11. */
bool agx3_clr(enum agx_isa_encoding enc, uint16_t dest, bool half, bool hint,
              uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len);

bool agx3_stage_copy(enum agx_isa_encoding enc, uint16_t dest, uint16_t src,
                     uint8_t slot, uint16_t wait_mask,
                     uint8_t out[AGX3_STAGE_MAX_LENGTH], uint8_t *len);

#ifdef __cplusplus
}
#endif
