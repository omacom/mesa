/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include "compiler/shader_enums.h"

/* A vertex-stage program compiled for API stage api_stage. API vertex and
 * evaluation shaders that need scratch on a render queue without vertex
 * scratch run on the compute engine instead. A geometry shader's raster
 * replay is itself that vertex program and has no such route, so on such a
 * queue it must be compiled without scratch: it either fits in registers or
 * is refused at compile time. Giving it scratch (as a forced spill would)
 * only gets it refused later, at upload.
 */
static inline bool
hk_vertex_program_lacks_scratch(mesa_shader_stage nir_stage,
                                mesa_shader_stage api_stage,
                                bool queue_lacks_vertex_scratch)
{
   return queue_lacks_vertex_scratch && nir_stage == MESA_SHADER_VERTEX &&
          api_stage != MESA_SHADER_VERTEX &&
          api_stage != MESA_SHADER_TESS_EVAL;
}
