/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>
#include "hk_vertex_scratch.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

int
main(void)
{
   /* Geometry raster replay (including the passthrough GS) on a queue
    * without vertex scratch: no scratch. */
   CHECK(hk_vertex_program_lacks_scratch(MESA_SHADER_VERTEX,
                                         MESA_SHADER_GEOMETRY, true));

   /* With vertex scratch on the queue it keeps scratch. */
   CHECK(!hk_vertex_program_lacks_scratch(MESA_SHADER_VERTEX,
                                          MESA_SHADER_GEOMETRY, false));

   /* API vertex and evaluation shaders keep scratch: they have a compute
    * variant to fall back to. */
   CHECK(!hk_vertex_program_lacks_scratch(MESA_SHADER_VERTEX,
                                          MESA_SHADER_VERTEX, true));
   CHECK(!hk_vertex_program_lacks_scratch(MESA_SHADER_VERTEX,
                                          MESA_SHADER_TESS_EVAL, true));

   /* Non-vertex programs are not affected. */
   CHECK(!hk_vertex_program_lacks_scratch(MESA_SHADER_COMPUTE,
                                          MESA_SHADER_GEOMETRY, true));
   CHECK(!hk_vertex_program_lacks_scratch(MESA_SHADER_FRAGMENT,
                                          MESA_SHADER_FRAGMENT, true));

   printf("hk_vertex_scratch: ok\n");
   return 0;
}
