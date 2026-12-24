/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Conservative overestimate rasterization applies only to triangle mesh
 * shaders. On M5, point and line mesh shaders also compile
 * HK_MESH_VARIANT_SW for PerVertexKHR fragment inputs; binding one with
 * overestimate set must not select the triangle-only conservative geometry
 * shader.
 */

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../hk_cmd_draw.c"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct mesh_fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_buffer cmd;
   struct hk_api_shader *mesh;
   struct hk_api_shader *fs;
};

static void
fixture_init(struct mesh_fixture *f, enum mesa_prim prim)
{
   memset(f, 0, sizeof(*f));
   f->mesh = calloc(1, sizeof(struct hk_api_shader) +
                          HK_MESH_VARIANTS * sizeof(struct hk_shader));
   f->fs = calloc(1, sizeof(struct hk_api_shader) + sizeof(struct hk_shader));
   CHECK(f->mesh && f->fs);

   f->pdev.dev.chip = AGX_CHIP_G17G;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.dev.chip = AGX_CHIP_G17G;
   f->cmd.vk.base.device = &f->dev.vk;

   struct vk_dynamic_graphics_state *dyn = &f->cmd.vk.dynamic_graphics_state;
   dyn->rs.conservative_mode =
      VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
   dyn->rs.polygon_mode = VK_POLYGON_MODE_FILL;

   f->mesh->vk.stage = MESA_SHADER_MESH;
   hk_sw_mesh_variant(f->mesh)->compiled = true;
   hk_sw_mesh_variant(f->mesh)->info.mesh.prim = prim;
   f->fs->vk.stage = MESA_SHADER_FRAGMENT;
   f->cmd.state.gfx.shaders[MESA_SHADER_MESH] = f->mesh;
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = f->fs;
}

static void
fixture_fini(struct mesh_fixture *f)
{
   free(f->fs);
   free(f->mesh);
}

static void
test_overestimate_needs_triangles(void)
{
   static const enum mesa_prim prims[] = {
      MESA_PRIM_POINTS,
      MESA_PRIM_LINES,
      MESA_PRIM_TRIANGLES,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(prims); ++i) {
      struct mesh_fixture f;
      fixture_init(&f, prims[i]);

      const bool triangles = prims[i] == MESA_PRIM_TRIANGLES;
      CHECK(hk_conservative_rast_mesh_active(&f.cmd) == triangles);
      CHECK(hk_conservative_rast_active(&f.cmd) == triangles);

      fixture_fini(&f);
   }
}

static void
test_per_vertex_non_triangles_keep_sw_mesh(void)
{
   static const enum mesa_prim prims[] = {
      MESA_PRIM_POINTS,
      MESA_PRIM_LINES,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(prims); ++i) {
      struct mesh_fixture f;
      fixture_init(&f, prims[i]);
      hk_any_variant(f.fs)->info.fs.per_vertex_inputs =
         BITFIELD64_BIT(VARYING_SLOT_VAR0);

      /* The software mesh path stays on for PerVertexKHR inputs, with the
       * native passthrough geometry shader in place of the conservative one.
       */
      CHECK(!hk_conservative_rast_mesh_active(&f.cmd));
      CHECK(hk_m5_mesh_per_vertex_active(&f.cmd));
      CHECK(hk_mesh_sw_active(&f.cmd));

      fixture_fini(&f);
   }
}

int
main(void)
{
   test_overestimate_needs_triangles();
   test_per_vertex_non_triangles_keep_sw_mesh();
   printf("hk_conservative_mesh_prim tests passed.\n");
   return 0;
}
