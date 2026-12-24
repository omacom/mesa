/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify VK_EXT_conservative_rasterization (overestimate) MSAA full-coverage
 * helpers:
 * 1. hk_primitive_msaa_enable() sets CULL bit 15 for conservative overestimate
 *    draws (in addition to Bresenham lines) and leaves ordinary triangles,
 *    points, and non-Bresenham lines unaffected.
 * 2. hk_conservative_ndc_half_px() adds the 1/256 px subpixel rounding margin
 *    above exact half-pixel NDC dilation so a pixel center on a dilated
 *    bottom/right diagonal edge is strictly inside (not excluded by the
 *    top-left fill rule), while non-touching neighbor pixel centers remain
 *    strictly outside, and zero/negative viewports behave safely.
 */

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>

#include "hk_cmd_buffer.h"

static void
test_primitive_msaa_enable(void)
{
   /* Ordinary primitives without Bresenham or conservative overestimate. */
   assert(!hk_primitive_msaa_enable(AGX_OBJECT_TYPE_TRIANGLE, false, false));
   assert(!hk_primitive_msaa_enable(AGX_OBJECT_TYPE_TRIANGLE, true, false));
   assert(!hk_primitive_msaa_enable(AGX_OBJECT_TYPE_POINT_SPRITE_UV01, true, false));
   assert(!hk_primitive_msaa_enable(AGX_OBJECT_TYPE_LINE, false, false));

   /* Bresenham lines keep CULL bit 15 enabled. */
   assert(hk_primitive_msaa_enable(AGX_OBJECT_TYPE_LINE, true, false));

   /* Conservative overestimate enables 1x pixel-center broadcast on triangles
    * regardless of line mode. */
   assert(hk_primitive_msaa_enable(AGX_OBJECT_TYPE_TRIANGLE, false, true));
   assert(hk_primitive_msaa_enable(AGX_OBJECT_TYPE_TRIANGLE, true, true));
}

static void
test_conservative_ndc_half_px(void)
{
   assert(hk_conservative_ndc_half_px(0.0f) == 0.0f);

   /* Negative viewport height (flipped Y) uses absolute extent. */
   const float pos10 = hk_conservative_ndc_half_px(10.0f);
   const float neg10 = hk_conservative_ndc_half_px(-10.0f);
   assert(pos10 == neg10);
   assert(pos10 > 1.0f / 10.0f);
   assert(fabsf(pos10 - (1.0f + 1.0f / 128.0f) / 10.0f) < 1e-7f);

   /* Diagonal triangle (0,0)-(10,0)-(0,10) in a 10x10 viewport:
    * NDC edge is x + y = 0 (outward normal nx = ny = 1).
    * Pixel (1, 9) touches the edge at corner (1, 9); its center (1.5, 9.5) is
    * at NDC (-0.7, +0.9), so x + y = +0.2.
    * Exact half-pixel dilation (hx = hy = 0.1) puts the dilated edge at
    * x + y = 0.2, where top-left fill excludes the pixel center; with the
    * 1/256 px margin, the dilated edge is strictly past +0.2 while neighbor
    * pixel (2, 9) (center NDC (-0.5, +0.9), x + y = +0.4) stays strictly outside. */
   const float pad = pos10 + pos10;
   const float touching_center_sum = -0.7f + 0.9f;
   const float neighbor_center_sum = -0.5f + 0.9f;
   assert(pad > touching_center_sum + 1e-4f);
   assert(pad < neighbor_center_sum - 0.1f);
}

int
main(void)
{
   test_primitive_msaa_enable();
   test_conservative_ndc_half_px();
   printf("hk_conservative_msaa tests passed.\n");
   return 0;
}
