/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify Gen9 compressed resource metadata initialization in Gallium aurora:
 *
 * 1. Freshly allocated Gen9 (G15/G16/G17P) compressed resources initialize
 *    their contiguous metadata region [metadata_offset_B .. size_B) to
 *    ail_subtile_uncompressed_mode(layout.format) (0x1f/0x3f/0x7f/0xff),
 *    never leaving 0x00 metadata that Gen9 hardware decodes as #FF00FF on
 *    4-byte formats, while leaving the body zeroed.
 * 2. Recycled BOs from agx_bo_cache carrying stale 0x00 or foreign-format
 *    metadata bytes at metadata_offset_B are unconditionally re-initialized
 *    to the new format's uncompressed subtile mode.
 * 3. Partial scissored FBO draws without clear and after invalidate_resource()
 *    keep valid uncompressed metadata on untouched tiles without batch reject.
 * 4. Gen10 (M5/G18G), AGX2 (M1/M2), and uncompressed resources keep their
 *    existing untouched allocation behavior.
 * 5. A failed BO mmap during creation degrades safely without crashing.
 */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/layout/layout.h"
#include "aurora/lib/agx_chip.h"
#include "drm-uapi/drm_fourcc.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr) do { \
   if (!(expr)) { \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
      exit(1); \
   } \
} while (0)

static bool
bytes_all_eq(const uint8_t *buf, size_t len, uint8_t expected)
{
   for (size_t i = 0; i < len; ++i) {
      if (buf[i] != expected)
         return false;
   }
   return true;
}

static struct pipe_resource *
create_tex(struct pipe_screen *screen, enum pipe_texture_target target,
           enum pipe_format format, unsigned w, unsigned h, unsigned d,
           unsigned array_size, unsigned last_level, unsigned samples,
           unsigned bind, const uint64_t *modifiers, int modifier_count)
{
   struct pipe_resource templ = {
      .target = target,
      .format = format,
      .width0 = w,
      .height0 = h,
      .depth0 = d,
      .array_size = array_size,
      .last_level = last_level,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = bind,
   };
   struct pipe_resource *res =
      modifiers ? screen->resource_create_with_modifiers(
                     screen, &templ, modifiers, modifier_count)
                : screen->resource_create(screen, &templ);
   return res;
}

static void
check_fresh_metadata(struct pipe_screen *screen, const struct agx_device *dev,
                     struct pipe_resource *res, bool expect_gen9_init)
{
   CHECK(res != NULL);
   struct agx_resource *rsrc = agx_resource(res);
   CHECK(rsrc->bo != NULL);

   if (!rsrc->layout.compressed) {
      CHECK(rsrc->layout.metadata_offset_B == 0);
      return;
   }

   CHECK(rsrc->layout.metadata_offset_B > 0);
   CHECK(rsrc->layout.size_B > rsrc->layout.metadata_offset_B);
   CHECK(rsrc->layout.size_B <= rsrc->bo->size);

   const size_t body_size = (size_t)rsrc->layout.metadata_offset_B;
   const size_t meta_size =
      (size_t)(rsrc->layout.size_B - rsrc->layout.metadata_offset_B);
   const uint8_t expected_meta =
      expect_gen9_init ? ail_subtile_uncompressed_mode(rsrc->layout.format) : 0;

   if (!expect_gen9_init) {
      /* Non-Gen9 chips must not eagerly mmap freshly allocated compressed BOs
       * just to initialize metadata. */
      CHECK(rsrc->bo->_map == NULL);
   }

   const uint8_t *map = agx_bo_map(rsrc->bo);
   CHECK(map != NULL);
   CHECK(bytes_all_eq(map, body_size, 0x00));
   CHECK(bytes_all_eq(map + body_size, meta_size, expected_meta));
   if (expect_gen9_init)
      CHECK(expected_meta != 0x00);
}

static void
check_fresh_shapes(struct pipe_screen *screen, const struct agx_device *dev,
                   bool is_gen9)
{
   const bool extended = agx_chip_gen9_extended_compression(dev->chip);

   /* Hold all test resources live until the end of this check: drm-shim
    * allocates backing storage from a shared mem_fd VMA heap without
    * re-zeroing freed ranges, so keeping each BO live ensures every shape
    * sees a fresh zeroed region matching real kernel GEM_CREATE behavior. */
   struct pipe_resource *live[32] = {0};
   unsigned nr_live = 0;

   agx_bo_cache_evict_all((struct agx_device *)dev);

   const enum pipe_format color_fmts[] = {
      PIPE_FORMAT_R8_UNORM,           /* 1B -> 0x1f */
      PIPE_FORMAT_R16_FLOAT,          /* 2B -> 0x3f */
      PIPE_FORMAT_R8G8B8A8_UNORM,     /* 4B -> 0x7f */
      PIPE_FORMAT_B8G8R8A8_UNORM,     /* 4B -> 0x7f */
      PIPE_FORMAT_R16G16B16A16_FLOAT, /* 8B -> 0xff */
      PIPE_FORMAT_R32G32B32A32_FLOAT, /* 16B -> 0xff */
   };

   for (unsigned i = 0; i < ARRAY_SIZE(color_fmts); ++i) {
      struct pipe_resource *res = create_tex(
         screen, PIPE_TEXTURE_2D, color_fmts[i], 64, 64, 1, 1, 0, 1,
         PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
      CHECK(res != NULL);
      if (is_gen9 && (color_fmts[i] != PIPE_FORMAT_R32G32B32A32_FLOAT || extended))
         CHECK(agx_resource(res)->layout.compressed);
      check_fresh_metadata(screen, dev, res, is_gen9);
      CHECK(nr_live < ARRAY_SIZE(live));
      live[nr_live++] = res;
   }

   /* Depth formats (Z16_UNORM -> 0x3f, Z32_FLOAT -> 0x7f). */
   const enum pipe_format depth_fmts[] = {
      PIPE_FORMAT_Z16_UNORM,
      PIPE_FORMAT_Z32_FLOAT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(depth_fmts); ++i) {
      struct pipe_resource *res = create_tex(
         screen, PIPE_TEXTURE_2D, depth_fmts[i], 64, 64, 1, 1, 0, 1,
         PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_DEPTH_STENCIL, NULL, 0);
      CHECK(res != NULL);
      if (is_gen9 && agx_chip_gen9_depth_compression(dev->chip))
         CHECK(agx_resource(res)->layout.compressed);
      check_fresh_metadata(screen, dev, res, is_gen9);
      CHECK(nr_live < ARRAY_SIZE(live));
      live[nr_live++] = res;
   }

   /* Mipmapped 2D (64x64, levels 0..6: levels 0..2 compressed). */
   struct pipe_resource *mip = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 6, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(mip != NULL);
   if (is_gen9 && extended)
      CHECK(agx_resource(mip)->layout.compressed);
   check_fresh_metadata(screen, dev, mip, is_gen9);
   CHECK(nr_live < ARRAY_SIZE(live));
   live[nr_live++] = mip;

   /* 2D array (64x64x4). */
   struct pipe_resource *arr = create_tex(
      screen, PIPE_TEXTURE_2D_ARRAY, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 4,
      0, 1, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(arr != NULL);
   if (is_gen9 && extended)
      CHECK(agx_resource(arr)->layout.compressed);
   check_fresh_metadata(screen, dev, arr, is_gen9);
   CHECK(nr_live < ARRAY_SIZE(live));
   live[nr_live++] = arr;

   /* 3D volume (64x64x4). */
   struct pipe_resource *vol = create_tex(
      screen, PIPE_TEXTURE_3D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 4, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(vol != NULL);
   if (is_gen9 && extended)
      CHECK(agx_resource(vol)->layout.compressed);
   check_fresh_metadata(screen, dev, vol, is_gen9);
   CHECK(nr_live < ARRAY_SIZE(live));
   live[nr_live++] = vol;

   /* 4x MSAA 2D (64x64). */
   struct pipe_resource *msaa = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 4,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(msaa != NULL);
   if (is_gen9 && extended)
      CHECK(agx_resource(msaa)->layout.compressed);
   check_fresh_metadata(screen, dev, msaa, is_gen9);
   CHECK(nr_live < ARRAY_SIZE(live));
   live[nr_live++] = msaa;

   /* Compressed Interchange (DRM_FORMAT_MOD_APPLE_INTERCHANGE). */
   if (agx_gallium_interchange_supported(dev->chip,
                                         PIPE_FORMAT_B8G8R8A8_UNORM)) {
      const uint64_t ix_mod = DRM_FORMAT_MOD_APPLE_INTERCHANGE;
      struct pipe_resource *ix = create_tex(
         screen, PIPE_TEXTURE_2D, PIPE_FORMAT_B8G8R8A8_UNORM, 96, 48, 1, 1, 0,
         1, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET | PIPE_BIND_SCANOUT,
         &ix_mod, 1);
      CHECK(ix != NULL);
      CHECK(agx_resource(ix)->layout.tiling == AIL_TILING_INTERCHANGE);
      CHECK(agx_resource(ix)->layout.compressed);
      check_fresh_metadata(screen, dev, ix, is_gen9);
      CHECK(nr_live < ARRAY_SIZE(live));
      live[nr_live++] = ix;
   }

   /* Uncompressed textures (shader image binding & sub-16px) stay untouched. */
   struct pipe_resource *uncomp = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET | PIPE_BIND_SHADER_IMAGE,
      NULL, 0);
   CHECK(uncomp != NULL);
   CHECK(!agx_resource(uncomp)->layout.compressed);
   CHECK(agx_resource(uncomp)->bo->_map == NULL);
   const uint8_t *umap = agx_bo_map(agx_resource(uncomp)->bo);
   CHECK(umap != NULL);
   CHECK(bytes_all_eq(umap, agx_resource(uncomp)->bo->size, 0x00));
   CHECK(nr_live < ARRAY_SIZE(live));
   live[nr_live++] = uncomp;

   /* Writeback-mapped compressed texture (PIPE_RESOURCE_FLAG_MAP_COHERENT)
    * exercises the cache-flush path too. */
   struct pipe_resource wb_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      .flags = PIPE_RESOURCE_FLAG_MAP_COHERENT,
   };
   struct pipe_resource *wb = screen->resource_create(screen, &wb_templ);
   CHECK(wb != NULL);
   CHECK(agx_resource(wb)->bo->flags & AGX_BO_WRITEBACK);
   check_fresh_metadata(screen, dev, wb, is_gen9);
   CHECK(nr_live < ARRAY_SIZE(live));
   live[nr_live++] = wb;

   for (unsigned i = 0; i < nr_live; ++i)
      pipe_resource_reference(&live[i], NULL);
}

static void
check_recycled_bo_metadata(struct pipe_screen *screen, struct agx_device *dev)
{
   /* Test poisoning a cached BO with both 0x00 (zeroed buffer / magenta case)
    * and stale foreign-format metadata bytes (0x1f from R8, 0xaa garbage),
    * then verifying reuse re-initializes metadata to 0x7f (RGBA8). */
   const uint8_t poisons[] = {0x00, 0x1f, 0xaa, 0xff};

   for (unsigned p = 0; p < ARRAY_SIZE(poisons); ++p) {
      agx_bo_cache_evict_all(dev);

      struct pipe_resource *first = create_tex(
         screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0,
         1, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
      CHECK(first != NULL);
      struct agx_resource *r1 = agx_resource(first);
      CHECK(r1->layout.compressed);
      const uint32_t handle1 = r1->bo->handle;
      const uint64_t meta_off = r1->layout.metadata_offset_B;
      const size_t meta_size = (size_t)(r1->layout.size_B - meta_off);

      uint8_t *map1 = agx_bo_map(r1->bo);
      CHECK(map1 != NULL);
      memset(map1 + meta_off, poisons[p], meta_size);
      pipe_resource_reference(&first, NULL);

      /* Immediate reallocation of the same size/flags must hit agx_bo_cache
       * and overwrite the poisoned metadata with AIL_COMP_UNCOMPRESSED_4. */
      struct pipe_resource *second = create_tex(
         screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0,
         1, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
      CHECK(second != NULL);
      struct agx_resource *r2 = agx_resource(second);
      CHECK(r2->layout.compressed);
      CHECK(r2->bo->handle == handle1);
      const uint8_t *map2 = agx_bo_map(r2->bo);
      CHECK(map2 != NULL);
      CHECK(bytes_all_eq(map2 + r2->layout.metadata_offset_B,
                         (size_t)(r2->layout.size_B - r2->layout.metadata_offset_B),
                         AIL_COMP_UNCOMPRESSED_4));
      pipe_resource_reference(&second, NULL);
   }

   /* Cross-format BO cache reuse: R8_UNORM (0x1f) -> R16G16B16A16_FLOAT (0xff)
    * or matching-size R8_UNORM (128x128, 16 KiB body + meta) -> RGBA8 (64x64). */
   agx_bo_cache_evict_all(dev);
   struct pipe_resource *r8 = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8_UNORM, 128, 128, 1, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(r8 != NULL);
   struct agx_resource *r8_res = agx_resource(r8);
   CHECK(r8_res->layout.compressed);
   const uint32_t r8_handle = r8_res->bo->handle;
   const size_t r8_bo_size = r8_res->bo->size;
   uint8_t *r8_map = agx_bo_map(r8_res->bo);
   CHECK(r8_map != NULL);
   CHECK(bytes_all_eq(r8_map + r8_res->layout.metadata_offset_B,
                      (size_t)(r8_res->layout.size_B -
                               r8_res->layout.metadata_offset_B),
                      AIL_COMP_UNCOMPRESSED_1));
   pipe_resource_reference(&r8, NULL);

   struct pipe_resource *rgba8 = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(rgba8 != NULL);
   struct agx_resource *rgba8_res = agx_resource(rgba8);
   CHECK(rgba8_res->layout.compressed);
   if (rgba8_res->bo->size == r8_bo_size)
      CHECK(rgba8_res->bo->handle == r8_handle);
   const uint8_t *rgba8_map = agx_bo_map(rgba8_res->bo);
   CHECK(rgba8_map != NULL);
   CHECK(bytes_all_eq(rgba8_map + rgba8_res->layout.metadata_offset_B,
                      (size_t)(rgba8_res->layout.size_B -
                               rgba8_res->layout.metadata_offset_B),
                      AIL_COMP_UNCOMPRESSED_4));
   pipe_resource_reference(&rgba8, NULL);
}

static void
check_partial_fbo_and_invalidate(struct pipe_screen *screen,
                                 struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   struct agx_device *dev = agx_device(screen);

   agx_bo_cache_evict_all(dev);

   struct pipe_resource *tex = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   CHECK(tex != NULL);
   struct agx_resource *rsrc = agx_resource(tex);
   CHECK(rsrc->layout.compressed);
   CHECK(!agx_resource_valid(rsrc, 0));

   const size_t meta_size =
      (size_t)(rsrc->layout.size_B - rsrc->layout.metadata_offset_B);
   const uint8_t *map = agx_bo_map(rsrc->bo);
   CHECK(map != NULL);
   CHECK(bytes_all_eq(map + rsrc->layout.metadata_offset_B, meta_size,
                      AIL_COMP_UNCOMPRESSED_4));

   /* Minimal vertex/fragment pipeline for a scissored 16x16 FBO draw. */
   const float verts[3][8] = {
      {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
      { 3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
      {-1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f},
   };
   struct pipe_resource *vbo = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts));
   CHECK(vbo != NULL);
   pipe_buffer_write(pipe, vbo, 0, sizeof(verts), verts);
   struct pipe_vertex_buffer vb = {.buffer.resource = vbo};
   pipe->set_vertex_buffers(pipe, 1, &vb);

   struct pipe_vertex_element ve[2] = {
      {.src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 32},
      {.src_offset = 16, .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
       .src_stride = 32},
   };
   void *velems = pipe->create_vertex_elements_state(pipe, 2, ve);
   CHECK(velems != NULL);
   pipe->bind_vertex_elements_state(pipe, velems);

   const enum tgsi_semantic sems[] = {TGSI_SEMANTIC_POSITION,
                                      TGSI_SEMANTIC_GENERIC};
   const unsigned idxs[] = {0, 0};
   void *vs = util_make_vertex_passthrough_shader(pipe, 2, sems, idxs, false);
   void *fs = util_make_fragment_cloneinput_shader(
      pipe, 1, TGSI_SEMANTIC_GENERIC, TGSI_INTERPOLATE_PERSPECTIVE);
   CHECK(vs != NULL && fs != NULL);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);

   struct pipe_blend_state blend = {0};
   blend.rt[0].colormask = PIPE_MASK_RGBA;
   void *blend_st = pipe->create_blend_state(pipe, &blend);
   CHECK(blend_st != NULL);
   pipe->bind_blend_state(pipe, blend_st);

   struct pipe_depth_stencil_alpha_state zsa = {0};
   void *zsa_st = pipe->create_depth_stencil_alpha_state(pipe, &zsa);
   CHECK(zsa_st != NULL);
   pipe->bind_depth_stencil_alpha_state(pipe, zsa_st);

   struct pipe_rasterizer_state rast = {
      .half_pixel_center = 1,
      .bottom_edge_rule = 1,
      .scissor = 1,
      .depth_clip_near = 1,
      .depth_clip_far = 1,
   };
   void *rast_st = pipe->create_rasterizer_state(pipe, &rast);
   CHECK(rast_st != NULL);
   pipe->bind_rasterizer_state(pipe, rast_st);
   pipe->set_sample_mask(pipe, ~0u);

   struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   struct pipe_scissor_state scissor = {
      .minx = 0,
      .miny = 0,
      .maxx = 16,
      .maxy = 16,
   };
   pipe->set_scissor_states(pipe, 0, 1, &scissor);

   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = tex, .format = tex->format},
   };
   pipe->set_framebuffer_state(pipe, &fb);

   /* Case E: partial scissored FBO draw without glClear. */
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.count = 3};
   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);

   struct agx_batch *batch = agx_writer_get(ctx, rsrc->bo->handle);
   CHECK(batch != NULL);
   CHECK(!batch->native_rejected);
   CHECK(batch->clear == 0);
   CHECK((batch->load & PIPE_CLEAR_COLOR0) == 0);
   CHECK((batch->resolve & PIPE_CLEAR_COLOR0) != 0);
   CHECK(agx_resource_valid(rsrc, 0));

   pipe->flush(pipe, NULL, 0);
   CHECK(bytes_all_eq(map + rsrc->layout.metadata_offset_B, meta_size,
                      AIL_COMP_UNCOMPRESSED_4));

   /* Case F: invalidate_resource followed by a partial scissored FBO draw. */
   pipe->invalidate_resource(pipe, tex);
   CHECK(!agx_resource_valid(rsrc, 0));
   CHECK(bytes_all_eq(map + rsrc->layout.metadata_offset_B, meta_size,
                      AIL_COMP_UNCOMPRESSED_4));

   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);
   batch = agx_writer_get(ctx, rsrc->bo->handle);
   CHECK(batch != NULL);
   CHECK(!batch->native_rejected);
   CHECK(batch->clear == 0);
   CHECK((batch->load & PIPE_CLEAR_COLOR0) == 0);
   CHECK((batch->resolve & PIPE_CLEAR_COLOR0) != 0);
   pipe->flush(pipe, NULL, 0);
   CHECK(bytes_all_eq(map + rsrc->layout.metadata_offset_B, meta_size,
                      AIL_COMP_UNCOMPRESSED_4));

   struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->bind_blend_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->set_vertex_buffers(pipe, 0, NULL);
   pipe->delete_rasterizer_state(pipe, rast_st);
   pipe->delete_depth_stencil_alpha_state(pipe, zsa_st);
   pipe->delete_blend_state(pipe, blend_st);
   pipe->delete_fs_state(pipe, fs);
   pipe->delete_vs_state(pipe, vs);
   pipe->delete_vertex_elements_state(pipe, velems);
   pipe_resource_reference(&vbo, NULL);
   pipe_resource_reference(&tex, NULL);
}

static void
fail_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *addr, size_t len)
{
   (void)dev;
   (void)addr;
   (void)len;
   bo->_map = NULL;
}

static void
check_null_mmap_safety(struct pipe_screen *screen, struct agx_device *dev)
{
   agx_bo_cache_evict_all(dev);

   void (*saved_mmap)(struct agx_device *, struct agx_bo *, void *, size_t) =
      dev->ops.bo_mmap;
   dev->ops.bo_mmap = fail_bo_mmap;

   struct pipe_resource *res = create_tex(
      screen, PIPE_TEXTURE_2D, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1, 0, 1,
      PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET, NULL, 0);
   dev->ops.bo_mmap = saved_mmap;

   CHECK(res != NULL);
   CHECK(agx_resource(res)->layout.compressed);
   pipe_resource_reference(&res, NULL);
   agx_bo_cache_evict_all(dev);
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };

   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen != NULL);

   struct agx_device *dev = agx_device(screen);
   const bool is_gen9 =
      agx_chip_descriptor_generation(dev->chip) == AGX_DESCRIPTOR_GENERATION_9;

   check_fresh_shapes(screen, dev, is_gen9);

   if (is_gen9) {
      check_recycled_bo_metadata(screen, dev);
      check_null_mmap_safety(screen, dev);

      struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
      CHECK(pipe != NULL);
      check_partial_fbo_and_invalidate(screen, pipe);
      pipe->destroy(pipe);
   }

   screen->destroy(screen);
   driDestroyOptionCache(&options);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
