/* SPDX-License-Identifier: MIT
 *
 * A texture cache takes 256 KiB, and a context has one per shader stage and
 * sampler view. Only slots that a view was bound to may have one.
 */
#include <stdio.h>
#include <stdlib.h>

#include "sw/null/null_sw_winsys.h"
#include "util/u_inlines.h"
#include "util/u_sampler.h"

#include "sp_context.h"
#include "sp_flush.h"
#include "sp_public.h"
#include "sp_tex_sample.h"
#include "sp_tex_tile_cache.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static unsigned
count_caches(const struct softpipe_context *sp)
{
   unsigned n = 0;
   for (unsigned sh = 0; sh < ARRAY_SIZE(sp->tex_cache); sh++) {
      for (unsigned i = 0; i < ARRAY_SIZE(sp->tex_cache[0]); i++)
         n += sp->tex_cache[sh][i] != NULL;
   }
   return n;
}

int
main(void)
{
   struct pipe_screen *screen = softpipe_create_screen(null_sw_create());
   CHECK(screen);
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);
   struct softpipe_context *sp = softpipe_context(pipe);
   CHECK(count_caches(sp) == 0);

   const uint32_t texel = 0xff0000ff; /* opaque red */
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 1,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *tex = screen->resource_create(screen, &templ);
   CHECK(tex);
   struct pipe_box box;
   u_box_2d(0, 0, 1, 1, &box);
   pipe->texture_subdata(pipe, tex, 0, PIPE_MAP_WRITE, &box, &texel, 4, 0);

   struct pipe_sampler_view view_templ;
   u_sampler_view_default_template(&view_templ, tex, tex->format);
   struct pipe_sampler_view *view = pipe->create_sampler_view(pipe, tex, &view_templ);
   CHECK(view);

   /* Slot 2 only: slots 0 and 1 are inside the bound range without a cache. */
   struct pipe_sampler_view *views[3] = {NULL, NULL, view};
   pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 3, 0, views);
   CHECK(sp->num_sampler_views[MESA_SHADER_FRAGMENT] == 3);
   CHECK(count_caches(sp) == 1);

   struct softpipe_tex_tile_cache *tc = sp->tex_cache[MESA_SHADER_FRAGMENT][2];
   CHECK(tc);
   CHECK(sp->tgsi.sampler[MESA_SHADER_FRAGMENT]->sp_sview[2].cache == tc);
   const struct softpipe_tex_cached_tile *tile =
      sp_get_cached_tile_tex(tc, tex_tile_address(0, 0, 0, 0, 0));
   CHECK(tile->data.color[0][0][0] == 1.0f && tile->data.color[0][0][1] == 0.0f);

   /* Both walk the bound range, including the empty slots. */
   softpipe_flush(pipe, SP_FLUSH_TEXTURE_CACHE, NULL);
   pipe->texture_barrier(pipe, PIPE_TEXTURE_BARRIER_SAMPLER);

   /* Unbinding slots that never had a view, and one that did */
   pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 0, 4, NULL);
   CHECK(sp->num_sampler_views[MESA_SHADER_FRAGMENT] == 0);
   CHECK(tc->texture == NULL);

   /* The slot keeps its cache for the next view. */
   pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 3, 0, views);
   CHECK(sp->tex_cache[MESA_SHADER_FRAGMENT][2] == tc && count_caches(sp) == 1);

   pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 0, 3, NULL);
   pipe->sampler_view_release(pipe, view);
   pipe_resource_reference(&tex, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   return 0;
}
