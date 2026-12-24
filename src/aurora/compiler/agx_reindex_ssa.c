/*
 * Copyright 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include "agx_compiler.h"

/* Reindex SSA to reduce memory usage */

void
agx_reindex_ssa(agx_context *ctx)
{
   if (!ctx->alloc)
      return;

   unsigned stack_remap[2048];
   unsigned *remap = ctx->alloc <= ARRAY_SIZE(stack_remap)
                        ? stack_remap
                        : calloc(ctx->alloc, sizeof(*remap));
   if (remap == stack_remap)
      memset(stack_remap, 0, ctx->alloc * sizeof(*remap));

   ctx->alloc = 0;

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d) {
         assert(!remap[I->dest[d].value] && "input is SSA");
         remap[I->dest[d].value] = ctx->alloc++;
         I->dest[d].value = remap[I->dest[d].value];
      }
   }

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s) {
         I->src[s].value = remap[I->src[s].value];
      }
   }

   if (remap != stack_remap)
      free(remap);
}
