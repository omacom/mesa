/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "compiler/nir/nir.h"

static inline bool
agx_block_has_texture_pair(nir_block *block)
{
   unsigned samples = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_tex &&
          !nir_tex_instr_is_query(nir_instr_as_tex(instr)) &&
          ++samples == 2)
         return true;
   }
   return false;
}

static inline bool
agx_compute_has_texture_loop(const nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         const nir_cf_node *parent = block->cf_node.parent;
         while (parent && parent->type == nir_cf_node_if)
            parent = parent->parent;
         if (!parent || parent->type != nir_cf_node_loop)
            continue;

         if (agx_block_has_texture_pair(block))
            return true;
      }
   }
   return false;
}
