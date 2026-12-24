/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

/* After address lowering, fields of a record can have the same base and
 * byte index but different signed immediates. Bounds checks have already
 * been lowered separately for each field. Only combine the raw reads.
 */
static bool
record_load(nir_intrinsic_instr *load)
{
   const unsigned access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                           ACCESS_CAN_SPECULATE | ACCESS_ROBUST_PER_ELEMENT;

   return load->intrinsic == nir_intrinsic_load_agx &&
          load->def.bit_size == 32 &&
          (load->def.num_components == 1 || load->def.num_components == 3) &&
          nir_intrinsic_format(load) == PIPE_FORMAT_R32_UINT &&
          !nir_intrinsic_sign_extend(load) &&
          (nir_intrinsic_access(load) & ~ACCESS_IN_BOUNDS) == access &&
          (nir_intrinsic_base(load) & ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK) ==
             AGX_NIR_MEMORY_INDEX_BYTES;
}

static int
offset_B(nir_intrinsic_instr *load)
{
   return (int16_t)(nir_intrinsic_base(load) >>
                    AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
}

static nir_cf_node *
enclosing_loop(nir_block *block)
{
   nir_cf_node *p = block->cf_node.parent;
   while (p && p->type != nir_cf_node_loop)
      p = p->parent;
   return p;
}

static bool
pair_loads(nir_intrinsic_instr *first, nir_intrinsic_instr *second)
{
   if (first->src[0].ssa != second->src[0].ssa ||
       first->src[1].ssa != second->src[1].ssa ||
       nir_intrinsic_access(first) != nir_intrinsic_access(second))
      return false;

   bool reverse = offset_B(first) > offset_B(second);
   nir_intrinsic_instr *lo = reverse ? second : first;
   nir_intrinsic_instr *hi = reverse ? first : second;
   int n = lo->def.num_components;

   /* Complete a pair or vec4 at a naturally aligned displacement. Do not
    * read padding or extend the access beyond either original field.
    */
   if (hi->def.num_components != 1 || offset_B(lo) % (4 * (n + 1)) ||
       offset_B(hi) != offset_B(lo) + 4 * n)
      return false;

   nir_builder b = nir_builder_at(nir_before_instr(&first->instr));
   nir_def *vec = nir_load_agx(&b, n + 1, 32, lo->src[0].ssa, lo->src[1].ssa,
                               .access = nir_intrinsic_access(lo),
                               .base = nir_intrinsic_base(lo),
                               .format = PIPE_FORMAT_R32_UINT);
   nir_def_rewrite_uses(&lo->def, nir_trim_vector(&b, vec, n));
   nir_def_rewrite_uses(&hi->def, nir_channel(&b, vec, n));
   nir_instr_remove(&lo->instr);
   nir_instr_remove(&hi->instr);
   return true;
}

static bool
pair_impl(nir_function_impl *impl)
{
   bool progress = false;
   nir_foreach_block(block, impl) {
      if (!enclosing_loop(block))
         continue;

      /* Keep both reads on exactly the same paths. Bound the search to
       * the last 16 eligible fields to limit compile time on unrolled code.
       */
      nir_intrinsic_instr *recent[16] = {0};
      unsigned next = 0;
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (!record_load(load))
            continue;

         bool paired = false;
         for (unsigned i = 0; i < ARRAY_SIZE(recent); ++i) {
            if (recent[i] && pair_loads(recent[i], load)) {
               recent[i] = NULL;
               paired = true;
               progress = true;
               break;
            }
         }
         if (!paired)
            recent[next++ % ARRAY_SIZE(recent)] = load;
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_pair_record_loads(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader)
      progress |= pair_impl(impl);
   return progress;
}
