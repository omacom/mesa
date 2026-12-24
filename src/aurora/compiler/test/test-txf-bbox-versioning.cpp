/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "agx_pack.h"
#include "aurora/lib/agx_abi.h"
}

namespace {

nir_tex_instr *
make_txf(nir_builder *b, nir_def *handle, nir_def *coord, nir_def *lod,
         enum glsl_sampler_dim dim = GLSL_SAMPLER_DIM_2D,
         bool is_array = false, nir_alu_type dest_type = nir_type_uint32)
{
   unsigned num_srcs = lod ? 3 : 2;
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = nir_texop_txf;
   tex->sampler_dim = dim;
   tex->is_array = is_array;
   tex->dest_type = dest_type;
   tex->coord_components = coord->num_components;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
   if (lod)
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

void
lower_gen9_robust(nir_shader *shader, unsigned gen = 9, bool robust = true)
{
   nir_validate_shader(shader, "before txf bbox lowering");
   EXPECT_TRUE(agx_nir_lower_texture_with_buffer_metadata(shader, gen, robust,
                                                          0, false));
   bool progress;
   do {
      progress = nir_opt_constant_folding(shader);
      progress |= nir_opt_algebraic(shader);
      progress |= nir_opt_dead_cf(shader);
      progress |= nir_opt_dce(shader);
      progress |= nir_opt_copy_prop(shader);
   } while (progress);
   nir_validate_shader(shader, "after txf bbox lowering");
}

struct CfStats {
   unsigned txf_count = 0;
   unsigned txf_no_clamp = 0;
   unsigned bcsel_count = 0;
   unsigned uge_count = 0;
   unsigned desc_loads = 0;
};

CfStats
count_list_stats(struct exec_list *list)
{
   CfStats s;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         CfStats t = count_list_stats(&nif->then_list);
         CfStats e = count_list_stats(&nif->else_list);
         s.txf_count += t.txf_count + e.txf_count;
         s.txf_no_clamp += t.txf_no_clamp + e.txf_no_clamp;
         s.bcsel_count += t.bcsel_count + e.bcsel_count;
         s.uge_count += t.uge_count + e.uge_count;
         s.desc_loads += t.desc_loads + e.desc_loads;
      } else if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               if (tex->op == nir_texop_txf) {
                  s.txf_count++;
                  if (tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP)
                     s.txf_no_clamp++;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_bcsel)
                  s.bcsel_count++;
               else if (alu->op == nir_op_uge)
                  s.uge_count++;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_global_constant)
                  s.desc_loads++;
            }
         }
      }
   }
   return s;
}

std::vector<nir_if *>
collect_txf_ifs(nir_shader *shader)
{
   std::vector<nir_if *> ifs;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_if *nif = nir_block_get_following_if(block);
         if (nif && (count_list_stats(&nif->then_list).txf_count > 0 ||
                     count_list_stats(&nif->else_list).txf_count > 0))
            ifs.push_back(nif);
      }
   }
   return ifs;
}

struct Gen9TexDesc {
   struct agx_texture_gen9_packed packed = {};
   uint32_t width = 0;
   uint32_t height = 0;
   uint32_t depth = 1;
   uint32_t levels = 1;
   bool is_null = false;
   bool alpha_one = false;

   static Gen9TexDesc make(uint32_t w, uint32_t h, uint32_t d = 1,
                           uint32_t lvls = 1,
                           enum agx_texture_dimension dim = AGX_TEXTURE_DIMENSION_2D,
                           bool alpha1 = false)
   {
      Gen9TexDesc desc;
      desc.width = w;
      desc.height = h;
      desc.depth = d;
      desc.levels = lvls;
      desc.is_null = false;
      desc.alpha_one = alpha1;

      struct AGX_TEXTURE_GEN9 cfg = {};
      cfg.dimension = dim;
      cfg.layout = AGX_LAYOUT_TWIDDLED;
      cfg.channels = AGX_CHANNELS_R32G32B32A32;
      cfg.type = AGX_TEXTURE_TYPE_UINT;
      cfg.swizzle_r = AGX_CHANNEL_R;
      cfg.swizzle_g = AGX_CHANNEL_G;
      cfg.swizzle_b = AGX_CHANNEL_B;
      cfg.swizzle_a = alpha1 ? AGX_CHANNEL_1 : AGX_CHANNEL_A;
      cfg.width = w;
      cfg.height = h;
      cfg.has_levels = lvls > 1;
      cfg.address = UINT64_C(0x123450000);
      cfg.depth = d;
      cfg.depth_linear = 1;
      cfg.first_level = 0;
      cfg.last_level = lvls - 1;
      AGX_TEXTURE_GEN9_pack(desc.packed.opaque, &cfg);
      return desc;
   }

   static Gen9TexDesc make_null()
   {
      Gen9TexDesc desc;
      desc.is_null = true;
      desc.alpha_one = false;
      struct AGX_TEXTURE_GEN9 cfg = {};
      cfg.dimension = AGX_TEXTURE_DIMENSION_2D;
      cfg.layout = AGX_LAYOUT_TWIDDLED;
      cfg.channels = AGX_CHANNELS_R8;
      cfg.type = AGX_TEXTURE_TYPE_UNORM;
      cfg.swizzle_r = AGX_CHANNEL_0;
      cfg.swizzle_g = AGX_CHANNEL_0;
      cfg.swizzle_b = AGX_CHANNEL_0;
      cfg.swizzle_a = AGX_CHANNEL_0;
      cfg.width = 1;
      cfg.height = 1;
      cfg.depth = 1;
      cfg.depth_linear = 1;
      cfg.address = AGX_ZERO_PAGE_ADDRESS;
      AGX_TEXTURE_GEN9_pack(desc.packed.opaque, &cfg);
      return desc;
   }
};

struct Gen9TxfEvaluator {
   using Value = std::array<uint64_t, NIR_MAX_VEC_COMPONENTS>;
   std::unordered_map<nir_def *, Value> values;
   std::vector<Value> outputs;
   nir_block *previous = nullptr;
   Gen9TexDesc desc;
   uint32_t in_x = 0, in_y = 0, in_z = 0, in_lod = 0;
   unsigned fast_txfs = 0;
   unsigned slow_txfs = 0;

   static uint32_t texel_val(uint32_t x, uint32_t y, uint32_t z, uint32_t lod,
                             unsigned comp)
   {
      return uint32_t((x * 0x9e3779b1u) ^ (y * 0x85ebca6bu) ^
                      (z * 0xc2b2ae35u) ^ (lod * 0x27d4eb2fu) ^
                      (comp * 0x165667b1u) ^ 0x13579bdfu);
   }

   static Value ref_txf(const Gen9TexDesc &d, uint32_t x, uint32_t y,
                        uint32_t z, uint32_t lod,
                        enum glsl_sampler_dim dim, bool is_array)
   {
      Value out = {0, 0, 0, 0};
      if (d.is_null)
         return out;

      bool oob = (lod >= d.levels);
      if (!oob) {
         uint32_t w = lod < 32 ? std::max(d.width >> lod, 1u) : 1u;
         uint32_t h = lod < 32 ? std::max(d.height >> lod, 1u) : 1u;
         uint32_t dep = (dim == GLSL_SAMPLER_DIM_3D)
                           ? (lod < 32 ? std::max(d.depth >> lod, 1u) : 1u)
                           : d.depth;

         oob = (x >= w) || (y >= h);
         if (dim == GLSL_SAMPLER_DIM_3D || is_array)
            oob |= (z >= dep);
      }

      if (oob) {
         out[3] = d.alpha_one ? 1u : 0u;
         return out;
      }

      for (unsigned c = 0; c < 4; ++c)
         out[c] = (c == 3 && d.alpha_one) ? 1u : texel_val(x, y, z, lod, c);
      return out;
   }

   uint64_t scalar(nir_def *def, unsigned comp = 0) const
   {
      auto it = values.find(def);
      EXPECT_NE(it, values.end());
      return it == values.end() ? 0 : it->second[comp];
   }

   static uint64_t mask_bits(uint64_t v, unsigned bits)
   {
      if (bits >= 64)
         return v;
      return v & ((UINT64_C(1) << bits) - 1);
   }

   static int64_t sext_bits(uint64_t v, unsigned bits)
   {
      v = mask_bits(v, bits);
      uint64_t sign = UINT64_C(1) << (bits - 1);
      return (v & sign) ? int64_t(v | ~(sign - 1)) : int64_t(v);
   }

   void eval_instr(nir_instr *instr)
   {
      Value res = {};
      nir_def *def = nullptr;

      if (instr->type == nir_instr_type_load_const) {
         nir_load_const_instr *lc = nir_instr_as_load_const(instr);
         def = &lc->def;
         for (unsigned c = 0; c < def->num_components; ++c)
            res[c] = nir_const_value_as_uint(lc->value[c], def->bit_size);
      } else if (instr->type == nir_instr_type_undef) {
         def = &nir_instr_as_undef(instr)->def;
      } else if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         def = &alu->def;
         unsigned bs = def->bit_size;
         for (unsigned c = 0; c < def->num_components; ++c) {
            auto src = [&](unsigned i) {
               unsigned sbits = nir_src_bit_size(alu->src[i].src);
               return mask_bits(scalar(alu->src[i].src.ssa,
                                       alu->src[i].swizzle[c]),
                                sbits);
            };
            switch (alu->op) {
            case nir_op_mov: res[c] = src(0); break;
            case nir_op_vec2:
            case nir_op_vec3:
            case nir_op_vec4:
               res[c] = scalar(alu->src[c].src.ssa, alu->src[c].swizzle[0]);
               break;
            case nir_op_iadd: res[c] = src(0) + src(1); break;
            case nir_op_isub: res[c] = src(0) - src(1); break;
            case nir_op_ineg: res[c] = uint64_t(-int64_t(src(0))); break;
            case nir_op_imul: res[c] = src(0) * src(1); break;
            case nir_op_iand: res[c] = src(0) & src(1); break;
            case nir_op_ior:  res[c] = src(0) | src(1); break;
            case nir_op_ixor: res[c] = src(0) ^ src(1); break;
            case nir_op_inot: res[c] = ~src(0); break;
            case nir_op_ishl:
               res[c] = src(0) << (src(1) & (bs - 1));
               break;
            case nir_op_ushr:
               res[c] = src(0) >> (src(1) & (bs - 1));
               break;
            case nir_op_ishr:
               res[c] = uint64_t(sext_bits(src(0), bs) >> (src(1) & (bs - 1)));
               break;
            case nir_op_umax: res[c] = std::max(src(0), src(1)); break;
            case nir_op_umin: res[c] = std::min(src(0), src(1)); break;
            case nir_op_usub_sat:
               res[c] = src(0) < src(1) ? 0 : (src(0) - src(1));
               break;
            case nir_op_ult: res[c] = src(0) < src(1); break;
            case nir_op_uge: res[c] = src(0) >= src(1); break;
            case nir_op_ieq: res[c] = src(0) == src(1); break;
            case nir_op_ine: res[c] = src(0) != src(1); break;
            case nir_op_bcsel: res[c] = src(0) ? src(1) : src(2); break;
            case nir_op_b2i32: res[c] = src(0) ? 1 : 0; break;
            case nir_op_u2u16:
            case nir_op_u2u32:
            case nir_op_u2u64:
               res[c] = mask_bits(src(0), bs);
               break;
            case nir_op_i2i16:
            case nir_op_i2i32:
            case nir_op_i2i64:
               res[c] = mask_bits(uint64_t(sext_bits(
                  src(0), nir_src_bit_size(alu->src[0].src))), bs);
               break;
            case nir_op_ubitfield_extract: {
               unsigned off = src(1) & 31u;
               unsigned bits = src(2) & 31u;
               res[c] = bits == 0 ? 0 : ((src(0) >> off) & ((UINT64_C(1) << bits) - 1));
               break;
            }
            case nir_op_extract_u8:
               res[c] = (src(0) >> (8u * src(1))) & 0xffu;
               break;
            case nir_op_extract_u16:
               res[c] = (src(0) >> (16u * src(1))) & 0xffffu;
               break;
            case nir_op_unpack_64_2x32_split_x:
               res[c] = src(0) & 0xffffffffu;
               break;
            case nir_op_unpack_64_2x32_split_y:
               res[c] = src(0) >> 32;
               break;
            case nir_op_pack_64_2x32_split:
               res[c] = (src(0) & 0xffffffffu) | ((src(1) & 0xffffffffu) << 32);
               break;
            case nir_op_pack_32_2x16_split:
               res[c] = (src(0) & 0xffffu) | ((src(1) & 0xffffu) << 16);
               break;
            case nir_op_bany_inequal2:
               res[c] = (scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]) !=
                         scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0])) ||
                        (scalar(alu->src[0].src.ssa, alu->src[0].swizzle[1]) !=
                         scalar(alu->src[1].src.ssa, alu->src[1].swizzle[1]));
               break;
            default:
               ADD_FAILURE() << "Unhandled ALU op: " << nir_op_infos[alu->op].name;
               break;
            }
         }
      } else if (instr->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         def = &phi->def;
         bool found = false;
         nir_foreach_phi_src(src, phi) {
            if (src->pred == previous) {
               res = values.at(src->src.ssa);
               found = true;
            }
         }
         EXPECT_TRUE(found);
      } else if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         EXPECT_EQ(tex->op, nir_texop_txf);
         def = &tex->def;
         int b1 = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
         EXPECT_GE(b1, 0);
         if (b1 < 0)
            return;
         nir_def *cdef = tex->src[b1].src.ssa;
         uint32_t x = uint32_t(scalar(cdef, 0));
         uint32_t y = uint32_t(scalar(cdef, 1));
         uint32_t z = (tex->sampler_dim == GLSL_SAMPLER_DIM_3D || tex->is_array)
                         ? uint32_t(scalar(cdef, 2))
                         : 0u;
         int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
         uint32_t lod = lod_idx >= 0 ? uint32_t(scalar(tex->src[lod_idx].src.ssa, 0)) : 0u;

         if (tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP)
            fast_txfs++;
         else
            slow_txfs++;

         if (desc.is_null) {
            /* Null descriptor swizzles every channel to zero on Gen9 HW. */
            res = {0, 0, 0, 0};
         } else {
            /* Assert HW fetch never executes OOB! (Either proven in-bounds in
             * fast arm, or clamped to (0,0,0) lod 0 in slow arm.) */
            uint32_t w = std::max(desc.width >> lod, 1u);
            uint32_t h = std::max(desc.height >> lod, 1u);
            uint32_t dep = (tex->sampler_dim == GLSL_SAMPLER_DIM_3D)
                              ? std::max(desc.depth >> lod, 1u)
                              : desc.depth;
            EXPECT_LT(lod, desc.levels);
            EXPECT_LT(x, w);
            EXPECT_LT(y, h);
            if (tex->sampler_dim == GLSL_SAMPLER_DIM_3D || tex->is_array)
               EXPECT_LT(z, dep);

            for (unsigned c = 0; c < 4; ++c)
               res[c] = (c == 3 && desc.alpha_one) ? 1u : texel_val(x, y, z, lod, c);
         }
      } else if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         def = nir_intrinsic_infos[intr->intrinsic].has_dest ? &intr->def : nullptr;
         switch (intr->intrinsic) {
         case nir_intrinsic_load_ssbo: {
            res[0] = in_x;
            res[1] = in_y;
            res[2] = in_z;
            res[3] = in_lod;
            break;
         }
         case nir_intrinsic_bindless_image_agx:
            res[0] = scalar(intr->src[0].ssa, 0);
            break;
         case nir_intrinsic_load_from_texture_handle_agx:
            res[0] = UINT64_C(0x10000);
            break;
         case nir_intrinsic_load_global_constant: {
            uint64_t addr = scalar(intr->src[0].ssa, 0);
            EXPECT_GE(addr, UINT64_C(0x10000));
            uint64_t off = addr - UINT64_C(0x10000);
            unsigned elem_B = intr->def.bit_size / 8;
            EXPECT_LE(off + elem_B * intr->def.num_components, sizeof(desc.packed.opaque));
            const uint8_t *bytes = reinterpret_cast<const uint8_t *>(desc.packed.opaque);
            for (unsigned c = 0; c < intr->def.num_components; ++c) {
               uint64_t v = 0;
               memcpy(&v, bytes + off + c * elem_B, elem_B);
               res[c] = v;
            }
            break;
         }
         case nir_intrinsic_store_ssbo:
            outputs.push_back(values.at(intr->src[0].ssa));
            break;
         default:
            ADD_FAILURE() << "Unhandled intrinsic: "
                          << nir_intrinsic_infos[intr->intrinsic].name;
            break;
         }
      } else {
         ADD_FAILURE() << "Unhandled instruction type " << instr->type;
      }

      if (def) {
         for (unsigned c = 0; c < def->num_components; ++c)
            res[c] = mask_bits(res[c], def->bit_size);
         values[def] = res;
      }
   }

   void run_list(struct exec_list *nodes)
   {
      foreach_list_typed(nir_cf_node, node, node, nodes) {
         if (node->type == nir_cf_node_block) {
            nir_block *block = nir_cf_node_as_block(node);
            nir_foreach_instr(instr, block)
               eval_instr(instr);
            previous = block;
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            run_list(scalar(nif->condition.ssa, 0) ? &nif->then_list
                                                   : &nif->else_list);
         } else {
            ADD_FAILURE() << "Unexpected CF node";
         }
      }
   }

   void run(nir_shader *shader)
   {
      values.clear();
      outputs.clear();
      previous = nullptr;
      fast_txfs = 0;
      slow_txfs = 0;
      run_list(&nir_shader_get_entrypoint(shader)->body);
   }
};

} /* namespace */

TEST(TxfBboxVersioning, Stencil2x2And3x3InterleavedAlu)
{
   for (unsigned side : {2u, 3u}) {
      SCOPED_TRACE(::testing::Message() << side << "x" << side);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "2D txf stencil");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *bx = nir_channel(&b, in, 0);
      nir_def *by = nir_channel(&b, in, 1);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);

      nir_def *acc = nullptr;
      for (unsigned dy = 0; dy < side; ++dy) {
         for (unsigned dx = 0; dx < side; ++dx) {
            nir_def *cx = dx ? nir_iadd_imm(&b, bx, (int)dx) : bx;
            nir_def *cy = dy ? nir_iadd_imm(&b, by, (int)dy) : by;
            nir_tex_instr *t =
               make_txf(&b, handle, nir_vec2(&b, cx, cy), lod0);
            /* Interleave ALU between taps to ensure accumulation does not
             * break clustering or get cloned into the if/else. */
            acc = acc ? nir_iadd(&b, acc, &t->def) : &t->def;
         }
      }
      nir_store_ssbo(&b, acc, nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                     .write_mask = 15, .align_mul = 16);
      b.shader->info.num_ssbos = 1;

      lower_gen9_robust(b.shader);

      auto ifs = collect_txf_ifs(b.shader);
      ASSERT_EQ(ifs.size(), 1u);

      CfStats fast = count_list_stats(&ifs[0]->then_list);
      CfStats slow = count_list_stats(&ifs[0]->else_list);
      const unsigned taps = side * side;
      EXPECT_EQ(fast.txf_count, taps);
      EXPECT_EQ(fast.txf_no_clamp, taps);
      EXPECT_EQ(fast.bcsel_count, 0u);
      EXPECT_EQ(fast.uge_count, 0u);
      EXPECT_EQ(fast.desc_loads, 0u);

      EXPECT_EQ(slow.txf_count, taps);
      EXPECT_EQ(slow.txf_no_clamp, 0u);
      EXPECT_GE(slow.bcsel_count, taps);

      /* Exhaustive evaluation across valid, border, wraparound, and null. */
      std::vector<Gen9TexDesc> descs = {
         Gen9TexDesc::make(8, 8, 1, 1, AGX_TEXTURE_DIMENSION_2D, false),
         Gen9TexDesc::make(8, 8, 1, 1, AGX_TEXTURE_DIMENSION_2D, true),
         Gen9TexDesc::make(2, 2, 1, 1, AGX_TEXTURE_DIMENSION_2D, true),
         Gen9TexDesc::make_null(),
      };
      const uint32_t coords[] = {0, 1, 5, 6, 7, 8, UINT32_MAX - 1, UINT32_MAX};

      bool saw_fast = false;
      bool saw_slow = false;
      for (const auto &d : descs) {
         for (uint32_t x : coords) {
            for (uint32_t y : coords) {
               Gen9TxfEvaluator ev;
               ev.desc = d;
               ev.in_x = x;
               ev.in_y = y;
               ev.run(b.shader);
               ASSERT_EQ(ev.outputs.size(), 1u);

               Gen9TxfEvaluator::Value expected = {0, 0, 0, 0};
               for (unsigned dy = 0; dy < side; ++dy) {
                  for (unsigned dx = 0; dx < side; ++dx) {
                     auto tap = Gen9TxfEvaluator::ref_txf(
                        d, x + dx, y + dy, 0, 0, GLSL_SAMPLER_DIM_2D, false);
                     for (unsigned c = 0; c < 4; ++c)
                        expected[c] = uint32_t(expected[c] + tap[c]);
                  }
               }

               for (unsigned c = 0; c < 4; ++c)
                  EXPECT_EQ(ev.outputs[0][c], expected[c]);

               const bool expect_fast =
                  !d.is_null && d.width > (side - 1) && d.height > (side - 1) &&
                  x < d.width - (side - 1) && y < d.height - (side - 1);
               EXPECT_EQ(ev.fast_txfs, expect_fast ? taps : 0u);
               EXPECT_EQ(ev.slow_txfs, expect_fast ? 0u : taps);
               saw_fast |= expect_fast;
               saw_slow |= !expect_fast;
            }
         }
      }
      EXPECT_TRUE(saw_fast);
      EXPECT_TRUE(saw_slow);

      ralloc_free(b.shader);
   }
}

TEST(TxfBboxVersioning, WraparoundAndNullDescriptorEdgeCases)
{
   /* Test offsets [-2, -1, 0, +1, +2] and [+1, +2, +3] against wraparound
    * bases (0, 1, 2, UINT32_MAX - 1, UINT32_MAX) and widths (0=null, 2, 4, 5, 16). */
   const std::vector<std::vector<int>> offset_sets = {
      {-2, -1, 0, 1, 2},
      {0, 1, 2},
      {1, 2, 3},
   };

   for (const auto &offs : offset_sets) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wraparound txf");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *bx = nir_channel(&b, in, 0);
      nir_def *by = nir_channel(&b, in, 1);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);

      std::vector<nir_def *> reads;
      for (size_t i = 0; i < offs.size(); ++i) {
         nir_def *cx = offs[i] ? nir_iadd_imm(&b, bx, offs[i]) : bx;
         nir_tex_instr *t = make_txf(&b, handle, nir_vec2(&b, cx, by), lod0);
         reads.push_back(&t->def);
      }
      for (size_t i = 0; i < reads.size(); ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);

      auto ifs = collect_txf_ifs(b.shader);
      ASSERT_EQ(ifs.size(), 1u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).bcsel_count, 0u);

      std::vector<Gen9TexDesc> descs = {
         Gen9TexDesc::make_null(),
         Gen9TexDesc::make(2, 4, 1, 1, AGX_TEXTURE_DIMENSION_2D, true),
         Gen9TexDesc::make(4, 4, 1, 1, AGX_TEXTURE_DIMENSION_2D, true),
         Gen9TexDesc::make(5, 4, 1, 1, AGX_TEXTURE_DIMENSION_2D, false),
         Gen9TexDesc::make(16, 4, 1, 1, AGX_TEXTURE_DIMENSION_2D, true),
      };
      const uint32_t xvals[] = {0, 1, 2, 3, 12, 13, 14, 15, UINT32_MAX - 1, UINT32_MAX};

      for (const auto &d : descs) {
         for (uint32_t x : xvals) {
            Gen9TxfEvaluator ev;
            ev.desc = d;
            ev.in_x = x;
            ev.in_y = 1;
            ev.run(b.shader);
            ASSERT_EQ(ev.outputs.size(), offs.size());

            for (size_t i = 0; i < offs.size(); ++i) {
               uint32_t tx = x + uint32_t(offs[i]);
               auto exp = Gen9TxfEvaluator::ref_txf(
                  d, tx, 1, 0, 0, GLSL_SAMPLER_DIM_2D, false);
               for (unsigned c = 0; c < 4; ++c)
                  EXPECT_EQ(ev.outputs[i][c], exp[c]);
            }

            if (d.is_null) {
               EXPECT_EQ(ev.fast_txfs, 0u);
               EXPECT_EQ(ev.slow_txfs, offs.size());
            }
         }
      }

      /* Specifically assert bx = 0xFFFFFFFF with offsets [+1, +2, +3] takes
       * fast path on W=16 (since 0, 1, 2 are all in-bounds), while bx = 1 with
       * [-2..+2] takes slow path (since 1 + (-2) = 0xFFFFFFFF is OOB). */
      if (offs[0] == 1) {
         Gen9TxfEvaluator ev;
         ev.desc = Gen9TexDesc::make(16, 4, 1, 1, AGX_TEXTURE_DIMENSION_2D, false);
         ev.in_x = UINT32_MAX;
         ev.in_y = 1;
         ev.run(b.shader);
         EXPECT_EQ(ev.fast_txfs, offs.size());
      } else if (offs[0] == -2) {
         Gen9TxfEvaluator ev;
         ev.desc = Gen9TexDesc::make(16, 4, 1, 1, AGX_TEXTURE_DIMENSION_2D, true);
         ev.in_x = 1;
         ev.in_y = 1;
         ev.run(b.shader);
         EXPECT_EQ(ev.fast_txfs, 0u);
         EXPECT_EQ(ev.slow_txfs, offs.size());
      }

      ralloc_free(b.shader);
   }
}

TEST(TxfBboxVersioning, DisjointIor2x2TileCoords)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "ior 2x2 tile");
   nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                               nir_imm_int(&b, 0), .align_mul = 16);
   nir_def *x0 = nir_ishl_imm(&b, nir_channel(&b, in, 0), 1);
   nir_def *y0 = nir_ishl_imm(&b, nir_channel(&b, in, 1), 1);
   nir_def *x1 = nir_ior_imm(&b, x0, 1);
   nir_def *y1 = nir_ior_imm(&b, y0, 1);
   nir_def *handle =
      nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
   nir_def *lod0 = nir_imm_int(&b, 0);

   nir_def *coords[4] = {
      nir_vec2(&b, x0, y0),
      nir_vec2(&b, x1, y0),
      nir_vec2(&b, x0, y1),
      nir_vec2(&b, x1, y1),
   };
   nir_def *reads[4];
   for (unsigned i = 0; i < 4; ++i) {
      nir_tex_instr *t = make_txf(&b, handle, coords[i], lod0);
      reads[i] = &t->def;
   }
   for (unsigned i = 0; i < 4; ++i) {
      nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                     nir_imm_int(&b, 16 * (int)(i + 1)),
                     .write_mask = 15, .align_mul = 16);
   }
   b.shader->info.num_ssbos = 1;
   lower_gen9_robust(b.shader);

   auto ifs = collect_txf_ifs(b.shader);
   ASSERT_EQ(ifs.size(), 1u);
   EXPECT_EQ(count_list_stats(&ifs[0]->then_list).txf_no_clamp, 4u);
   EXPECT_EQ(count_list_stats(&ifs[0]->then_list).bcsel_count, 0u);

   Gen9TexDesc d = Gen9TexDesc::make(8, 8, 1, 1, AGX_TEXTURE_DIMENSION_2D, true);
   for (uint32_t gx : {0u, 3u, 4u, 0x7fffffffu}) {
      Gen9TxfEvaluator ev;
      ev.desc = d;
      ev.in_x = gx;
      ev.in_y = 1;
      ev.run(b.shader);
      ASSERT_EQ(ev.outputs.size(), 4u);
      uint32_t bx = gx << 1;
      uint32_t by = 2;
      for (unsigned i = 0; i < 4; ++i) {
         auto exp = Gen9TxfEvaluator::ref_txf(
            d, bx + (i & 1u), by + (i >> 1), 0, 0, GLSL_SAMPLER_DIM_2D, false);
         for (unsigned c = 0; c < 4; ++c)
            EXPECT_EQ(ev.outputs[i][c], exp[c]);
      }
      EXPECT_EQ(ev.fast_txfs, (gx < 4u) ? 4u : 0u);
   }

   ralloc_free(b.shader);
}

TEST(TxfBboxVersioning, ArrayAnd3DAndNonzeroLod)
{
   /* 2D_ARRAY with dynamic layer + dynamic LOD */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "2D array dynamic lod");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *bx = nir_channel(&b, in, 0);
      nir_def *by = nir_channel(&b, in, 1);
      nir_def *layer = nir_channel(&b, in, 2);
      nir_def *lod = nir_channel(&b, in, 3);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);

      nir_def *reads[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *cx = (i & 1u) ? nir_iadd_imm(&b, bx, 1) : bx;
         nir_def *cy = (i >> 1) ? nir_iadd_imm(&b, by, 1) : by;
         nir_tex_instr *t = make_txf(&b, handle, nir_vec3(&b, cx, cy, layer),
                                     lod, GLSL_SAMPLER_DIM_2D, true);
         reads[i] = &t->def;
      }
      for (unsigned i = 0; i < 4; ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);

      auto ifs = collect_txf_ifs(b.shader);
      ASSERT_EQ(ifs.size(), 1u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).txf_no_clamp, 4u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).bcsel_count, 0u);

      /* 16x16, 4 layers, 3 mip levels (16x16, 8x8, 4x4) */
      Gen9TexDesc d =
         Gen9TexDesc::make(16, 16, 4, 3, AGX_TEXTURE_DIMENSION_2D_ARRAY, true);

      /* Interior at lod=1 (8x8): x=5, y=5, layer=2 -> fast arm */
      Gen9TxfEvaluator ev;
      ev.desc = d;
      ev.in_x = 5;
      ev.in_y = 5;
      ev.in_z = 2;
      ev.in_lod = 1;
      ev.run(b.shader);
      EXPECT_EQ(ev.fast_txfs, 4u);
      for (unsigned i = 0; i < 4; ++i) {
         auto exp = Gen9TxfEvaluator::ref_txf(
            d, 5 + (i & 1u), 5 + (i >> 1), 2, 1, GLSL_SAMPLER_DIM_2D, true);
         for (unsigned c = 0; c < 4; ++c)
            EXPECT_EQ(ev.outputs[i][c], exp[c]);
      }

      /* OOB layer (layer = 4 >= 4) -> slow arm */
      ev.in_z = 4;
      ev.run(b.shader);
      EXPECT_EQ(ev.fast_txfs, 0u);
      EXPECT_EQ(ev.slow_txfs, 4u);
      for (unsigned i = 0; i < 4; ++i)
         EXPECT_EQ(ev.outputs[i][3], 1u);

      /* Wide layer (65536) must not truncate to layer 0 in fast arm! */
      ev.in_z = 65536;
      ev.run(b.shader);
      EXPECT_EQ(ev.fast_txfs, 0u);
      EXPECT_EQ(ev.slow_txfs, 4u);

      /* OOB lod (lod = 3 >= 3) -> slow arm */
      ev.in_z = 0;
      ev.in_lod = 3;
      ev.run(b.shader);
      EXPECT_EQ(ev.fast_txfs, 0u);
      EXPECT_EQ(ev.slow_txfs, 4u);

      /* At lod=2 (4x4), x=3 -> x+1=4 OOB at mip 2 -> MUST take slow arm! */
      ev.in_x = 3;
      ev.in_y = 1;
      ev.in_z = 0;
      ev.in_lod = 2;
      ev.run(b.shader);
      EXPECT_EQ(ev.fast_txfs, 0u);
      EXPECT_EQ(ev.slow_txfs, 4u);

      ralloc_free(b.shader);
   }

   /* 3D 4-tap stencil */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "3D txf stencil");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *bx = nir_channel(&b, in, 0);
      nir_def *by = nir_channel(&b, in, 1);
      nir_def *bz = nir_channel(&b, in, 2);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);

      nir_def *reads[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *cx = (i & 1u) ? nir_iadd_imm(&b, bx, 1) : bx;
         nir_def *cz = (i >> 1) ? nir_iadd_imm(&b, bz, 1) : bz;
         nir_tex_instr *t = make_txf(&b, handle, nir_vec3(&b, cx, by, cz),
                                     lod0, GLSL_SAMPLER_DIM_3D, false);
         reads[i] = &t->def;
      }
      for (unsigned i = 0; i < 4; ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);

      auto ifs = collect_txf_ifs(b.shader);
      ASSERT_EQ(ifs.size(), 1u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).txf_no_clamp, 4u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).bcsel_count, 0u);

      Gen9TexDesc d = Gen9TexDesc::make(8, 8, 4, 1, AGX_TEXTURE_DIMENSION_3D, false);
      Gen9TxfEvaluator ev;
      ev.desc = d;
      ev.in_x = 3;
      ev.in_y = 2;
      ev.in_z = 2;
      ev.run(b.shader);
      EXPECT_EQ(ev.fast_txfs, 4u);

      ev.in_z = 3; /* z + 1 == 4 OOB */
      ev.run(b.shader);
      EXPECT_EQ(ev.fast_txfs, 0u);
      EXPECT_EQ(ev.slow_txfs, 4u);

      ralloc_free(b.shader);
   }
}

TEST(TxfBboxVersioning, NegativeCasesNotVersioned)
{
   /* 1. Single txf and 2-tap txf are not versioned. */
   for (unsigned count : {1u, 2u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "small txf");
      nir_def *in = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 8);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);
      std::vector<nir_def *> reads;
      for (unsigned i = 0; i < count; ++i) {
         nir_def *cx = i ? nir_iadd_imm(&b, nir_channel(&b, in, 0), (int)i)
                         : nir_channel(&b, in, 0);
         nir_tex_instr *t =
            make_txf(&b, handle, nir_vec2(&b, cx, nir_channel(&b, in, 1)), lod0);
         reads.push_back(&t->def);
      }
      for (unsigned i = 0; i < count; ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);
      EXPECT_EQ(collect_txf_ifs(b.shader).size(), 0u);
      ralloc_free(b.shader);
   }

   /* 2. Mixed handles (2 of handle 0 + 2 of handle 1) are not versioned. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "mixed handles");
      nir_def *in = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 8);
      nir_def *h0 = nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *h1 = nir_bindless_image_agx(&b, nir_imm_int(&b, 1), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);
      nir_def *reads[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *cx = nir_iadd_imm(&b, nir_channel(&b, in, 0), (int)i);
         nir_tex_instr *t = make_txf(&b, (i & 1u) ? h1 : h0,
                                     nir_vec2(&b, cx, nir_channel(&b, in, 1)),
                                     lod0);
         reads[i] = &t->def;
      }
      for (unsigned i = 0; i < 4; ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);
      EXPECT_EQ(collect_txf_ifs(b.shader).size(), 0u);
      ralloc_free(b.shader);
   }

   /* 3. Non-robust G17P and Gen10 do not version. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "disabled versioning");
      nir_def *in = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 8);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);
      nir_def *reads[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *cx = nir_iadd_imm(&b, nir_channel(&b, in, 0), (int)i);
         nir_tex_instr *t = make_txf(
            &b, handle, nir_vec2(&b, cx, nir_channel(&b, in, 1)), lod0);
         reads[i] = &t->def;
      }
      for (unsigned i = 0; i < 4; ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader, mode == 0 ? 9 : 10, mode == 1);
      EXPECT_EQ(collect_txf_ifs(b.shader).size(), 0u);
      ralloc_free(b.shader);
   }

   /* 4. Barrier between taps prevents merging across the barrier. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "barrier splits taps");
      nir_def *in = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 8);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);
      nir_def *reads[4];
      for (unsigned i = 0; i < 4; ++i) {
         if (i == 2) {
            nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);
         }
         nir_def *cx = nir_iadd_imm(&b, nir_channel(&b, in, 0), (int)i);
         nir_tex_instr *t = make_txf(
            &b, handle, nir_vec2(&b, cx, nir_channel(&b, in, 1)), lod0);
         reads[i] = &t->def;
      }
      for (unsigned i = 0; i < 4; ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);
      EXPECT_EQ(collect_txf_ifs(b.shader).size(), 0u);
      ralloc_free(b.shader);
   }

   /* 5. LDS store_shared between taps DOES cluster (tile preload pattern). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "LDS preload taps");
      nir_def *in = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 8);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *cx = nir_iadd_imm(&b, nir_channel(&b, in, 0), (int)i);
         nir_tex_instr *t = make_txf(
            &b, handle, nir_vec2(&b, cx, nir_channel(&b, in, 1)), lod0);
         nir_store_shared(&b, &t->def, nir_imm_int(&b, 16 * (int)i),
                          .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.shared_size = 64;
      lower_gen9_robust(b.shader);
      auto ifs = collect_txf_ifs(b.shader);
      ASSERT_EQ(ifs.size(), 1u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).txf_no_clamp, 4u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).bcsel_count, 0u);
      ralloc_free(b.shader);
   }

   /* 6. Wide span (> 32) is not merged into one bounding box. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wide span");
      nir_def *in = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 8);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);
      const int offs[3] = {0, 1, 40};
      nir_def *reads[3];
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *cx = nir_iadd_imm(&b, nir_channel(&b, in, 0), offs[i]);
         nir_tex_instr *t = make_txf(
            &b, handle, nir_vec2(&b, cx, nir_channel(&b, in, 1)), lod0);
         reads[i] = &t->def;
      }
      for (unsigned i = 0; i < 3; ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);
      EXPECT_EQ(collect_txf_ifs(b.shader).size(), 0u);
      ralloc_free(b.shader);
   }
}

TEST(TxfBboxVersioning, ZeroCoordFastPathG17P)
{
   /* 1. txf(0, 0) at lod 0 on G17P: zero bounds ALU, zero descriptor loads! */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "G17P txf(0,0)");
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_tex_instr *t =
         make_txf(&b, handle, nir_imm_ivec2(&b, 0, 0), nir_imm_int(&b, 0));
      nir_store_ssbo(&b, &t->def, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                     .write_mask = 15, .align_mul = 16);
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);

      CfStats st = count_list_stats(&nir_shader_get_entrypoint(b.shader)->body);
      EXPECT_EQ(collect_txf_ifs(b.shader).size(), 0u);
      EXPECT_EQ(st.txf_count, 1u);
      EXPECT_EQ(st.bcsel_count, 0u);
      EXPECT_EQ(st.uge_count, 0u);
      EXPECT_EQ(st.desc_loads, 0u);

      /* Verify both non-null and null descriptor return exact values. */
      for (const auto &d : {
              Gen9TexDesc::make(4, 4, 1, 1, AGX_TEXTURE_DIMENSION_2D, true),
              Gen9TexDesc::make_null(),
           }) {
         Gen9TxfEvaluator ev;
         ev.desc = d;
         ev.run(b.shader);
         ASSERT_EQ(ev.outputs.size(), 1u);
         auto exp = Gen9TxfEvaluator::ref_txf(d, 0, 0, 0, 0,
                                              GLSL_SAMPLER_DIM_2D, false);
         for (unsigned c = 0; c < 4; ++c)
            EXPECT_EQ(ev.outputs[0][c], exp[c]);
      }

      ralloc_free(b.shader);
   }

   /* 2. txf(0, 0, 0) on 2D_ARRAY at lod 0 on G17P: zero bounds ALU/loads. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "G17P array txf(0,0,0)");
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_tex_instr *t = make_txf(&b, handle, nir_imm_ivec3(&b, 0, 0, 0),
                                  nir_imm_int(&b, 0), GLSL_SAMPLER_DIM_2D, true);
      nir_store_ssbo(&b, &t->def, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                     .write_mask = 15, .align_mul = 16);
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);

      CfStats st = count_list_stats(&nir_shader_get_entrypoint(b.shader)->body);
      EXPECT_EQ(st.txf_count, 1u);
      EXPECT_EQ(st.bcsel_count, 0u);
      EXPECT_EQ(st.uge_count, 0u);
      EXPECT_EQ(st.desc_loads, 0u);
      ralloc_free(b.shader);
   }

   /* 3. txf(0, 0) with dynamic lod MUST still check lod < levels! */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "G17P txf(0,0) dyn lod");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_tex_instr *t = make_txf(&b, handle, nir_imm_ivec2(&b, 0, 0),
                                  nir_channel(&b, in, 3));
      nir_store_ssbo(&b, &t->def, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                     .write_mask = 15, .align_mul = 16);
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);

      CfStats st = count_list_stats(&nir_shader_get_entrypoint(b.shader)->body);
      EXPECT_EQ(st.uge_count, 1u); /* Only lod >= levels, no x/y checks. */

      Gen9TexDesc d = Gen9TexDesc::make(8, 8, 1, 2, AGX_TEXTURE_DIMENSION_2D, true);
      for (uint32_t lod : {0u, 1u, 2u, 100u}) {
         Gen9TxfEvaluator ev;
         ev.desc = d;
         ev.in_lod = lod;
         ev.run(b.shader);
         ASSERT_EQ(ev.outputs.size(), 1u);
         auto exp = Gen9TxfEvaluator::ref_txf(d, 0, 0, 0, lod,
                                              GLSL_SAMPLER_DIM_2D, false);
         for (unsigned c = 0; c < 4; ++c)
            EXPECT_EQ(ev.outputs[0][c], exp[c]);
      }

      ralloc_free(b.shader);
   }

   /* 4. txf(x, 0) at lod 0: only checks x (1 uge), drops y check. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "G17P txf(x,0)");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_tex_instr *t = make_txf(
         &b, handle, nir_vec2(&b, nir_channel(&b, in, 0), nir_imm_int(&b, 0)),
         nir_imm_int(&b, 0));
      nir_store_ssbo(&b, &t->def, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                     .write_mask = 15, .align_mul = 16);
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);

      CfStats st = count_list_stats(&nir_shader_get_entrypoint(b.shader)->body);
      EXPECT_EQ(st.uge_count, 1u);

      for (const auto &d : {
              Gen9TexDesc::make(4, 4, 1, 1, AGX_TEXTURE_DIMENSION_2D, true),
              Gen9TexDesc::make_null(),
           }) {
         for (uint32_t x : {0u, 3u, 4u, UINT32_MAX}) {
            Gen9TxfEvaluator ev;
            ev.desc = d;
            ev.in_x = x;
            ev.run(b.shader);
            ASSERT_EQ(ev.outputs.size(), 1u);
            auto exp = Gen9TxfEvaluator::ref_txf(d, x, 0, 0, 0,
                                                 GLSL_SAMPLER_DIM_2D, false);
            for (unsigned c = 0; c < 4; ++c)
               EXPECT_EQ(ev.outputs[0][c], exp[c]);
         }
      }

      ralloc_free(b.shader);
   }
}

TEST(TxfBboxVersioning, MultiClusterCapAndInterleavedDualTexture)
{
   /* 1. 18 vec4 taps split into 2 bounded clusters (9 + 9) rather than 1 huge
    *    cluster that would spike register pressure. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "18-tap multi-cluster");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *bx = nir_channel(&b, in, 0);
      nir_def *by = nir_channel(&b, in, 1);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);

      nir_def *acc = nullptr;
      for (unsigned i = 0; i < 18; ++i) {
         nir_def *cx = nir_iadd_imm(&b, bx, (int)(i % 6));
         nir_def *cy = nir_iadd_imm(&b, by, (int)(i / 6));
         nir_tex_instr *t = make_txf(&b, handle, nir_vec2(&b, cx, cy), lod0);
         acc = acc ? nir_iadd(&b, acc, &t->def) : &t->def;
      }
      nir_store_ssbo(&b, acc, nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                     .write_mask = 15, .align_mul = 16);
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);

      auto ifs = collect_txf_ifs(b.shader);
      ASSERT_EQ(ifs.size(), 2u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).txf_no_clamp, 9u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).bcsel_count, 0u);
      EXPECT_EQ(count_list_stats(&ifs[1]->then_list).txf_no_clamp, 9u);
      EXPECT_EQ(count_list_stats(&ifs[1]->then_list).bcsel_count, 0u);

      Gen9TexDesc d =
         Gen9TexDesc::make(16, 16, 1, 1, AGX_TEXTURE_DIMENSION_2D, false);
      for (uint32_t x : {0u, 10u, 11u, UINT32_MAX}) {
         Gen9TxfEvaluator ev;
         ev.desc = d;
         ev.in_x = x;
         ev.in_y = 2;
         ev.run(b.shader);
         ASSERT_EQ(ev.outputs.size(), 1u);
         Gen9TxfEvaluator::Value exp = {0, 0, 0, 0};
         for (unsigned i = 0; i < 18; ++i) {
            auto tap = Gen9TxfEvaluator::ref_txf(
               d, x + (i % 6), 2 + (i / 6), 0, 0, GLSL_SAMPLER_DIM_2D, false);
            for (unsigned c = 0; c < 4; ++c)
               exp[c] = uint32_t(exp[c] + tap[c]);
         }
         for (unsigned c = 0; c < 4; ++c)
            EXPECT_EQ(ev.outputs[0][c], exp[c]);
      }
      ralloc_free(b.shader);
   }

   /* 2. Bilateral-blur pattern alternating two textures (texA, texB) for 4
    *    taps each clusters BOTH textures independently. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "dual-tex bilateral");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *bx = nir_channel(&b, in, 0);
      nir_def *by = nir_channel(&b, in, 1);
      nir_def *hA = nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *hB = nir_bindless_image_agx(&b, nir_imm_int(&b, 1), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);

      nir_def *acc = nullptr;
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *cx = (i & 1u) ? nir_iadd_imm(&b, bx, 1) : bx;
         nir_def *cy = (i >> 1) ? nir_iadd_imm(&b, by, 1) : by;
         nir_def *coord = nir_vec2(&b, cx, cy);
         nir_tex_instr *tA = make_txf(&b, hA, coord, lod0);
         nir_tex_instr *tB = make_txf(&b, hB, coord, lod0);
         nir_def *sum = nir_iadd(&b, &tA->def, &tB->def);
         acc = acc ? nir_iadd(&b, acc, sum) : sum;
      }
      nir_store_ssbo(&b, acc, nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                     .write_mask = 15, .align_mul = 16);
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);

      auto ifs = collect_txf_ifs(b.shader);
      ASSERT_EQ(ifs.size(), 2u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).txf_no_clamp, 4u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).bcsel_count, 0u);
      EXPECT_EQ(count_list_stats(&ifs[1]->then_list).txf_no_clamp, 4u);
      EXPECT_EQ(count_list_stats(&ifs[1]->then_list).bcsel_count, 0u);
      ralloc_free(b.shader);
   }
}

TEST(TxfBboxVersioning, MultiTermLinearAndShiftedCoords)
{
   /* 1. Commutative/reassociated 2-term additive coords (wg + lid + delta)
    *    with non-minimum first tap. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "2-term additive txf");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *wg_x = nir_channel(&b, in, 0);
      nir_def *lid_x = nir_channel(&b, in, 1);
      nir_def *wg_y = nir_channel(&b, in, 2);
      nir_def *lid_y = nir_channel(&b, in, 3);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);

      nir_def *cxs[4] = {
         nir_iadd(&b, nir_iadd_imm(&b, wg_x, 1), lid_x),               /* +1 (first) */
         nir_iadd(&b, wg_x, lid_x),                                    /* +0 (min)   */
         nir_iadd(&b, nir_iadd_imm(&b, lid_x, 2), wg_x),               /* +2         */
         nir_iadd(&b, nir_iadd_imm(&b, wg_x, 1), nir_iadd_imm(&b, lid_x, 2)), /* +3 */
      };
      nir_def *cys[4] = {
         nir_iadd(&b, wg_y, lid_y),
         nir_iadd(&b, lid_y, wg_y),
         nir_iadd(&b, nir_iadd_imm(&b, wg_y, 1), lid_y),
         nir_iadd(&b, wg_y, nir_iadd_imm(&b, lid_y, 1)),
      };

      nir_def *reads[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_tex_instr *t =
            make_txf(&b, handle, nir_vec2(&b, cxs[i], cys[i]), lod0);
         reads[i] = &t->def;
      }
      for (unsigned i = 0; i < 4; ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);

      auto ifs = collect_txf_ifs(b.shader);
      ASSERT_EQ(ifs.size(), 1u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).txf_no_clamp, 4u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).bcsel_count, 0u);

      const uint32_t dxs[4] = {1u, 0u, 2u, 3u};
      const uint32_t dys[4] = {0u, 0u, 1u, 1u};
      std::vector<Gen9TexDesc> descs = {
         Gen9TexDesc::make(8, 8, 1, 1, AGX_TEXTURE_DIMENSION_2D, true),
         Gen9TexDesc::make(3, 3, 1, 1, AGX_TEXTURE_DIMENSION_2D, false),
         Gen9TexDesc::make_null(),
      };
      const std::array<std::array<uint32_t, 4>, 6> cases = {{
         {1u, 1u, 2u, 1u},                 /* interior -> fast on 8x8 */
         {3u, 2u, 4u, 2u},                 /* x_min=5, x_max=8 -> slow */
         {UINT32_MAX - 1u, 3u, 0u, 2u},    /* wrapped wg+lid=1 -> fast on 8x8 */
         {UINT32_MAX, 0u, 0u, 0u},         /* wrapped x_min=UINT32_MAX -> slow */
         {0u, 4u, 0u, 6u},                 /* interior x=4..7, y=6..7 -> fast */
         {0u, 4u, 0u, 7u},                 /* y_max=8 -> slow */
      }};

      bool saw_fast = false, saw_slow = false;
      for (const auto &d : descs) {
         for (const auto &tc : cases) {
            Gen9TxfEvaluator ev;
            ev.desc = d;
            ev.in_x = tc[0];
            ev.in_y = tc[1];
            ev.in_z = tc[2];
            ev.in_lod = tc[3];
            ev.run(b.shader);
            ASSERT_EQ(ev.outputs.size(), 4u);

            uint32_t bx = tc[0] + tc[1];
            uint32_t by = tc[2] + tc[3];
            for (unsigned i = 0; i < 4; ++i) {
               auto exp = Gen9TxfEvaluator::ref_txf(
                  d, bx + dxs[i], by + dys[i], 0, 0, GLSL_SAMPLER_DIM_2D, false);
               for (unsigned c = 0; c < 4; ++c)
                  EXPECT_EQ(ev.outputs[i][c], exp[c]);
            }

            const bool expect_fast =
               !d.is_null && d.width > 3u && d.height > 1u &&
               bx < d.width - 3u && by < d.height - 1u;
            EXPECT_EQ(ev.fast_txfs, expect_fast ? 4u : 0u);
            EXPECT_EQ(ev.slow_txfs, expect_fast ? 0u : 4u);
            saw_fast |= expect_fast;
            saw_slow |= !expect_fast;
         }
      }
      EXPECT_TRUE(saw_fast);
      EXPECT_TRUE(saw_slow);
      ralloc_free(b.shader);
   }

   /* 2. Subtractive 2-term coordinates (a - b) with offsets on both sides. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "2-term subtractive txf");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *a = nir_channel(&b, in, 0);
      nir_def *off = nir_channel(&b, in, 1);
      nir_def *by = nir_channel(&b, in, 2);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);

      nir_def *cxs[4] = {
         nir_isub(&b, nir_iadd_imm(&b, a, 2), off),   /* (a - off) + 2 */
         nir_isub(&b, a, nir_iadd_imm(&b, off, 1)),   /* (a - off) - 1 */
         nir_isub(&b, a, nir_iadd_imm(&b, off, -1)),  /* (a - off) + 1 */
         nir_isub(&b, a, off),                        /* (a - off) + 0 */
      };
      const int32_t dxs[4] = {2, -1, 1, 0};

      nir_def *reads[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_tex_instr *t =
            make_txf(&b, handle, nir_vec2(&b, cxs[i], by), lod0);
         reads[i] = &t->def;
      }
      for (unsigned i = 0; i < 4; ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);

      auto ifs = collect_txf_ifs(b.shader);
      ASSERT_EQ(ifs.size(), 1u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).txf_no_clamp, 4u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).bcsel_count, 0u);

      Gen9TexDesc d = Gen9TexDesc::make(10, 4, 1, 1, AGX_TEXTURE_DIMENSION_2D, true);
      const std::array<std::array<uint32_t, 2>, 5> pairs = {{
         {5u, 2u},          /* a-off=3 -> taps 2..5 -> fast */
         {2u, 2u},          /* a-off=0 -> tap -1 wraps -> slow */
         {1u, 3u},          /* a-off=-2 -> wraps -> slow */
         {10u, 2u},         /* a-off=8 -> tap +2=10 OOB -> slow */
         {9u, 2u},          /* a-off=7 -> taps 6..9 -> fast */
      }};
      for (const auto &p : pairs) {
         Gen9TxfEvaluator ev;
         ev.desc = d;
         ev.in_x = p[0];
         ev.in_y = p[1];
         ev.in_z = 1;
         ev.run(b.shader);
         ASSERT_EQ(ev.outputs.size(), 4u);
         uint32_t base = p[0] - p[1];
         for (unsigned i = 0; i < 4; ++i) {
            auto exp = Gen9TxfEvaluator::ref_txf(
               d, base + uint32_t(dxs[i]), 1, 0, 0, GLSL_SAMPLER_DIM_2D, false);
            for (unsigned c = 0; c < 4; ++c)
               EXPECT_EQ(ev.outputs[i][c], exp[c]);
         }
         const bool expect_fast = uint32_t(base - 1u) < (10u - 3u);
         EXPECT_EQ(ev.fast_txfs, expect_fast ? 4u : 0u);
      }
      ralloc_free(b.shader);
   }

   /* 3. Shifted 2x-downsample stencil: 2*(gx+1), 2*gx, (2*gx)|1, (2*(gx+1))|1 */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shifted 2x downsample txf");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *gx = nir_channel(&b, in, 0);
      nir_def *by = nir_channel(&b, in, 1);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);

      nir_def *x0 = nir_ishl_imm(&b, gx, 1);
      nir_def *x2 = nir_ishl_imm(&b, nir_iadd_imm(&b, gx, 1), 1);
      nir_def *cxs[4] = {
         x2,                       /* delta +2 (first, non-min) */
         x0,                       /* delta  0 (min)            */
         nir_ior_imm(&b, x0, 1),   /* delta +1                  */
         nir_ior_imm(&b, x2, 1),   /* delta +3                  */
      };
      const uint32_t dxs[4] = {2u, 0u, 1u, 3u};

      nir_def *reads[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_tex_instr *t =
            make_txf(&b, handle, nir_vec2(&b, cxs[i], by), lod0);
         reads[i] = &t->def;
      }
      for (unsigned i = 0; i < 4; ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      lower_gen9_robust(b.shader);

      auto ifs = collect_txf_ifs(b.shader);
      ASSERT_EQ(ifs.size(), 1u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).txf_no_clamp, 4u);
      EXPECT_EQ(count_list_stats(&ifs[0]->then_list).bcsel_count, 0u);

      Gen9TexDesc d = Gen9TexDesc::make(8, 4, 1, 1, AGX_TEXTURE_DIMENSION_2D, true);
      for (uint32_t gxv : {0u, 2u, 3u, 4u, 0x7fffffffu, 0x80000000u, UINT32_MAX}) {
         Gen9TxfEvaluator ev;
         ev.desc = d;
         ev.in_x = gxv;
         ev.in_y = 1;
         ev.run(b.shader);
         ASSERT_EQ(ev.outputs.size(), 4u);
         uint32_t base = gxv << 1;
         for (unsigned i = 0; i < 4; ++i) {
            auto exp = Gen9TxfEvaluator::ref_txf(
               d, base + dxs[i], 1, 0, 0, GLSL_SAMPLER_DIM_2D, false);
            for (unsigned c = 0; c < 4; ++c)
               EXPECT_EQ(ev.outputs[i][c], exp[c]);
         }
         const bool expect_fast = base < (8u - 3u);
         EXPECT_EQ(ev.fast_txfs, expect_fast ? 4u : 0u);
      }
      ralloc_free(b.shader);
   }

   /* 4. Negative controls: self-cancelling zero coords (isub(a, a), 0) must
    *    not trigger an empty predicate, mismatched signs (a - b vs b - a) must
    *    not cluster, and 3 isolated taps across separate blocks must fast-out. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "self-cancelling zero txf");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *a = nir_channel(&b, in, 0);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);
      nir_def *zero_sub = nir_isub(&b, a, a);
      nir_def *reads[3];
      for (unsigned i = 0; i < 3; ++i) {
         nir_tex_instr *t = make_txf(
            &b, handle, nir_vec2(&b, zero_sub, nir_imm_int(&b, 0)), lod0);
         reads[i] = &t->def;
      }
      for (unsigned i = 0; i < 3; ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      EXPECT_FALSE(agx_nir_opt_txf_bounds(b.shader));
      nir_validate_shader(b.shader, "after self-cancelling zero txf");
      ralloc_free(b.shader);
   }

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "mismatched sign txf");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *a = nir_channel(&b, in, 0);
      nir_def *off = nir_channel(&b, in, 1);
      nir_def *by = nir_channel(&b, in, 2);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);
      nir_def *cxs[3] = {
         nir_iadd(&b, a, off),
         nir_isub(&b, a, off),
         nir_isub(&b, off, a),
      };
      nir_def *reads[3];
      for (unsigned i = 0; i < 3; ++i) {
         nir_tex_instr *t =
            make_txf(&b, handle, nir_vec2(&b, cxs[i], by), lod0);
         reads[i] = &t->def;
      }
      for (unsigned i = 0; i < 3; ++i) {
         nir_store_ssbo(&b, reads[i], nir_imm_int(&b, 0),
                        nir_imm_int(&b, 16 * (int)(i + 1)),
                        .write_mask = 15, .align_mul = 16);
      }
      b.shader->info.num_ssbos = 1;
      EXPECT_FALSE(agx_nir_opt_txf_bounds(b.shader));
      nir_validate_shader(b.shader, "after mismatched sign txf");
      ralloc_free(b.shader);
   }

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cross-block isolated txf");
      nir_def *in = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 16);
      nir_def *bx = nir_channel(&b, in, 0);
      nir_def *by = nir_channel(&b, in, 1);
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, in, 2), 0);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
      nir_def *lod0 = nir_imm_int(&b, 0);

      nir_tex_instr *t0 = make_txf(&b, handle, nir_vec2(&b, bx, by), lod0);
      nir_store_ssbo(&b, &t0->def, nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                     .write_mask = 15, .align_mul = 16);
      nir_push_if(&b, cond);
      nir_tex_instr *t1 = make_txf(
         &b, handle, nir_vec2(&b, nir_iadd_imm(&b, bx, 1), by), lod0);
      nir_store_ssbo(&b, &t1->def, nir_imm_int(&b, 0), nir_imm_int(&b, 32),
                     .write_mask = 15, .align_mul = 16);
      nir_pop_if(&b, NULL);
      nir_tex_instr *t2 = make_txf(
         &b, handle, nir_vec2(&b, nir_iadd_imm(&b, bx, 2), by), lod0);
      nir_store_ssbo(&b, &t2->def, nir_imm_int(&b, 0), nir_imm_int(&b, 48),
                     .write_mask = 15, .align_mul = 16);

      b.shader->info.num_ssbos = 1;
      EXPECT_FALSE(agx_nir_opt_txf_bounds(b.shader));
      nir_validate_shader(b.shader, "after cross-block isolated txf");
      ralloc_free(b.shader);
   }
}
