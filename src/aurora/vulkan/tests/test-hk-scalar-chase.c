/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Matchers in hk_shader.c that walk ALU sources with nir_scalar_chase_alu_src
 * must only do so through scalar-input opcodes they recognize. Each case
 * checks the transformation result, so it holds for release builds too.
 */
#include "../hk_shader.c"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static nir_builder
make_shader(const char *name)
{
   return nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "%s", name);
}

static nir_def *
load_descriptor(nir_builder *b, unsigned offset_B)
{
   nir_def *set = nir_load_preamble(b, 1, 64, .base = 0);
   return nir_load_global_constant(
      b, 4, 32, nir_iadd_imm(b, set, offset_B),
      .access = (enum gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                      ACCESS_BUFFER_DESCRIPTOR_AGX),
      .align_mul = 16);
}

/* pack_64_2x32 of `src` with its own source swizzle (lo, hi). */
static nir_def *
pack_swizzled(nir_builder *b, nir_def *src, unsigned lo, unsigned hi)
{
   nir_alu_instr *alu = nir_alu_instr_create(b->shader, nir_op_pack_64_2x32);
   alu->src[0].src = nir_src_for_ssa(src);
   alu->src[0].swizzle[0] = lo;
   alu->src[0].swizzle[1] = hi;
   nir_def_init(&alu->instr, &alu->def, 1, 64);
   nir_builder_instr_insert(b, &alu->instr);
   return &alu->def;
}

enum desc_case {
   SPLIT_XY,      /* pack_64_2x32_split(d.x, d.y): positive control */
   UNSPLIT_XY,    /* pack_64_2x32(d.xy) */
   UNSPLIT_YX,    /* pack_64_2x32(d.yx) */
   UNSPLIT_XX,    /* pack_64_2x32(d.xx) */
   REVERSED_VEC,  /* pack_64_2x32(vec2(d.y, d.x).yx) */
   OTHER_HIGH,    /* pack_64_2x32(vec2(d.x, e.y)), e another descriptor */
};

/* Lower a readonly, reorderable hard-fault bounded load whose bound is the
 * descriptor's size word, and report whether its data load may speculate. */
static bool
bounded_load_speculates(enum desc_case c)
{
   nir_builder b = make_shader("bounded-descriptor");
   nir_def *d = load_descriptor(&b, 0);
   nir_def *base;
   switch (c) {
   case SPLIT_XY:
      base = nir_pack_64_2x32_split(&b, nir_channel(&b, d, 0),
                                    nir_channel(&b, d, 1));
      break;
   case UNSPLIT_XY:
      base = pack_swizzled(&b, d, 0, 1);
      break;
   case UNSPLIT_YX:
      base = pack_swizzled(&b, d, 1, 0);
      break;
   case UNSPLIT_XX:
      base = pack_swizzled(&b, d, 0, 0);
      break;
   case REVERSED_VEC:
      base = pack_swizzled(
         &b, nir_vec2(&b, nir_channel(&b, d, 1), nir_channel(&b, d, 0)), 1, 0);
      break;
   case OTHER_HIGH:
   default: {
      nir_def *e = load_descriptor(&b, 16);
      base = pack_swizzled(
         &b, nir_vec2(&b, nir_channel(&b, d, 0), nir_channel(&b, e, 1)), 0, 1);
      break;
   }
   }

   nir_def *bound = nir_channel(&b, d, 2);
   nir_def *offset = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *v = nir_load_global_constant_bounded(
      &b, 1, 32, base, offset, bound,
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
      .align_mul = 4);
   nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 8),
                    .align_mul = 4);
   nir_validate_shader(b.shader, "bounded-descriptor setup");

   nir_intrinsic_instr *bounded = nir_def_as_intrinsic(v);
   lower_load_global_bounded(&b, bounded, false);
   nir_validate_shader(b.shader, "bounded-descriptor lowered");

   bool found = false, speculates = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *ld = nir_instr_as_intrinsic(instr);
         if (ld->intrinsic != nir_intrinsic_load_global_constant ||
             (nir_intrinsic_access(ld) & ACCESS_BUFFER_DESCRIPTOR_AGX))
            continue;
         CHECK(!found);
         found = true;
         speculates = nir_intrinsic_access(ld) & ACCESS_CAN_SPECULATE;
      }
   }
   CHECK(found);
   ralloc_free(b.shader);
   return speculates;
}

static void
test_bounded_descriptor_pack(void)
{
   CHECK(bounded_load_speculates(SPLIT_XY));
   CHECK(bounded_load_speculates(UNSPLIT_XY));
   CHECK(!bounded_load_speculates(UNSPLIT_YX));
   CHECK(!bounded_load_speculates(UNSPLIT_XX));
   CHECK(bounded_load_speculates(REVERSED_VEC));
   CHECK(!bounded_load_speculates(OTHER_HIGH));
}

/* Operand `i` of `alu`, with moves resolved. */
static nir_scalar
resolved_operand(nir_alu_instr *alu, unsigned i)
{
   return nir_scalar_resolved(alu->src[i].src.ssa, alu->src[i].swizzle[0]);
}

/* Lower one storage image store whose PBE byte offset is `offset_of(x)` and
 * check its record index. With `expect_shift`, the index is the original byte
 * offset shifted right by the record size; otherwise it is imul(x, 3). */
static void
check_pbe_record(nir_def *(*offset_of)(nir_builder *, nir_def *),
                 bool expect_shift)
{
   nir_builder b = make_shader("pbe-record");
   nir_def *x = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *offset = offset_of(&b, x);
   nir_def *handle = nir_bindless_image_agx(&b, offset, .desc_set = 0);
   nir_bindless_image_store(&b, handle, nir_imm_ivec4(&b, 0, 0, 0, 0),
                            nir_imm_int(&b, 0), nir_imm_vec4(&b, 0, 0, 0, 0),
                            nir_imm_int(&b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
                            .src_type = nir_type_float32);
   nir_validate_shader(b.shader, "pbe-record setup");

   CHECK(nir_shader_intrinsics_pass(b.shader, hk_g17p_lower_storage_records,
                                    nir_metadata_control_flow, NULL));
   nir_validate_shader(b.shader, "pbe-record lowered");

   bool found = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic != nir_intrinsic_bindless_image_store)
            continue;
         nir_intrinsic_instr *h = nir_src_as_intrinsic(store->src[0]);
         CHECK(h && h->intrinsic == nir_intrinsic_bindless_image_agx);
         nir_alu_instr *rec = nir_def_as_alu_or_null(h->src[0].ssa);
         CHECK(rec);
         CHECK(!found);
         found = true;

         CHECK(rec->op == (expect_shift ? nir_op_ushr : nir_op_imul));
         nir_scalar src0 = resolved_operand(rec, 0);
         nir_scalar src1 = resolved_operand(rec, 1);
         if (expect_shift) {
            CHECK(src0.def == offset && src0.comp == 0);
            CHECK(nir_scalar_is_const(src1) &&
                  nir_scalar_as_uint(src1) ==
                     util_logbase2(HK_G17P_PBE_RECORD_SIZE));
         } else {
            CHECK(src0.def == x && src0.comp == 0);
            CHECK(nir_scalar_is_const(src1) && nir_scalar_as_uint(src1) == 3);
         }
      }
   }
   CHECK(found);
   ralloc_free(b.shader);
}

static nir_def *
aligned_multiply(nir_builder *b, nir_def *x)
{
   return nir_imul_imm(b, x, 3 * HK_G17P_PBE_RECORD_SIZE);
}

static nir_def *
unary_offset(nir_builder *b, nir_def *x)
{
   return nir_bitfield_reverse(b, x);
}

static void
test_pbe_record(void)
{
   check_pbe_record(aligned_multiply, false);
   check_pbe_record(unary_offset, true);
}

/* agx3_push_read_dwords for one root read at load_root_agx + offset_of(). */
static uint64_t
root_push_reads(nir_def *(*offset_of)(nir_builder *, uint32_t), uint32_t off)
{
   nir_builder b = make_shader("root-reads");
   nir_def *addr =
      nir_iadd(&b, nir_load_root_agx(&b), offset_of(&b, off));
   nir_def *v = nir_load_global_constant(&b, 1, 32, addr, .align_mul = 4);
   nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 0),
                    .align_mul = 4);
   nir_validate_shader(b.shader, "root-reads");

   uint64_t dynbuf = 0, push = 0;
   hk_nir_root_reads(b.shader, &dynbuf, &push, NULL);
   ralloc_free(b.shader);
   return push;
}

/* u2u64(iadd(off - 4, 4)): a widened constant sum. */
static nir_def *
widened_sum(nir_builder *b, uint32_t off)
{
   return nir_u2u64(b, nir_iadd(b, nir_imm_int(b, off - 4), nir_imm_int(b, 4)));
}

/* pack_64_2x32(vec2(off, 0)): not an offset form the classifier knows. */
static nir_def *
packed_offset(nir_builder *b, uint32_t off)
{
   return nir_pack_64_2x32(b, nir_imm_ivec2(b, off, 0));
}

static bool
root_cs_reads_group_count(nir_def *(*offset_of)(nir_builder *, uint32_t),
                          uint32_t off, unsigned size_B)
{
   nir_builder b = make_shader("root-cs-gc");
   nir_def *addr =
      nir_iadd(&b, nir_load_root_agx(&b), offset_of(&b, off));
   nir_def *v = nir_load_global_constant(&b, size_B / 4, 32, addr,
                                         .align_mul = 4);
   nir_store_global(&b, v, nir_load_preamble(&b, 1, 64, .base = 0),
                    .align_mul = 4);
   nir_validate_shader(b.shader, "root-cs-gc");

   uint64_t dynbuf = 0, push = 0;
   bool cs_reads_group_count = true;
   hk_nir_root_reads(b.shader, &dynbuf, &push, &cs_reads_group_count);
   ralloc_free(b.shader);
   return cs_reads_group_count;
}

static void
test_root_reads(void)
{
   const uint32_t push_B = hk_root_descriptor_offset(push);
   const uint32_t gc_B = hk_root_descriptor_offset(cs.group_count_addr);
   const uint32_t bg_B = hk_root_descriptor_offset(cs.base_group);
   const uint32_t set0_B = hk_root_descriptor_offset(sets);
   CHECK(root_push_reads(widened_sum, push_B + 8) == BITFIELD64_BIT(2));
   CHECK(root_push_reads(packed_offset, push_B + 8) == UINT64_MAX);

   /* Pure compute reads of base_group, set pointers, or push constants must
    * not mark cs_reads_group_count; reading cs.group_count_addr (directly or
    * overlapping) or using an opaque root offset must mark it conservatively. */
   CHECK(!root_cs_reads_group_count(widened_sum, bg_B, 12));
   CHECK(!root_cs_reads_group_count(widened_sum, set0_B, 8));
   CHECK(!root_cs_reads_group_count(widened_sum, push_B, 16));
   CHECK(root_cs_reads_group_count(widened_sum, gc_B, 8));
   CHECK(root_cs_reads_group_count(widened_sum, gc_B - 4, 8));
   CHECK(root_cs_reads_group_count(packed_offset, bg_B, 4));
}

static bool
eval_check_in_bounds_amul(uint32_t index, uint32_t stride, uint32_t bound)
{
   nir_builder b = make_shader("check-in-bounds-wrap");
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *offset = nir_amul(&b, nir_imm_int(&b, index),
                              nir_imm_int(&b, stride));
   nir_def *v = nir_load_global_bounded(&b, 1, 32, base, offset,
                                        nir_imm_int(&b, bound), .align_mul = 4);
   nir_intrinsic_instr *bounded = nir_def_as_intrinsic(v);
   nir_def *in_bounds = check_in_bounds(&b, bounded);
   nir_store_global(&b, nir_b2i32(&b, in_bounds),
                    nir_load_preamble(&b, 1, 64, .base = 8), .align_mul = 4);
   nir_instr_remove(&bounded->instr);
   nir_validate_shader(b.shader, "check-in-bounds-wrap setup");

   nir_opt_constant_folding(b.shader);
   nir_validate_shader(b.shader, "check-in-bounds-wrap folded");

   bool found = false;
   uint32_t result = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
         if (st->intrinsic != nir_intrinsic_store_global)
            continue;
         CHECK(!found);
         found = true;
         CHECK(nir_src_is_const(st->src[0]));
         result = nir_src_as_uint(st->src[0]);
      }
   }
   CHECK(found);
   ralloc_free(b.shader);
   return result != 0;
}

static void
test_check_in_bounds_wrap(void)
{
   /* 0x80000008 * 4 wraps mod 2^32 to byte offset 32, which is in-bounds of
    * a 4096-byte SSBO for a 4-byte load. */
   CHECK(eval_check_in_bounds_amul(0x80000008u, 4, 4096));
   /* 0x800003ff * 4 wraps to 4092 (last valid 4-byte load in 4096 bytes). */
   CHECK(eval_check_in_bounds_amul(0x800003ffu, 4, 4096));
   /* 0x80000400 * 4 wraps to 4096 (out-of-bounds). */
   CHECK(!eval_check_in_bounds_amul(0x80000400u, 4, 4096));
   /* Bound smaller than load_size must always reject. */
   CHECK(!eval_check_in_bounds_amul(0u, 4, 2));
}

static void
test_local_read_input_attachment_intrinsics(void)
{
   /* Color input attachment lowered by vk_nir_lower_input_attachment_loads(). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "ia-color");
      const struct glsl_type *subpass_t =
         glsl_image_type(GLSL_SAMPLER_DIM_SUBPASS, false, GLSL_TYPE_FLOAT);
      nir_variable *var =
         nir_variable_create(b.shader, nir_var_image, subpass_t, "ia0");
      var->data.index = 1;
      var->data.descriptor_set = 0;
      var->data.binding = 2;

      nir_deref_instr *deref = nir_build_deref_var(&b, var);
      nir_def *val = nir_image_deref_input_attachment_load(
         &b, 4, 32, &deref->def, nir_imm_ivec2(&b, 0, 0), nir_imm_int(&b, 0),
         nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_SUBPASS,
         .dest_type = nir_type_float32, .base = 1, .range = 1);
      nir_store_output(&b, val, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_validate_shader(b.shader, "ia-color setup");

      struct hk_local_read_info info = {0};
      bool has_any = false;
      CHECK(hk_nir_scan_input_attachments(b.shader, &info, &has_any));
      CHECK(has_any);
      CHECK(info.ia_mask == BITFIELD_BIT(1));
      CHECK(info.binding_count == 1);
      CHECK(info.bindings[0].ia_idx == 1);
      CHECK(info.bindings[0].set == 0);
      CHECK(info.bindings[0].binding == 2);

      hk_nir_lower_input_attachments_to_outputs(b.shader);
      nir_validate_shader(b.shader, "ia-color lowered");
      CHECK(b.shader->info.fs.uses_fbfetch_output);
      CHECK(b.shader->info.outputs_read == BITFIELD64_BIT(FRAG_RESULT_DATA1));

      bool found_load = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            CHECK(intr->intrinsic !=
                  nir_intrinsic_image_deref_input_attachment_load);
            if (intr->intrinsic == nir_intrinsic_load_output) {
               CHECK(nir_intrinsic_io_semantics(intr).location ==
                     FRAG_RESULT_DATA1);
               CHECK(nir_intrinsic_io_semantics(intr).fb_fetch_output);
               found_load = true;
            }
         }
      }
      CHECK(found_load);
      ralloc_free(b.shader);
   }

   /* Arrayed color input attachment with constant element index. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "ia-array");
      const struct glsl_type *subpass_t =
         glsl_image_type(GLSL_SAMPLER_DIM_SUBPASS, false, GLSL_TYPE_FLOAT);
      const struct glsl_type *arr_t = glsl_array_type(subpass_t, 4, 0);
      nir_variable *var =
         nir_variable_create(b.shader, nir_var_image, arr_t, "ia_arr");
      var->data.index = 1;
      var->data.descriptor_set = 0;
      var->data.binding = 3;

      nir_deref_instr *deref =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, var), 2);
      nir_def *val = nir_image_deref_input_attachment_load(
         &b, 4, 32, &deref->def, nir_imm_ivec2(&b, 0, 0), nir_imm_int(&b, 0),
         nir_imm_int(&b, 2), .image_dim = GLSL_SAMPLER_DIM_SUBPASS,
         .dest_type = nir_type_float32, .base = 1, .range = 4);
      nir_store_output(&b, val, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_validate_shader(b.shader, "ia-array setup");

      struct hk_local_read_info info = {0};
      bool has_any = false;
      CHECK(hk_nir_scan_input_attachments(b.shader, &info, &has_any));
      CHECK(has_any);
      CHECK(info.ia_mask == BITFIELD_BIT(3));
      CHECK(info.binding_count == 1);
      CHECK(info.bindings[0].ia_idx == 3);
      CHECK(info.bindings[0].elem == 2);

      hk_nir_lower_input_attachments_to_outputs(b.shader);
      nir_validate_shader(b.shader, "ia-array lowered");
      CHECK(b.shader->info.outputs_read == BITFIELD64_BIT(FRAG_RESULT_DATA3));
      ralloc_free(b.shader);
   }

   /* Depth and stencil input attachments must fail closed to DRAM. */
   for (unsigned is_stencil = 0; is_stencil < 2; ++is_stencil) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "ia-zs");
      const struct glsl_type *subpass_t = glsl_image_type(
         GLSL_SAMPLER_DIM_SUBPASS, false,
         is_stencil ? GLSL_TYPE_UINT : GLSL_TYPE_FLOAT);
      nir_variable *var =
         nir_variable_create(b.shader, nir_var_image, subpass_t, "ia_zs");
      var->data.index = NIR_VARIABLE_NO_INDEX;
      var->data.descriptor_set = 0;
      var->data.binding = 0;

      nir_deref_instr *deref = nir_build_deref_var(&b, var);
      nir_def *val = is_stencil
         ? nir_image_deref_stencil_input_attachment_load(
              &b, 1, 32, &deref->def, nir_imm_ivec2(&b, 0, 0),
              nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_SUBPASS,
              .dest_type = nir_type_uint32)
         : nir_image_deref_depth_input_attachment_load(
              &b, 1, 32, &deref->def, nir_imm_ivec2(&b, 0, 0),
              nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_SUBPASS,
              .dest_type = nir_type_float32);
      nir_store_output(&b, val, nir_imm_int(&b, 0), .write_mask = 0x1,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      nir_validate_shader(b.shader, "ia-zs setup");

      struct hk_local_read_info info = {0};
      bool has_any = false;
      CHECK(!hk_nir_scan_input_attachments(b.shader, &info, &has_any));
      CHECK(has_any);
      CHECK(info.ia_mask == 0);
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_bounded_descriptor_pack();
   test_pbe_record();
   test_root_reads();
   test_check_in_bounds_wrap();
   test_local_read_input_attachment_intrinsics();
   glsl_type_singleton_decref();
   printf("hk_scalar_chase: PASS\n");
   return 0;
}
