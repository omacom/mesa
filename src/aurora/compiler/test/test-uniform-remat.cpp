/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"

TEST(UniformRemat, ImmutableAlignedCopiesOnly)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   b->shader->key = &key;
   struct target {
      agx_isa_encoding encoding;
      agx_chip chip;
      bool emit_agx3d;
      bool remat;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, false, true},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G14G, false, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G15S, false, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17G, false, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17C, false, true},
      /* G18G: AGX3C re-encoded as agx3d */
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17G, true, false},
   };
   for (const target &t : targets) {
      key.dev.encoding = t.encoding;
      key.dev.chip = t.chip;
      key.dev.emit_agx3d = t.emit_agx3d;
      for (bool preamble : {false, true}) {
         b->shader->is_preamble = preamble;
         for (auto size : {AGX_SIZE_16, AGX_SIZE_32, AGX_SIZE_64}) {
            for (unsigned value : {0u, 1u, 126u, 254u, 508u, 509u, 510u, 512u,
                                   0xfffffffcu, 0xfffffffeu}) {
               agx_index uniform = agx_uniform(0, size);
               uniform.value = value;
               agx_instr *I = agx_mov_to(b, agx_temp(b->shader, size), uniform);
               EXPECT_EQ(agx_can_rematerialize_uniform(b->shader, I),
                         t.remat && !preamble && !(value & 1) &&
                            ((size == AGX_SIZE_16 && value <= 510) ||
                             (size == AGX_SIZE_32 && value <= 510) ||
                             (size == AGX_SIZE_64 && value <= 508)))
                  << "chip " << t.chip << " agx3d " << t.emit_agx3d;
            }
         }
      }
   }
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.emit_agx3d = false;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   b->shader->is_preamble = false;
   for (bool absolute : {false, true}) {
      agx_index src = agx_uniform(8, AGX_SIZE_32);
      src.abs = absolute;
      src.neg = !absolute;
      agx_instr *I = agx_mov_to(b, agx_temp(b->shader, AGX_SIZE_32), src);
      EXPECT_FALSE(agx_can_rematerialize_uniform(b->shader, I));
   }
   ralloc_free(mem);
}

static void
spill_sixteen_uniform_copies(agx_isa_encoding encoding, agx_chip chip,
                            agx_size size)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = encoding;
   key.dev.chip = chip;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   const unsigned n = size == AGX_SIZE_16 ? 32u : 16u;
   const unsigned step = MAX2(agx_size_align_16(size), 2u);
   std::vector<agx_index> values(n);
   for (unsigned i = 0; i < n; ++i)
      values[i] = agx_mov(b, agx_uniform(508 - step * i, size));
   for (agx_index value : values)
      agx_unit_test(b, value);
   agx_stop(b);
   agx_compute_liveness(b->shader);
   EXPECT_GT(agx_calc_register_demand(b->shader, false), 24u);
   agx_spill(b->shader, 24, false);
   unsigned copies = 0, rematerialized = 0;
   bool used_copy = false;
   agx_foreach_instr_global(b->shader, I) {
      EXPECT_NE(I->op, AGX_OPCODE_STACK_LOAD);
      EXPECT_NE(I->op, AGX_OPCODE_STACK_STORE);
      agx_foreach_src(I, s)
         EXPECT_FALSE(I->src[s].memory);
      agx_foreach_dest(I, d)
         EXPECT_FALSE(I->dest[d].memory);
      used_copy |= I->op == AGX_OPCODE_UNIT_TEST;
      if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_UNIFORM) {
         ++copies;
         rematerialized += used_copy;
      }
   }
   EXPECT_GE(copies, n) << "chip " << chip;
   EXPECT_GT(rematerialized, 0u) << "chip " << chip;
   /* Allocate the recreated copies, then verify both halves can be encoded. */
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = b->shader->stage;
   agx_ra(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_EQ(b->shader->scratch_size_B, 0u);
   agx_foreach_instr_global_safe(b->shader, I) {
      if (I->op == AGX_OPCODE_UNIT_TEST)
         agx_remove_instruction(I);
   }
   agx_lower_64bit_postra(b->shader);
   agx_lower_pseudo(b->shader);
   util_dynarray binary;
   util_dynarray_init(&binary, mem);
   EXPECT_TRUE(agx3_pack_binary(b->shader, &binary));
   EXPECT_GT(binary.size, 0u);
   ralloc_free(mem);
}

TEST(UniformRemat, SpillerRecreatesUniformsWithoutMemoryTraffic)
{
   for (auto chip : {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P})
      for (auto size : {AGX_SIZE_16, AGX_SIZE_32, AGX_SIZE_64})
         spill_sixteen_uniform_copies(AGX_ISA_ENCODING_AGX3B, chip, size);
}

TEST(UniformRemat, SpillerRecreatesUniformsWithoutMemoryTrafficOnAGX3C)
{
   for (auto chip : {AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C})
      for (auto size : {AGX_SIZE_16, AGX_SIZE_32, AGX_SIZE_64})
         spill_sixteen_uniform_copies(AGX_ISA_ENCODING_AGX3C, chip, size);
}

/* G18G keeps the spilled copies in memory (see agx_can_rematerialize_uniform) */
TEST(UniformRemat, G18GSpillsUniformCopies)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17G;
   key.dev.emit_agx3d = true;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   agx_index values[16];
   for (unsigned i = 0; i < 16; ++i)
      values[i] = agx_mov(b, agx_uniform(2 * i, AGX_SIZE_32));
   for (agx_index value : values)
      agx_unit_test(b, value);
   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 24, false);
   unsigned memory = 0;
   agx_foreach_instr_global(b->shader, I) {
      agx_foreach_src(I, s)
         memory += I->src[s].memory;
      agx_foreach_dest(I, d)
         memory += I->dest[d].memory;
   }
   EXPECT_GT(memory, 0u);
   ralloc_free(mem);
}

TEST(UniformRemat, UniformWritesKeepCapturedValuesInMemory)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   agx_index values[16];
   for (unsigned i = 0; i < 16; ++i)
      values[i] = agx_mov(b, agx_uniform(2 * i, AGX_SIZE_32));
   agx_uniform_store(b, agx_register(0, AGX_SIZE_32), agx_immediate(8), 1);
   for (agx_index value : values)
      agx_unit_test(b, value);
   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 24, false);
   EXPECT_TRUE(b->shader->uniforms_written);
   unsigned memory = 0;
   agx_foreach_instr_global(b->shader, I) {
      agx_foreach_src(I, s)
         memory += I->src[s].memory;
      agx_foreach_dest(I, d)
         memory += I->dest[d].memory;
   }
   EXPECT_GT(memory, 0u);
   ralloc_free(mem);
}

namespace {

class UniformRematPressure : public testing::Test {
 protected:
   UniformRematPressure()
   {
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
   }

   ~UniformRematPressure() { ralloc_free(mem); }

   /* Eight word values evict the test value from the spill budget of 16
    * halves. Retain 'keep' words across its reload. */
   void spill_value(agx_index value, unsigned keep = 0)
   {
      agx_index pressure[8];
      for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
         pressure[i] = agx_dfdx(b, agx_uniform(16 + 2 * i, AGX_SIZE_32));
      for (agx_index p : pressure)
         agx_unit_test(b, p);
      agx_unit_test(b, value);
      for (unsigned i = 0; i < keep; ++i)
         agx_unit_test(b, pressure[i]);

      agx_compute_liveness(b->shader);
      agx_spill(b->shader, 24, false);
      agx_compute_liveness(b->shader);
      EXPECT_LE(agx_calc_register_demand(b->shader, false), 24u);
   }

   unsigned fills()
   {
      unsigned count = 0;
      agx_foreach_instr_global(b->shader, I) {
         count += I->op == AGX_OPCODE_MOV && I->src[0].memory;
      }
      return count;
   }

   void check_device_load(bool can_reorder, bool writes_uniforms,
                          bool add_offset)
   {
      agx_index base = agx_mov(b, agx_uniform(4, AGX_SIZE_64));
      if (add_offset) {
         agx_index addr = agx_temp(b->shader, AGX_SIZE_64);
         agx_iadd_to(b, addr, base, agx_immediate(8), 0);
         base = addr;
      }
      agx_index result = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *load = agx_device_load_to(b, result, base, agx_immediate(0),
                                           AGX_FORMAT_I32, 1, 0, false);
      load->memory_can_reorder = can_reorder;
      if (writes_uniforms)
         agx_uniform_store(b, agx_register(0, AGX_SIZE_32), agx_immediate(4), 1);
      spill_value(result);

      unsigned repeated = 0;
      bool after_peak = false;
      agx_foreach_instr_global(b->shader, I) {
         after_peak |= I->op == AGX_OPCODE_UNIT_TEST;
         repeated += after_peak && I->op == AGX_OPCODE_DEVICE_LOAD;
      }
      bool remat = can_reorder && !writes_uniforms;
      EXPECT_EQ(repeated, remat ? 1u : 0u);
      EXPECT_EQ(fills(), remat ? 0u : 1u);
   }

   void check_uniform_split(agx_size size, unsigned base, unsigned lane,
                            bool remat)
   {
      agx_index uniform = agx_uniform(0, size);
      uniform.value = base;
      uniform.channels_m1 = 2;
      agx_index vector = agx_vec_temp(b->shader, size, 3);
      agx_mov_to(b, vector, uniform);
      agx_instr *split = agx_alloc_instr(b, AGX_OPCODE_SPLIT, 3, 1);
      split->src[0] = vector;
      for (unsigned i = 0; i < 3; ++i)
         split->dest[i] = agx_temp(b->shader, size);
      agx_builder_insert(&b->cursor, split);
      spill_value(split->dest[lane]);

      unsigned scalar_copies = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op != AGX_OPCODE_MOV || I->src[0].type != AGX_INDEX_UNIFORM ||
             agx_channels(I->src[0]) != 1)
            continue;
         EXPECT_EQ(I->src[0].value, base + lane * agx_size_align_16(size));
         EXPECT_EQ(I->src[0].size, size);
         ++scalar_copies;
      }
      EXPECT_EQ(scalar_copies, remat ? 1u : 0u);
      EXPECT_EQ(fills(), remat ? 0u : 1u);
   }

   void check_two_alu_chain(unsigned keep, bool remat)
   {
      agx_index c = agx_mov_imm(b, 32, 0xffffffe0);
      agx_index masked = agx_and(b, c, agx_uniform(2, AGX_SIZE_32));
      agx_index indexed = agx_imad(b, masked, agx_immediate(12),
                                   agx_immediate(4), 0);
      agx_index value = agx_iadd(b, indexed, agx_immediate(8), 0);
      spill_value(value, keep);

      unsigned repeated = 0;
      bool after_peak = false;
      agx_foreach_instr_global(b->shader, I) {
         after_peak |= I->op == AGX_OPCODE_UNIT_TEST;
         repeated += after_peak && I->op == AGX_OPCODE_IMAD;
      }
      EXPECT_EQ(repeated, remat ? 1u : 0u);
      EXPECT_EQ(fills(), remat ? 0u : 1u);
   }

   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
};

} // namespace

TEST_F(UniformRematPressure, RepeatsDeviceLoadWithEvictedUniformBase)
{
   check_device_load(true, false, false);
}

TEST_F(UniformRematPressure, RepeatsDeviceLoadWithEvictedAddressAdd)
{
   check_device_load(true, false, true);
}

TEST_F(UniformRematPressure, OrderedLoadMustBeFilled)
{
   check_device_load(false, false, false);
}

TEST_F(UniformRematPressure, MutableUniformBaseCannotBeRecreated)
{
   check_device_load(true, true, false);
}

TEST_F(UniformRematPressure, SplitRecreatesLastEncodableWord)
{
   check_uniform_split(AGX_SIZE_32, 506, 2, true);
}

TEST_F(UniformRematPressure, SplitRecreatesEvenHalf)
{
   check_uniform_split(AGX_SIZE_16, 508, 2, true);
}

TEST_F(UniformRematPressure, SplitRejectsOddHalf)
{
   check_uniform_split(AGX_SIZE_16, 508, 1, false);
}

TEST_F(UniformRematPressure, SplitRejectsOutOfRangeWord)
{
   check_uniform_split(AGX_SIZE_32, 508, 2, false);
}

TEST_F(UniformRematPressure, SplitRejectsWrappingUniformIndex)
{
   check_uniform_split(AGX_SIZE_32, UINT32_MAX - 3, 2, false);
}

TEST_F(UniformRematPressure, RepeatsTwoIntermediateALUs)
{
   check_two_alu_chain(6, true);
}

TEST_F(UniformRematPressure, TwoIntermediateALUsRequireRoom)
{
   check_two_alu_chain(7, false);
}

TEST(UniformRemat, AGX3BSplitPaddedLoadBothModesFragmentAndCompute)
{
   for (mesa_shader_stage stage :
        {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE}) {
      for (bool remat_only : {true, false}) {
         SCOPED_TRACE(::testing::Message()
                      << "stage=" << stage << " remat_only=" << remat_only);
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         key.dev.chip = AGX_CHIP_G17P;
         key.has_scratch = true;
         b->shader->key = &key;
         b->shader->stage = stage;

         agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
         agx_index idx = agx_preload(b, agx_register(4, AGX_SIZE_32));

         /* 3 computed-base vec3 loads + 1 indexed sparse vec4 load. Keeping
          * all four vector defs live until their delayed splits peaks at
          * 4 * 8 + 6 = 38 halves; hoisting each split immediately after its
          * load drops peak demand by 8 halves (2 per padded load). */
         agx_instr *loads[4];
         agx_index vecs[4];
         for (unsigned i = 0; i < 3; ++i) {
            vecs[i] = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
            loads[i] = agx_device_load_to(b, vecs[i], base,
                                          agx_immediate(i * 12), AGX_FORMAT_I32,
                                          0x7, 0, false);
         }
         vecs[3] = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         loads[3] = agx_device_load_to(b, vecs[3], base, idx, AGX_FORMAT_I32,
                                       0xf, 0, false);

         agx_instr *splits[4];
         agx_index scalars[12];
         unsigned s = 0;
         for (unsigned i = 0; i < 4; ++i) {
            const unsigned n = i < 3 ? 3 : 4;
            splits[i] = agx_split(b, n, vecs[i]);
            for (unsigned c = 0; c < 3; ++c) {
               scalars[s] = agx_temp(b->shader, AGX_SIZE_32);
               splits[i]->dest[c] = scalars[s++];
            }
            if (n == 4)
               splits[i]->dest[3] = agx_null();
         }
         for (unsigned i = 0; i < s; ++i)
            agx_unit_test(b, scalars[i]);
         agx_stop(b);

         agx_compute_liveness(b->shader);
         const unsigned before = agx_calc_register_demand(b->shader, false);
         ASSERT_GE(before, 36u);

         /* Budget fits after split_padded_load() without needing spills. */
         const unsigned k = remat_only ? 36u : 40u;
         agx_spill(b->shader, k, remat_only);
         ASSERT_FALSE(b->shader->ra_failed);
         agx_validate(b->shader, "agx3b split_padded_load");
         agx_compute_liveness(b->shader);
         const unsigned after = agx_calc_register_demand(b->shader, false);
         EXPECT_LT(after, before);

         for (unsigned i = 0; i < 4; ++i)
            EXPECT_EQ(loads[i]->link.next, &splits[i]->link);

         if (remat_only) {
            unsigned mem_ops = 0;
            agx_foreach_instr_global(b->shader, I) {
               agx_foreach_src(I, src)
                  mem_ops += I->src[src].memory;
               agx_foreach_dest(I, dst)
                  mem_ops += I->dest[dst].memory;
            }
            EXPECT_EQ(mem_ops, 0u);
         }
         ralloc_free(mem);
      }
   }
}

TEST(UniformRemat, AGX3BRepeatSharedFfmasFragmentAndCompute)
{
   for (mesa_shader_stage stage :
        {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE}) {
      for (bool writes_uniforms : {false, true}) {
         SCOPED_TRACE(::testing::Message()
                      << "stage=" << stage
                      << " writes_uniforms=" << writes_uniforms);
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         key.dev.chip = AGX_CHIP_G17P;
         key.has_scratch = true;
         b->shader->key = &key;
         b->shader->stage = stage;
         b->shader->any_cf = true;

         agx_block *entry =
            list_first_entry(&b->shader->blocks, agx_block, link);
         agx_block *loop = agx_test_block(b->shader);
         agx_block *exit_blk = agx_test_block(b->shader);
         loop->loop_header = true;
         agx_block_add_successor(entry, loop);
         agx_block_add_successor(loop, loop);
         agx_block_add_successor(loop, exit_blk);

         b->cursor = agx_after_block(entry);
         agx_index c = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index x[3], prod[3];
         for (unsigned i = 0; i < 3; ++i)
            x[i] = agx_preload(b, agx_register(2 + 2 * i, AGX_SIZE_32));
         for (unsigned i = 0; i < 3; ++i) {
            if (writes_uniforms) {
               agx_index biased =
                  agx_fadd(b, x[i], agx_uniform(4 * i, AGX_SIZE_32));
               prod[i] = agx_ffma(b, biased, c,
                                  agx_uniform(4 * i + 2, AGX_SIZE_32));
            } else {
               prod[i] = agx_ffma(b, x[i], c, x[i]);
            }
         }
         if (writes_uniforms) {
            /* Also add 3 non-uniform fanout expressions so c's fanout >= 3
             * would otherwise pass; the uniform-biased FFMA itself must still
             * decline due to ctx->uniforms_written. */
            agx_uniform_store(b, agx_register(0, AGX_SIZE_32),
                              agx_immediate(8), 1);
            for (unsigned i = 0; i < 3; ++i) {
               agx_index dummy = agx_ffma(b, x[i], c, x[i]);
               agx_unit_test(b, dummy);
            }
         }

         b->cursor = agx_after_block(loop);
         agx_index pressure[8];
         for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
            pressure[i] = agx_dfdx(b, agx_uniform(16 + 2 * i, AGX_SIZE_32));
         for (agx_index p : pressure)
            agx_unit_test(b, p);
         agx_jmp_exec_any(b, loop);

         b->cursor = agx_after_block(exit_blk);
         for (unsigned i = 0; i < 3; ++i) {
            agx_index res = agx_fmul(b, prod[i], x[i]);
            agx_unit_test(b, res);
         }
         agx_stop(b);

         agx_compute_liveness(b->shader);
         agx_spill(b->shader, 24, false);
         ASSERT_FALSE(b->shader->ra_failed);
         agx_validate(b->shader, "agx3b repeat_shared_ffmas");

         unsigned exit_ffmas = 0;
         agx_foreach_instr_in_block(exit_blk, I)
            exit_ffmas += I->op == AGX_OPCODE_FFMA;

         if (writes_uniforms) {
            EXPECT_TRUE(b->shader->uniforms_written);
            EXPECT_EQ(exit_ffmas, 0u);
         } else {
            EXPECT_EQ(exit_ffmas, 3u);
         }
         ralloc_free(mem);
      }
   }
}

TEST(UniformRemat, Agx2RematerializesUniformCopiesAndRepeatsScalarLoads)
{
   /* 1. Uniform copies on AGX2 (G14G) rematerialize from the uniform file
    *    instead of spilling to scratch, and pack cleanly via agx_pack_binary. */
   for (auto size : {AGX_SIZE_16, AGX_SIZE_32, AGX_SIZE_64}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.dev.chip = AGX_CHIP_G14G;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      const unsigned n = size == AGX_SIZE_16 ? 32u : 16u;
      std::vector<agx_index> values(n);
      const unsigned step = MAX2(agx_size_align_16(size), 2u);
      for (unsigned i = 0; i < n; ++i)
         values[i] = agx_mov(b, agx_uniform(508 - step * i, size));
      for (agx_index value : values)
         agx_unit_test(b, value);
      agx_stop(b);

      agx_compute_liveness(b->shader);
      ASSERT_GT(agx_calc_register_demand(b->shader, false), 24u);
      agx_spill(b->shader, 24, false);
      EXPECT_EQ(b->shader->scratch_size_B, 0u);
      agx_dce(b->shader, false);
      agx_validate(b->shader, "agx2 uniform remat");

      unsigned rematerialized = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_UNIFORM)
            rematerialized++;
      }
      EXPECT_GT(rematerialized, 0u);
      ralloc_free(mem);
   }

   /* 2. Read-only scalar device loads + cheap ALU on AGX2 (G14G) repeat on
    *    eviction instead of writing/reading scratch slots. */
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G14G;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;

   agx_index base = agx_uniform(0, AGX_SIZE_64);
   agx_index loads[12];
   for (unsigned i = 0; i < 12; ++i) {
      agx_instr *ld = agx_device_load_to(
         b, agx_temp(b->shader, AGX_SIZE_32), base, agx_immediate(i * 4),
         AGX_FORMAT_I32, 0x1, 0, false);
      ld->memory_can_reorder = true;
      loads[i] = agx_iadd(b, ld->dest[0], agx_immediate(1), 0);
   }
   for (agx_index v : loads)
      agx_unit_test(b, v);
   agx_stop(b);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 16, false);
   EXPECT_EQ(b->shader->scratch_size_B, 0u);
   ralloc_free(mem);
}

TEST(UniformRemat, Agx2RematScanSkipsInstructionsWithoutDestinations)
{
   /* The AGX2 spiller asks can_remat_load() about every instruction. It must
    * check the opcode and destination count before reading dest[0]: an
    * instruction without destinations owns no dest[0], so reading it is past
    * the end of the instruction. Give the destination-less instructions no
    * destination storage at all and spill a G13G and a G14G shader. */
   for (auto chip : {AGX_CHIP_G13G, AGX_CHIP_G14G}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX2;
      key.dev.chip = chip;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index loads[12];
      for (unsigned i = 0; i < 12; ++i) {
         agx_instr *ld = agx_device_load_to(
            b, agx_temp(b->shader, AGX_SIZE_32), base, agx_immediate(i * 4),
            AGX_FORMAT_I32, 0x1, 0, false);
         ld->memory_can_reorder = true;
         loads[i] = agx_iadd(b, ld->dest[0], agx_immediate(1), 0);
      }
      for (agx_index v : loads)
         agx_unit_test(b, v);
      agx_stop(b);

      unsigned without_dests = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->nr_dests == 0) {
            I->dest = NULL;
            without_dests++;
         }
      }
      ASSERT_GT(without_dests, 0u);

      agx_compute_liveness(b->shader);
      ASSERT_GT(agx_calc_register_demand(b->shader, false), 16u);
      agx_spill(b->shader, 16, false);

      /* Read-only scalar loads are still repeated instead of spilled. */
      EXPECT_EQ(b->shader->scratch_size_B, 0u);
      ralloc_free(mem);
   }
}
