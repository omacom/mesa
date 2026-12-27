#undef NDEBUG
#include "agx3_graphics_program.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void
check_refused(enum agx_chip chip, const struct agx3_g17p_graphics_program_desc *d,
              bool object, size_t capacity)
{
   uint8_t out[AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
   memset(out, 0xa5, sizeof(out));
   assert(capacity <= sizeof(out));
   size_t written = SIZE_MAX;
   struct agx3_g17g_mesh_body_cache cache = {0};
   assert(!agx3_g17g_mesh_program_upload(chip, d, object, &cache, out, capacity,
                                         &written));
   assert(written == SIZE_MAX);
   for (size_t i = 0; i < sizeof(out); ++i)
      assert(out[i] == 0xa5);
}

static void
check_uploads(enum agx_chip chip, struct agx3_g17p_graphics_program_desc d,
              bool object)
{
   struct agx3_ioto_uniform_range ranges[] = {
      {0, 4, UINT64_C(0x100100000)},
      {4, 32, UINT64_C(0x100100008)},
      {36, 8, UINT64_C(0x300000000)},
      /* Force multiple load rounds with a separate descriptor base. */
      {64, 180, UINT64_C(0x5000010000)},
   };
   d.uniform_ranges = ranges;
   struct agx3_g17g_mesh_body_cache cache = {0};
   for (size_t n = 0; n <= sizeof(ranges) / sizeof(ranges[0]); ++n) {
      d.uniform_range_count = n;
      d.program_va += AGX_IOTO_PROGRAM_ALIGNMENT;
      struct agx3_g17p_graphics_program stock;
      size_t bound;
      assert(agx3_g17g_graphics_program_bound(chip, ranges, n, &bound));
      assert(agx3_g17g_mesh_program_generate(chip, &d, object, &stock));
      assert(stock.length > 0 && stock.length <= bound);
      uint8_t out[AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE + 2];
      for (unsigned exact = 0; exact < 2; ++exact) {
         memset(out, 0xa5, sizeof(out));
         size_t written = SIZE_MAX;
         assert(agx3_g17g_mesh_program_upload(chip, &d, object,
                                             exact ? &cache : NULL, out + 1,
                                             exact ? stock.length : bound,
                                             &written));
         assert(written == stock.length && out[0] == 0xa5);
         assert(memcmp(out + 1, stock.bytes, written) == 0);
         for (size_t i = written + 1; i < sizeof(out); ++i)
            assert(out[i] == 0xa5);
      }
      check_refused(chip, &d, object, stock.length - 1);
   }

   const size_t cap = AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE;
   size_t out[AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE / sizeof(size_t)] = {0};
   size_t written = SIZE_MAX;
   assert(!agx3_g17g_mesh_program_upload(chip, &d, object, &cache, NULL, cap,
                                         &written));
   assert(!agx3_g17g_mesh_program_upload(chip, &d, object, &cache, out, cap,
                                         NULL));
   assert(!agx3_g17g_mesh_program_upload(chip, &d, object, &cache, out, cap,
                                         out + 1));
   assert(!agx3_g17g_mesh_program_upload(chip, &d, object, &cache, out,
                                         SIZE_MAX, &written));
   assert(!agx3_g17g_mesh_program_upload(chip, &d, object, &cache, cache.bytes,
                                         sizeof(cache.bytes), &written));
   assert(!agx3_g17g_mesh_program_upload(chip, &d, object, &cache, out, cap,
                                         &cache.size));
   assert(written == SIZE_MAX);
   for (size_t i = 0; i < sizeof(out) / sizeof(out[0]); ++i)
      assert(out[i] == 0);

   check_refused(chip, NULL, object, cap);
   check_refused(chip, &d, object, 0);
   check_refused(AGX_CHIP_G17P, &d, object, cap);
   d.program_va++;
   check_refused(chip, &d, object, cap);
   d.program_va--;
   d.fragment = true;
   check_refused(chip, &d, object, cap);
   d.fragment = false;
   d.constant_program.code_size = 4;
   check_refused(chip, &d, object, cap);
   d.constant_program.code_size = 0;
   const struct agx3_cprog_inputs inputs = {0};
   d.cprog_inputs = &inputs;
   check_refused(chip, &d, object, cap);
   d.cprog_inputs = NULL;
   const struct agx_ioto_preshader_desc preshader = {0};
   d.preshader = &preshader;
   check_refused(chip, &d, object, cap);
   d.preshader = NULL;
   d.compiler_d_valid = false;
   check_refused(chip, &d, object, cap);
   d.compiler_d_valid = true;
   d.program_va = (UINT64_C(1) << 48) - 128;
   check_refused(chip, &d, object, cap);
   d.program_va = UINT64_C(0x10000128000);
   ranges[0].address = UINT64_MAX - 3;
   check_refused(chip, &d, object, cap);
   ranges[0].address = 0x1001;
   check_refused(chip, &d, object, cap);
   d.uniform_range_count = SIZE_MAX;
   check_refused(chip, &d, object, cap);
}

static void
check_body_cache(enum agx_chip chip, struct agx3_g17p_graphics_program_desc d,
                 bool object)
{
   struct agx3_g17g_mesh_body_cache cache = {0};
   struct agx3_ioto_uniform_range ranges[] = {
      {0, 12, 0}, {16, 8, UINT64_C(0x8001000000)},
      {24, 4, UINT64_C(0x2000400000)}, {32, 8, 0x80000000},
   };
   d.uniform_ranges = ranges;
   d.uniform_range_count = 4;

   /* Move the low and high immediates across the short-encoding boundary,
    * switch base ordering and enter/leave the shared displacement window. */
   const uint64_t roots[] = {
      0, 124, 128, 256, UINT64_C(0x7f00000100), UINT64_C(0x8000000100),
      UINT64_C(0x8000ff8000), UINT64_C(0x8000ff8004), UINT64_C(0x8001000000),
      UINT64_C(0x8001000004), UINT64_C(0x8002000000), UINT64_MAX - 23,
   };
   for (unsigned i = 0; i < sizeof(roots) / sizeof(roots[0]); ++i) {
      ranges[0].address = roots[i];
      d.program_va += AGX_IOTO_PROGRAM_ALIGNMENT;
      struct agx3_g17p_graphics_program reference;
      assert(agx3_g17g_mesh_program_generate(chip, &d, object, &reference));
      uint8_t out[AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
      memset(out, 0xa5, sizeof(out));
      size_t n = SIZE_MAX;
      assert(!agx3_g17g_mesh_program_upload(chip, &d, object, &cache, out,
                                            reference.length - 1, &n));
      assert(n == SIZE_MAX);
      for (size_t j = 0; j < sizeof(out); ++j)
         assert(out[j] == 0xa5);
      assert(agx3_g17g_mesh_program_upload(chip, &d, object, &cache, out,
                                           reference.length, &n));
      assert(n == reference.length && memcmp(out, reference.bytes, n) == 0);
      assert(cache.size);
      if (i == 0) {
         /* Treat corrupt scratch as a miss. Exercise offset wrap and the
          * end of the buffer with an address that needs repacking. */
         ranges[0].address = 4;
         assert(agx3_g17g_mesh_program_generate(chip, &d, object, &reference));
         for (unsigned k = 0; k < 4; ++k) {
            struct agx3_g17g_mesh_body_cache bad = cache;
            switch (k) {
            case 0: bad.size = SIZE_MAX; break;
            case 1: bad.first_copy = bad.size + 1; break;
            case 2: bad.relocations[0].offset = SIZE_MAX; break;
            case 3: bad.relocations[0].offset = bad.size - 1; break;
            }
            assert(agx3_g17g_mesh_program_upload(chip, &d, object, &bad, out,
                                                 sizeof(out), &n));
            assert(n == reference.length && memcmp(out, reference.bytes, n) == 0);
            assert(bad.ranges[0].address == 4);
         }
         ranges[0].address = 0;
      }
      if (i == 1)
         assert(cache.ranges[0].address == 0);
      if (i == 2)
         assert(cache.ranges[0].address == 128);
   }
}

int main(void)
{
   const struct {
      bool object; unsigned shared, binary_size, scratch, compiler_d;
      uint64_t shader; uint8_t tail[28];
   } cases[] = {
      {true,0,32,0,1,UINT64_C(0x1000000280),
       {7,0,0,12,0,0,0,0,135,2,64,14,0,0,0,0,16,0,
        39,0,0,13,0,0,0,0,0,0}},
      {false,192,660,16,0,UINT64_C(0x10000002a40),
       {15,24,0,12,0,0,0,0,71,42,88,14,0,0,0,0,0,1,
        7,0,0,13,0,0,4,0,4,0}},
      {true,64,334,16,1,UINT64_C(0x10000002e40),
       {15,8,0,12,0,0,0,0,71,46,88,14,0,0,0,0,0,1,
        39,0,0,13,0,0,4,0,4,0}},
   };
   for (unsigned i=0;i<sizeof(cases)/sizeof(cases[0]);i++) {
      const __typeof__(cases[0]) c=cases[i];
      struct agx3_g17p_graphics_program_desc d = {0};
      d.program_va = UINT64_C(0x10000128000);d.shader_va=c.shader;
      d.shader_binary_size=c.binary_size;d.scratch_size=c.scratch;
      d.nr_gprs=32;d.compiler_d_valid=true;d.compiler_d=c.compiler_d;
      d.threadgroup_memory_size_B=c.shared;
      d.usc_clusters=2; /* the M5 Pro's lead */
      struct agx3_g17p_graphics_program p = {0};
      const enum agx_chip m5_chips[] = {
         AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D,
      };
      for (unsigned ci = 0; ci < sizeof(m5_chips)/sizeof(m5_chips[0]); ci++) {
         assert(agx3_g17g_mesh_program_generate(m5_chips[ci],&d,c.object,&p));
         assert(p.length>=28);assert(memcmp(p.bytes,c.tail,28)==0);
         check_uploads(m5_chips[ci], d, c.object);
         check_body_cache(m5_chips[ci], d, c.object);
      }
      assert(!agx3_g17g_mesh_program_generate(AGX_CHIP_G17P,&d,c.object,&p));
      d.fragment=true;
      for (unsigned ci = 0; ci < sizeof(m5_chips)/sizeof(m5_chips[0]); ci++)
         assert(!agx3_g17g_mesh_program_generate(m5_chips[ci],&d,c.object,&p));
   }
   puts("Native mesh/object IOTO tails: 3/3 exact captured matches");
   return 0;
}
