/* SPDX-License-Identifier: MIT
 * Buffer copies recorded as many vkCmdCopyBuffer2 calls of one region each.
 * The driver may run consecutive calls as one copy dispatch; every case here
 * replays the same commands on a CPU copy of the buffers and compares every
 * byte. Cases: scattered small copies with no barrier, the same with a
 * transfer-to-transfer barrier every few copies, overlapping pairs ordered by
 * a barrier (write after write, read after write, write after read), copies
 * inside one buffer with disjoint ranges, odd sizes and offsets, fills and
 * updates between copies, a call with several regions between copies,
 * 1200 copies of mixed sizes (1 byte to 8 KiB) and alignments (1 to 16
 * bytes) with and without a barrier, interleaved disjoint ranges of one
 * buffer, and copies reading or overwriting what 200 or 600 queued copies
 * wrote, across a barrier, and regions of several MiB.
 *
 * --record-only records the commands without submitting them (for drm-shim;
 * no results are checked). With ASAHI_MESA_DEBUG=perf, each queued batch
 * prints "Queued buffer copies: N regions in one dispatch", which shows the
 * batching without a GPU.
 * --bench times, with GPU timestamps, 115 one-region 416-byte copies as
 * separate calls, as separate calls with 25 transfer barriers, and as one
 * call of 115 regions, and 2500 copies of 64 bytes to 64 KiB with mixed
 * alignments as separate calls and as one call, and the bandwidth of a few
 * regions of 1 to 16 MiB, aligned and not, as one call or separate calls.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CHECK(call) do { VkResult r = (call); if (r != VK_SUCCESS) { \
   fprintf(stderr, "%s: %d\n", #call, r); exit(2); } } while (0)

#define NBUF 3
#define BUF_SIZE (32u << 20)

static VkDevice dev;
static VkPhysicalDevice physical;
static VkQueue queue;
static VkCommandPool pool;
static bool record_only;
static float timestamp_period;

static VkBuffer bufs[NBUF];
static VkDeviceMemory mems[NBUF];
static uint8_t *maps[NBUF];
static uint8_t *ref[NBUF];

static uint32_t rng = 0x12345678;
static uint32_t
rnd(void)
{
   rng ^= rng << 13;
   rng ^= rng >> 17;
   rng ^= rng << 5;
   return rng;
}

static VkDeviceMemory
memory(VkMemoryRequirements req, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties props;
   vkGetPhysicalDeviceMemoryProperties(physical, &props);
   unsigned i;
   for (i = 0; i < props.memoryTypeCount; ++i)
      if ((req.memoryTypeBits & (1u << i)) &&
          (props.memoryTypes[i].propertyFlags & flags) == flags) break;
   if (i == props.memoryTypeCount) exit(3);
   VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size, .memoryTypeIndex = i };
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev, &ai, NULL, &mem));
   return mem;
}

static void
make_buffers(void)
{
   for (unsigned b = 0; b < NBUF; ++b) {
      VkBufferCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = BUF_SIZE,
         .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT };
      CHECK(vkCreateBuffer(dev, &ci, NULL, &bufs[b]));
      VkMemoryRequirements req;
      vkGetBufferMemoryRequirements(dev, bufs[b], &req);
      mems[b] = memory(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      CHECK(vkBindBufferMemory(dev, bufs[b], mems[b], 0));
      CHECK(vkMapMemory(dev, mems[b], 0, VK_WHOLE_SIZE, 0, (void **)&maps[b]));
      ref[b] = malloc(BUF_SIZE);
   }
}

static void
fill_random(void)
{
   for (unsigned b = 0; b < NBUF; ++b) {
      for (unsigned i = 0; i < BUF_SIZE; ++i)
         ref[b][i] = (uint8_t)rnd();
      memcpy(maps[b], ref[b], BUF_SIZE);
   }
}

/* Recording helpers: each records the command and applies it to the CPU
 * reference in API order. */
static void
copy(VkCommandBuffer cb, unsigned sb, uint64_t so, unsigned db, uint64_t dof,
     uint64_t size)
{
   VkBufferCopy2 region = { .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
      .srcOffset = so, .dstOffset = dof, .size = size };
   VkCopyBufferInfo2 info = { .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
      .srcBuffer = bufs[sb], .dstBuffer = bufs[db], .regionCount = 1,
      .pRegions = &region };
   vkCmdCopyBuffer2(cb, &info);
   memmove(ref[db] + dof, ref[sb] + so, size);
}

static void
xfer_barrier(VkCommandBuffer cb)
{
   VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT };
   VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
   vkCmdPipelineBarrier2(cb, &dep);
}

static void
all_barrier(VkCommandBuffer cb)
{
   VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
      .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                       VK_ACCESS_2_HOST_READ_BIT };
   VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
   vkCmdPipelineBarrier2(cb, &dep);
}

static VkCommandBuffer
begin(void)
{
   VkCommandBufferAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
   VkCommandBuffer cb;
   CHECK(vkAllocateCommandBuffers(dev, &ai, &cb));
   VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
   CHECK(vkBeginCommandBuffer(cb, &bi));
   return cb;
}

static unsigned
finish(VkCommandBuffer cb, const char *name)
{
   all_barrier(cb);
   CHECK(vkEndCommandBuffer(cb));
   unsigned bad = 0;
   if (!record_only) {
      VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1, .pCommandBuffers = &cb };
      CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));
      for (unsigned b = 0; b < NBUF; ++b) {
         for (unsigned i = 0; i < BUF_SIZE; ++i) {
            if (maps[b][i] != ref[b][i]) {
               if (bad < 8)
                  fprintf(stderr, "  %s: buffer %u byte %u: got %02x want %02x\n",
                          name, b, i, maps[b][i], ref[b][i]);
               bad++;
            }
         }
      }
   }
   vkFreeCommandBuffers(dev, pool, 1, &cb);
   printf("%s %s\n", record_only ? "RECORDED" : bad ? "FAIL" : "PASS", name);
   return bad != 0;
}

/* n distinct 416-byte slots of buffer db, in random order: destinations that
 * never overlap. */
static void
scattered_slots(unsigned n, uint64_t *slots)
{
   const unsigned nslots = BUF_SIZE / 416;
   for (unsigned i = 0; i < n; ++i) {
      bool again;
      do {
         slots[i] = (uint64_t)(rnd() % nslots) * 416;
         again = false;
         for (unsigned j = 0; j < i; ++j)
            again |= slots[j] == slots[i];
      } while (again);
   }
}

static unsigned
case_scattered(unsigned barrier_every, const char *name)
{
   fill_random();
   VkCommandBuffer cb = begin();
   uint64_t slots[115];
   scattered_slots(115, slots);
   for (unsigned i = 0; i < 115; ++i) {
      if (barrier_every && i && (i % barrier_every) == 0)
         xfer_barrier(cb);
      /* Sources from buffer 0, destinations in buffers 1 and 2. */
      copy(cb, 0, (uint64_t)(rnd() % (BUF_SIZE / 16 - 26)) * 16,
           1 + (i % 5 == 0), slots[i], 416);
   }
   return finish(cb, name);
}

/* A size from [lo, hi], log-uniform. */
static uint64_t
rnd_size(uint64_t lo, uint64_t hi)
{
   const unsigned bits = 64 - __builtin_clzll(hi / lo);
   for (;;) {
      const uint64_t size = lo << (rnd() % bits);
      const uint64_t v = size + rnd() % size;
      if (v <= hi)
         return v;
   }
}

/* An offset in [base, base + 16) aligned to a random power of two from 1 to
 * 16 bytes; base is 16-byte aligned. */
static uint64_t
rnd_offset(uint64_t base)
{
   const unsigned align = 1u << (rnd() % 5);
   return base + align * (rnd() % (16 / align));
}

/* n copies of mixed sizes and alignments from buffer 0 into disjoint ranges
 * of buffers 1 and 2: none conflicts with another. */
static void
mixed_copies(VkCommandBuffer cb, unsigned n, uint64_t lo, uint64_t hi,
             unsigned barrier_every, bool record)
{
   uint64_t next[2] = {0, 0};
   for (unsigned i = 0; i < n; ++i) {
      if (barrier_every && i && (i % barrier_every) == 0)
         xfer_barrier(cb);
      const uint64_t size = rnd_size(lo, hi);
      const unsigned db = 1 + (i & 1);
      const uint64_t dof = rnd_offset(next[db - 1]);
      next[db - 1] = (dof + size + 16 + 15) & ~15ull;
      const uint64_t so = rnd_offset((rnd() % ((BUF_SIZE - hi - 16) / 16)) * 16);
      if (next[db - 1] > BUF_SIZE)
         exit(4);
      if (record) {
         copy(cb, 0, so, db, dof, size);
      } else {
         VkBufferCopy2 region = { .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
            .srcOffset = so, .dstOffset = dof, .size = size };
         VkCopyBufferInfo2 info = { .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
            .srcBuffer = bufs[0], .dstBuffer = bufs[db], .regionCount = 1,
            .pRegions = &region };
         vkCmdCopyBuffer2(cb, &info);
      }
   }
}

static unsigned
case_mixed(unsigned barrier_every, const char *name)
{
   fill_random();
   VkCommandBuffer cb = begin();
   mixed_copies(cb, 1200, 1, 8192, barrier_every, true);
   return finish(cb, name);
}

/* Disjoint source and destination ranges interleaved in one buffer, in
 * shuffled order: their bounds overlap, so each copy is checked against the
 * queued ones. */
static unsigned
case_interleaved(void)
{
   fill_random();
   VkCommandBuffer cb = begin();
   for (unsigned n = 0; n < 700; ++n) {
      const unsigned i = (n * 337) % 700; /* a permutation of 0..699 */
      copy(cb, 1, 8192 * (2 * i + 1) + (i % 13), 1, 8192 * 2 * i + (i % 16),
           1 + rnd() % 8000);
   }
   return finish(cb, "700 copies between interleaved ranges of one buffer");
}

/* n copies into disjoint ranges, a barrier, then n copies that each read
 * (or overwrite) one range the first ones wrote: every second-round copy
 * conflicts with a queued one. */
static unsigned
case_conflict_after(unsigned n, bool waw, const char *name)
{
   fill_random();
   VkCommandBuffer cb = begin();
   for (unsigned i = 0; i < n; ++i)
      copy(cb, 0, 4096 * i + (i & 7), 1, 4096 * i + (i & 15), 1000 + i);
   xfer_barrier(cb);
   for (unsigned i = 0; i < n; ++i) {
      const unsigned j = (i * 7) % n;
      if (waw)
         copy(cb, 0, BUF_SIZE / 2 + 1024 * i, 1, 4096 * j + 500, 777);
      else
         copy(cb, 1, 4096 * j + 100, 2, 2048 * i, 900);
   }
   return finish(cb, name);
}

static unsigned
case_overlap(void)
{
   fill_random();
   VkCommandBuffer cb = begin();
   for (unsigned k = 0; k < 8; ++k) {
      const uint64_t x = 4096 * (k + 1);
      /* Write after write: the second copy lands half over the first. */
      copy(cb, 0, 64 * k, 1, x, 416);
      xfer_barrier(cb);
      copy(cb, 0, 8192 + 64 * k, 1, x + 208, 416);
      /* An unrelated copy that may join the batch. */
      copy(cb, 0, 16384 + 512 * k, 2, 512 * k, 416);
      xfer_barrier(cb);
      /* Read after write: copy out what was just written. */
      copy(cb, 1, x, 2, 65536 + 512 * k, 624);
      xfer_barrier(cb);
      /* Write after read: overwrite the source of the previous copy, with
       * the alignment and size class of the copies before it so that only
       * the overlap can keep it out of their batch. */
      copy(cb, 0, 32768 + 64 * k, 1, x + 96, 304);
   }
   /* Overlaps without a barrier between them have no defined order, so
    * every overlapping pair above has one. */
   return finish(cb, "overlapping pairs with barriers");
}

static unsigned
case_same_buffer(void)
{
   fill_random();
   VkCommandBuffer cb = begin();
   /* Disjoint source and destination ranges within buffer 1. */
   for (unsigned i = 0; i < 40; ++i)
      copy(cb, 1, 1024 * i, 1, 131072 + 1024 * i + 16 * (i % 7), 400 + 4 * i);
   xfer_barrier(cb);
   /* Chain inside one buffer: each copy reads the previous one's output. */
   for (unsigned i = 0; i < 12; ++i) {
      copy(cb, 1, 131072 + 2048 * i, 1, 131072 + 2048 * (i + 1), 416);
      xfer_barrier(cb);
   }
   return finish(cb, "source == destination buffer, disjoint ranges");
}

static unsigned
case_odd_sizes(void)
{
   static const unsigned sizes[] = {1, 2, 3, 4, 5, 15, 16, 17, 31, 64, 100,
                                    416, 417, 1000, 4096, 4100, 65536};
   fill_random();
   VkCommandBuffer cb = begin();
   uint64_t dst = 0;
   for (unsigned r = 0; r < 3; ++r) {
      for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
         const unsigned src_off = (rnd() % 4096) + (r == 0 ? 0 : (rnd() & 15));
         copy(cb, 0, src_off, 1 + (i & 1), dst + (r == 2 ? (rnd() & 3) : 0),
              sizes[i]);
         dst += (sizes[i] + 64) & ~15u;
      }
   }
   return finish(cb, "odd sizes and offsets");
}

static unsigned
case_mixed_commands(void)
{
   fill_random();
   VkCommandBuffer cb = begin();
   for (unsigned k = 0; k < 6; ++k) {
      const uint64_t x = 8192 * k;
      copy(cb, 0, 128 * k, 1, x, 416);
      copy(cb, 0, 4096 + 128 * k, 1, x + 1024, 416);
      xfer_barrier(cb);
      /* A fill over part of the first copy. */
      vkCmdFillBuffer(cb, bufs[1], x + 64, 128, 0xdeadbeef);
      for (unsigned i = 0; i < 128; i += 4)
         memcpy(ref[1] + x + 64 + i, &(uint32_t){0xdeadbeef}, 4);
      xfer_barrier(cb);
      copy(cb, 1, x, 2, x, 416);
      xfer_barrier(cb);
      /* An update over part of the second copy, then a copy reading it. */
      uint32_t words[8];
      for (unsigned i = 0; i < 8; ++i)
         words[i] = rnd();
      vkCmdUpdateBuffer(cb, bufs[1], x + 1024 + 32, sizeof(words), words);
      memcpy(ref[1] + x + 1024 + 32, words, sizeof(words));
      xfer_barrier(cb);
      copy(cb, 1, x + 1024, 2, x + 1024, 416);
      /* A 4-byte update queued among copies. */
      vkCmdUpdateBuffer(cb, bufs[2], x + 4096, 4, &words[0]);
      memcpy(ref[2] + x + 4096, &words[0], 4);
   }
   return finish(cb, "fills and updates between copies");
}

/* A call with several regions is dispatched at once: the copies queued
 * before it have to be dispatched first, and the ones after it start a new
 * batch. */
static unsigned
case_multi_region(void)
{
   fill_random();
   VkCommandBuffer cb = begin();
   for (unsigned k = 0; k < 6; ++k) {
      const uint64_t x = 16384 * k;
      copy(cb, 0, 256 * k, 1, x, 416);
      copy(cb, 0, 8192 + 256 * k, 1, x + 2048, 416);
      xfer_barrier(cb);
      /* Region 0 reads the first queued copy, region 1 lands half over the
       * second, region 2 is unrelated. */
      VkBufferCopy2 regions[3] = {
         { .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
           .srcOffset = x, .dstOffset = x + 4096, .size = 416 },
         { .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
           .srcOffset = x + 8192, .dstOffset = x + 2048 + 208, .size = 416 },
         { .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
           .srcOffset = x + 10240, .dstOffset = x + 6144, .size = 1000 },
      };
      VkCopyBufferInfo2 info = { .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
         .srcBuffer = bufs[1], .dstBuffer = bufs[1], .regionCount = 3,
         .pRegions = regions };
      vkCmdCopyBuffer2(cb, &info);
      for (unsigned r = 0; r < 3; ++r)
         memmove(ref[1] + regions[r].dstOffset, ref[1] + regions[r].srcOffset,
                 regions[r].size);
      xfer_barrier(cb);
      /* Queued again: read what the call wrote, and overwrite one of its
       * sources. */
      copy(cb, 1, x + 4096, 2, x, 416);
      copy(cb, 1, x + 2048, 2, x + 1024, 624);
      copy(cb, 0, 32768 + 256 * k, 1, x + 8192, 416);
   }
   return finish(cb, "a call with several regions between copies");
}

/* Bandwidth of few large regions: count regions of size bytes, buffer 0 to
 * buffer 1 at src_off/dst_off past a BUF_SIZE / count stride, recorded as
 * one call or as separate calls. */
struct large_bench {
   const char *name;
   unsigned count;
   uint64_t size, src_off, dst_off;
   bool separate;
};

static const struct large_bench large[] = {
   {"16 calls x 1 MiB",              16, 1u << 20, 0, 0, true},
   {"16 calls x 1 MiB-7, unaligned", 16, (1u << 20) - 7, 1, 3, true},
   {"1 call, 2 x 16 MiB",             2, 16u << 20, 0, 0, false},
   {"1 call, 2 x 15 MiB+5, unal.",    2, (15u << 20) + 5, 1, 3, false},
   {"1 call, 8 x 4 MiB",              8, 4u << 20, 0, 0, false},
   {"1 call, 8 x 3 MiB+9, 4B-al.",    8, (3u << 20) + 9, 4, 8, false},
   {"1 call, 8 x 3 MiB+9, unal.",     8, (3u << 20) + 9, 1, 3, false},
   {"1 call, 4 x 1-8 MiB mixed",      4, 0, 0, 0, false},
};

static double
submit_timed(VkCommandBuffer cb, VkQueryPool qp)
{
   vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 1);
   CHECK(vkEndCommandBuffer(cb));
   VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &cb };
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));
   uint64_t ts[2];
   CHECK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, 8,
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
   vkFreeCommandBuffers(dev, pool, 1, &cb);
   return (double)(ts[1] - ts[0]) * timestamp_period / 1000.0;
}

static void
bench_large(VkQueryPool qp, const struct large_bench *lb)
{
   /* The mixed row: 1, 2, 3 and 8 MiB with offsets of every alignment. */
   static const uint64_t mixed_size[4] = {(1u << 20) + 3, (2u << 20) + 16,
                                          (3u << 20) + 1, (8u << 20) - 21};
   static const uint64_t mixed_off[4] = {0, 4, 1, 16};
   VkBufferCopy2 regions[16];
   uint64_t bytes = 0;
   for (unsigned i = 0; i < lb->count; ++i) {
      const uint64_t base = (uint64_t)i * (BUF_SIZE / lb->count);
      const bool mix = !lb->size;
      regions[i] = (VkBufferCopy2){ .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
         .srcOffset = base + (mix ? mixed_off[i] : lb->src_off),
         .dstOffset = base + (mix ? mixed_off[3 - i] : lb->dst_off),
         .size = mix ? mixed_size[i] : lb->size };
      if (regions[i].srcOffset + regions[i].size > BUF_SIZE ||
          regions[i].dstOffset + regions[i].size > BUF_SIZE)
         exit(4);
      bytes += regions[i].size;
   }

   double best = 1e30;
   for (unsigned rep = 0; rep < 20; ++rep) {
      VkCommandBuffer cb = begin();
      vkCmdResetQueryPool(cb, qp, 0, 2);
      vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 0);
      for (unsigned i = 0; i < (lb->separate ? lb->count : 1); ++i) {
         VkCopyBufferInfo2 info = { .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
            .srcBuffer = bufs[0], .dstBuffer = bufs[1],
            .regionCount = lb->separate ? 1 : lb->count,
            .pRegions = &regions[lb->separate ? i : 0] };
         vkCmdCopyBuffer2(cb, &info);
      }
      const double us = submit_timed(cb, qp);
      if (us < best)
         best = us;
   }
   printf("BENCH %-30s best of 20: %8.1f us %6.1f GB/s\n", lb->name, best,
          bytes / best / 1000.0);
}

/* Regions of several MiB, where a batch's workgroup and byte offsets get
 * large: one call of three regions of mixed alignment, then queued 1 MiB
 * copies at odd offsets that read what it wrote. */
static unsigned
case_large(void)
{
   fill_random();
   VkCommandBuffer cb = begin();
   VkBufferCopy2 regions[3] = {
      { .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
        .srcOffset = 1, .dstOffset = 3, .size = (9u << 20) + 5 },
      { .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
        .srcOffset = 10u << 20, .dstOffset = 12u << 20, .size = (7u << 20) + 13 },
      { .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
        .srcOffset = (20u << 20) + 4, .dstOffset = (22u << 20) + 8,
        .size = (5u << 20) + 2 },
   };
   VkCopyBufferInfo2 info = { .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
      .srcBuffer = bufs[0], .dstBuffer = bufs[2], .regionCount = 3,
      .pRegions = regions };
   vkCmdCopyBuffer2(cb, &info);
   for (unsigned r = 0; r < 3; ++r)
      memcpy(ref[2] + regions[r].dstOffset, ref[0] + regions[r].srcOffset,
             regions[r].size);
   /* The copies below read what the call wrote. */
   xfer_barrier(cb);
   for (unsigned i = 0; i < 8; ++i)
      copy(cb, 2, (uint64_t)i * (2u << 20) + 7, 1, (uint64_t)i * (3u << 20) + 1,
           (1u << 20) - 7);
   return finish(cb, "large regions of mixed alignment, then 1 MiB copies of them");
}

static void
bench(void)
{
   VkQueryPoolCreateInfo qi = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
   VkQueryPool qp;
   CHECK(vkCreateQueryPool(dev, &qi, NULL, &qp));
   uint64_t slots[115], srcs[115];
   scattered_slots(115, slots);
   for (unsigned i = 0; i < 115; ++i)
      srcs[i] = (uint64_t)i * 416;

   static const char *names[] = {"115 calls", "115 calls, 25 barriers",
                                 "1 call, 115 regions", "2500 mixed calls",
                                 "1 call, 2500 mixed regions"};
   static VkBufferCopy2 mixed[2500];
   const unsigned nmodes = 5 + sizeof(large) / sizeof(large[0]);
   for (unsigned mode = 0; mode < nmodes; ++mode) {
      if (mode >= 5) {
         bench_large(qp, &large[mode - 5]);
         continue;
      }
      double best = 1e30;
      for (unsigned rep = 0; rep < 20; ++rep) {
         VkCommandBuffer cb = begin();
         vkCmdResetQueryPool(cb, qp, 0, 2);
         vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 0);
         if (mode >= 3) {
            rng = 0x9e3779b9;
            if (mode == 3) {
               mixed_copies(cb, 2500, 64, 65536, 0, false);
            } else {
               uint64_t next = 0;
               for (unsigned i = 0; i < 2500; ++i) {
                  const uint64_t size = rnd_size(64, 65536);
                  const uint64_t dof = rnd_offset(next);
                  next = (dof + size + 16 + 15) & ~15ull;
                  if (next > BUF_SIZE)
                     exit(4);
                  mixed[i] = (VkBufferCopy2){ .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                     .srcOffset = rnd_offset(i * 4096ull), .dstOffset = dof,
                     .size = size };
               }
               VkCopyBufferInfo2 info = { .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
                  .srcBuffer = bufs[0], .dstBuffer = bufs[1], .regionCount = 2500,
                  .pRegions = mixed };
               vkCmdCopyBuffer2(cb, &info);
            }
         } else if (mode == 2) {
            VkBufferCopy2 regions[115];
            for (unsigned i = 0; i < 115; ++i)
               regions[i] = (VkBufferCopy2){ .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                  .srcOffset = srcs[i], .dstOffset = slots[i], .size = 416 };
            VkCopyBufferInfo2 info = { .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
               .srcBuffer = bufs[0], .dstBuffer = bufs[1], .regionCount = 115,
               .pRegions = regions };
            vkCmdCopyBuffer2(cb, &info);
         } else {
            for (unsigned i = 0; i < 115; ++i) {
               if (mode == 1 && i && (i * 26) / 115 != ((i - 1) * 26) / 115)
                  xfer_barrier(cb);
               copy(cb, 0, srcs[i], 1, slots[i], 416);
            }
         }
         const double us = submit_timed(cb, qp);
         if (us < best)
            best = us;
      }
      printf("BENCH %-24s best of 20: %8.1f us\n", names[mode], best);
   }
   vkDestroyQueryPool(dev, qp, NULL);
}

int
main(int argc, char **argv)
{
   bool do_bench = false;
   for (int i = 1; i < argc; ++i) {
      if (!strcmp(argv[i], "--record-only")) record_only = true;
      else if (!strcmp(argv[i], "--bench")) do_bench = true;
      else return 2;
   }
   if (record_only && do_bench) return 2;

   VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3 };
   VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app };
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 1;
   VkResult r = vkEnumeratePhysicalDevices(instance, &count, &physical);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || !count) return 3;
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(physical, &props);
   timestamp_period = props.limits.timestampPeriod;

   float priority = 1;
   VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &priority };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE };
   VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
   CHECK(vkCreateDevice(physical, &dci, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);
   VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
   CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));
   fprintf(stderr, "Device: %s; mode: %s\n", props.deviceName,
           record_only ? "record only, no GPU submit" : "GPU readback");

   make_buffers();
   unsigned failures = 0;
   failures += case_scattered(0, "115 scattered 416-byte copies, no barrier");
   failures += case_scattered(4, "115 scattered 416-byte copies, barrier every 4");
   failures += case_scattered(1, "115 scattered 416-byte copies, barrier after each");
   failures += case_overlap();
   failures += case_same_buffer();
   failures += case_odd_sizes();
   failures += case_mixed_commands();
   failures += case_multi_region();
   failures += case_mixed(0, "1200 mixed sizes and alignments, no barrier");
   failures += case_mixed(7, "1200 mixed sizes and alignments, barrier every 7");
   failures += case_interleaved();
   failures += case_conflict_after(200, false, "200 copies, then reads of them");
   failures += case_conflict_after(600, false, "600 copies, then reads of them");
   failures += case_conflict_after(600, true, "600 copies, then overwrites of them");
   failures += case_large();
   if (do_bench)
      bench();

   printf("%s: %u failing case(s)\n", failures ? "FAIL" : "PASS", failures);
   return failures ? 1 : 0;
}
