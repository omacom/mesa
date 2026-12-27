/*
 * Copyright © 2018 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

/* it is a test after all */
#undef NDEBUG

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

#ifndef _WIN32
#include <err.h>
#else
#define errx(code, msg, ...)             \
   do {                                  \
      fprintf(stderr, msg, __VA_ARGS__); \
      exit(code);                        \
   } while (0);
#endif

#include "util/vma.h"

namespace {

static const uint64_t MEM_PAGE_SIZE = 4096;

struct allocation {
   uint64_t start_page;
   uint64_t num_pages;
};

struct allocation_less {
   bool operator()(const allocation& lhs, const allocation& rhs) const
   {
      assert(lhs.start_page + lhs.num_pages > lhs.start_page);
      return lhs.start_page + lhs.num_pages <= rhs.start_page;
   }
};

constexpr uint64_t allocation_end_page(const allocation& a) {
   return a.start_page + a.num_pages;
}

struct random_test {
   static const uint64_t MEM_START_PAGE = 1;
   static const uint64_t MEM_SIZE = 0xfffffffffffff000;
   static const uint64_t MEM_PAGES = MEM_SIZE / MEM_PAGE_SIZE;

   random_test(uint_fast32_t seed, bool alloc_high = true)
      : heap_holes{allocation{MEM_START_PAGE, MEM_PAGES}}, rand{seed}
   {
      util_vma_heap_init(&heap, MEM_START_PAGE * MEM_PAGE_SIZE, MEM_SIZE);
      heap.alloc_high = alloc_high;
   }

   ~random_test()
   {
      util_vma_heap_finish(&heap);
   }

   void test(unsigned long count)
   {
      std::uniform_int_distribution<> one_to_thousand(1, 1000);
      while (count-- > 0) {
         int action = one_to_thousand(rand);
         if (action == 1)          fill();
         else if (action == 2)     empty();
         else if (action < 374)    dealloc();
         else                      alloc();
      }
   }

   bool alloc(uint64_t size_order=52, uint64_t align_order=52)
   {
      std::geometric_distribution<> dist;

      if (align_order > 51)
         align_order = std::min(dist(rand), 51);
      uint64_t align_pages = 1ULL << align_order;
      uint64_t align = align_pages * MEM_PAGE_SIZE;

      if (size_order > 51)
         size_order = std::min(dist(rand), 51);
      uint64_t size_pages = 1ULL << size_order;
      uint64_t size = size_pages * MEM_PAGE_SIZE;

      uint64_t addr = util_vma_heap_alloc(&heap, size, align);

      if (addr == 0) {
         /* assert no gaps are present in the tracker that could satisfy this
          * allocation.
          */
         for (const auto& hole : heap_holes) {
            uint64_t hole_alignment_pages =
               (align_pages - (hole.start_page % align_pages)) % align_pages;
            assert(hole.num_pages < size_pages + hole_alignment_pages);
         }
         return false;
      } else {
         assert(addr % align == 0);
         uint64_t addr_page = addr / MEM_PAGE_SIZE;
         allocation a{addr_page, size_pages};
         auto i = heap_holes.find(a);
         assert(i != end(heap_holes));
         allocation hole = *i;

         assert(hole.start_page <= addr_page);
         assert(hole.num_pages >= size_pages + addr_page - hole.start_page);

         heap_holes.erase(i);
         if (hole.start_page < a.start_page) {
            heap_holes.emplace(allocation{hole.start_page,
                     a.start_page - hole.start_page});
         }
         if (allocation_end_page(hole) > allocation_end_page(a)) {
            heap_holes.emplace(allocation{allocation_end_page(a),
                     allocation_end_page(hole) - allocation_end_page(a)});
         }

         allocations.push_back(a);
         return true;
      }
   }

   void dealloc()
   {
      if (allocations.size() == 0)
         return;

      std::uniform_int_distribution<> dist(0, allocations.size() - 1);
      int to_dealloc = dist(rand);

      std::swap(allocations.at(to_dealloc), allocations.back());
      allocation a = allocations.back();
      allocations.pop_back();

      util_vma_heap_free(&heap, a.start_page * MEM_PAGE_SIZE,
                         a.num_pages * MEM_PAGE_SIZE);

      assert(heap_holes.find(a) == end(heap_holes));
      auto next = heap_holes.upper_bound(a);
      if (next != end(heap_holes)) {
         if (next->start_page == allocation_end_page(a)) {
            allocation x {a.start_page, a.num_pages + next->num_pages};
            next = heap_holes.erase(next);
            next = heap_holes.insert(next, x);

            if (next != begin(heap_holes)) {
               auto prev = next;
               prev--;
               if (allocation_end_page(*prev) == next->start_page) {
                  allocation x {prev->start_page,
                        prev->num_pages + next->num_pages};

                  heap_holes.erase(prev);
                  next = heap_holes.erase(next);
                  heap_holes.insert(next, x);
               }
            }

            return;
         }
      }

      if (next != begin(heap_holes)) {
         auto prev = next;
         prev--;
         if (allocation_end_page(*prev) == a.start_page) {
            allocation x {prev->start_page, prev->num_pages + a.num_pages};
            next = heap_holes.erase(prev);
            heap_holes.insert(next, x);

            return;
         }
      }

      heap_holes.emplace(a);
   }

   void fill()
   {
      for (int sz = 51; sz >= 0; sz--) {
         while (alloc(sz, 0))
            ;
      }
      assert(heap_holes.empty());
   }

   void empty()
   {
      while (allocations.size() != 0)
         dealloc();
      assert(heap_holes.size() == 1);
      auto& hole = *begin(heap_holes);
      assert(hole.start_page == MEM_START_PAGE && hole.num_pages == MEM_PAGES);
   }

   struct util_vma_heap heap;
   std::set<allocation, allocation_less> heap_holes;
   std::default_random_engine rand;
   std::vector<allocation> allocations;
};

void test_coalesce_and_alloc_addr()
{
   struct util_vma_heap heap;
   const uint64_t base = 0x10000;
   const uint64_t block = 0x1000;
   const unsigned n = 512;

   for (int high = 0; high < 2; high++) {
      util_vma_heap_init(&heap, base, n * block);
      heap.alloc_high = high != 0;

      /* Allocate the entire heap in block-sized chunks. */
      std::vector<uint64_t> addrs;
      addrs.reserve(n);
      for (unsigned i = 0; i < n; i++) {
         uint64_t a = util_vma_heap_alloc(&heap, block, block);
         assert(a >= base && a < base + n * block);
         addrs.push_back(a);
      }
      assert(heap.free_size == 0);
      assert(util_vma_heap_alloc(&heap, block, block) == 0);
      assert(!util_vma_heap_alloc_addr(&heap, base, block));

      /* Free every even block in ascending order -> n/2 disjoint holes
       * (tests fragmented low-address frees and isolated hole insertion). */
      std::sort(addrs.begin(), addrs.end());
      for (unsigned i = 0; i < n; i += 2)
         util_vma_heap_free(&heap, addrs[i], block);
      assert(heap.free_size == (n / 2) * block);

      /* Exercise alloc_addr hits and misses across fragmented holes. */
      assert(!util_vma_heap_alloc_addr(&heap, base - block, block));
      assert(!util_vma_heap_alloc_addr(&heap, addrs[1], block));
      assert(!util_vma_heap_alloc_addr(&heap, addrs[0], block * 2));
      assert(!util_vma_heap_alloc_addr(&heap, base + n * block, block));

      /* Split middle of an even hole via alloc_addr, then re-free to coalesce
       * both sides. */
      assert(util_vma_heap_alloc_addr(&heap, addrs[4] + 0x400, 0x400));
      assert(!util_vma_heap_alloc_addr(&heap, addrs[4] + 0x400, 0x400));
      util_vma_heap_free(&heap, addrs[4] + 0x400, 0x400);

      /* Allocate bottom and top sub-ranges of holes via alloc_addr. */
      assert(util_vma_heap_alloc_addr(&heap, addrs[6], 0x400));
      assert(util_vma_heap_alloc_addr(&heap, addrs[6] + 0xc00, 0x400));
      assert(util_vma_heap_alloc_addr(&heap, addrs[6] + 0x400, 0x800));
      /* Coalesce left-only (bottom), right-only (top), and both-sides (mid). */
      util_vma_heap_free(&heap, addrs[6], 0x400);
      util_vma_heap_free(&heap, addrs[6] + 0xc00, 0x400);
      util_vma_heap_free(&heap, addrs[6] + 0x400, 0x800);

      /* Free all remaining odd blocks to coalesce everything into one hole. */
      for (unsigned i = 1; i < n; i += 2)
         util_vma_heap_free(&heap, addrs[i], block);
      assert(heap.free_size == n * block);
      assert(util_vma_heap_get_max_free_continuous_size(&heap) == n * block);

      /* Re-allocate the entire coalesced region with alloc_addr. */
      assert(util_vma_heap_alloc_addr(&heap, base, n * block));
      assert(heap.free_size == 0);
      util_vma_heap_free(&heap, base, n * block);

      util_vma_heap_finish(&heap);
   }

   /* Top-of-64-bit address space boundary (offset + size wraps to 0). */
   const uint64_t top_start = UINT64_C(0xffffffffffff0000);
   const uint64_t top_size = UINT64_C(0x10000);
   util_vma_heap_init(&heap, top_start, top_size);
   assert(util_vma_heap_alloc_addr(&heap, top_start + 0x8000, 0x8000));
   assert(heap.free_size == 0x8000);
   util_vma_heap_free(&heap, top_start + 0x8000, 0x8000);
   assert(heap.free_size == top_size);
   util_vma_heap_finish(&heap);
}

}

int main(int argc, char **argv)
{
   unsigned long seed, count;
   if (argc == 3) {
      char *arg_end = NULL;
      seed = strtoul(argv[1], &arg_end, 0);
      if (!arg_end || *arg_end || seed == ULONG_MAX)
         errx(1, "invalid seed \"%s\"", argv[1]);

      arg_end = NULL;
      count = strtoul(argv[2], &arg_end, 0);
      if (!arg_end || *arg_end || count == ULONG_MAX)
         errx(1, "invalid count \"%s\"", argv[2]);
   } else if (argc == 1) {
      /* importantly chosen prime numbers. */
      seed = 8675309;
      count = 2459;
   } else {
      errx(1, "USAGE: %s seed iter_count\n", argv[0]);
   }

   random_test r_high{(uint_fast32_t)seed, true};
   r_high.test(count);

   random_test r_low{(uint_fast32_t)seed + 1, false};
   r_low.test(count);

   test_coalesce_and_alloc_addr();

   printf("ok\n");
   return 0;
}
