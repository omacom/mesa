/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include "hk_memory_budget.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void
write_bytes(const char *path, const void *data, size_t len)
{
   FILE *file = fopen(path, "wb");
   assert(file);
   assert(fwrite(data, 1, len, file) == len);
   assert(!fclose(file));
}

static void
write_file(const char *path, const char *value)
{
   write_bytes(path, value, strlen(value));
}

static void
make_temp_dir(char *buf, size_t size)
{
   const char *tmp = getenv("TMPDIR");
   if (!tmp || !tmp[0])
      tmp = "/tmp";
   int n = snprintf(buf, size, "%s/hk-memory-budget-XXXXXX", tmp);
   assert(n > 0 && (size_t)n < size);
   assert(mkdtemp(buf));
}

static int
check_null_guards(void)
{
   char temp[512];
   make_temp_dir(temp, sizeof(temp));
   char cg_path[640], mi_path[640], mnt_dir[640], max_path[700], cur_path[700];
   snprintf(cg_path, sizeof(cg_path), "%s/cgroup", temp);
   snprintf(mi_path, sizeof(mi_path), "%s/mountinfo", temp);
   snprintf(mnt_dir, sizeof(mnt_dir), "%s/cg", temp);
   snprintf(max_path, sizeof(max_path), "%s/memory.max", mnt_dir);
   snprintf(cur_path, sizeof(cur_path), "%s/memory.current", mnt_dir);
   assert(!mkdir(mnt_dir, 0700));
   write_file(cg_path, "0::/\n");
   char mountinfo[1024];
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s rw - cgroup2 cgroup rw\n", mnt_dir);
   write_file(mi_path, mountinfo);
   write_file(max_path, "4096\n");
   write_file(cur_path, "1024\n");

   uint64_t avail = UINT64_C(0xdeadbeefcafebabe);
   if (hk_get_cgroup_memory_available(NULL, mi_path, &avail) ||
       avail != UINT64_C(0xdeadbeefcafebabe)) {
      fprintf(stderr, "FAIL: NULL proc_cgroup accepted or mutated output\n");
      return 1;
   }
   if (hk_get_cgroup_memory_available(cg_path, NULL, &avail) ||
       avail != UINT64_C(0xdeadbeefcafebabe)) {
      fprintf(stderr, "FAIL: NULL proc_mountinfo accepted or mutated output\n");
      return 1;
   }
   if (hk_get_cgroup_memory_available(cg_path, mi_path, NULL)) {
      fprintf(stderr, "FAIL: NULL available output accepted\n");
      return 1;
   }

   /* Positive control: valid arguments still succeed. */
   if (!hk_get_cgroup_memory_available(cg_path, mi_path, &avail) ||
       avail != 3072) {
      fprintf(stderr, "FAIL: valid cgroup query failed (avail=%llu)\n",
              (unsigned long long)avail);
      return 1;
   }

   assert(!unlink(max_path));
   assert(!unlink(cur_path));
   assert(!unlink(cg_path));
   assert(!unlink(mi_path));
   assert(!rmdir(mnt_dir));
   assert(!rmdir(temp));
   return 0;
}

static int
check_octal_unescape_bounds(void)
{
   char temp[512];
   make_temp_dir(temp, sizeof(temp));
   char cg_path[640], mi_path[640], grp_dir[640], sub_dir[640], dot_dir[640];
   char p1[700], p2[700], p3[700], p4[700], p5[700], p6[700];
   snprintf(cg_path, sizeof(cg_path), "%s/cgroup", temp);
   snprintf(mi_path, sizeof(mi_path), "%s/mountinfo", temp);
   snprintf(grp_dir, sizeof(grp_dir), "%s/group", temp);
   snprintf(sub_dir, sizeof(sub_dir), "%s/group/sub", temp);
   snprintf(dot_dir, sizeof(dot_dir), "%s/v1.2", temp);
   assert(!mkdir(grp_dir, 0700));
   assert(!mkdir(sub_dir, 0700));
   assert(!mkdir(dot_dir, 0700));
   snprintf(p1, sizeof(p1), "%s/memory.max", grp_dir);
   snprintf(p2, sizeof(p2), "%s/memory.current", grp_dir);
   snprintf(p3, sizeof(p3), "%s/memory.max", sub_dir);
   snprintf(p4, sizeof(p4), "%s/memory.current", sub_dir);
   snprintf(p5, sizeof(p5), "%s/memory.max", dot_dir);
   snprintf(p6, sizeof(p6), "%s/memory.current", dot_dir);
   write_file(p1, "1000\n");
   write_file(p2, "200\n");
   write_file(p3, "2000\n");
   write_file(p4, "500\n");
   write_file(p5, "3000\n");
   write_file(p6, "1000\n");
   write_file(cg_path, "0::/\n");

   char mountinfo[1024];
   uint64_t avail = 99;

   /* \000 in mount path must be rejected instead of NUL-truncating to grp_dir. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s\\000ignored rw - cgroup2 cgroup rw\n", grp_dir);
   write_file(mi_path, mountinfo);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 99) {
      fprintf(stderr, "FAIL: \\000 NUL-truncation in mount accepted\n");
      return 1;
   }

   /* \400 (=256) wraps to NUL on narrowing to char; must be rejected. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s\\400ignored rw - cgroup2 cgroup rw\n", grp_dir);
   write_file(mi_path, mountinfo);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 99) {
      fprintf(stderr, "FAIL: \\400 overflow-to-NUL in mount accepted\n");
      return 1;
   }

   /* \457 (=303) wraps modulo 256 to '/' (0x2f); must be rejected. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s\\457sub rw - cgroup2 cgroup rw\n", grp_dir);
   write_file(mi_path, mountinfo);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 99) {
      fprintf(stderr, "FAIL: \\457 overflow-to-slash in mount accepted\n");
      return 1;
   }

   /* \000 in root field must not truncate "/\000other" to "/". */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 /\\000other %s rw - cgroup2 cgroup rw\n", grp_dir);
   write_file(mi_path, mountinfo);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 99) {
      fprintf(stderr, "FAIL: \\000 NUL-truncation in root accepted\n");
      return 1;
   }

   /* Escaped ".." traversal in mount must be rejected. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s/\\056\\056/group rw - cgroup2 cgroup rw\n", sub_dir);
   write_file(mi_path, mountinfo);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 99) {
      fprintf(stderr, "FAIL: escaped .. traversal in mount accepted\n");
      return 1;
   }

   /* Positive control: valid octal escape (\056 -> '.') in normal name succeeds. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s/v1\\0562 rw - cgroup2 cgroup rw\n", temp);
   write_file(mi_path, mountinfo);
   if (!hk_get_cgroup_memory_available(cg_path, mi_path, &avail) ||
       avail != 2000) {
      fprintf(stderr, "FAIL: valid \\056 octal escape rejected (avail=%llu)\n",
              (unsigned long long)avail);
      return 1;
   }

   assert(!unlink(p1));
   assert(!unlink(p2));
   assert(!unlink(p3));
   assert(!unlink(p4));
   assert(!unlink(p5));
   assert(!unlink(p6));
   assert(!unlink(cg_path));
   assert(!unlink(mi_path));
   assert(!rmdir(sub_dir));
   assert(!rmdir(grp_dir));
   assert(!rmdir(dot_dir));
   assert(!rmdir(temp));
   return 0;
}

static int
check_counter_truncation(void)
{
   char temp[512];
   make_temp_dir(temp, sizeof(temp));
   char cg_path[640], mi_path[640], mnt_dir[640], max_path[700], cur_path[700];
   snprintf(cg_path, sizeof(cg_path), "%s/cgroup", temp);
   snprintf(mi_path, sizeof(mi_path), "%s/mountinfo", temp);
   snprintf(mnt_dir, sizeof(mnt_dir), "%s/cg", temp);
   snprintf(max_path, sizeof(max_path), "%s/memory.max", mnt_dir);
   snprintf(cur_path, sizeof(cur_path), "%s/memory.current", mnt_dir);
   assert(!mkdir(mnt_dir, 0700));
   write_file(cg_path, "0::/\n");
   char mountinfo[1024];
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s rw - cgroup2 cgroup rw\n", mnt_dir);
   write_file(mi_path, mountinfo);
   write_file(cur_path, "10\n");

   /* 60 leading zeroes + "100" + "garbage\n": fgets(text, 64) stops right before
    * "garbage", falsely parsing 100! */
   const char *overlong =
      "000000000000000000000000000000000000000000000000000000000000100garbage\n";
   write_file(max_path, overlong);
   uint64_t avail = 77;
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 77) {
      fprintf(stderr, "FAIL: overlong >63-byte counter accepted (avail=%llu)\n",
              (unsigned long long)avail);
      return 1;
   }

   /* Embedded NUL inside counter file must be rejected. */
   const char nul_counter[] = "100\0garbage\n";
   write_bytes(max_path, nul_counter, sizeof(nul_counter) - 1);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 77) {
      fprintf(stderr, "FAIL: embedded-NUL counter accepted\n");
      return 1;
   }

   /* Multi-line corrupted counter file must be rejected. */
   write_file(max_path, "100\n200\n");
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 77) {
      fprintf(stderr, "FAIL: multi-line counter accepted\n");
      return 1;
   }

   /* Positive controls: UINT64_MAX boundary and counter without trailing LF. */
   write_file(max_path, "18446744073709551615\n");
   write_file(cur_path, "15\n");
   if (!hk_get_cgroup_memory_available(cg_path, mi_path, &avail) ||
       avail != UINT64_MAX - 15) {
      fprintf(stderr, "FAIL: UINT64_MAX counter rejected (avail=%llu)\n",
              (unsigned long long)avail);
      return 1;
   }

   write_file(max_path, "100");
   write_file(cur_path, "25");
   if (!hk_get_cgroup_memory_available(cg_path, mi_path, &avail) ||
       avail != 75) {
      fprintf(stderr, "FAIL: no-newline counter rejected (avail=%llu)\n",
              (unsigned long long)avail);
      return 1;
   }

   assert(!unlink(max_path));
   assert(!unlink(cur_path));
   assert(!unlink(cg_path));
   assert(!unlink(mi_path));
   assert(!rmdir(mnt_dir));
   assert(!rmdir(temp));
   return 0;
}

static int
check_mountinfo_separator(void)
{
   char temp[512];
   make_temp_dir(temp, sizeof(temp));
   char cg_path[640], mi_path[640], mnt_dir[640], max_path[700], cur_path[700];
   snprintf(cg_path, sizeof(cg_path), "%s/cgroup", temp);
   snprintf(mi_path, sizeof(mi_path), "%s/mountinfo", temp);
   snprintf(mnt_dir, sizeof(mnt_dir), "%s/fake", temp);
   snprintf(max_path, sizeof(max_path), "%s/memory.max", mnt_dir);
   snprintf(cur_path, sizeof(cur_path), "%s/memory.current", mnt_dir);
   assert(!mkdir(mnt_dir, 0700));
   write_file(cg_path, "0::/\n");
   write_file(max_path, "500\n");
   write_file(cur_path, "100\n");

   /* Non-cgroup2 mount (tmpfs) containing " - cgroup2 " in super options must
    * not be misclassified as cgroup2. */
   char mountinfo[1024];
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s rw - tmpfs tmpfs rw,opt=x - cgroup2 y\n", mnt_dir);
   write_file(mi_path, mountinfo);
   uint64_t avail = 55;
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 55) {
      fprintf(stderr, "FAIL: spoofed tmpfs line with ' - cgroup2 ' accepted\n");
      return 1;
   }

   /* Non-exact fstype prefix must be rejected. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s rw - cgroup20 cgroup rw\n", mnt_dir);
   write_file(mi_path, mountinfo);
   if (hk_get_cgroup_memory_available(cg_path, mi_path, &avail) || avail != 55) {
      fprintf(stderr, "FAIL: cgroup20 fstype accepted\n");
      return 1;
   }

   /* Positive control: real cgroup2 with optional fields and trailing slash. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s/ rw shared:1 master:2 - cgroup2 cgroup rw\n", mnt_dir);
   write_file(mi_path, mountinfo);
   if (!hk_get_cgroup_memory_available(cg_path, mi_path, &avail) ||
       avail != 400) {
      fprintf(stderr, "FAIL: valid cgroup2 with optional fields failed (avail=%llu)\n",
              (unsigned long long)avail);
      return 1;
   }

   assert(!unlink(max_path));
   assert(!unlink(cur_path));
   assert(!unlink(cg_path));
   assert(!unlink(mi_path));
   assert(!rmdir(mnt_dir));
   assert(!rmdir(temp));
   return 0;
}


static int
check_swap_memory_budget(void)
{
   const uint64_t mib = UINT64_C(1) << 20;
   const uint64_t gib = UINT64_C(1) << 30;

   /* Null pointer guard and live Linux query sanity. */
   assert(!hk_get_free_swap_memory(NULL));
#ifdef __linux__
   uint64_t live_swap = UINT64_MAX;
   assert(hk_get_free_swap_memory(&live_swap));
#endif

   /* Reserve is max(1 GiB, 2% of total RAM). */
   assert(hk_memory_reserve_for_total(0) == gib);
   assert(hk_memory_reserve_for_total(8 * gib) == gib);
   assert(hk_memory_reserve_for_total(50 * gib) == gib);
   assert(hk_memory_reserve_for_total(64 * gib) == (64 * gib) / 50);
   assert(hk_memory_reserve_for_total(128 * gib) == (128 * gib) / 50);
   assert(hk_memory_reserve_for_total(UINT64_MAX) == UINT64_MAX / 50);

   /* Swapless host (swap_free == 0): exact preservation of RAM-only checks. */
   assert(hk_effective_available_memory(768 * mib, 0, 16 * gib) == 768 * mib);
   assert(!hk_system_memory_budget_allows(mib, gib, 0, 16 * gib));
   assert(!hk_system_memory_budget_allows(64 * mib, gib + 64 * mib - 1, 0,
                                          16 * gib));
   assert(hk_system_memory_budget_allows(64 * mib, gib + 64 * mib, 0, 16 * gib));

   /* Allocations below 1 MiB always pass, even with zero RAM and zero swap. */
   assert(hk_system_memory_budget_allows(0, 0, 0, 16 * gib));
   assert(hk_system_memory_budget_allows(HK_MEMORY_CHECK_MIN - 1, 0, 0,
                                         16 * gib));
   assert(!hk_system_memory_budget_allows(HK_MEMORY_CHECK_MIN, 0, 0, 16 * gib));

   /* Swap / RAM-backed zram active: MemAvailable < 1 GiB reserve (e.g. cold
    * anonymous pages awaiting kswapd under default watermark_scale_factor)
    * credits half of SwapFree for ~2:1 zram overhead. */
   assert(hk_effective_available_memory(768 * mib, 8 * gib, 16 * gib) ==
          768 * mib + 4 * gib);
   assert(hk_system_memory_budget_allows(256 * mib, 768 * mib, 8 * gib,
                                         16 * gib));
   assert(hk_system_memory_budget_allows(3 * gib + 768 * mib, 768 * mib,
                                         8 * gib, 16 * gib));
   assert(!hk_system_memory_budget_allows(3 * gib + 768 * mib + 1, 768 * mib,
                                          8 * gib, 16 * gib));

   /* Nearly exhausted swap still enforces the 1 GiB reserve. */
   assert(hk_effective_available_memory(700 * mib, 512 * mib, 16 * gib) ==
          956 * mib);
   assert(!hk_system_memory_budget_allows(mib, 700 * mib, 512 * mib, 16 * gib));
   assert(hk_effective_available_memory(700 * mib, gib, 16 * gib) ==
          1212 * mib);
   assert(hk_system_memory_budget_allows(188 * mib, 700 * mib, gib, 16 * gib));
   assert(!hk_system_memory_budget_allows(188 * mib + 1, 700 * mib, gib,
                                          16 * gib));

   /* Oversized swap (e.g. 64 GiB swap on 16 GiB RAM) is capped at half of
    * currently occupied physical RAM so effective availability never exceeds
    * total physical RAM. */
   const uint64_t eff_big_swap =
      hk_effective_available_memory(512 * mib, 64 * gib, 16 * gib);
   assert(eff_big_swap == 512 * mib + (16 * gib - 512 * mib) / 2);
   assert(eff_big_swap <= 16 * gib);
   assert(hk_system_memory_budget_allows(eff_big_swap - gib, 512 * mib,
                                         64 * gib, 16 * gib));
   assert(!hk_system_memory_budget_allows(eff_big_swap - gib + 1, 512 * mib,
                                          64 * gib, 16 * gib));

   /* Hard physical RAM floor (reserve / 8): critically low MemAvailable
    * withholds all swap credit even when gigabytes of swap are free. */
   const uint64_t floor_16g = gib / HK_MEMORY_PHYSICAL_FLOOR_DIV;
   assert(floor_16g == 128 * mib);
   assert(hk_effective_available_memory(floor_16g - 1, 16 * gib, 16 * gib) ==
          floor_16g - 1);
   assert(hk_effective_available_memory(floor_16g - 1, UINT64_MAX, 16 * gib) ==
          floor_16g - 1);
   assert(!hk_system_memory_budget_allows(mib, floor_16g - 1, 16 * gib,
                                          16 * gib));
   assert(hk_system_memory_budget_allows(HK_MEMORY_CHECK_MIN - 1,
                                         floor_16g - 1, 16 * gib, 16 * gib));
   /* At the floor, swap credit applies cleanly. */
   assert(hk_effective_available_memory(floor_16g, 8 * gib, 16 * gib) ==
          floor_16g + 4 * gib);
   assert(hk_system_memory_budget_allows(256 * mib, floor_16g, 8 * gib,
                                         16 * gib));

   /* Above 50 GiB RAM, both the reserve (2%) and the floor (reserve / 8)
    * scale proportionally with total RAM. */
   const uint64_t reserve_128g = (128 * gib) / 50;
   const uint64_t floor_128g = reserve_128g / HK_MEMORY_PHYSICAL_FLOOR_DIV;
   assert(floor_128g > 128 * mib);
   assert(hk_effective_available_memory(floor_128g - 1, 64 * gib, 128 * gib) ==
          floor_128g - 1);
   assert(!hk_system_memory_budget_allows(mib, floor_128g - 1, 64 * gib,
                                          128 * gib));
   assert(hk_effective_available_memory(floor_128g, 64 * gib, 128 * gib) ==
          floor_128g + 32 * gib);
   assert(hk_system_memory_budget_allows(gib, floor_128g, 64 * gib, 128 * gib));

   /* Overflow, underflow, total_ram == 0, and avail_ram > total_ram safety. */
   assert(hk_effective_available_memory(512 * mib, 8 * gib, 0) ==
          512 * mib + 4 * gib);
   assert(hk_effective_available_memory(UINT64_MAX, UINT64_MAX, 0) ==
          UINT64_MAX);
   assert(hk_effective_available_memory(UINT64_MAX - 10, UINT64_MAX, 0) ==
          UINT64_MAX);
   assert(hk_effective_available_memory(64 * gib, 16 * gib, 32 * gib) ==
          64 * gib);
   assert(hk_effective_available_memory(UINT64_MAX, UINT64_MAX, UINT64_MAX) ==
          UINT64_MAX);
   assert(!hk_system_memory_budget_allows(UINT64_MAX, UINT64_MAX, UINT64_MAX,
                                          0));
   assert(!hk_system_memory_budget_allows(UINT64_MAX, UINT64_MAX, UINT64_MAX,
                                          UINT64_MAX));

   /* Monotonicity above the floor: raising avail_ram or swap_free never
    * reduces effective availability. */
   uint64_t prev = 0;
   for (uint64_t a = floor_16g; a <= 16 * gib; a += 256 * mib) {
      const uint64_t eff = hk_effective_available_memory(a, 16 * gib, 16 * gib);
      assert(eff >= prev);
      assert(eff >= a);
      assert(eff <= 16 * gib);
      prev = eff;
   }
   prev = 0;
   for (uint64_t s = 0; s <= 32 * gib; s += 2 * gib) {
      const uint64_t eff =
         hk_effective_available_memory(512 * mib, s, 16 * gib);
      assert(eff >= prev);
      assert(eff <= 16 * gib);
      prev = eff;
   }

   return 0;
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-null-guards"))
         return check_null_guards();
      if (!strcmp(argv[1], "--check-octal-unescape-bounds"))
         return check_octal_unescape_bounds();
      if (!strcmp(argv[1], "--check-counter-truncation"))
         return check_counter_truncation();
      if (!strcmp(argv[1], "--check-mountinfo-separator"))
         return check_mountinfo_separator();
      fprintf(stderr, "unknown check: %s\n", argv[1]);
      return 2;
   }

   char temp[512];
   make_temp_dir(temp, sizeof(temp));
   assert(!chdir(temp));
   assert(!mkdir("group mount", 0700));
   assert(!mkdir("group mount/parent", 0700));
   assert(!mkdir("group mount/parent/leaf", 0700));
   write_file("cgroup", "0::/parent/leaf\n");
   char mountinfo[4096];
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 / %s/group\\040mount rw - cgroup2 cgroup rw\n", temp);
   write_file("mountinfo", mountinfo);
   write_file("group mount/parent/memory.max", "2147483648\n");
   write_file("group mount/parent/memory.current", "1073741824\n");
   write_file("group mount/parent/leaf/memory.max", "max\n");
   write_file("group mount/parent/leaf/memory.current", "536870912\n");
   uint64_t available = 42;
   assert(hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(available == UINT64_C(1073741824));

   /* The leaf is unlimited; the ancestor counts sibling charges too. */
   write_file("group mount/parent/memory.current", "2147483648\n");
   assert(hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(available == 0);
   write_file("group mount/parent/memory.current", "2147483649\n");
   assert(hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(available == 0);

   write_file("group mount/parent/memory.current", "1073741824\n");
   write_file("group mount/parent/leaf/memory.max", "805306368\n");
   assert(hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(available == UINT64_C(268435456));

   /* A subtree mount's root is stripped from the process's cgroup path. */
   snprintf(mountinfo, sizeof(mountinfo),
            "1 0 0:1 /outside %s/group\\040mount rw - cgroup2 cgroup rw\n", temp);
   write_file("mountinfo", mountinfo);
   write_file("cgroup", "0::/outside/parent/leaf\n");
   assert(hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(available == UINT64_C(268435456));
   write_file("cgroup", "0::/outside-other/parent/leaf\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));

   write_file("cgroup", "0::/outside\n");
   write_file("group mount/memory.max", "100\n");
   write_file("group mount/memory.current", "75\n");
   assert(hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(available == 25);
   write_file("group mount/memory.max", "max\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   write_file("group mount/memory.max", "18446744073709551616\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   write_file("group mount/memory.max", "-1\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   write_file("group mount/memory.max", "100garbage\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   assert(!hk_get_cgroup_memory_available("missing", "mountinfo", &available));
   write_file("cgroup", "0::/../outside\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));
   write_file("cgroup", "2:memory:/outside\n");
   assert(!hk_get_cgroup_memory_available("cgroup", "mountinfo", &available));

   const char *files[] = {"cgroup", "mountinfo", "group mount/memory.max",
      "group mount/memory.current", "group mount/parent/memory.max",
      "group mount/parent/memory.current", "group mount/parent/leaf/memory.max",
      "group mount/parent/leaf/memory.current"};
   for (unsigned i = 0; i < sizeof(files) / sizeof(files[0]); ++i)
      assert(!unlink(files[i]));
   assert(!rmdir("group mount/parent/leaf"));
   assert(!rmdir("group mount/parent"));
   assert(!rmdir("group mount"));
   assert(!chdir("/"));
   assert(!rmdir(temp));
   assert(check_null_guards() == 0);
   assert(check_octal_unescape_bounds() == 0);
   assert(check_counter_truncation() == 0);
   assert(check_mountinfo_separator() == 0);
   assert(check_swap_memory_budget() == 0);
   puts("PASS: cgroup memory headroom, swap/zram budget math, and malformed input");
   return 0;
}
