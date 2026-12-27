/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Check each AGX3B compact (88 B/thread, Profile 1) gen1 intersector body
 * against the full body it is cut from, instruction by instruction.
 *
 * The expected compact body is worked out here from the full body and the
 * op tables, not from the generators' own skip lists: drop the instructions
 * of the ops listed below, move the immediate SCS offsets listed below down
 * past the omitted [1792, 8320) region, and point every branch back at the
 * instruction it reached in the full body. test-agx3b-compact-rq.c compares
 * only lengths, which let mesa#2924's bug through: the compact triangle body
 * had also dropped ops 618..625, the leaf-action arm that updates the hit
 * word.
 *
 * Every check reports and fails on its own, so the test still checks in
 * -Db_ndebug=true builds.
 */

#include "agx3_alu_core.h"
#include "agx3_binder.h"
#include "agx3_cf_core.h"
#include "agx3_rt_gen1_aabb.h"
#include "agx3_rt_gen1_aabb_ops.h"
#include "agx3_rt_gen1_clique.h"
#include "agx3_rt_gen1_clique_ops.h"
#include "agx3_rt_gen1_instance_push.h"
#include "agx3_rt_gen1_instance_push_ops.h"
#include "agx3_rt_gen1_triangle.h"
#include "agx3_rt_gen1_triangle_ops.h"
#include "aurora/isa/disasm.h"
#include "util/macros.h"

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define ENC AGX_ISA_ENCODING_AGX3B

/* Every body starts with the same 64-byte header. */
#define HEADER     64u
#define BODY_MAX   (HEADER + 16384u)
#define INSTR_MAX  8192u
#define REBASE_MAX  16u
#define REPLACE_MAX 4u

/* Field 71 of ldscs/stscs is the immediate SCS byte offset. */
#define SCS_OFFSET_FIELD 71u

/* The compact layout leaves out the full layout's candidate control and
 * queue region [1792, 8320), so the SCS offsets above it that a compact
 * body still uses move down by its size. */
#define OMITTED_REGION_SIZE 6528u

struct op_range {
   unsigned first, last; /* inclusive */
};

struct op_replace {
   unsigned op;
   uint8_t bytes[16];
   uint8_t len;
};

struct compact_spec {
   const char *name;
   /* Ops of the full program that the compact body leaves out. */
   const struct op_range *omit;
   unsigned omit_count;
   /* Ops of the full program replaced by a different instruction in the
    * compact body (e.g., triangle op 589 draining scoreboards). */
   const struct op_replace *replace;
   unsigned replace_count;
   /* Immediate SCS offsets that move down by OMITTED_REGION_SIZE. Each one
    * must occur in an op the compact body keeps. */
   const unsigned *rebase;
   unsigned rebase_count;
};

struct instrs {
   unsigned count;
   unsigned start[INSTR_MAX + 1]; /* start[count] is the body length */
};

static uint8_t branch_template[AGX3_CF_MAX_LENGTH];

static bool PRINTFLIKE(2, 3)
fail(const char *name, const char *format, ...)
{
   va_list args;
   va_start(args, format);
   fprintf(stderr, "%s: ", name);
   vfprintf(stderr, format, args);
   fputc('\n', stderr);
   va_end(args);
   return false;
}

static void
print_bytes(const char *label, const uint8_t *bytes, unsigned count)
{
   fprintf(stderr, "  %-8s", label);
   for (unsigned i = 0; i < count; ++i)
      fprintf(stderr, " %02x", bytes[i]);
   fputc('\n', stderr);
}

static unsigned
instr_size(const struct instrs *in, unsigned k)
{
   return in->start[k + 1] - in->start[k];
}

static bool
split(const char *name, const uint8_t *code, unsigned length,
      struct instrs *out)
{
   out->count = 0;
   for (unsigned at = 0; at < length;) {
      if (out->count == INSTR_MAX)
         return fail(name, "more than %u instructions", INSTR_MAX);
      const signed n = agx3b_instr_length(code + at, length - at, NULL);
      if (n <= 0 || (unsigned)n > length - at)
         return fail(name, "no instruction decodes at byte %u", at);
      out->start[out->count++] = at;
      at += (unsigned)n;
   }
   out->start[out->count] = length;
   return true;
}

/* The branch the generators emit (agx3_cf_branch()), with displacement d. */
static bool
make_branch(int64_t d, uint8_t out[AGX3_CF_BRANCH_LENGTH])
{
   memcpy(out, branch_template, AGX3_CF_BRANCH_LENGTH);
   return agx3_cf_patch_branch(ENC, true, out, d);
}

/* The instruction that the branch at instruction k lands on (in->count for
 * the end of the body), or -1 when instruction k is not such a branch. */
static int
branch_target(const uint8_t *code, const struct instrs *in, unsigned k)
{
   if (instr_size(in, k) != AGX3_CF_BRANCH_LENGTH)
      return -1;
   for (unsigned t = 0; t <= in->count; ++t) {
      uint8_t branch[AGX3_CF_BRANCH_LENGTH];
      if (make_branch((int64_t)in->start[t] - (int64_t)in->start[k], branch) &&
          !memcmp(branch, code + in->start[k], AGX3_CF_BRANCH_LENGTH))
         return (int)t;
   }
   return -1;
}

static bool
op_matches(const uint8_t *code, const struct instrs *in, const int *target,
           unsigned k, const struct agx3_rt_gen1_native_op *op)
{
   if (instr_size(in, k) != op->size)
      return false;
   if (op->target != UINT32_MAX)
      return target[k] >= 0;
   uint8_t bytes[16], n = 0;
   return agx3_bind_compose(ENC, op->name, op->ep, op->fields, op->nfields,
                            NULL, 0, bytes, &n) &&
          n == op->size && !memcmp(bytes, code + in->start[k], n);
}

static bool
omitted(const struct compact_spec *spec, unsigned j)
{
   for (unsigned i = 0; i < spec->omit_count; ++i) {
      if (j >= spec->omit[i].first && j <= spec->omit[i].last)
         return true;
   }
   return false;
}

static int
replace_index(const struct compact_spec *spec, int op)
{
   if (op < 0)
      return -1;
   for (unsigned i = 0; i < spec->replace_count; ++i) {
      if (spec->replace[i].op == (unsigned)op)
         return (int)i;
   }
   return -1;
}

/* The index in spec->rebase of the SCS offset op moves, or -1. */
static int
rebase_index(const struct compact_spec *spec,
             const struct agx3_rt_gen1_native_op *op)
{
   if (op->name != AGX3_MN_ldscs && op->name != AGX3_MN_stscs)
      return -1;
   for (unsigned f = 0; f < op->nfields; ++f) {
      if (op->fields[f].field != SCS_OFFSET_FIELD)
         continue;
      for (unsigned r = 0; r < spec->rebase_count; ++r) {
         if (op->fields[f].value == spec->rebase[r])
            return (int)r;
      }
   }
   return -1;
}

static bool
check_compact_body(const struct compact_spec *spec,
                   const struct agx3_rt_gen1_native_op *ops, unsigned count,
                   const uint8_t *full, size_t full_length,
                   const uint8_t *compact, size_t compact_length)
{
   static struct instrs fi, ci;
   static int op_of[INSTR_MAX], target[INSTR_MAX];
   static bool keep[INSTR_MAX];
   static unsigned at[INSTR_MAX + 1];
   static uint8_t expect[BODY_MAX];
   const char *name = spec->name;

   if (spec->rebase_count > REBASE_MAX)
      return fail(name, "more than %u SCS offsets to move", REBASE_MAX);
   if (spec->replace_count > REPLACE_MAX)
      return fail(name, "more than %u ops to replace", REPLACE_MAX);
   for (unsigned i = 0; i < spec->omit_count; ++i) {
      if (spec->omit[i].first > spec->omit[i].last ||
          spec->omit[i].last >= count)
         return fail(name, "bad omitted op range %u..%u", spec->omit[i].first,
                     spec->omit[i].last);
   }
   if (full_length < HEADER || compact_length < HEADER ||
       full_length > BODY_MAX || compact_length > BODY_MAX)
      return fail(name, "body lengths %zu and %zu out of range", full_length,
                  compact_length);
   if (memcmp(full, compact, HEADER))
      return fail(name, "the 64-byte headers differ");

   const uint8_t *code = full + HEADER;
   if (!split(name, code, full_length - HEADER, &fi) ||
       !split(name, compact + HEADER, compact_length - HEADER, &ci))
      return false;

   for (unsigned k = 0; k < fi.count; ++k) {
      op_of[k] = -1;
      target[k] = branch_target(code, &fi, k);
   }

   /* Place the table's ops on the full body's instructions from both ends.
    * What stays unplaced is code the full body adds between ops (the
    * triangle's and the AABB's exact edge rules). */
   unsigned lo_op = 0, lo = 0;
   while (lo_op < count && lo < fi.count &&
          op_matches(code, &fi, target, lo, &ops[lo_op])) {
      op_of[lo] = (int)lo_op;
      lo++;
      lo_op++;
   }
   unsigned hi_op = count, hi = fi.count;
   while (hi_op > lo_op && hi > lo &&
          op_matches(code, &fi, target, hi - 1, &ops[hi_op - 1])) {
      hi--;
      hi_op--;
      op_of[hi] = (int)hi_op;
   }

   /* The unplaced instructions [lo, hi) lie among ops [lo_op, hi_op) and may
    * belong to the placed op on either side, so all of those ops must be
    * kept, or all omitted. */
   bool unplaced_kept = true;
   unsigned unplaced_omitted_ops = 0;
   if (lo < hi || lo_op < hi_op) {
      if (lo == hi)
         return fail(name, "ops %u..%u are not in the full body", lo_op,
                     hi_op - 1);
      const unsigned first = lo_op ? lo_op - 1 : 0;
      const unsigned last = hi_op < count ? hi_op : count - 1;
      unsigned kept = 0, dropped = 0;
      for (unsigned j = first; j <= last; ++j) {
         if (omitted(spec, j))
            dropped++;
         else
            kept++;
      }
      if (kept && dropped)
         return fail(name,
                     "ops %u..%u are partly omitted, but full instructions "
                     "%u..%u between them could not be placed",
                     first, last, lo, hi - 1);
      unplaced_kept = kept != 0;
      for (unsigned j = lo_op; j < hi_op; ++j) {
         if (unplaced_kept && rebase_index(spec, &ops[j]) >= 0)
            return fail(name, "op %u moves an SCS offset but could not be placed",
                        j);
         unplaced_omitted_ops += !unplaced_kept;
      }
   }

   unsigned omitted_ops = 0, placed_omitted_ops = 0;
   for (unsigned j = 0; j < count; ++j)
      omitted_ops += omitted(spec, j);
   for (unsigned k = 0; k < fi.count; ++k) {
      keep[k] = op_of[k] < 0 ? unplaced_kept : !omitted(spec, op_of[k]);
      placed_omitted_ops += op_of[k] >= 0 && !keep[k];
   }
   if (placed_omitted_ops + unplaced_omitted_ops != omitted_ops)
      return fail(name, "%u of the %u omitted ops were found in the full body",
                  placed_omitted_ops + unplaced_omitted_ops, omitted_ops);

   at[0] = 0;
   for (unsigned k = 0; k < fi.count; ++k) {
      if (!keep[k]) {
         at[k + 1] = at[k];
         continue;
      }
      const int rep = replace_index(spec, op_of[k]);
      at[k + 1] = at[k] + (rep >= 0 ? spec->replace[rep].len : instr_size(&fi, k));
   }

   /* Build the expected compact body. */
   bool used[REBASE_MAX] = {false};
   bool replaced[REPLACE_MAX] = {false};
   unsigned moved = 0, branches = 0;
   for (unsigned k = 0; k < fi.count; ++k) {
      if (!keep[k])
         continue;
      const int rep = replace_index(spec, op_of[k]);
      if (rep >= 0) {
         memcpy(expect + at[k], spec->replace[rep].bytes, spec->replace[rep].len);
         replaced[rep] = true;
         continue;
      }
      const unsigned n = instr_size(&fi, k);
      uint8_t *out = expect + at[k];
      memcpy(out, code + fi.start[k], n);

      if (target[k] >= 0) {
         const unsigned t = (unsigned)target[k];
         if (t < fi.count && !keep[t])
            return fail(name,
                        "the branch at full instruction %u (op %d) lands on "
                        "full instruction %u (op %d), which is omitted",
                        k, op_of[k], t, op_of[t]);
         if (!make_branch((int64_t)at[t] - (int64_t)at[k], out))
            return fail(name, "cannot re-aim the branch at full instruction %u",
                        k);
         branches++;
         continue;
      }

      if (op_of[k] < 0)
         continue;
      const struct agx3_rt_gen1_native_op *op = &ops[op_of[k]];
      const int r = rebase_index(spec, op);
      if (r < 0)
         continue;
      const struct agx3_field_kv offset = {
         .field = SCS_OFFSET_FIELD,
         .value = spec->rebase[r] - OMITTED_REGION_SIZE,
      };
      uint8_t bytes[16], len = 0;
      if (!agx3_bind_compose(ENC, op->name, op->ep, op->fields, op->nfields,
                             &offset, 1, bytes, &len) ||
          len != n)
         return fail(name, "op %d does not encode with SCS offset %u",
                     op_of[k], (unsigned)offset.value);
      memcpy(out, bytes, n);
      used[r] = true;
      moved++;
   }
   for (unsigned r = 0; r < spec->rebase_count; ++r) {
      if (!used[r])
         return fail(name, "no kept op uses SCS offset %u", spec->rebase[r]);
   }
   for (unsigned r = 0; r < spec->replace_count; ++r) {
      if (!replaced[r])
         return fail(name, "no kept op matches replacement op %u",
                     spec->replace[r].op);
   }

   /* Compare instruction by instruction, so that a difference names its op. */
   const uint8_t *got = compact + HEADER;
   unsigned c = 0;
   for (unsigned k = 0; k < fi.count; ++k) {
      if (!keep[k])
         continue;
      const unsigned n = at[k + 1] - at[k];
      if (c < ci.count && ci.start[c] == at[k] && instr_size(&ci, c) == n &&
          !memcmp(got + at[k], expect + at[k], n)) {
         c++;
         continue;
      }
      if (op_of[k] >= 0)
         fail(name,
              "compact instruction %u (byte %u) should be op %d, full "
              "instruction %u",
              c, at[k], op_of[k], k);
      else
         fail(name,
              "compact instruction %u (byte %u) should be full instruction "
              "%u, which the full body adds between ops",
              c, at[k], k);
      fprintf(stderr, "  compact body is %zu bytes, expected %u\n",
              compact_length - HEADER, at[fi.count]);
      print_bytes("expected", expect + at[k], n);
      if (c < ci.count)
         print_bytes("got", got + ci.start[c], instr_size(&ci, c));
      return false;
   }
   if (c != ci.count)
      return fail(name, "compact body has %u instructions, expected %u",
                  ci.count, c);

   printf("%s: %u ops, %u omitted, %u SCS offsets moved, %u branches: OK\n",
          name, count, omitted_ops, moved, branches);
   return true;
}

typedef bool (*body_generate)(uint8_t *out, size_t capacity, size_t *length);

static bool
check_program(const struct compact_spec *spec,
              const struct agx3_rt_gen1_native_op *ops, unsigned count,
              body_generate generate_full, body_generate generate_compact)
{
   static uint8_t full[BODY_MAX], compact[BODY_MAX];
   size_t full_length = 0, compact_length = 0;
   if (!generate_full(full, sizeof(full), &full_length))
      return fail(spec->name, "the full body does not generate");
   if (!generate_compact(compact, sizeof(compact), &compact_length))
      return fail(spec->name, "the compact body does not generate");
   return check_compact_body(spec, ops, count, full, full_length, compact,
                             compact_length);
}

/* The triangle leaf leaves out its candidate-queue code: the
 * enqueue block 450..588 (op 449 branches over it), and the queue-full
 * check 609..617 with the end 626 that closes it. Ops 618..625 between
 * them stay: they pick the leaf action and update the hit word at query
 * offset 260 (mesa#2924). The instance pointers move from 8960/9152 to
 * 2432/2624. */
static const struct op_range triangle_omit[] = {
   {450, 588},
   {609, 617},
   {626, 626},
};
static const unsigned triangle_rebase[] = {8960, 8964, 9152, 9156};

/* Compact Profile 1 never generates AABB hits: only the AABB body's 7-op
 * traversal-exit tail stays. */
static const struct op_range aabb_omit[] = {
   {0, ARRAY_SIZE(agx3_rt_gen1_aabb_ops) - 8},
};

static const unsigned instance_push_rebase[] = {
   8320, 8576, 8580, 8582, 8584, 8586, 9152, 9154, 9156,
};

/* Slot 140 leaves out slot 190's candidate-queue count check at query
 * offset 1792. */
static const struct op_range clique_140_omit[] = {
   {7, 7},
   {10, 11},
   {15, 19},
};
static const unsigned clique_147_rebase[] = {8576, 8580, 8582, 8584, 8586};

static const struct {
   unsigned slot, source_slot;
   struct compact_spec spec;
} clique_specs[] = {
   {140, 190,
    {.name = "clique 140",
     .omit = clique_140_omit,
     .omit_count = ARRAY_SIZE(clique_140_omit)}},
   {22, 102, {.name = "clique 22"}},
   {146, 196, {.name = "clique 146"}},
   {147, 197,
    {.name = "clique 147",
     .rebase = clique_147_rebase,
     .rebase_count = ARRAY_SIZE(clique_147_rebase)}},
   {145, 195, {.name = "clique 145"}},
   {26, 106, {.name = "clique 26"}},
};

static bool
check_cliques(void)
{
   static uint8_t full[BODY_MAX], compact[BODY_MAX];
   bool seen[ARRAY_SIZE(clique_specs)] = {false};
   bool ok = true;
   unsigned slot, source_slot;

   for (unsigned i = 0;
        agx3b_rt_gen1_compact_clique_slot(i, &slot, &source_slot); ++i) {
      unsigned s = 0;
      while (s < ARRAY_SIZE(clique_specs) && clique_specs[s].slot != slot)
         s++;
      if (s == ARRAY_SIZE(clique_specs) || seen[s] ||
          clique_specs[s].source_slot != source_slot) {
         ok = fail("clique", "unexpected compact slot %u from slot %u", slot,
                   source_slot);
         continue;
      }
      seen[s] = true;
      const struct compact_spec *spec = &clique_specs[s].spec;

      unsigned p = 0;
      while (p < ARRAY_SIZE(agx3_rt_gen1_clique_programs) &&
             agx3_rt_gen1_clique_programs[p].slot != source_slot)
         p++;
      if (p == ARRAY_SIZE(agx3_rt_gen1_clique_programs)) {
         ok = fail(spec->name, "no op table for slot %u", source_slot);
         continue;
      }

      size_t full_length = 0, compact_length = 0;
      if (!agx3_rt_gen1_clique_body_generate(source_slot, full, sizeof(full),
                                             &full_length) ||
          !agx3b_rt_gen1_compact_clique_body_generate(
             slot, compact, sizeof(compact), &compact_length)) {
         ok = fail(spec->name, "a body does not generate");
         continue;
      }
      if (!check_compact_body(spec, agx3_rt_gen1_clique_programs[p].ops,
                              agx3_rt_gen1_clique_programs[p].count, full,
                              full_length, compact, compact_length))
         ok = false;
   }
   for (unsigned s = 0; s < ARRAY_SIZE(clique_specs); ++s) {
      if (!seen[s])
         ok = fail(clique_specs[s].spec.name, "no such compact slot");
   }
   return ok;
}

int
main(void)
{
   uint8_t n = 0;
   if (!agx3_cf_branch(ENC, true, branch_template, &n) ||
       n != AGX3_CF_BRANCH_LENGTH) {
      fprintf(stderr, "agx3_cf_branch() failed\n");
      return 1;
   }

   /* Compact triangle replaces op 589 (clr r19 on the non-opaque arm) with a
    * 16-bit zeroing AND carrying scoreboard wait mask 0x3f so ops 168/169
    * (r18/r74) have completed before op 591 despite omitting ops 450..588. */
   struct op_replace triangle_replace[1] = {{.op = 589}};
   if (!agx3_alu_bit_imm(ENC, AGX3_ALU_BAND, true, 19, 19, 0,
                         AGX3_ALU_HINT_NONE, 0x3f,
                         triangle_replace[0].bytes,
                         &triangle_replace[0].len)) {
      fprintf(stderr, "agx3_alu_bit_imm() failed\n");
      return 1;
   }

   const struct compact_spec triangle = {
      .name = "triangle",
      .omit = triangle_omit,
      .omit_count = ARRAY_SIZE(triangle_omit),
      .replace = triangle_replace,
      .replace_count = ARRAY_SIZE(triangle_replace),
      .rebase = triangle_rebase,
      .rebase_count = ARRAY_SIZE(triangle_rebase),
   };
   static const struct compact_spec aabb = {
      .name = "aabb",
      .omit = aabb_omit,
      .omit_count = ARRAY_SIZE(aabb_omit),
   };
   static const struct compact_spec instance_push = {
      .name = "instance push",
      .rebase = instance_push_rebase,
      .rebase_count = ARRAY_SIZE(instance_push_rebase),
   };

   bool ok = true;
   if (!check_program(&triangle, agx3_rt_gen1_triangle_ops,
                      ARRAY_SIZE(agx3_rt_gen1_triangle_ops),
                      agx3_rt_gen1_triangle_body_generate,
                      agx3b_rt_gen1_compact_triangle_body_generate))
      ok = false;
   if (!check_program(&aabb, agx3_rt_gen1_aabb_ops,
                      ARRAY_SIZE(agx3_rt_gen1_aabb_ops),
                      agx3_rt_gen1_aabb_body_generate,
                      agx3b_rt_gen1_compact_aabb_body_generate))
      ok = false;
   if (!check_program(&instance_push, agx3_rt_gen1_instance_push_ops,
                      ARRAY_SIZE(agx3_rt_gen1_instance_push_ops),
                      agx3_rt_gen1_instance_push_body_generate,
                      agx3b_rt_gen1_compact_instance_push_body_generate))
      ok = false;
   if (!check_cliques())
      ok = false;

   puts(ok ? "agx3b_compact_bodies: PASS" : "agx3b_compact_bodies: FAIL");
   return ok ? 0 : 1;
}
