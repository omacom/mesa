/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Batched tessellation stages (hk_tess_batch.c): the real
 * hk_launch_tess_batched(), side streams, splice, flush points and
 * hk_cs_merge_cdm(), with launches, cache flushes, chunks and stream links
 * replaced by words this test decodes again. No GPU or DRM calls.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_tess_batch.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned tests, failures;

#define T(name, cond)                                                          \
   do {                                                                        \
      tests++;                                                                 \
      if (!(cond)) {                                                           \
         failures++;                                                           \
         printf("FAIL %s line %d\n", name, __LINE__);                          \
      } else                                                                   \
         printf("PASS %s\n", name);                                            \
   } while (0)

/* Records, one word each; a link carries its target in the next two. */
enum {
   LAUNCH = 0x10000000, /* | draw << 4 | stage */
   WEAK = 0x20000000,   /* the weak ordering tail of a launch */
   STRONG = 0x30000000, /* a cache flush */
   LINK = 0x40000000,
   OTHER = 0x50000000,  /* unrelated pre-graphics work */
   KIND = 0xf0000000,
};

#define CHUNK 65536
static void *chunks[256];
static unsigned nchunks;

static struct agx_ptr
chunk_alloc(void)
{
   assert(nchunks < ARRAY_SIZE(chunks));
   void *p = calloc(1, CHUNK);
   chunks[nchunks++] = p;
   return (struct agx_ptr){.cpu = p, .gpu = (uintptr_t)p};
}

struct agx_ptr
hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   (void)cmd;
   (void)alignment;
   assert(size <= CHUNK);
   return chunk_alloc();
}

void *
hk_cmd_buffer_emit_cs_jump(struct hk_cmd_buffer *cmd, void *current,
                           uint64_t target, bool vdm)
{
   (void)cmd;
   assert(!vdm);
   uint32_t *w = current;
   w[0] = LINK;
   memcpy(&w[1], &target, sizeof(target));
   return (uint8_t *)current + AGX_CDM_STREAM_LINK_LENGTH;
}

void
hk_fs2cs_flush_pending_slow(struct hk_cmd_buffer *cmd)
{
   assert(!cmd->state.fs2cs.pending);
}

/* The streams here record no sparse sites (hk_cs::sparse_sites stays zero),
 * so the merge never moves any. */
void
hk_cmd_buffer_move_sparse_sites(struct hk_cmd_buffer *cmd, const void *from,
                                const void *from_end, uint8_t *to, size_t skip)
{
   assert(!"no sparse sites are recorded");
}

/* As the driver's: move to a new chunk through a link when the space does
 * not fit. */
void
hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       size_t space)
{
   if (hk_cs_space_fits((uint8_t *)cs->end - (uint8_t *)cs->current, space,
                        AGX_CDM_STREAM_LINK_LENGTH))
      return;

   struct agx_ptr t = chunk_alloc();
   hk_cmd_buffer_emit_cs_jump(cmd, cs->current, t.gpu, false);
   cs->current = t.cpu;
   cs->end = (uint8_t *)t.cpu + CHUNK;
   cs->chunk = t;
   cs->stream_linked = true;
}

static void
put(struct hk_cs *cs, uint32_t word)
{
   *(uint32_t *)cs->current = word;
   cs->current = (uint8_t *)cs->current + 4;
}

static bool stub_alias_scope;
static unsigned alias_site_notes;

bool
hk_cmd_alias_scope(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   return stub_alias_scope;
}

void
hk_cdm_note_alias_site(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   alias_site_notes++;
}

/* As hk_cdm_flush(): strengthen a trailing barrier in place, else append. */
void
hk_cdm_cache_flush(struct hk_device *dev, struct hk_cs *cs)
{
   (void)dev;
   if (cs->current == cs->strong_flush_end)
      return;
   if (cs->current == cs->weak_barrier_end)
      ((uint32_t *)cs->current)[-1] = STRONG;
   else
      put(cs, STRONG);
   cs->strong_flush_end = cs->current;
   cs->weak_barrier_end = NULL;
   cs->stats.flushes++;
}

/* A native launch: the record and its weak ordering tail. */
static void
launch(struct hk_cs *cs, unsigned draw, unsigned stage)
{
   hk_ensure_cs_has_space(cs->cmd, cs, 0x2000);
   put(cs, LAUNCH | draw << 4 | stage);
   put(cs, WEAK);
   cs->weak_barrier_end = cs->current;
   cs->stats.cmds++;
}

static unsigned cur_draw;

static unsigned
stage_of(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   for (unsigned i = 0; i < HK_TESS_STAGES; ++i) {
      if (cmd->tess_batch.stages[i] == cs)
         return i;
   }
   for (unsigned i = 0; i < HK_GS_STAGES; ++i) {
      if (cmd->gs_batch.stages[i] == cs)
         return i;
   }
   for (unsigned i = 0; i < HK_MESH_CONS_STAGES; ++i) {
      if (cmd->mesh_cons_batch.stages[i] == cs)
         return i;
   }
   abort();
}

static unsigned m5_dispatches;
static unsigned g18_dispatches;

static void
launch_g18(struct hk_cs *cs, unsigned draw, unsigned stage)
{
   assert(!cs->stream_linked && !cs->g18_dispatch_sealed);
   assert(cs->stats.cmds + 1 < HK_G18_BATCH_LAUNCHES);
   put(cs, LAUNCH | draw << 4 | stage);
   put(cs, STRONG);
   cs->strong_flush_end = cs->current;
   cs->memory_flush_end = stub_alias_scope ? cs->current : NULL;
   cs->weak_barrier_end = NULL;
   cs->app_dispatch_end = cs->current;
   cs->g18_compute_resources.version = 2;
   cs->g18_compute_resources.flags = 1u;
   cs->g18_compute_resources.registers_16 =
      MAX2(cs->g18_compute_resources.registers_16, 16u + stage);
   cs->stats.cmds++;
}

/* The VS and TCS/GS launches. */
void
hk_dispatch_g17p_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_shader *s, struct agx_grid grid,
                        struct agx_workgroup local_size)
{
   (void)s;
   (void)local_size;
   if (agx_is_indirect(grid) || grid.count[0])
      launch(cs, cur_draw, stage_of(cmd, cs));
}

void
hk_dispatch_m5_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                      struct hk_shader *s, struct agx_grid grid,
                      struct agx_workgroup local_size)
{
   (void)s;
   (void)local_size;
   if (agx_is_indirect(grid) || grid.count[0]) {
      m5_dispatches++;
      launch(cs, cur_draw, stage_of(cmd, cs));
   }
}

void
hk_dispatch_g17g_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_shader *s, struct agx_grid grid,
                        struct agx_workgroup local_size)
{
   (void)s;
   (void)local_size;
   assert(!agx_is_indirect(grid));
   if (grid.count[0]) {
      g18_dispatches++;
      launch_g18(cs, cur_draw, stage_of(cmd, cs));
   }
}

static uint32_t last_precomp_threads;
static enum libagx_program last_precomp_idx;
static unsigned precomp_log_count;
static enum libagx_program precomp_log_idx[8];
static uint32_t precomp_log_threads[8];

/* The precompiled kernels, through the pre-graphics getter as the driver's
 * hk_dispatch_precomp_g17p(); a batched launch asks for no flush. */
void
hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                    enum agx_barrier barrier, enum libagx_program idx,
                    void *data, size_t data_size)
{
   (void)data;
   (void)data_size;
   assert(barrier == AGX_PREGFX);
   if (!grid.count[0])
      return;
   last_precomp_idx = idx;
   last_precomp_threads = grid.count[0];
   if (precomp_log_count < ARRAY_SIZE(precomp_log_idx)) {
      precomp_log_idx[precomp_log_count] = idx;
      precomp_log_threads[precomp_log_count] = grid.count[0];
      precomp_log_count++;
   }
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
   if (agx_chip_is_agx3d(hk_cmd_buffer_device(cmd)->dev.chip))
      launch_g18(cs, cur_draw, stage_of(cmd, cs));
   else
      launch(cs, cur_draw, stage_of(cmd, cs));
}

static uint8_t test_pool_buf[65536];
struct agx_ptr
hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd,
                        struct hk_uploader *uploader, uint32_t size,
                        uint32_t alignment, enum hk_cmd_bo_type type)
{
   (void)cmd;
   (void)uploader;
   (void)alignment;
   (void)type;
   assert(size <= sizeof(test_pool_buf));
   return (struct agx_ptr){
      .cpu = test_pool_buf,
      .gpu = (uint64_t)(uintptr_t)test_pool_buf,
   };
}

/* hk_launch_tess_batched() for one draw. `skip` stages dispatch nothing (an
 * empty grid); the count and tessellate stages share one grid, and the prefix
 * sum always runs. */
#define SKIP_TESS                                                              \
   (BITFIELD_BIT(HK_TESS_STAGE_COUNT) | BITFIELD_BIT(HK_TESS_STAGE_TESSELLATE))
static void
record_draw(struct hk_cmd_buffer *cmd, unsigned draw, unsigned skip)
{
   static struct hk_shader vs, tcs;
   vs.b.info.stats.instrs = tcs.b.info.stats.instrs = 2;
   tcs.info.tess.tcs_output_patch_size = 3;

   const struct agx_grid none = agx_1d(0);
   cur_draw = draw;
   hk_launch_tess_batched(
      cmd, &vs, &tcs, skip & BITFIELD_BIT(HK_TESS_STAGE_VS) ? none : agx_1d(3),
      skip & BITFIELD_BIT(HK_TESS_STAGE_TCS) ? none : agx_1d(3),
      skip & SKIP_TESS ? none : agx_1d(1),
      (struct hk_tess_info){.mode = TESS_PRIMITIVE_TRIANGLES}, 0);
}

/* Other work for the pre-graphics stream, ending in a flush. */
static void
other_work(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   put(cs, OTHER);
   cs->stats.cmds++;
   hk_cdm_cache_flush(NULL, cs);
}

/* The records of a stream in execution order, following its links. A link
 * must follow a barrier, or start the stream; returns the record count. */
static unsigned
decode(const struct hk_cs *cs, uint32_t *out, unsigned max, bool *link_ok)
{
   const uint32_t *w = cs->start;
   unsigned n = 0;
   *link_ok = true;
   while ((const void *)w != cs->current) {
      if ((*w & KIND) == LINK) {
         uint64_t target;
         memcpy(&target, &w[1], sizeof(target));
         if (n && (out[n - 1] & KIND) != WEAK && (out[n - 1] & KIND) != STRONG)
            *link_ok = false;
         w = (const uint32_t *)(uintptr_t)target;
         continue;
      }
      assert(n < max);
      out[n++] = *w++;
   }
   return n;
}

static unsigned
count(const uint32_t *r, unsigned n, uint32_t kind)
{
   unsigned c = 0;
   for (unsigned i = 0; i < n; ++i)
      c += (r[i] & KIND) == kind;
   return c;
}

/* Whether r is `draws` launches of each stage not in `skip`, stage by stage
 * in draw order, with weak ordering barriers between internal stages when
 * `weak_inter_stage` is true and a strong cache flush after the final stage
 * (or every stage when `weak_inter_stage` is false). */
static bool
stage_major_ex(const uint32_t *r, unsigned n, unsigned first, unsigned draws,
               unsigned skip, bool weak_inter_stage)
{
   int last_stage = -1;
   for (unsigned stage = 0; stage < HK_TESS_STAGES; ++stage) {
      if (!(skip & BITFIELD_BIT(stage)))
         last_stage = (int)stage;
   }
   unsigned i = 0;
   for (unsigned stage = 0; stage < HK_TESS_STAGES; ++stage) {
      if (skip & BITFIELD_BIT(stage))
         continue;
      for (unsigned d = first; d < first + draws; ++d) {
         if (i >= n || r[i++] != (LAUNCH | d << 4 | stage))
            return false;
      }
      const uint32_t want =
         (weak_inter_stage && (int)stage < last_stage) ? WEAK : STRONG;
      if (i >= n || r[i++] != want)
         return false;
   }
   return i == n;
}

static bool
stage_major(const uint32_t *r, unsigned n, unsigned first, unsigned draws,
            unsigned skip)
{
   return stage_major_ex(r, n, first, draws, skip, true);
}

static struct hk_cmd_buffer *
new_cmd(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   dev->dev.chip = AGX_CHIP_G17P;
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   cmd->vk.base.device = &dev->vk;
   list_inithead(&cmd->control_streams);
   return cmd;
}

static struct hk_cs *
open_pre_gfx(struct hk_cmd_buffer *cmd)
{
   return hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
}

#define MAX_RECORDS (16384 * HK_TESS_STAGES + 64)
static uint32_t r[MAX_RECORDS];

int
main(void)
{
   bool link_ok;
   unsigned n;

   /* Three draws: five flushes, not fifteen, and no weak barrier between
    * the launches of a stage. */
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *pre = open_pre_gfx(cmd);
   for (unsigned d = 0; d < 3; ++d)
      record_draw(cmd, d, 0);
   T("pending until a flush point",
     pre->current == pre->start && cmd->tess_batch.draws == 3);
   void *roots[HK_TESS_STAGES];
   for (unsigned i = 0; i < HK_TESS_STAGES; ++i)
      roots[i] = cmd->tess_batch.stages[i]->start;
   alias_site_notes = 0;
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("3 draws: stage-major", stage_major(r, n, 0, 3, 0));
   T("3 draws: 4 weak + 1 final strong barrier",
     count(r, n, STRONG) == 1 && count(r, n, WEAK) == 4 &&
     alias_site_notes == 4);
   T("3 draws: stats", pre->stats.cmds == 15 && cmd->tess_batch.draws == 0);
   bool kept = true;
   for (unsigned i = 0; i < HK_TESS_STAGES; ++i) {
      const struct hk_cs *stage = cmd->tess_batch.stages[i];
      kept &= stage && stage->start == roots[i] && stage->current == roots[i] &&
              !stage->stats.cmds;
   }
   T("copied side streams keep their roots, empty", kept);

   /* Alternating with other pre-graphics work reuses the five roots: no new
    * chunks beyond what the pre-graphics stream itself fills. */
   const unsigned chunks_before = nchunks;
   for (unsigned d = 3; d < 2003; ++d) {
      record_draw(cmd, d, 0);
      other_work(cmd);
   }
   T("alternating: roots reused", nchunks - chunks_before <= 2 &&
                                     cmd->tess_batch.stages[0]->start == roots[0]);

   /* The same where each stream lies behind a flush: a root that is taken
    * again starts at its chunk and not behind the last flush. */
   cmd = new_cmd();
   hk_cmd_buffer_device(cmd)->cdm_host_write_flush = OTHER;
   open_pre_gfx(cmd);
   bool behind = true;
   for (unsigned d = 0; d < 3; ++d) {
      record_draw(cmd, d, 0);
      other_work(cmd);
      for (unsigned i = 0; i < HK_TESS_STAGES; ++i) {
         const struct hk_cs *stage = cmd->tess_batch.stages[i];
         behind &= stage->host_write_flush && !stage->stats.cmds &&
                   stage->start == (uint8_t *)stage->chunk.cpu +
                                      HK_HOST_WRITE_FLUSH_SIZE &&
                   stage->addr == stage->chunk.gpu + HK_HOST_WRITE_FLUSH_SIZE;
         if (!d)
            roots[i] = stage->start;
         behind &= stage->start == roots[i];
      }
   }
   T("roots behind a flush stay where they are", behind);

   /* 1024 draws: each stage fits its 16 KiB side root unlinked, while all
    * five together outgrow the 16 KiB pre-graphics root so it links to a new
    * chunk and still copies the side streams. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   for (unsigned d = 0; d < 1024; ++d)
      record_draw(cmd, d, 0);
   for (unsigned i = 0; i < HK_TESS_STAGES; ++i)
      roots[i] = cmd->tess_batch.stages[i]->start;
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("1024 draws: stage-major", stage_major(r, n, 0, 1024, 0));
   T("1024 draws: 4 weak + 1 strong barrier",
     count(r, n, STRONG) == 1 && count(r, n, WEAK) == 4);
   T("1024 draws: linked", pre->stream_linked);
   T("1024 draws: links follow barriers", link_ok);
   T("1024 draws: copied into the linked stream",
     cmd->tess_batch.stages[0] && cmd->tess_batch.stages[4] &&
        cmd->tess_batch.stages[0]->start == roots[0] &&
        cmd->tess_batch.stages[4]->start == roots[4]);

   /* 16384 draws: side streams of more than one chunk are linked to instead
    * of copied, and become part of the pre-graphics stream. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   for (unsigned d = 0; d < 16384; ++d)
      record_draw(cmd, d, 0);
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("16384 draws: links follow barriers", link_ok);
   /* A side stream's own chunk links keep an intra-stage weak barrier before
    * them (between two launches of the same stage). */
   unsigned weak = 0, m = 0;
   for (unsigned i = 0; i < n; ++i) {
      const bool intra_stage_weak =
         (r[i] & KIND) == WEAK && i > 0 && i + 1 < n &&
         (r[i - 1] & KIND) == LAUNCH && (r[i + 1] & KIND) == LAUNCH &&
         (r[i - 1] & 0xf) == (r[i + 1] & 0xf);
      if (intra_stage_weak)
         weak++;
      else
         r[m++] = r[i];
   }
   T("16384 draws: stage-major, weak barriers only at chunk links & stage boundaries",
     stage_major(r, m, 0, 16384, 0) && weak && weak < 5 * 4);
   T("16384 draws: 1 final flush + 4 inter-stage weak",
     count(r, m, STRONG) == 1 && count(r, m, WEAK) == 4);
   T("16384 draws: linked side streams handed over",
     !cmd->tess_batch.stages[0] && !cmd->tess_batch.stages[4]);

   /* A small batch after that is still copied, into the linked stream. */
   const unsigned linked_before = n;
   for (unsigned d = 0; d < 3; ++d)
      record_draw(cmd, d, 0);
   for (unsigned i = 0; i < HK_TESS_STAGES; ++i)
      roots[i] = cmd->tess_batch.stages[i]->start;
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("into a linked stream: copied",
     stage_major(r + linked_before, n - linked_before, 0, 3, 0) && link_ok &&
        cmd->tess_batch.stages[0]->start == roots[0] &&
        cmd->tess_batch.stages[4]->start == roots[4]);

   /* A stage that exactly fills what is left of the pre-graphics chunk is
    * still copied whole, its flush in place, the link to the next chunk
    * after that flush. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   for (unsigned d = 0; d < 3; ++d)
      record_draw(cmd, d, 0);
   const struct hk_cs *vs0 = cmd->tess_batch.stages[HK_TESS_STAGE_VS];
   pre->end = (uint8_t *)pre->current +
              ((uint8_t *)vs0->current - (uint8_t *)vs0->start) +
              AGX_CDM_STREAM_LINK_LENGTH + HK_CS_SPACE_PADDING;
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("exact fit: barrier before the link",
     stage_major(r, n, 0, 3, 0) && count(r, n, STRONG) == 1 &&
        count(r, n, WEAK) == 4 && link_ok && pre->stream_linked);

   /* A patch site at a stage's tail (hk_cdm_note_alias_site()) stays: the
    * next draw's launch goes after it. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   record_draw(cmd, 0, 0);
   struct hk_cs *pinned = cmd->tess_batch.stages[HK_TESS_STAGE_VS];
   pinned->alias_pin = pinned->current;
   record_draw(cmd, 1, 0);
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("patch site: kept", n > 2 && r[0] == (LAUNCH | HK_TESS_STAGE_VS) &&
                            r[1] == WEAK && count(r, n, WEAK) == 5 &&
                            count(r, n, STRONG) == 1);

   /* Other pre-graphics work splits the batch: it follows the tessellation
    * of the draws before it and precedes that of the draws after it. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   record_draw(cmd, 0, 0);
   record_draw(cmd, 1, 0);
   other_work(cmd);
   T("other work flushes the batch", cmd->tess_batch.draws == 0);
   record_draw(cmd, 2, 0);
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   const unsigned first = 2 * HK_TESS_STAGES + HK_TESS_STAGES;
   T("split: first batch", stage_major(r, first, 0, 2, 0));
   T("split: other work after it", n > first && r[first] == OTHER &&
                                      r[first + 1] == STRONG);
   T("split: second batch",
     stage_major(r + first + 2, n - first - 2, 2, 1, 0));

   /* The batch's own fetch of the pre-graphics stream does not flush it. */
   record_draw(cmd, 3, 0);
   cmd->tess_batch.recording = true;
   T("recording: kept", open_pre_gfx(cmd) == pre && cmd->tess_batch.draws == 1);
   cmd->tess_batch.recording = false;

   /* The end of the render splices what is pending. */
   const unsigned before = n;
   hk_cmd_buffer_end_graphics(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("end of render flushes", cmd->current_cs.pre_gfx == NULL &&
                                 cmd->tess_batch.draws == 0 &&
                                 stage_major(r + before, n - before, 3, 1, 0));

   /* Stages without launches add no barrier: no two barriers adjacent. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   const unsigned skip = BITFIELD_BIT(HK_TESS_STAGE_TCS);
   for (unsigned d = 0; d < 4; ++d)
      record_draw(cmd, d, skip);
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("empty stage: no barrier for it",
     stage_major(r, n, 0, 4, skip) && count(r, n, STRONG) == 1 &&
        count(r, n, WEAK) == 3);

   /* A launch that a stage then skips (an empty grid after its tail was
    * dropped) still gets a barrier after it. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   record_draw(cmd, 0, 0);
   record_draw(cmd, 1, ~BITFIELD_BIT(HK_TESS_STAGE_PREFIX_SUM));
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   const uint32_t skipped[] = {
      LAUNCH | HK_TESS_STAGE_VS, WEAK, LAUNCH | HK_TESS_STAGE_TCS, WEAK,
      LAUNCH | HK_TESS_STAGE_COUNT, WEAK, LAUNCH | HK_TESS_STAGE_PREFIX_SUM,
      LAUNCH | 1 << 4 | HK_TESS_STAGE_PREFIX_SUM, WEAK,
      LAUNCH | HK_TESS_STAGE_TESSELLATE, STRONG,
   };
   T("skipped last launch: flushed",
     n == ARRAY_SIZE(skipped) && !memcmp(r, skipped, sizeof(skipped)));

   /* ... and a chunk link the next draw needs comes after that barrier, which
    * is put back, not right after the launch. */
   cmd = new_cmd();
   pre = open_pre_gfx(cmd);
   record_draw(cmd, 0, 0);
   record_draw(cmd, 1, BITFIELD_BIT(HK_TESS_STAGE_VS));
   struct hk_cs *vs = cmd->tess_batch.stages[HK_TESS_STAGE_VS];
   vs->end = (uint8_t *)vs->current + 0x100;
   record_draw(cmd, 2, 0);
   T("skipped launch, then a link: chunk linked", vs->stream_linked);
   hk_tess_batch_flush(cmd);
   n = decode(pre, r, MAX_RECORDS, &link_ok);
   T("skipped launch, then a link: link after a barrier",
     link_ok && n > 3 && r[0] == (LAUNCH | HK_TESS_STAGE_VS) && r[1] == WEAK &&
        r[2] == (LAUNCH | 2 << 4 | HK_TESS_STAGE_VS) && r[3] == WEAK);

   /* Nothing pending: no records. */
   hk_tess_batch_flush(cmd);
   T("empty flush", decode(pre, r, MAX_RECORDS, &link_ok) == n);

   /* Reset drops unspliced side streams. */
   record_draw(cmd, 2, 0);
   hk_tess_batch_reset(cmd);
   T("reset", cmd->tess_batch.draws == 0 && !cmd->tess_batch.stages[0]);

   /* M5 HAL300 path routes VS/TCS through hk_dispatch_m5_native() and uses
    * weak inter-stage barriers + 1 final strong flush on single-die M5. */
   struct hk_cmd_buffer *m5_cmd = new_cmd();
   hk_cmd_buffer_device(m5_cmd)->dev.chip = AGX_CHIP_G17S;
   struct hk_cs *m5_pre = open_pre_gfx(m5_cmd);
   m5_dispatches = 0;
   for (unsigned d = 0; d < 3; ++d)
      record_draw(m5_cmd, d, 0);
   hk_tess_batch_flush(m5_cmd);
   n = decode(m5_pre, r, MAX_RECORDS, &link_ok);
   T("M5 3 draws: routes VS/TCS via hk_dispatch_m5_native", m5_dispatches == 6);
   T("M5 3 draws: stage-major", stage_major(r, n, 0, 3, 0));
   T("M5 3 draws: 4 weak + 1 strong barrier",
     count(r, n, STRONG) == 1 && count(r, n, WEAK) == 4);
   T("M5 3 draws: stats", m5_pre->stats.cmds == 15 && m5_cmd->tess_batch.draws == 0);
   hk_tess_batch_reset(m5_cmd);

   /* Conservative fallbacks keep 5 strong flushes:
    * 1) FULLCDMBARRIER perftest override
    * 2) alias_scope active
    * 3) VS/TCS shader writes storage images
    * 4) dual-die chip without agx_chip_cdm_pure_ssbo_weak() (G17D) */
   {
      struct hk_cmd_buffer *fb_cmd = new_cmd();
      hk_cmd_buffer_device(fb_cmd)->perftest |= HK_PERF_FULLCDMBARRIER;
      struct hk_cs *fb_pre = open_pre_gfx(fb_cmd);
      record_draw(fb_cmd, 0, 0);
      hk_tess_batch_flush(fb_cmd);
      n = decode(fb_pre, r, MAX_RECORDS, &link_ok);
      T("FULLCDMBARRIER keeps 5 strong flushes",
        stage_major_ex(r, n, 0, 1, 0, false) && count(r, n, STRONG) == 5 &&
           count(r, n, WEAK) == 0);
      hk_tess_batch_reset(fb_cmd);
   }
   {
      struct hk_cmd_buffer *fb_cmd = new_cmd();
      struct hk_cs *fb_pre = open_pre_gfx(fb_cmd);
      stub_alias_scope = true;
      record_draw(fb_cmd, 0, 0);
      hk_tess_batch_flush(fb_cmd);
      stub_alias_scope = false;
      n = decode(fb_pre, r, MAX_RECORDS, &link_ok);
      T("alias_scope keeps 5 strong flushes",
        stage_major_ex(r, n, 0, 1, 0, false) && count(r, n, STRONG) == 5 &&
           count(r, n, WEAK) == 0);
      hk_tess_batch_reset(fb_cmd);
   }
   {
      struct hk_cmd_buffer *fb_cmd = new_cmd();
      struct hk_cs *fb_pre = open_pre_gfx(fb_cmd);
      static struct hk_shader vs_img, tcs_plain;
      vs_img.b.info.stats.instrs = tcs_plain.b.info.stats.instrs = 2;
      vs_img.info.writes_images = true;
      tcs_plain.info.tess.tcs_output_patch_size = 3;
      cur_draw = 0;
      hk_launch_tess_batched(fb_cmd, &vs_img, &tcs_plain, agx_1d(3), agx_1d(3),
                             agx_1d(1),
                             (struct hk_tess_info){.mode = TESS_PRIMITIVE_TRIANGLES},
                             0);
      hk_tess_batch_flush(fb_cmd);
      n = decode(fb_pre, r, MAX_RECORDS, &link_ok);
      T("writes_images VS keeps 5 strong flushes",
        stage_major_ex(r, n, 0, 1, 0, false) && count(r, n, STRONG) == 5 &&
           count(r, n, WEAK) == 0);
      hk_tess_batch_reset(fb_cmd);
   }
   {
      struct hk_cmd_buffer *fb_cmd = new_cmd();
      hk_cmd_buffer_device(fb_cmd)->dev.chip = AGX_CHIP_G17D;
      struct hk_cs *fb_pre = open_pre_gfx(fb_cmd);
      record_draw(fb_cmd, 0, 0);
      hk_tess_batch_flush(fb_cmd);
      n = decode(fb_pre, r, MAX_RECORDS, &link_ok);
      T("dual-die G17D keeps 5 strong flushes",
        stage_major_ex(r, n, 0, 1, 0, false) && count(r, n, STRONG) == 5 &&
           count(r, n, WEAK) == 0);
      hk_tess_batch_reset(fb_cmd);
   }

   /* Which draws may join a batch. */
   struct agx_draw direct = {.b = agx_3d(3, 1, 1)};
   struct agx_draw direct_restart = {.b = agx_3d(3, 1, 1), .restart = true};
   struct agx_draw indirect = {.b = agx_grid_indirect(0x10000)};
   T("batchable: direct (HAL200)",
     hk_tess_batchable(AGX_CHIP_G17P, direct, false, false));
   T("batchable: native AGX3 G15/G16",
     hk_tess_batchable(AGX_CHIP_G15G, direct, false, false) &&
        hk_tess_batchable(AGX_CHIP_G16G, direct, false, false));
   T("batchable: direct (M5 G17S)",
     hk_tess_batchable(AGX_CHIP_G17S, direct, false, false));
   T("batchable: direct (M5 G17G)",
     hk_tess_batchable(AGX_CHIP_G17G, direct, false, false));
   T("batchable: not indirect",
     !hk_tess_batchable(AGX_CHIP_G17P, indirect, false, false) &&
     !hk_tess_batchable(AGX_CHIP_G17S, indirect, false, false));
   T("batchable: not with primitive restart",
     !hk_tess_batchable(AGX_CHIP_G17P, direct_restart, false, false) &&
     !hk_tess_batchable(AGX_CHIP_G15S, direct_restart, false, false) &&
     !hk_tess_batchable(AGX_CHIP_G17S, direct_restart, false, false));
   T("batchable: not with a geometry shader",
     !hk_tess_batchable(AGX_CHIP_G17P, direct, true, false) &&
     !hk_tess_batchable(AGX_CHIP_G17S, direct, true, false));
   T("batchable: not with queries counting",
     !hk_tess_batchable(AGX_CHIP_G17P, direct, false, true) &&
     !hk_tess_batchable(AGX_CHIP_G17S, direct, false, true));
   T("batchable: direct (G18G)",
     hk_tess_batchable(AGX_CHIP_G18G, direct, false, false) &&
        !hk_tess_batchable(AGX_CHIP_G18G, indirect, false, false) &&
        !hk_tess_batchable(AGX_CHIP_G18G, direct_restart, false, false) &&
        !hk_tess_batchable(AGX_CHIP_G18G, direct, true, false) &&
        !hk_tess_batchable(AGX_CHIP_G18G, direct, false, true));
   T("batchable: not on AGX2",
     !hk_tess_batchable(AGX_CHIP_G13G, direct, false, false));

   /* Batched indirect GS draws on G17P: 1 batched setup launch (3 threads) ->
    * 1 strong flush -> 3 low-scratch indirect-local SW VS overlapped ->
    * 1 strong flush -> 3 low-scratch indirect-local SW GS overlapped ->
    * 1 strong flush. */
   {
      struct hk_cmd_buffer *gs_cmd = new_cmd();
      struct hk_cs *gs_pre = open_pre_gfx(gs_cmd);
      static struct hk_shader gs_vs, gs_main;
      gs_vs.b.info.stats.instrs = gs_main.b.info.stats.instrs = 2;
      const struct libagx_gs_setup_indirect_args gsi = {0};
      const struct agx_workgroup wg = agx_workgroup(64, 1, 1);

      for (unsigned d = 0; d < 3; ++d) {
         cur_draw = d;
         hk_launch_gs_batched(gs_cmd, &gsi, &gs_vs, &gs_main,
                              agx_grid_indirect_local(0x1000 + d * 64),
                              agx_grid_indirect_local(0x2000 + d * 64), wg);
      }
      T("gs batch: pending before flush", gs_cmd->gs_batch.draws == 3 &&
                                             gs_pre->stats.cmds == 0);
      cur_draw = 0;
      other_work(gs_cmd);
      n = decode(gs_pre, r, MAX_RECORDS, &link_ok);
      /* 1 batched setup + STRONG + 3 VS + STRONG + 3 GS + STRONG + OTHER + STRONG = 12. */
      const uint32_t exp_gs[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_SETUP,
         STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_VS,
         STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_GS,
         STRONG,
         OTHER,
         STRONG,
      };
      T("gs batch: 3 indirect draws batch setup + overlap and flush before other_work",
        link_ok && gs_cmd->gs_batch.draws == 0 && n == ARRAY_SIZE(exp_gs) &&
           memcmp(r, exp_gs, sizeof(exp_gs)) == 0 &&
           last_precomp_idx == LIBAGX_GS_SETUP_INDIRECT_BATCH &&
           last_precomp_threads == 3);
      T("gs batchable predicates",
        hk_gs_batchable(AGX_CHIP_G17P, false, false, false, false) &&
           hk_gs_batchable(AGX_CHIP_G17P, true, false, false, false) &&
           hk_gs_batchable(AGX_CHIP_G17S, false, false, false, false) &&
           hk_gs_batchable(AGX_CHIP_G17S, true, false, false, false) &&
           hk_gs_batchable(AGX_CHIP_G18G, false, false, false, false) &&
           !hk_gs_batchable(AGX_CHIP_G18G, true, false, false, false) &&
           !hk_gs_batchable(AGX_CHIP_G17P, false, true, false, false) &&
           !hk_gs_batchable(AGX_CHIP_G17P, false, false, true, false) &&
           !hk_gs_batchable(AGX_CHIP_G17P, false, false, false, true) &&
           !hk_gs_batchable(AGX_CHIP_G18G, false, true, false, false) &&
           !hk_gs_batchable(AGX_CHIP_G18G, false, false, true, false) &&
           !hk_gs_batchable(AGX_CHIP_G18G, false, false, false, true) &&
           !hk_gs_batchable(AGX_CHIP_G13G, false, false, false, false));

      /* Direct GS draws overlap without separating weak barriers and skip the
       * empty SETUP stage. */
      struct hk_cmd_buffer *gs_dir = new_cmd();
      struct hk_cs *dir_pre = open_pre_gfx(gs_dir);
      for (unsigned d = 0; d < 3; ++d) {
         cur_draw = d;
         hk_launch_gs_batched(gs_dir, NULL, &gs_vs, &gs_main, agx_1d(64),
                              agx_1d(32), wg);
      }
      hk_tess_batch_flush(gs_dir);
      n = decode(dir_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_dir[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_VS,
         STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_GS,
         STRONG,
      };
      T("gs batch: direct draws overlap without weak barriers",
        link_ok && n == ARRAY_SIZE(exp_dir) &&
           memcmp(r, exp_dir, sizeof(exp_dir)) == 0);
      hk_tess_batch_reset(gs_dir);

      /* High-scratch indirect GS draw -> empty direct GS grid (e.g. 2 vertices
       * on TRIANGLE_LIST) -> non-empty direct GS draw must NOT drop the
       * non-overlapping launch's trailing weak ordering barrier. */
      static struct hk_shader gs_vs_spill, gs_main_spill;
      gs_vs_spill.b.info.stats.instrs = gs_main_spill.b.info.stats.instrs = 2;
      gs_vs_spill.b.info.scratch_size = HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
      gs_main_spill.b.info.scratch_size = HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
      struct hk_cmd_buffer *gs_mix = new_cmd();
      struct hk_cs *mix_pre = open_pre_gfx(gs_mix);
      cur_draw = 0;
      hk_launch_gs_batched(gs_mix, &gsi, &gs_vs_spill, &gs_main_spill,
                           agx_grid_indirect_local(0x1000),
                           agx_grid_indirect_local(0x2000), wg);
      cur_draw = 1;
      hk_launch_gs_batched(gs_mix, NULL, &gs_vs, &gs_main, agx_1d(2),
                           agx_1d(0), wg);
      cur_draw = 2;
      hk_launch_gs_batched(gs_mix, NULL, &gs_vs, &gs_main, agx_1d(3),
                           agx_1d(1), wg);
      cur_draw = 0;
      hk_tess_batch_flush(gs_mix);
      n = decode(mix_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_mix[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_SETUP,
         STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         WEAK,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_VS,
         STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         WEAK,
         LAUNCH | (2u << 4) | HK_GS_STAGE_GS,
         STRONG,
      };
      T("gs batch: high-scratch indirect -> empty direct -> direct keeps weak barrier",
        link_ok && n == ARRAY_SIZE(exp_mix) &&
           memcmp(r, exp_mix, sizeof(exp_mix)) == 0 &&
           last_precomp_idx == LIBAGX_GS_SETUP_INDIRECT &&
           last_precomp_threads == 1);
      hk_tess_batch_reset(gs_mix);

      /* Direct G17P GS draws must apply the same scratch, SpecTPR scratch,
       * ray-traversal, and FULLCDMBARRIER overlap guards as indirect/G18G. */
      const uint32_t exp_dir_guarded[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         WEAK,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
         STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         WEAK,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
         STRONG,
      };
      {
         struct hk_cmd_buffer *gs_dir_spill = new_cmd();
         struct hk_cs *pre = open_pre_gfx(gs_dir_spill);
         cur_draw = 0;
         hk_launch_gs_batched(gs_dir_spill, NULL, &gs_vs_spill, &gs_main_spill,
                              agx_1d(64), agx_1d(32), wg);
         cur_draw = 1;
         hk_launch_gs_batched(gs_dir_spill, NULL, &gs_vs, &gs_main, agx_1d(64),
                              agx_1d(32), wg);
         cur_draw = 0;
         hk_tess_batch_flush(gs_dir_spill);
         n = decode(pre, r, MAX_RECORDS, &link_ok);
         T("gs batch: direct high-scratch draw keeps weak barrier on G17P",
           link_ok && n == ARRAY_SIZE(exp_dir_guarded) &&
              memcmp(r, exp_dir_guarded, sizeof(exp_dir_guarded)) == 0);
         hk_tess_batch_reset(gs_dir_spill);
      }
      {
         static struct hk_shader gs_vs_spec, gs_main_spec;
         gs_vs_spec.b.info.stats.instrs = gs_main_spec.b.info.stats.instrs = 2;
         gs_vs_spec.b.info.agx3_spectpr_scratch_size =
            HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
         gs_main_spec.b.info.agx3_spectpr_scratch_size =
            HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
         struct hk_cmd_buffer *gs_dir_spec = new_cmd();
         struct hk_cs *pre = open_pre_gfx(gs_dir_spec);
         cur_draw = 0;
         hk_launch_gs_batched(gs_dir_spec, NULL, &gs_vs_spec, &gs_main_spec,
                              agx_1d(64), agx_1d(32), wg);
         cur_draw = 1;
         hk_launch_gs_batched(gs_dir_spec, NULL, &gs_vs, &gs_main, agx_1d(64),
                              agx_1d(32), wg);
         cur_draw = 0;
         hk_tess_batch_flush(gs_dir_spec);
         n = decode(pre, r, MAX_RECORDS, &link_ok);
         T("gs batch: shader agx3_spectpr_scratch_size keeps weak barrier on G17P",
           link_ok && n == ARRAY_SIZE(exp_dir_guarded) &&
              memcmp(r, exp_dir_guarded, sizeof(exp_dir_guarded)) == 0);
         hk_tess_batch_reset(gs_dir_spec);

         struct hk_cmd_buffer *g18_dir_spec = new_cmd();
         hk_cmd_buffer_device(g18_dir_spec)->dev.chip = AGX_CHIP_G18G;
         struct hk_cs *g18_pre = open_pre_gfx(g18_dir_spec);
         cur_draw = 0;
         hk_launch_gs_batched(g18_dir_spec, NULL, &gs_vs_spec, &gs_main_spec,
                              agx_1d(64), agx_1d(32), wg);
         cur_draw = 1;
         hk_launch_gs_batched(g18_dir_spec, NULL, &gs_vs, &gs_main, agx_1d(64),
                              agx_1d(32), wg);
         cur_draw = 0;
         hk_tess_batch_flush(g18_dir_spec);
         n = decode(g18_pre, r, MAX_RECORDS, &link_ok);
         const uint32_t exp_g18_spec[] = {
            LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
            STRONG,
            LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
            STRONG,
            LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
            STRONG,
            LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
            STRONG,
         };
         T("gs batch: shader agx3_spectpr_scratch_size keeps strong barrier on G18G",
           link_ok && n == ARRAY_SIZE(exp_g18_spec) &&
              memcmp(r, exp_g18_spec, sizeof(exp_g18_spec)) == 0);
         hk_tess_batch_reset(g18_dir_spec);
      }
      {
         static struct hk_shader gs_vs_rq, gs_main_rq;
         gs_vs_rq.b.info.stats.instrs = gs_main_rq.b.info.stats.instrs = 2;
         gs_vs_rq.b.info.uses_ray_traversal = true;
         gs_main_rq.b.info.uses_ray_traversal = true;
         struct hk_cmd_buffer *gs_dir_rq = new_cmd();
         struct hk_cs *pre = open_pre_gfx(gs_dir_rq);
         cur_draw = 0;
         hk_launch_gs_batched(gs_dir_rq, NULL, &gs_vs_rq, &gs_main_rq,
                              agx_1d(64), agx_1d(32), wg);
         cur_draw = 1;
         hk_launch_gs_batched(gs_dir_rq, NULL, &gs_vs, &gs_main, agx_1d(64),
                              agx_1d(32), wg);
         cur_draw = 0;
         hk_tess_batch_flush(gs_dir_rq);
         n = decode(pre, r, MAX_RECORDS, &link_ok);
         T("gs batch: direct ray-traversal draw keeps weak barrier on G17P",
           link_ok && n == ARRAY_SIZE(exp_dir_guarded) &&
              memcmp(r, exp_dir_guarded, sizeof(exp_dir_guarded)) == 0);
         hk_tess_batch_reset(gs_dir_rq);
      }
      {
         struct hk_cmd_buffer *fb2_cmd = new_cmd();
         hk_cmd_buffer_device(fb2_cmd)->perftest |= HK_PERF_FULLCDMBARRIER;
         struct hk_cs *fb2_pre = open_pre_gfx(fb2_cmd);
         record_draw(fb2_cmd, 0, 0);
         record_draw(fb2_cmd, 1, 0);
         hk_tess_batch_flush(fb2_cmd);
         n = decode(fb2_pre, r, MAX_RECORDS, &link_ok);
         T("FULLCDMBARRIER 2 draws on G17P keeps intra-stage weak + 5 strong flushes",
           link_ok && n == 20 && count(r, n, WEAK) == 5 &&
              count(r, n, STRONG) == 5);
         hk_tess_batch_reset(fb2_cmd);
      }

      hk_tess_batch_reset(gs_cmd);

      /* Conservative-mesh batching: 3 draws emit 1 batched prep (3 threads) ->
       * 1 strong flush -> 3 overlapping SW mesh launches -> 1 strong flush ->
       * 1 batched finish (3 threads) -> 1 strong flush -> 3 overlapping GS
       * launches -> 1 strong flush. */
      static struct hk_shader mc_mesh, mc_gs;
      mc_mesh.b.info.stats.instrs = mc_gs.b.info.stats.instrs = 2;
      const struct libagx_mesh_conservative_prep_job pj = {
         .params = 0x1000, .vp = 0x2000, .out_dispatch = 0x3000,
         .heap = 0x4000, .info = 0x5000,
      };
      const struct libagx_mesh_conservative_finish_job fj = {
         .draw_cmd = 0x6000, .vp = 0x2000, .p = 0x7000,
         .heap = 0x4000, .max_indices = 3, .shape_u32 = 0, .prim_u32 = 4,
      };
      struct hk_cmd_buffer *mc_cmd = new_cmd();
      struct hk_cs *mc_pre = open_pre_gfx(mc_cmd);
      for (unsigned d = 0; d < 3; ++d) {
         cur_draw = d;
         hk_launch_mesh_cons_batched(mc_cmd, &pj, &fj, &mc_mesh, &mc_gs,
                                     agx_grid_indirect_local(0x3000 + d * 64),
                                     agx_workgroup(32, 1, 1),
                                     agx_grid_indirect_local(0x7000 + d * 64));
      }
      cur_draw = 0;
      T("mesh_cons batch: pending before flush",
        mc_cmd->mesh_cons_batch.draws == 3 && mc_pre->stats.cmds == 0);

      /* Queueing a G17P mesh-skip job must NOT prematurely flush an open
       * conservative-mesh batch. */
      mc_cmd->state.g17p_mesh_skip_recording = true;
      struct hk_cs *skip_pre =
         hk_cmd_buffer_get_cs_general(mc_cmd, &mc_cmd->current_cs.pre_gfx, true);
      mc_cmd->state.g17p_mesh_skip_recording = false;
      T("mesh_cons batch: g17p_mesh_skip_recording does not flush",
        skip_pre == mc_pre && mc_cmd->mesh_cons_batch.draws == 3 &&
           mc_pre->stats.cmds == 0);

      precomp_log_count = 0;
      hk_tess_batch_flush(mc_cmd);
      n = decode(mc_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_mc[] = {
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_PREP,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_MESH,
         LAUNCH | (1u << 4) | HK_MESH_CONS_STAGE_MESH,
         LAUNCH | (2u << 4) | HK_MESH_CONS_STAGE_MESH,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_FINISH,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_MESH_CONS_STAGE_GS,
         LAUNCH | (2u << 4) | HK_MESH_CONS_STAGE_GS,
         STRONG,
      };
      T("mesh_cons batch: 3 draws splice into 4 stages with batched prep/finish",
        link_ok && mc_cmd->mesh_cons_batch.draws == 0 &&
           n == ARRAY_SIZE(exp_mc) && memcmp(r, exp_mc, sizeof(exp_mc)) == 0 &&
           precomp_log_count == 2 &&
           precomp_log_idx[0] == LIBAGX_MESH_CONSERVATIVE_PREP_BATCH &&
           precomp_log_threads[0] == 3 &&
           precomp_log_idx[1] == LIBAGX_MESH_CONSERVATIVE_FINISH_BATCH &&
           precomp_log_threads[1] == 3);

      /* Single draw uses the 1-thread prep/finish kernels directly without a
       * batch job upload. */
      struct hk_cmd_buffer *mc_one = new_cmd();
      struct hk_cs *mc_one_pre = open_pre_gfx(mc_one);
      cur_draw = 0;
      hk_launch_mesh_cons_batched(mc_one, &pj, &fj, &mc_mesh, &mc_gs,
                                  agx_grid_indirect_local(0x3000),
                                  agx_workgroup(32, 1, 1),
                                  agx_grid_indirect_local(0x7000));
      precomp_log_count = 0;
      hk_tess_batch_flush(mc_one);
      n = decode(mc_one_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_mc_one[] = {
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_PREP,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_MESH,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_FINISH,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_GS,
         STRONG,
      };
      T("mesh_cons batch: single draw uses single-job prep and finish",
        link_ok && n == ARRAY_SIZE(exp_mc_one) &&
           memcmp(r, exp_mc_one, sizeof(exp_mc_one)) == 0 &&
           precomp_log_count == 2 &&
           precomp_log_idx[0] == LIBAGX_MESH_CONSERVATIVE_PREP &&
           precomp_log_threads[0] == 1 &&
           precomp_log_idx[1] == LIBAGX_MESH_CONSERVATIVE_FINISH &&
           precomp_log_threads[1] == 1);

      /* High-scratch SW mesh keeps a weak ordering barrier before the next
       * draw while still sharing batched prep/finish and strong stage flushes. */
      static struct hk_shader mc_mesh_spill;
      mc_mesh_spill.b.info.stats.instrs = 2;
      mc_mesh_spill.b.info.scratch_size = HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
      struct hk_cmd_buffer *mc_spill = new_cmd();
      struct hk_cs *mc_spill_pre = open_pre_gfx(mc_spill);
      cur_draw = 0;
      hk_launch_mesh_cons_batched(mc_spill, &pj, &fj, &mc_mesh_spill, &mc_gs,
                                  agx_grid_indirect_local(0x3000),
                                  agx_workgroup(32, 1, 1),
                                  agx_grid_indirect_local(0x7000));
      cur_draw = 1;
      hk_launch_mesh_cons_batched(mc_spill, &pj, &fj, &mc_mesh, &mc_gs,
                                  agx_grid_indirect_local(0x3040),
                                  agx_workgroup(32, 1, 1),
                                  agx_grid_indirect_local(0x7040));
      cur_draw = 0;
      hk_tess_batch_flush(mc_spill);
      n = decode(mc_spill_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_mc_spill[] = {
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_PREP,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_MESH,
         WEAK,
         LAUNCH | (1u << 4) | HK_MESH_CONS_STAGE_MESH,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_FINISH,
         STRONG,
         LAUNCH | (0u << 4) | HK_MESH_CONS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_MESH_CONS_STAGE_GS,
         STRONG,
      };
      T("mesh_cons batch: high-scratch mesh keeps weak barrier before next draw",
        link_ok && n == ARRAY_SIZE(exp_mc_spill) &&
           memcmp(r, exp_mc_spill, sizeof(exp_mc_spill)) == 0);

      T("mesh_cons batch: eligibility rejects task, ray traversal, non-AGX3BC",
        hk_mesh_cons_batchable(AGX_CHIP_G17P, false, false) &&
           hk_mesh_cons_batchable(AGX_CHIP_G16G, false, false) &&
           hk_mesh_cons_batchable(AGX_CHIP_G17S, false, false) &&
           !hk_mesh_cons_batchable(AGX_CHIP_G17P, true, false) &&
           !hk_mesh_cons_batchable(AGX_CHIP_G17P, false, true) &&
           !hk_mesh_cons_batchable(AGX_CHIP_G13G, false, false) &&
           !hk_mesh_cons_batchable(AGX_CHIP_G18G, false, false));

      hk_tess_batch_reset(mc_spill);
      hk_tess_batch_reset(mc_one);
      hk_tess_batch_reset(mc_cmd);
   }

   /* G18G (AGX3D) direct tessellation and direct GS batching:
    * - inline flags=5 barriers are dropped between overlapping launches within
    *   a stage and preserved at stage boundaries (5 strong flushes, 0 weak).
    * - high-scratch shaders keep their trailing strong barrier.
    * - batches > HK_G18_BATCH_LAUNCHES-1 auto-flush and rotate pre_gfx streams
    *   without chunk links or exceeding HK_G18_BATCH_LAUNCHES per stream. */
   {
      struct hk_cmd_buffer *g18_cmd = new_cmd();
      hk_cmd_buffer_device(g18_cmd)->dev.chip = AGX_CHIP_G18G;
      struct hk_cs *g18_pre = open_pre_gfx(g18_cmd);
      g18_dispatches = 0;
      for (unsigned d = 0; d < 3; ++d)
         record_draw(g18_cmd, d, 0);
      hk_tess_batch_flush(g18_cmd);
      n = decode(g18_pre, r, MAX_RECORDS, &link_ok);
      T("G18G 3 draws: stage-major with 5 strong flushes and merged resources",
        link_ok && !g18_pre->stream_linked && g18_dispatches == 6 &&
           g18_pre->stats.cmds == 15 &&
           g18_pre->g18_compute_resources.registers_16 ==
              16u + HK_TESS_STAGE_TESSELLATE &&
           stage_major_ex(r, n, 0, 3, 0, false) &&
           count(r, n, STRONG) == 5 && count(r, n, WEAK) == 0);
      hk_tess_batch_reset(g18_cmd);

      /* G18G 70 tessellation draws: auto-flushes at 63 draws and rotates
       * unlinked pre_gfx streams within HK_G18_BATCH_LAUNCHES each. */
      struct hk_cmd_buffer *g18_big = new_cmd();
      hk_cmd_buffer_device(g18_big)->dev.chip = AGX_CHIP_G18G;
      open_pre_gfx(g18_big);
      for (unsigned d = 0; d < 70; ++d)
         record_draw(g18_big, d, 0);
      hk_tess_batch_flush(g18_big);
      unsigned total_cmds = 0, total_recs = 0, streams = 0;
      bool bounds_ok = true;
      list_for_each_entry(struct hk_cs, s, &g18_big->control_streams, node) {
         streams++;
         bounds_ok &= !s->stream_linked && s->stats.cmds > 0 &&
                      s->stats.cmds <= HK_G18_BATCH_LAUNCHES;
         total_cmds += s->stats.cmds;
         unsigned k = decode(s, r + total_recs, MAX_RECORDS - total_recs, &link_ok);
         bounds_ok &= link_ok;
         total_recs += k;
      }
      const unsigned first_batch = HK_G18_BATCH_LAUNCHES - 1;
      const unsigned second_batch = 70 - first_batch;
      const unsigned first_recs = first_batch * HK_TESS_STAGES + HK_TESS_STAGES;
      T("G18G 70 draws: auto-flush + pre_gfx rotation within HK_G18_BATCH_LAUNCHES",
        bounds_ok && streams >= 6 && total_cmds == 70 * HK_TESS_STAGES &&
           total_recs == first_recs + second_batch * HK_TESS_STAGES + HK_TESS_STAGES &&
           stage_major_ex(r, first_recs, 0, first_batch, 0, false) &&
           stage_major_ex(r + first_recs, total_recs - first_recs, first_batch,
                          second_batch, 0, false));
      hk_tess_batch_reset(g18_big);

      /* G18G direct GS batching (low-scratch overlaps, high-scratch keeps STRONG). */
      struct hk_cmd_buffer *g18_gs = new_cmd();
      hk_cmd_buffer_device(g18_gs)->dev.chip = AGX_CHIP_G18G;
      struct hk_cs *g18_gs_pre = open_pre_gfx(g18_gs);
      static struct hk_shader g18_vs, g18_main, g18_vs_spill;
      g18_vs.b.info.stats.instrs = g18_main.b.info.stats.instrs =
         g18_vs_spill.b.info.stats.instrs = 2;
      g18_vs_spill.b.info.scratch_size = HK_M5_OVERLAP_MAX_SCRATCH_B + 16;
      const struct agx_workgroup wg = agx_workgroup(64, 1, 1);
      g18_dispatches = 0;
      cur_draw = 0;
      hk_launch_gs_batched(g18_gs, NULL, &g18_vs_spill, &g18_main,
                           agx_1d(64), agx_1d(32), wg);
      cur_draw = 1;
      hk_launch_gs_batched(g18_gs, NULL, &g18_vs, &g18_main,
                           agx_1d(64), agx_1d(32), wg);
      cur_draw = 2;
      hk_launch_gs_batched(g18_gs, NULL, &g18_vs, &g18_main,
                           agx_1d(64), agx_1d(32), wg);
      cur_draw = 0;
      hk_tess_batch_flush(g18_gs);
      n = decode(g18_gs_pre, r, MAX_RECORDS, &link_ok);
      const uint32_t exp_g18_gs[] = {
         LAUNCH | (0u << 4) | HK_GS_STAGE_VS,
         STRONG,
         LAUNCH | (1u << 4) | HK_GS_STAGE_VS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_VS,
         STRONG,
         LAUNCH | (0u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (1u << 4) | HK_GS_STAGE_GS,
         LAUNCH | (2u << 4) | HK_GS_STAGE_GS,
         STRONG,
      };
      T("G18G direct GS batch: high-scratch VS keeps STRONG, low-scratch overlaps",
        link_ok && !g18_gs_pre->stream_linked && g18_dispatches == 6 &&
           n == ARRAY_SIZE(exp_g18_gs) &&
           memcmp(r, exp_g18_gs, sizeof(exp_g18_gs)) == 0);
      hk_tess_batch_reset(g18_gs);

      /* G18G 64 direct GS draws pack into exactly 2 unlinked 64-launch streams
       * (32 VS + 32 GS each) instead of rotating between stages. */
      struct hk_cmd_buffer *g18_gs64 = new_cmd();
      hk_cmd_buffer_device(g18_gs64)->dev.chip = AGX_CHIP_G18G;
      open_pre_gfx(g18_gs64);
      for (unsigned d = 0; d < 64; ++d) {
         cur_draw = d;
         hk_launch_gs_batched(g18_gs64, NULL, &g18_vs, &g18_main,
                              agx_1d(64), agx_1d(32), wg);
      }
      cur_draw = 0;
      hk_tess_batch_flush(g18_gs64);
      unsigned gs_streams = 0, gs_cmds = 0;
      bool gs_bounds = true;
      list_for_each_entry(struct hk_cs, s, &g18_gs64->control_streams, node) {
         gs_streams++;
         gs_bounds &= !s->stream_linked && s->stats.cmds == HK_G18_BATCH_LAUNCHES;
         gs_cmds += s->stats.cmds;
      }
      T("G18G 64 direct GS draws pack into 2x 64-launch streams",
        gs_bounds && gs_streams == 2 && gs_cmds == 128);
      hk_tess_batch_reset(g18_gs64);
   }

   for (unsigned i = 0; i < nchunks; ++i)
      free(chunks[i]);
   printf("%u/%u passed\n", tests - failures, tests);
   return failures ? 1 : 0;
}

/* Paths these fixtures never take. */
void
hk_flush_deferred_clears_why(struct hk_cmd_buffer *cmd, const char *why)
{
   (void)cmd;
   (void)why;
   abort();
}

void
hk_reserve_scratch_slow(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_shader *s)
{
   (void)cmd;
   (void)cs;
   (void)s;
   abort();
}

void
hk_sync_check_cs(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

void
hk_sync_flush_lead_timestamp(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

void
hk_sync_flush_stamp_copies_as_carriers(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

bool
hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_sync_stream_created(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       struct hk_cs **slot, bool compute)
{
   (void)cmd;
   (void)cs;
   (void)slot;
   (void)compute;
}

void
hk_sync_promote_heap_reset(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
}

void
hk_sync_promote_robust_index_pre_gfx(struct hk_cmd_buffer *cmd,
                                     struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
}

void
hk_flush_query_resets(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

/* The depth value tracking counts here; nothing reads the counters. */
uint32_t hk_zclear_stats[HK_ZCLEAR_STAT_COUNT];
bool hk_zclear_stats_enabled;

/* No robust-index repairs are queued here. */
void
hk_flush_robust_index_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_g17p_mesh_skip_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_pending_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_sync_note_xfer_write(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

bool
hk_defer_oq_available(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_sync_forget_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

/* These devices never map memory at a second address, so the real
 * function adds no flush either.
 */
void
hk_cdm_end_stream_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
}

bool
hk_optimize_empty_vdm(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

void *
hk_cmd_buffer_emit_vdm_terminate(struct hk_cmd_buffer *cmd, void *current)
{
   (void)cmd;
   (void)current;
   abort();
}

uint64_t
hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data, uint32_t size,
               uint32_t alignment)
{
   (void)cmd;
   (void)data;
   (void)size;
   (void)alignment;
   abort();
}

uint64_t
hk_pool_usc_upload(struct hk_cmd_buffer *cmd, const void *data, uint32_t size,
                   uint32_t alignment)
{
   (void)cmd;
   (void)data;
   (void)size;
   (void)alignment;
   abort();
}

/* Only hk_tess_batch_open() sets an error, on allocation failure. */
VkResult
__vk_errorf(const void *obj, VkResult error, const char *file, int line,
            const char *format, ...)
{
   (void)obj;
   (void)file;
   (void)line;
   (void)format;
   abort();
   return error;
}
