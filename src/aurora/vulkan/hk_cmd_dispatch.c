/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include <math.h>
#include "libagx/query.h"
#include "vulkan/vulkan_core.h"
#include "agx_helpers.h"
#include "agx_linker.h"
#include "agx_pack.h"
#include "agx_scratch.h"
#include "agx_tilebuffer.h"
#include "hk_buffer.h"
#include "hk_2d_stencil.h"
#include "hk_byte_stencil.h"
#include "hk_compute_opt.h"
#include "hk_acceleration_structure.h"
#include "hk_cmd_buffer.h"
#include "hk_compute_pair.h"
#include "hk_nir_match_pointwise_clamp.h"
#include "hk_nir_root_size.h"
#include "hk_nir_wgid.h"
#include "hk_pack.h"
#include "hk_agx3b_storage_image.h"
#include "hk_frame_anatomy.h"
#include "hk_sampler_index.h"
#include "hk_agx3b_patch.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_gen1_rt_indirect_contract.h"
#include "hk_entrypoints.h"
#include "hk_agx3_ioto_program_core.h"
#include "aurora/compiler/agx3_compute_program.h"
#include "aurora/compiler/agx3_graphics_program.h"
#include "aurora/compiler/agx3_transcode.h"
#include "c11/threads.h"
#include "hk_native_sampler.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx3b_grid_helper_core.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_scs_layout.h"
#include "aurora/lib/agx_rt_compute_gen1.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "pool.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

/* The G18G image-write state record (AGX_G18G_WRITE_STATE1_INIT). */
static const uint8_t hk_g18g_write_state1[32] = AGX_G18G_WRITE_STATE1_INIT;

/* EXP-G1b's native access::write argument is a PBE pointer followed by a
 * pointer to this control descriptor, including when it follows a sampled
 * texture in the argument table. It is not the read_write clamp scalar. */
static const uint8_t hk_g17p_native_write_control[32] = {
   0x08, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00,
};

static const uint8_t hk_g17p_native_read_write_control[32] = {
   0x68, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x03, 0x1b,
   0x08, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00,
};

static uint64_t
hk_g17p_cs_upload_write_control(struct hk_cmd_buffer *cmd, bool write_only)
{
   uint64_t *slot = write_only ? &cmd->g17p_cs_tex_cache.write_control_va
                               : &cmd->g17p_cs_tex_cache.rw_control_va;
   if (*slot)
      return *slot;
   const uint64_t va =
      hk_pool_upload(cmd,
                     write_only ? hk_g17p_native_write_control
                                : hk_g17p_native_read_write_control,
                     sizeof(hk_g17p_native_write_control), 32);
   if (va) {
      *slot = va;
      cmd->g17p_cs_cache_used = true;
   }
   return va;
}

static uint64_t
hk_g17p_cs_upload_tex_pointers(struct hk_cmd_buffer *cmd,
                               const uint64_t *pointers, unsigned count)
{
   assert(count > 0 && count <= 4);
   struct hk_g17p_cs_tex_cache *tc = &cmd->g17p_cs_tex_cache;
   if (tc->pointers_va && tc->pointer_count == count &&
       memcmp(tc->pointers, pointers, count * sizeof(pointers[0])) == 0)
      return tc->pointers_va;

   const uint64_t va =
      hk_pool_upload(cmd, pointers, count * sizeof(pointers[0]), 8);
   if (va) {
      memcpy(tc->pointers, pointers, count * sizeof(pointers[0]));
      tc->pointer_count = (uint8_t)count;
      tc->pointers_va = va;
      cmd->g17p_cs_cache_used = true;
   }
   return va;
}

/* Root, texture pointers, promoted constants and the ray-query range, plus
 * the uniform DMA spans of an application kernel (each at most a buffer part
 * and a zero-page tail; hk_g17p_dma_ranges()). */
#define HK_G17P_LOADER_MAX_SHAPES  4u
static_assert(HK_G17P_COMPUTE_MAX_RANGES <= HK_G17P_PATCH_MAX_RANGES,
              "patch plan capacity");

/* The uniform loader of a G17P launch, composed once per program, uniform
 * layout and address shape (hk_g17p_patch.h); each launch copies it with its
 * own range base immediates. */
struct hk_g17p_loader {
   struct hk_g17p_loader *next;

   uint64_t shader_va;
   uint64_t constant_program_va;
   const struct agx3_cprog_inputs *cprog_inputs;
   struct agx3_cdm_direct_template_sources launch_sources;
   uint32_t shader_binary_size;
   uint32_t scratch_size;
   uint32_t compiler_d;
   uint32_t threadgroup_memory_size_B;
   uint16_t imageblock_stride_B;
   uint32_t constant_program_size;
   uint16_t nr_gprs;
   bool compiler_d_valid;
   bool constant_program_prelude;
   enum agx_ioto_g17p_compute_ldshdr_f1 kind;
   uint8_t range_count;
   uint16_t range_start[HK_G17P_COMPUTE_MAX_RANGES];
   uint16_t range_size[HK_G17P_COMPUTE_MAX_RANGES];

   struct agx3_compute_program launch;
   uint16_t length;
   struct hk_g17p_patch_plan plan;
   uint8_t bytes[];
};

struct hk_m5_compute_loader {
   struct hk_m5_compute_loader *next;
   struct agx3_g17p_graphics_program_desc desc;
   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
   struct hk_g17p_patch_plan plan;
   uint16_t length;
   uint8_t bytes[];
};

static void
hk_m5_loader_list_free(void **head)
{
   struct hk_m5_compute_loader *l = p_atomic_read(head);
   while (l) {
      struct hk_m5_compute_loader *next = l->next;
      free(l);
      l = next;
   }
   *head = NULL;
}

static void
hk_m5_compute_program_desc_set_device(
   const struct hk_device *dev,
   struct agx3_g17p_graphics_program_desc *desc)
{
   desc->usc_clusters = dev->dev.params.num_clusters_total;
}

static bool
hk_m5_compute_program_generate(const struct hk_device *dev,
                               struct agx3_g17p_graphics_program_desc *desc,
                               struct agx3_g17p_graphics_program *program)
{
   hk_m5_compute_program_desc_set_device(dev, desc);
   return agx3_g17g_compute_program_generate(dev->dev.chip, desc, program);
}

static bool
hk_m5_compute_launch_bind(const struct hk_device *dev,
                          struct agx3_g17p_native_compute_program_desc *desc,
                          struct agx3_compute_program *launch)
{
   desc->ordering_memory_scope = agx_cdm_ordering_memory_scope(&dev->dev);
   return agx3_m5_native_compute_program_bind(dev->dev.chip, desc, launch);
}

static bool
hk_m5_loader_matches(const struct hk_m5_compute_loader *l,
                      const struct agx3_g17p_graphics_program_desc *d)
{
   const struct agx3_g17p_graphics_program_desc *a = &l->desc;
   if (a->shader_va != d->shader_va ||
       a->shader_binary_size != d->shader_binary_size ||
       a->scratch_size != d->scratch_size || a->nr_gprs != d->nr_gprs ||
       a->compiler_d_valid != d->compiler_d_valid || a->compiler_d != d->compiler_d ||
       a->threadgroup_memory_size_B != d->threadgroup_memory_size_B ||
       a->uniform_range_count != d->uniform_range_count ||
       d->fragment || d->writes_sample_mask || d->colour_classes ||
       d->preloaded_root || d->patchable ||
       a->constant_program.code_va != d->constant_program.code_va ||
       a->constant_program.code_size != d->constant_program.code_size ||
       a->constant_program.request_prelude != d->constant_program.request_prelude ||
       a->constant_program.absolute_branch != d->constant_program.absolute_branch ||
       a->cprog_inputs != d->cprog_inputs)
      return false;
   for (unsigned i = 0; i < d->uniform_range_count; ++i)
      if (l->ranges[i].start_halfs != d->uniform_ranges[i].start_halfs ||
          l->ranges[i].size_halfs != d->uniform_ranges[i].size_halfs)
         return false;
   return true;
}

/* Per-thread scratch for composing G17P/M5 compute Ioto programs and
 * templates without bloating the recording stack (~12-14 KiB) or hitting
 * malloc/free on every cache miss or lazy-twin patch. Uses the same
 * tss_t + _Thread_local pattern as hk_g18_cs_cache_get() so initial-exec TLS
 * stays tiny and exiting threads release their scratch automatically. */
union hk_dispatch_composer_scratch {
   struct agx3_g17p_graphics_program_template m5_template;
   struct agx3_g17p_compute_program g17p_program;
};

static tss_t hk_dispatch_composer_scratch_key;
static once_flag hk_dispatch_composer_scratch_once = ONCE_FLAG_INIT;
static bool hk_dispatch_composer_scratch_key_valid;
static _Thread_local union hk_dispatch_composer_scratch *
   hk_dispatch_composer_scratch_tls;

static void
hk_dispatch_composer_scratch_key_init(void)
{
   hk_dispatch_composer_scratch_key_valid =
      tss_create(&hk_dispatch_composer_scratch_key, free) == thrd_success;
}

static union hk_dispatch_composer_scratch *
hk_dispatch_composer_scratch_get(bool *heap_fallback)
{
   *heap_fallback = false;
   union hk_dispatch_composer_scratch *scratch =
      hk_dispatch_composer_scratch_tls;
   if (likely(scratch))
      return scratch;

   call_once(&hk_dispatch_composer_scratch_once,
             hk_dispatch_composer_scratch_key_init);
   if (hk_dispatch_composer_scratch_key_valid) {
      scratch = calloc(1, sizeof(*scratch));
      if (!scratch)
         return NULL;
      if (tss_set(hk_dispatch_composer_scratch_key, scratch) == thrd_success) {
         hk_dispatch_composer_scratch_tls = scratch;
         return scratch;
      }
      *heap_fallback = true;
      return scratch;
   }

   scratch = calloc(1, sizeof(*scratch));
   if (scratch)
      *heap_fallback = true;
   return scratch;
}

static struct hk_m5_compute_loader *
hk_m5_loader_create(struct hk_device *dev,
                     const struct agx3_g17p_graphics_program_desc *d)
{
   if (d->uniform_range_count > HK_G17P_COMPUTE_MAX_RANGES)
      return NULL;
   bool heap_fallback = false;
   union hk_dispatch_composer_scratch *scratch =
      hk_dispatch_composer_scratch_get(&heap_fallback);
   if (!scratch)
      return NULL;
   struct agx3_g17p_graphics_program_template *t = &scratch->m5_template;
   memset(t, 0, sizeof(*t));
   struct agx3_g17p_graphics_program_desc desc = *d;
   hk_m5_compute_program_desc_set_device(dev, &desc);
   struct hk_m5_compute_loader *l = NULL;
   if (!agx3_g17g_compute_program_template_generate(dev->dev.chip, &desc, t))
      goto out;
   l = calloc(1, sizeof(*l) + t->program.length);
   if (!l)
      goto out;
   if (!hk_g17p_patch_plan_init(&l->plan, desc.uniform_ranges,
                                desc.uniform_range_count, t->relocations,
                                t->relocation_count, t->program.length, false)) {
      free(l);
      l = NULL;
      goto out;
   }
   l->desc = desc;
   l->desc.uniform_ranges = l->ranges;
   memcpy(l->ranges, desc.uniform_ranges,
          desc.uniform_range_count * sizeof(l->ranges[0]));
   l->length = t->program.length;
   memcpy(l->bytes, t->program.bytes, l->length);
out:
   if (unlikely(heap_fallback))
      free(scratch);
   return l;
}

static const struct hk_m5_compute_loader *
hk_m5_loader_get(struct hk_device *dev, struct hk_linked_shader *linked,
                  const struct agx3_g17p_graphics_program_desc *d)
{
   unsigned shapes = 0;
   for (struct hk_m5_compute_loader *l =
           p_atomic_read(&linked->m5_compute_templates); l; l = l->next) {
      if (hk_m5_loader_matches(l, d)) {
         if (hk_g17p_patch_plan_fits(&l->plan, d->uniform_ranges))
            return l;
         ++shapes;
      }
   }
   /* Preserve the normal load schedule. Unusual changing address layouts
    * fall back to fresh composition rather than lengthening GPU programs. */
   if (shapes >= HK_G17P_LOADER_MAX_SHAPES)
      return NULL;
   struct hk_m5_compute_loader *created = hk_m5_loader_create(dev, d);
   if (!created)
      return NULL;
   while (true) {
      struct hk_m5_compute_loader *first =
         p_atomic_read(&linked->m5_compute_templates);
      for (struct hk_m5_compute_loader *l = first; l; l = l->next) {
         if (hk_m5_loader_matches(l, d) &&
             hk_g17p_patch_plan_fits(&l->plan, d->uniform_ranges)) {
            free(created);
            return l;
         }
      }
      created->next = first;
      if (p_atomic_cmpxchg_ptr(&linked->m5_compute_templates, first, created) == first)
         return created;
   }
}

/* Hot recording needs only the published loader bytes for tracing and the
 * compact launch record. Keep the maximum-size composer object off the draw
 * stack; one such frame crosses a host page boundary and faults on the first
 * software tessellation/geometry draw. */
struct hk_g17p_compute_program_ref {
   const uint8_t *bytes;
   uint16_t length;
   struct agx3_compute_program launch;
};

static void
hk_g17p_loader_list_free(void **head)
{
   struct hk_g17p_loader *l = p_atomic_read(head);
   while (l) {
      struct hk_g17p_loader *next = l->next;
      free(l);
      l = next;
   }
   *head = NULL;
}

void
hk_g17p_compute_program_cache_finish(struct hk_device *dev)
{
   for (unsigned i = 0; i < LIBAGX_NUM_PROGRAMS; ++i)
      hk_g17p_loader_list_free(&dev->g17p_compute_program_cache.templates[i]);
}

void
hk_g17p_linked_compute_cache_finish(struct hk_linked_shader *linked)
{
   hk_g17p_loader_list_free(&linked->g17p_compute_templates);
   hk_m5_loader_list_free(&linked->m5_compute_templates);
}

static bool
hk_g17p_loader_matches(const struct hk_g17p_loader *l,
                       const struct agx3_g17p_compute_program_desc *d)
{
   if (l->shader_va != d->shader_va || l->kind != d->ldshdr_f1 ||
       l->range_count != d->uniform_range_count ||
       l->shader_binary_size != d->shader_binary_size ||
       l->scratch_size != d->scratch_size || l->nr_gprs != d->nr_gprs ||
       l->compiler_d_valid != d->compiler_d_valid ||
       l->compiler_d != d->compiler_d ||
       l->threadgroup_memory_size_B != d->threadgroup_memory_size_B ||
       l->imageblock_stride_B != d->imageblock_stride_B ||
       l->launch_sources.ti_spill_bytes != d->launch_sources.ti_spill_bytes ||
       l->launch_sources.ti_largest_ipr_bytes !=
          d->launch_sources.ti_largest_ipr_bytes ||
       l->launch_sources.ray_traversal_depth_nonzero !=
          d->launch_sources.ray_traversal_depth_nonzero ||
       l->constant_program_va != d->constant_program.code_va ||
       l->constant_program_size != d->constant_program.code_size ||
       l->constant_program_prelude != d->constant_program.request_prelude ||
       l->cprog_inputs != d->cprog_inputs)
      return false;

   for (unsigned i = 0; i < l->range_count; ++i) {
      if (l->range_start[i] != d->uniform_ranges[i].start_halfs ||
          l->range_size[i] != d->uniform_ranges[i].size_halfs)
         return false;
   }
   return true;
}

static struct hk_g17p_loader *
hk_g17p_loader_create(struct hk_device *dev,
                      const struct agx3_g17p_compute_program_desc *desc,
                      bool independent)
{
   if (desc->uniform_range_count > HK_G17P_COMPUTE_MAX_RANGES)
      return NULL;

   struct agx_ioto_load_relocation rels[HK_G17P_PATCH_MAX_RELOCS];
   size_t rel_count = 0;
   struct agx3_g17p_compute_program_desc composed = *desc;
   /* Any aligned address inside the USC window: the bytes do not depend on
    * it, and every launch binds its own copy. */
   composed.program_va = dev->dev.shader_base + 0x10000;
   composed.relocations = rels;
   composed.relocation_capacity = ARRAY_SIZE(rels);
   composed.relocation_count = &rel_count;
   composed.patchable = independent;

   /* The composer's output object is too large for the recording stack. */
   bool heap_fallback = false;
   union hk_dispatch_composer_scratch *scratch =
      hk_dispatch_composer_scratch_get(&heap_fallback);
   if (!scratch)
      return NULL;
   struct agx3_g17p_compute_program *program = &scratch->g17p_program;

   struct hk_g17p_loader *l = NULL;
   if (!agx3_g17p_compute_program_generate(dev->dev.chip, &composed,
                                           program))
      goto out;

   l = calloc(1, sizeof(*l) + program->length);
   if (!l)
      goto out;

   *l = (struct hk_g17p_loader){
      .shader_va = desc->shader_va,
      .constant_program_va = desc->constant_program.code_va,
      .cprog_inputs = desc->cprog_inputs,
      .launch_sources = desc->launch_sources,
      .shader_binary_size = desc->shader_binary_size,
      .scratch_size = desc->scratch_size,
      .compiler_d = desc->compiler_d,
      .threadgroup_memory_size_B = desc->threadgroup_memory_size_B,
      .imageblock_stride_B = desc->imageblock_stride_B,
      .constant_program_size = desc->constant_program.code_size,
      .nr_gprs = desc->nr_gprs,
      .compiler_d_valid = desc->compiler_d_valid,
      .constant_program_prelude = desc->constant_program.request_prelude,
      .kind = desc->ldshdr_f1,
      .range_count = desc->uniform_range_count,
      .launch = program->launch,
      .length = program->length,
   };
   memcpy(l->bytes, program->bytes, program->length);
   for (unsigned i = 0; i < l->range_count; ++i) {
      l->range_start[i] = desc->uniform_ranges[i].start_halfs;
      l->range_size[i] = desc->uniform_ranges[i].size_halfs;
   }

   if (!hk_g17p_patch_plan_init(&l->plan, desc->uniform_ranges,
                                desc->uniform_range_count, rels, rel_count,
                                program->length, independent)) {
      free(l);
      l = NULL;
   }

out:
   if (unlikely(heap_fallback))
      free(scratch);
   return l;
}

static bool
hk_g17p_ranges_overlap(const struct agx3_ioto_uniform_range *ranges,
                       unsigned range_count)
{
   for (unsigned i = 0; i < range_count; ++i) {
      if (!ranges[i].size_halfs)
         continue;
      const uint64_t a0 = ranges[i].address;
      const uint64_t a1 = a0 + (uint64_t)ranges[i].size_halfs * 2;
      for (unsigned j = i + 1; j < range_count; ++j) {
         if (!ranges[j].size_halfs)
            continue;
         const uint64_t b0 = ranges[j].address;
         const uint64_t b1 = b0 + (uint64_t)ranges[j].size_halfs * 2;
         if (a0 < b1 && b0 < a1)
            return true;
      }
   }
   return false;
}

/* The loader for desc's program and uniform layout, composed on first use.
 * Lists are shared by every command buffer of the device. */
static const struct hk_g17p_loader *
hk_g17p_loader_get_ex(struct hk_device *dev, void **head,
                      const struct agx3_g17p_compute_program_desc *desc,
                      bool force_independent)
{
   unsigned shapes = 0;
   for (struct hk_g17p_loader *l = p_atomic_read(head); l; l = l->next) {
      if (!hk_g17p_loader_matches(l, desc))
         continue;
      if ((!force_independent || !l->plan.shared) &&
          hk_g17p_patch_plan_fits(&l->plan, desc->uniform_ranges))
         return l;
      ++shapes;
   }

   /* Overlapping ranges cannot build an independent plan because relocation
    * matching resolves by address; do not cache duplicate shared loaders when
    * the caller explicitly requires independent patching. */
   if (force_independent &&
       hk_g17p_ranges_overlap(desc->uniform_ranges, desc->uniform_range_count))
      return NULL;

   /* A layout whose ranges keep moving relative to each other gets one
    * program with a base per range, which fits any addresses. */
   struct hk_g17p_loader *created = hk_g17p_loader_create(
      dev, desc, force_independent || shapes >= HK_G17P_LOADER_MAX_SHAPES);
   if (!created)
      return NULL;
   if (force_independent && created->plan.shared) {
      free(created);
      return NULL;
   }

   while (true) {
      struct hk_g17p_loader *first = p_atomic_read(head);
      for (struct hk_g17p_loader *l = first; l; l = l->next) {
         if (hk_g17p_loader_matches(l, desc) &&
             (!force_independent || !l->plan.shared) &&
             hk_g17p_patch_plan_fits(&l->plan, desc->uniform_ranges)) {
            free(created);
            return l;
         }
      }
      created->next = first;
      if (p_atomic_cmpxchg_ptr(head, first, created) == first)
         return created;
   }
}

static const struct hk_g17p_loader *
hk_g17p_loader_get(struct hk_device *dev, void **head,
                   const struct agx3_g17p_compute_program_desc *desc)
{
   return hk_g17p_loader_get_ex(dev, head, desc, false);
}

/* Copy the loader into the command buffer with ranges' addresses. */
static bool
hk_g17p_loader_emit(struct hk_cmd_buffer *cmd, const struct hk_g17p_loader *l,
                    const struct agx3_ioto_uniform_range *ranges,
                    uint64_t *program_va, struct hk_g17p_compute_program_ref *out)
{
   struct hk_ioto_arena *arena = &cmd->ioto;
   const uint32_t len = l->length;
   const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1;
   uint8_t *dst = NULL;
   uint64_t va = 0;
   struct hk_ioto_reservation r;
   bool slow = false;

   if (likely(len != 0 && arena->map && arena->cursor <= arena->capacity &&
              arena->cursor <= UINT32_MAX - mask)) {
      const uint32_t offset = (arena->cursor + mask) & ~mask;
      if (likely(offset <= arena->capacity && len <= arena->capacity - offset)) {
         dst = arena->map + offset;
         va = arena->base + offset;
         arena->cursor = offset + len;
         arena->programs++;
         arena->program_bytes += len;
         if (unlikely(!hk_g17p_cached_cmd_memory(&hk_cmd_buffer_device(cmd)->dev)))
            agx_bo_assert_range(arena->bo, offset, len);
      }
   }

   if (unlikely(!dst)) {
      if (!hk_cmd_reserve_ioto_program(cmd, len, "G17P loader", &r))
         return false;
      dst = r.map;
      slow = true;
   }

   memcpy(dst, l->bytes, len);
   hk_g17p_patch_plan_apply(&l->plan, ranges, dst);

   if (unlikely(slow)) {
      va = hk_cmd_publish_ioto_program(cmd, &r, len);
      if (!va)
         return false;
   }

   *program_va = va;
   *out = (struct hk_g17p_compute_program_ref){
      .bytes = dst,
      .length = l->length,
      .launch = l->launch,
   };
   out->launch.program_va = va;
   return true;
}

static bool
hk_g17p_precompiled_uniform_data_size(
   const struct agx_precompiled_shader *prog, size_t argument_size,
   size_t *uniform_data_size)
{
   if (!prog->info.printf_uniform) {
      *uniform_data_size = argument_size;
      return true;
   }

   if (prog->info.printf_uniform < AGX_ABI_AGX3_PRECOMP_ARG_HALFS)
      return false;

   const size_t printf_offset_B =
      (size_t)(prog->info.printf_uniform - AGX_ABI_AGX3_PRECOMP_ARG_HALFS) * 2;
   *uniform_data_size =
      MAX2(argument_size, printf_offset_B + sizeof(uint64_t));
   return true;
}

static bool
hk_g17p_compute_program_cache_prewarm_kind(
   struct hk_device *dev, enum libagx_program idx, size_t data_size,
   enum agx_ioto_g17p_compute_ldshdr_f1 kind)
{
   struct agx_precompiled_shader *prog =
      agx_get_precompiled(&dev->bg_eot, idx);
   if (!prog || prog->info.rodata.size_16)
      return prog != NULL;

   size_t uniform_data_size;
   if (!hk_g17p_precompiled_uniform_data_size(prog, data_size,
                                               &uniform_data_size))
      return false;

   uint32_t uploaded_size;
   uint16_t uniform_size_halfs;
   if (!hk_agx3_g17p_precompiled_data_layout(
          uniform_data_size, &uploaded_size, &uniform_size_halfs))
      return false;

   struct agx3_cdm_direct_template_sources launch_sources;
   if (!agx3_cdm_direct_template_sources_compute(false, false, false,
                                                  &launch_sources))
      return false;

   const uint32_t threadgroup_memory_size_B =
      prog->info.local_size
         ? MAX2(256u, ALIGN_POT(prog->info.local_size, 64u))
         : 0;
   const struct agx3_ioto_uniform_range range = {
      .start_halfs = AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
      .size_halfs = uniform_size_halfs,
      .address = dev->dev.shader_base,
   };
   const struct agx3_g17p_compute_program_desc desc = {
      .shader_va = prog->ptr + prog->entry_offset,
      .uniform_ranges = &range,
      .uniform_range_count = 1,
      .shader_binary_size = prog->info.main_size,
      .scratch_size = prog->info.agx3_tps_size,
      .nr_gprs = prog->info.nr_gprs,
      .compiler_d_valid = true,
      .compiler_d = (uint32_t)prog->info.agx3_staging_halfs * 2,
      .threadgroup_memory_size_B = threadgroup_memory_size_B,
      .launch_sources = launch_sources,
      .ldshdr_f1 = kind,
   };
   return hk_g17p_loader_get(dev, &dev->g17p_compute_program_cache.templates[idx],
                             &desc) != NULL;
}

bool
hk_g17p_compute_program_cache_prewarm(struct hk_device *dev,
                                      enum libagx_program program,
                                      size_t data_size)
{
   return hk_g17p_compute_program_cache_prewarm_kind(
             dev, program, data_size,
             AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3) &&
          hk_g17p_compute_program_cache_prewarm_kind(
             dev, program, data_size,
             AGX3_G17P_INDIRECT_MAIN_LDSHDR_F1);
}

void
hk_cmd_buffer_begin_compute(struct hk_cmd_buffer *cmd,
                            const VkCommandBufferBeginInfo *pBeginInfo)
{
}

void
hk_cmd_invalidate_compute_state(struct hk_cmd_buffer *cmd)
{
   /* Preserve active CDM stream barrier and image-use tracking across
    * vkCmdExecuteCommands(): Vulkan invalidates bound pipeline and descriptor
    * state at secondary command buffer boundaries, not recorded stream
    * synchronization state. */
   if (!cmd->used_cs)
      return;

   const bool cdm_barrier_pending = cmd->state.cs.cdm_barrier_pending;
   const bool cdm_barrier_full_needed = cmd->state.cs.cdm_barrier_full_needed;
   const bool cdm_barrier_war_only = cmd->state.cs.cdm_barrier_war_only;
   const bool cdm_stream_has_images = cmd->state.cs.cdm_stream_has_images;
   const bool cdm_stream_has_as_build = cmd->state.cs.cdm_stream_has_as_build;
   struct hk_push_descriptor_set *push[HK_MAX_SETS];
   memcpy(push, cmd->state.cs.descriptors.push, sizeof(push));
   memset(&cmd->state.cs, 0, sizeof(cmd->state.cs));
   memcpy(cmd->state.cs.descriptors.push, push, sizeof(push));
   cmd->state.cs.cdm_barrier_pending = cdm_barrier_pending;
   cmd->state.cs.cdm_barrier_full_needed = cdm_barrier_full_needed;
   cmd->state.cs.cdm_barrier_war_only = cdm_barrier_war_only;
   cmd->state.cs.cdm_stream_has_images = cdm_stream_has_images;
   cmd->state.cs.cdm_stream_has_as_build = cdm_stream_has_as_build;
   for (unsigned i = 0; i < HK_MAX_SETS; i++) {
      if (cmd->state.cs.descriptors.push[i])
         hk_push_descriptor_set_reset_upload(cmd->state.cs.descriptors.push[i]);
   }
}

void
hk_cmd_bind_compute_shader(struct hk_cmd_buffer *cmd,
                           struct hk_api_shader *shader)
{
   cmd->used_cs = true;
   cmd->state.cs.shader = shader;
}

static ATTRIBUTE_NOINLINE struct hk_api_shader *
hk_cmd_resolve_compute_emulation_slow(struct hk_cmd_buffer *cmd,
                                      struct hk_api_shader *shader)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_physical_device *phys = hk_device_physical(dev);

   if (shader->sparse_bda_source && p_atomic_read(&phys->sparse_bda_residency)) {
      struct hk_api_shader *twin = hk_sparse_bda_twin(dev, shader);
      if (twin) {
         cmd->state.cs.shader = twin;
         shader = twin;
      } else {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   if (hk_api_shader_needs_lod_bias_twin(phys, shader)) {
      struct hk_api_shader *twin = hk_lod_bias_twin(dev, shader);
      if (twin) {
         cmd->state.cs.shader = twin;
         shader = twin;
      } else {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   if (shader->long_texel_source && p_atomic_read(&phys->long_texel_buffer)) {
      struct hk_api_shader *twin = hk_long_texel_twin(dev, shader);
      if (twin) {
         cmd->state.cs.shader = twin;
         shader = twin;
      } else {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   if (shader->min_lod_source && hk_api_shader_needs_min_lod_twin(phys, shader)) {
      struct hk_api_shader *twin = hk_min_lod_twin(dev, shader);
      if (twin) {
         cmd->state.cs.shader = twin;
         shader = twin;
      } else {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   if (shader->minmax_source && p_atomic_read(&phys->minmax_emulation) &&
       (hk_descriptor_state_minmax_mask(phys, &cmd->state.cs.descriptors) &
        shader->minmax_set_mask)) {
      struct hk_api_shader *twin = hk_minmax_twin(dev, shader);
      if (twin) {
         cmd->state.cs.shader = twin;
         shader = twin;
      } else {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   if (shader->border_source && p_atomic_read(&phys->border_emulation)) {
      struct hk_api_shader *twin = hk_border_twin(dev, shader);
      if (twin) {
         cmd->state.cs.shader = twin;
         shader = twin;
      } else {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   return shader;
}

/* A compute shader compiled without sparse-buffer guards, image-view minLod
 * emulation, or custom-border emulation dispatches as its guarded / emulating
 * twin once the device needs it. */
static inline bool
hk_cs_needs_minmax_twin_relaxed(const struct hk_physical_device *phys,
                                const struct hk_compute_state *cs,
                                const struct hk_api_shader *shader)
{
   if (likely(!shader->minmax_source ||
              !p_atomic_read_relaxed(&phys->minmax_emulation)))
      return false;
   return (hk_descriptor_state_minmax_mask(phys, &cs->descriptors) &
           shader->minmax_set_mask) != 0;
}

static void
hk_cmd_resolve_compute_border(struct hk_cmd_buffer *cmd)
{
   struct hk_api_shader *shader = cmd->state.cs.shader;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (shader && unlikely(shader->tier0_origin)) {
      shader = shader->tier0_origin;
      cmd->state.cs.shader = shader;
   }
   struct hk_api_shader *tier0_orig = shader;

   if (shader) {
      const struct hk_physical_device *phys = hk_device_physical(dev);
      if (unlikely(
             (shader->sparse_bda_source &&
              p_atomic_read_relaxed(&phys->sparse_bda_residency)) ||
             (shader->lod_bias_source &&
              hk_api_shader_needs_lod_bias_twin_relaxed(phys, shader)) ||
             (shader->long_texel_source &&
              p_atomic_read_relaxed(&phys->long_texel_buffer)) ||
             (shader->min_lod_source &&
              hk_api_shader_needs_min_lod_twin_relaxed(phys, shader)) ||
             hk_cs_needs_minmax_twin_relaxed(phys, &cmd->state.cs, shader) ||
             (shader->border_source &&
              p_atomic_read_relaxed(&phys->border_emulation)))) {
         shader = hk_cmd_resolve_compute_emulation_slow(cmd, shader);
      }
   }

   if (shader && shader == tier0_orig && unlikely(shader->tier1_reopt) &&
       !shader->identity_copy4 && !shader->im2col_vec4 &&
       !shader->compute_pair && !shader->compute_pair_producer &&
       !shader->depthwise_vec4 && !shader->gemm_cmat16 &&
       !shader->gemm_cmat32 && !shader->gemm_cmat64 &&
       !shader->tensor_op_primary && !shader->tensor_op_secondary &&
       !shader->byte_stencil && !shader->stencil_2d &&
       !shader->compute_opt) {
      struct hk_api_shader *opt =
         __atomic_load_n(&shader->tier1_twin, __ATOMIC_ACQUIRE);
      if (opt)
         cmd->state.cs.shader = opt;
   }
}

/* Whether a strong flush recorded for `dev` with this request has memory
 * scope: on request where the form exists (G17P and M5). */
static bool
hk_cdm_flush_has_memory_scope(const struct hk_device *dev, bool memory)
{
   return memory && hk_cdm_memory_scope_form(dev);
}

bool
hk_cdm_visibility_flush_needed(const struct hk_device *dev,
                               const struct hk_cs *cs, bool memory)
{
   if (cs->stats.cmds == 0 || cs->g18_dispatch_sealed)
      return false;
   if (cs->current != cs->strong_flush_end)
      return true;
   return hk_cdm_flush_has_memory_scope(dev, memory) &&
          cs->current != cs->memory_flush_end;
}

bool
hk_cdm_pack_visibility_flush(const struct hk_device *dev, bool memory,
                             uint8_t packed[AGX3_CDM_BARRIER_SIZE])
{
   /* The AGX3 compute encoding uses flags=5 for its strong
    * post-dispatch cache flush on every grounded G15--G17 identity.  Keep
    * Honeykrisp's deliberately conservative flush-after-every-launch
    * policy, but encode it in the target command-stream ISA. */
   const bool memory_scope = hk_cdm_flush_has_memory_scope(dev, memory);
   const struct agx3_cdm_barrier_info info = {
      .chip = dev->dev.chip,
      .flags = 0x5,
      .wide_visibility = agx_chip_cdm_wide_visibility(dev->dev.chip) ||
                         (memory_scope &&
                          agx_chip_cdm_memory_scope_wide_vis(dev->dev.chip)),
      .flush_memory = memory_scope &&
                      agx_chip_has_record(dev->dev.chip,
                                          AGX_RECORD_CDM_BARRIER_FLUSH_MEMORY),
   };
   return agx3_cdm_barrier_pack(&info, packed);
}

/* The flush that empties the shader cores' caches of what the host has
 * overwritten since they were filled, 0 where none is needed. */
uint32_t
hk_cdm_host_write_flush_word(const struct hk_device *dev)
{
   uint8_t packed[AGX3_CDM_BARRIER_SIZE];
   switch (agx_chip_host_write_flush(dev->dev.chip)) {
   case AGX_HOST_WRITE_FLUSH_OTHER_KERNEL_QUEUE:
      return dev->cdm_barrier_default_mask |
             (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
   case AGX_HOST_WRITE_FLUSH_ANY_QUEUE:
      return hk_cdm_pack_visibility_flush(dev, true, packed)
                ? agx3_cmdstream_load_le32(packed) : 0;
   default:
      return 0;
   }
}

static void
hk_cdm_flush_impl(struct hk_device *dev, struct hk_cs *cs, bool memory,
                  bool pure_ssbo)
{
   assert(cs->type == HK_CS_CDM);
   assert(cs->current + AGX_CDM_BARRIER_LENGTH < cs->end &&
          "caller must ensure space");

   switch (agx_chip_command_stream_generation(dev->dev.chip)) {
   case AGX_CS_GENERATION_AGX2:
      cs->cdm_flush_pending = false;
      if (cs->current == cs->strong_flush_end) {
         cs->pending_ssbo_image_flush = false;
         cs->app_dispatch_end = NULL;
         cs->fs2cs_dirty_att_bloom = 0;
         if (cs == cs->cmd->current_cs.cs) {
            cs->cmd->state.cs.cdm_stream_has_images = false;
            cs->cmd->state.cs.cdm_stream_has_as_build = false;
            cs->cmd->state.cs.cdm_barrier_pending = false;
            cs->cmd->state.cs.cdm_barrier_full_needed = false;
            cs->cmd->state.cs.cdm_barrier_war_only = false;
         }
         return;
      }

      {
         /* The only Borealis AGX2 barrier-word path: pure compute-to-compute
          * SSBO dependencies inside an open stream derive 0x170 from the
          * device's measured 0x1ff default word (dropping bit 3 USC cache
          * inval and PBE/texture bits); all other barriers use the device
          * default word. Sparse resources and fullcdmbarrier upgrade to the
          * full word (0xfffff). */
         const uint32_t base_word =
            pure_ssbo ? agx2_cdm_barrier_ssbo_word(
                           dev->cdm_barrier_default_mask)
                      : dev->cdm_barrier_default_mask;
         const uint32_t mask = agx2_cdm_barrier_emit_word(
            base_word, p_atomic_read(&dev->sparse_used),
            HK_PERF(dev, FULLCDMBARRIER));

         uint32_t *word = cs->current;
         *word = mask | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
         cs->current = word + 1;
         if (!pure_ssbo || mask == dev->cdm_barrier_default_mask ||
             mask == AGX_CDM_BARRIER_FULL_WORD) {
            cs->strong_flush_end = cs->current;
            cs->pending_ssbo_image_flush = false;
            cs->app_dispatch_end = NULL;
            cs->fs2cs_dirty_att_bloom = 0;
            if (cs == cs->cmd->current_cs.cs) {
               cs->cmd->state.cs.cdm_stream_has_images = false;
               cs->cmd->state.cs.cdm_stream_has_as_build = false;
               cs->cmd->state.cs.cdm_barrier_pending = false;
               cs->cmd->state.cs.cdm_barrier_full_needed = false;
               cs->cmd->state.cs.cdm_barrier_war_only = false;
            }
         }

         /* A sparse resource created between recording and submission
          * still upgrades this record at submit. */
         if (mask != AGX_CDM_BARRIER_FULL_WORD)
            hk_cdm_note_sparse_site(cs, word);
      }
      break;

   case AGX_CS_GENERATION_G15:
   case AGX_CS_GENERATION_HAL200:
   case AGX_CS_GENERATION_HAL300: {
      const bool memory_scope = hk_cdm_flush_has_memory_scope(dev, memory);

      /* A strong flush already ends the stream: every launch has one in its
       * tail, and a second barrier with no launch between them is not a
       * shape Apple's CDM emitter produces. A request for memory scope the
       * flush lacks strengthens the record in place below. */
      const bool upgrade_strong = cs->current == cs->strong_flush_end;
      if (upgrade_strong &&
          (!memory_scope || cs->current == cs->memory_flush_end)) {
         cs->app_dispatch_end = NULL;
         cs->overlap_precomp_end = NULL;
         cs->pending_ssbo_barrier_end = NULL;
         cs->pending_ssbo_image_flush = false;
         cs->has_unflushed_xfer_write = false;
         cs->pending_xfer_visibility_flush = false;
         cs->pending_xfer_requires_global_store = false;
         if (cs == cs->cmd->current_cs.cs) {
            cs->cmd->state.cs.cdm_stream_has_images = false;
            cs->cmd->state.cs.cdm_stream_has_as_build = false;
         }
         return;
      }

      uint8_t packed[AGX3_CDM_BARRIER_SIZE];
      if (!hk_cdm_pack_visibility_flush(dev, memory, packed)) {
         mesa_loge("no grounded AGX3 CDM cache flush for %s",
                   agx_chip_name(dev->dev.chip));
         vk_command_buffer_set_error(&cs->cmd->vk,
                                     VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      /* Chips without AGX_RECORD_CDM_STANDALONE_FLUSH have no grounded
       * standalone strong flush record: leave the stream as is, and let
       * hk_cdm_flush_orders_image_writes() keep end-of-shader texture fences. */
      if (!hk_cdm_flush_recorded(dev))
         return;

      /* Native AGX3 launches carry a weak ordering barrier in their tail.
       * When an API operation immediately needs a cache flush, strengthen
       * that record in place. Apple's emitter does not produce adjacent weak
       * and strong barriers, and retaining the weak record buys no ordering
       * while making the control stream larger. A strong record that lacks
       * the requested memory scope is strengthened the same way. */
      if (upgrade_strong || cs->current == cs->weak_barrier_end) {
         memcpy((uint8_t *)cs->current - sizeof(packed), packed,
                sizeof(packed));
         cs->strong_flush_end = cs->current;
         cs->weak_barrier_end = NULL;
         cs->app_dispatch_end = NULL;
         cs->overlap_precomp_end = NULL;
         cs->pending_ssbo_barrier_end = NULL;
         cs->pending_ssbo_image_flush = false;
         cs->has_unflushed_xfer_write = false;
         cs->pending_xfer_visibility_flush = false;
         cs->pending_xfer_requires_global_store = false;
         cs->app_dispatch_end = NULL;
         cs->overlap_precomp_end = NULL;
         cs->fs2cs_dirty_att_bloom = 0;
         cs->memory_flush_end = memory_scope ? cs->current : NULL;
         if (cs == cs->cmd->current_cs.cs) {
            cs->cmd->state.cs.cdm_stream_has_images = false;
            cs->cmd->state.cs.cdm_stream_has_as_build = false;
         }
         if (!upgrade_strong)
            cs->stats.flushes++;
         return;
      }

      const bool at_stream_start = cs->current == cs->start;
      memcpy(cs->current, packed, sizeof(packed));
      cs->current = (uint32_t *)((uint8_t *)cs->current + sizeof(packed));
      cs->strong_flush_end = cs->current;
      cs->weak_barrier_end = NULL;
      cs->pending_ssbo_barrier_end = NULL;
      cs->pending_ssbo_image_flush = false;
      cs->has_unflushed_xfer_write = false;
      cs->pending_xfer_visibility_flush = false;
      cs->pending_xfer_requires_global_store = false;
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;
      cs->fs2cs_dirty_att_bloom = 0;
      cs->memory_flush_end = memory_scope ? cs->current : NULL;
      if (cs == cs->cmd->current_cs.cs) {
         cs->cmd->state.cs.cdm_stream_has_images = false;
         cs->cmd->state.cs.cdm_stream_has_as_build = false;
      }
      /* A barrier that opens the stream is the post-graphics strong flush.
       * It is canonical here and only here; record it so a later inline
       * concatenation can fold it into the preceding stream's trailing
       * barrier instead of leaving the two adjacent. */
      if (at_stream_start)
         cs->leading_barrier_end = cs->current;
      break;
   }

   case AGX_CS_GENERATION_UNKNOWN:
   default:
      mesa_loge("unknown CDM command-stream generation for %s",
                agx_chip_name(dev->dev.chip));
      vk_command_buffer_set_error(&cs->cmd->vk,
                                  VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   cs->stats.flushes++;
}

static void
hk_cdm_flush(struct hk_device *dev, struct hk_cs *cs, bool memory)
{
   hk_cdm_flush_impl(dev, cs, memory, false);
}

void
hk_cdm_cache_flush(struct hk_device *dev, struct hk_cs *cs)
{
   /* The driver's own flushes keep the memory scope M5 always gave them;
    * application dependencies ask for it (hk_cdm_visibility_flush()). */
   hk_cdm_flush(dev, cs, agx_chip_g17_m5(dev->dev.chip));
}

void
hk_cdm_visibility_flush(struct hk_device *dev, struct hk_cs *cs, bool memory)
{
   hk_cdm_flush(dev, cs, memory);
}

bool
hk_cmd_alias_scope(struct hk_cmd_buffer *cmd)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   return hk_cdm_alias_scope(dev) ||
          (dev->host_alias.dynamic &&
           (cmd->state.alias_host_wait || cmd->state.touches_alias_fd));
}

void
hk_cdm_note_alias_site(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev->host_alias.dynamic || cs->stats.cmds == 0)
      return;

   /* The record just before current: the strong flush or the last
    * launch's ordering record. A marker equal to current means it is in the
    * chunk being written. */
   const bool strong = cs->current == cs->strong_flush_end;
   if (strong && cs->current == cs->memory_flush_end)
      return;

   uint32_t *word =
      (uint32_t *)((uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE);
   if ((strong || cs->current == cs->weak_barrier_end) &&
       !((uintptr_t)word & (sizeof(*word) - 1))) {
      if (cmd->alias_sites.size &&
          util_dynarray_top_ptr(&cmd->alias_sites, struct hk_alias_site)
                ->word == word)
         return;

      struct hk_alias_site *site =
         util_dynarray_grow(&cmd->alias_sites, struct hk_alias_site, 1);
      if (site) {
         *site = (struct hk_alias_site){
            .word = word,
            .value = dev->host_alias.flush_word,
         };
         cs->alias_sites++;
         /* A following launch must not drop the record (application
          * dispatch barrier elision, hk_tess_batch_stage()). */
         cs->app_dispatch_end = NULL;
         cs->overlap_precomp_end = NULL;
         cs->alias_pin = cs->current;
         return;
      }
   }

   /* No record to write later: give the dependency memory scope now. */
   hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
   hk_cdm_visibility_flush(dev, cs, true);
}

void
hk_cdm_end_stream_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* A dependency declared but not yet emitted on AGX2 lands on the
    * trailing edge of the closing compute stream. Every stream close
    * funnels here, so no caller can end the compute stream with a declared
    * dependency left unemitted. This also keeps the drain out of
    * hk_cmd_buffer.h: standalone test binaries stub this function. */
   const bool flush_pending = cs->cdm_flush_pending;
   bool barrier_pending = false;
   if (cs == cmd->current_cs.cs) {
      cmd->state.cs.cdm_stream_has_images = false;
      cmd->state.cs.cdm_stream_has_as_build = false;
      if (cmd->state.cs.cdm_barrier_pending) {
         cmd->state.cs.cdm_barrier_pending = false;
         cmd->state.cs.cdm_barrier_full_needed = false;
         cmd->state.cs.cdm_barrier_war_only = false;
         barrier_pending = true;
      }
   }
   const bool ssbo_image_flush =
      cs->pending_ssbo_image_flush || cs->has_unflushed_xfer_write ||
      cs->pending_xfer_visibility_flush || cs->pending_robust_index_flush ||
      cs->pending_indirect_vdm_flush;
   cs->pending_ssbo_barrier_end = NULL;
   cs->pending_ssbo_image_flush = false;
   cs->has_unflushed_xfer_write = false;
   cs->pending_xfer_visibility_flush = false;
   const bool robust_flush_pending = cs->pending_robust_index_flush;
   const bool indirect_vdm_flush_pending = cs->pending_indirect_vdm_flush;
   cs->pending_robust_index_flush = false;
   cs->pending_indirect_vdm_flush = false;
   cs->pending_xfer_requires_global_store = false;
   if (barrier_pending || flush_pending) {
      hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH);
      hk_cdm_cache_flush(dev, cs);
   }


   /* A dependency recorded while no compute stream holding work is open
    * records no flush: the first barrier of a command buffer, or one after a
    * timestamp closed the stream. The writes of this stream may then be read
    * through another address of the same memory by the next stream, in this
    * command buffer or in a later one of the same submission. While memory
    * may be mapped at a second address, end the stream with memory scope.
    * Usually this only strengthens the last launch's ordering record in
    * place. Where only a resource created later could map it there, that
    * record is a patch site instead (hk_cdm_alias_scope()). */
   if (cs->stats.cmds == 0)
      return;

   /* Pure query-reset streams touch only driver-internal query pool and
    * occlusion-query storage, never user-bound or host-aliased device memory.
    * Avoid recording a dynamic alias patch site that would otherwise prevent
    * submit-time packing of consecutive query-reset command buffers on G17P. */
   if (hk_cs_is_pure_query_reset(cs))
      return;

   /* Pure robust-index repair streams write only driver-owned VDM command
    * slots and inline scratch / geometry heap memory, never user-bound or
    * host-aliased device memory. Materialize any deferred overlapping-launch
    * strong flush (with memory scope only on visible-completion chips) and
    * skip recording an alias patch site so hoisted render-pack pre_cs streams
    * remain copy-eligible for submit-time coalescing. */
   if (cs->robust_index_only) {
      const bool need_mem = hk_cdm_visible_completion(dev);
      if ((robust_flush_pending || indirect_vdm_flush_pending || need_mem) &&
          hk_cdm_visibility_flush_needed(dev, cs, need_mem)) {
         hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, cs, need_mem);
      }
      return;
   }

   const bool alias_scope = hk_cmd_alias_scope(cmd);
   const bool flush_mem_scope =
      alias_scope ||
      (indirect_vdm_flush_pending && hk_cdm_visible_completion(dev));
   if ((alias_scope || cs->pre_gfx_writes_preamble || ssbo_image_flush ||
        (hk_fs2cs_supported_chip(dev->dev.chip) &&
         (cs->sync.kind & HK_SYNC_GFX))) &&
       hk_cdm_visibility_flush_needed(dev, cs, flush_mem_scope)) {
      hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
      hk_cdm_visibility_flush(dev, cs, flush_mem_scope);
   }

   if (!alias_scope)
      hk_cdm_note_alias_site(cmd, cs);
}

bool
hk_cdm_record_pipeline_barrier(struct hk_cmd_buffer *cmd,
                               const VkDependencyInfo *dep)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const enum agx_command_stream_generation cs_gen =
      agx_chip_command_stream_generation(dev->dev.chip);
   const bool track = cs_gen == AGX_CS_GENERATION_AGX2 &&
                      !HK_PERF(dev, FULLCDMBARRIER);
   const bool gfx_open = cmd->current_cs.gfx ||
                         cmd->current_cs.pre_gfx ||
                         cmd->current_cs.post_gfx;

   const bool host_barrier = hk_sync_dependency_has_host_access(dep);
   if (track) {
      struct hk_cs *open_cs = cmd->current_cs.cs;
      if (!host_barrier && !gfx_open && open_cs && open_cs->stats.cmds > 0 &&
          (open_cs->sync.kind & HK_SYNC_GFX) &&
          !(open_cs->sync.kind & (HK_SYNC_COMPUTE | HK_SYNC_XFER)) &&
          !open_cs->imm_writes.size &&
          hk_sync_dependency_is_disjoint_att_only(cmd, dep,
                                                  open_cs->fs2cs_dirty_att_bloom)) {
         open_cs->app_dispatch_end = NULL;
         return false;
      }
      const bool war_exec_only =
         !host_barrier &&
         !(!gfx_open ? hk_dependency_needs_cdm_cache_flush(cmd, dep)
                     : hk_dependency_needs_cache_flush(cmd, dep));
      if (!cmd->state.cs.cdm_barrier_pending) {
         cmd->state.cs.cdm_barrier_pending = true;
         cmd->state.cs.cdm_barrier_full_needed = false;
         cmd->state.cs.cdm_barrier_war_only = war_exec_only;
      } else {
         cmd->state.cs.cdm_barrier_war_only &= war_exec_only;
      }
      if (gfx_open || host_barrier || !cmd->current_cs.cs ||
          cmd->current_cs.cs->stats.cmds == 0 ||
          (cmd->current_cs.cs->strong_flush_end &&
           cmd->current_cs.cs->current == cmd->current_cs.cs->strong_flush_end) ||
          (!war_exec_only &&
           (cmd->state.cs.cdm_stream_has_images ||
            !hk_dependency_is_pure_compute_ssbo(dep)))) {
         cmd->state.cs.cdm_barrier_full_needed = true;
         cmd->state.cs.cdm_barrier_war_only = false;
      }
   }

   /* Non-M5 HAL300 native compute launches (G18G) each end in an inline
    * flags=5 strong cache flush and maintain running-max
    * g18_compute_resources up to HK_G18_BATCH_LAUNCHES. Keep an open unsealed
    * compute stream alive across barriers outside render passes when no
    * graphics batch is open, no pending immediate writes, query resets or end
    * timestamps require a stream boundary, and no host access requires a
    * submit boundary; hk_sync_check_cs() still splits the stream if a later
    * dependency orders it after later work. */
   struct hk_cs *cs = cmd->current_cs.cs;
   const bool full_cdm_barrier = HK_PERF(dev, FULLCDMBARRIER);
   if (cs_gen == AGX_CS_GENERATION_AGX2 && cs && cs->stats.cmds > 0 &&
       (host_barrier || full_cdm_barrier))
      cs->cdm_barrier_split = true;
   if (cs_gen == AGX_CS_GENERATION_HAL300) {
      if (cs && cs->stats.cmds > 0 && (host_barrier || full_cdm_barrier)) {
         cs->cdm_barrier_split = true;
         return true;
      }
      if (!full_cdm_barrier && !gfx_open && cs && cs->stats.cmds > 0 &&
          !cs->g18_dispatch_sealed && !cs->imm_writes.size &&
          !cs->query_reset_pending && !cs->timestamp.end.handle &&
          !host_barrier) {
         cs->app_dispatch_end = NULL;
         cs->overlap_precomp_end = NULL;
         if (cs->current == cs->strong_flush_end &&
             cs->current != cs->memory_flush_end) {
            if (hk_cmd_alias_scope(cmd) && hk_cdm_memory_scope_form(dev)) {
               const struct agx3_cdm_barrier_info info = {
                  .chip = dev->dev.chip,
                  .flags = 5,
                  .flush_memory = true,
               };
               uint8_t packed[AGX3_CDM_BARRIER_SIZE];
               if (agx3_cdm_barrier_pack(&info, packed)) {
                  memcpy((uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE, packed,
                         sizeof(packed));
                  cs->memory_flush_end = cs->current;
               }
            } else {
               hk_cdm_note_alias_site(cmd, cs);
            }
         }
         return false;
      }
   }

   if (hk_fs2cs_supported_chip(dev->dev.chip) &&
       !full_cdm_barrier && !gfx_open && cs && cs->stats.cmds > 0 &&
       (cs->sync.kind & HK_SYNC_GFX) && !cs->g18_dispatch_sealed &&
       !cs->imm_writes.size && !cs->query_reset_pending &&
       !cs->timestamp.end.handle && !cs->timestamp.start.handle &&
       !host_barrier)
      return false;

   return !track || gfx_open || host_barrier;
}

static void
hk_cdm_narrow_trailing_barrier(struct hk_device *dev, struct hk_cs *cs,
                               bool preserve_strong_flush)
{
   assert(cs->type == HK_CS_CDM);
   assert(agx_chip_command_stream_generation(dev->dev.chip) ==
          AGX_CS_GENERATION_AGX2);

   const uint32_t base_word =
      agx2_cdm_barrier_ssbo_word(dev->cdm_barrier_default_mask);
   const uint32_t mask = agx2_cdm_barrier_emit_word(
      base_word, p_atomic_read(&dev->sparse_used),
      HK_PERF(dev, FULLCDMBARRIER));

   if (cs->strong_flush_end && cs->current == cs->strong_flush_end) {
      /* Never downgrade an already-emitted full flush when narrowing a pure
       * WAR barrier or when the stream already used images: the existing
       * strong flush already orders execution and keeps prior flush semantics. */
      if (!preserve_strong_flush &&
          mask != dev->cdm_barrier_default_mask &&
          mask != AGX_CDM_BARRIER_FULL_WORD) {
         uint32_t *word = (uint32_t *)cs->current - 1;
         *word = mask | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);
         cs->strong_flush_end = NULL;
      }
      return;
   }

   hk_ensure_cs_has_space(cs->cmd, cs, AGX_CDM_BARRIER_LENGTH);
   hk_cdm_flush_impl(dev, cs, false, true);
}

void
hk_dispatch_with_usc_launch(struct hk_device *dev, struct hk_cs *cs,
                            struct agx_cdm_launch_word_0_packed launch,
                            uint32_t usc, struct agx_grid grid,
                            struct agx_workgroup wg, bool allow_defer)
{
   switch (agx_chip_command_stream_generation(dev->dev.chip)) {
   case AGX_CS_GENERATION_AGX2:
      break;

   case AGX_CS_GENERATION_G15:
   case AGX_CS_GENERATION_HAL200:
   case AGX_CS_GENERATION_HAL300:
      /* `usc` addresses an AGX2 USC block.  AGX3 direct launches instead
       * require a dispatch-local, 64-byte-aligned Ioto program VA.  Reject
       * this legacy entry point until the caller supplies that joined object;
       * never feed an AGX2 launch to the AGX3 compute encoding. */
      mesa_loge("legacy USC compute launch rejected for %s",
                agx_chip_name(dev->dev.chip));
      vk_command_buffer_set_error(&cs->cmd->vk,
                                  VK_ERROR_FEATURE_NOT_PRESENT);
      return;

   case AGX_CS_GENERATION_UNKNOWN:
   default:
      mesa_loge("unknown compute command-stream generation for %s",
                agx_chip_name(dev->dev.chip));
      vk_command_buffer_set_error(&cs->cmd->vk,
                                  VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   /* Draw-feeding GS/tess compute prepasses run on current_cs.pre_gfx and must
    * never defer their trailing flush; cs == current_cs.cs enforces this. */
   const bool defer =
      allow_defer && cs == cs->cmd->current_cs.cs && !cs->cmd->in_meta &&
      !HK_PERF(dev, FULLCDMBARRIER) &&
      agx_chip_is_agx2(dev->dev.chip);
   assert(!defer || cs != cs->cmd->current_cs.pre_gfx);

   if (cs == cs->cmd->current_cs.cs && !HK_PERF(dev, FULLCDMBARRIER) &&
       cs->cmd->state.cs.cdm_barrier_pending) {
      const bool pure_ssbo =
         !cs->cmd->state.cs.cdm_barrier_full_needed && cs->stats.cmds > 0;
      const bool war_only = cs->cmd->state.cs.cdm_barrier_war_only;
      const bool preserve_strong =
         war_only || cs->cmd->state.cs.cdm_stream_has_images;
      cs->cmd->state.cs.cdm_barrier_pending = false;
      cs->cmd->state.cs.cdm_barrier_full_needed = false;
      cs->cmd->state.cs.cdm_barrier_war_only = false;
      if (pure_ssbo) {
         hk_cdm_narrow_trailing_barrier(dev, cs, preserve_strong);
         if (!war_only && cs->current != cs->strong_flush_end)
            cs->pending_ssbo_image_flush = true;
      } else {
         hk_ensure_cs_has_space(cs->cmd, cs, AGX_CDM_BARRIER_LENGTH);
         hk_cdm_cache_flush(dev, cs);
      }
   } else if (!defer &&
              (cs->cdm_flush_pending || cs->pending_ssbo_image_flush)) {
      hk_ensure_cs_has_space(cs->cmd, cs, AGX_CDM_BARRIER_LENGTH);
      hk_cdm_cache_flush(dev, cs);
   }

   hk_ensure_cs_has_space(cs->cmd, cs, 0x2000 /* TODO */);
   cs->stats.cmds++;

   cs->last_agx2_cdm_launch = cs->current;
   cs->current =
      agx_cdm_launch(cs->current, dev->dev.chip, grid, wg, launch, usc);

   if (defer) {
      cs->cdm_flush_pending = true;
   } else {
      hk_cdm_cache_flush(dev, cs);
   }
}

void
hk_dispatch_with_usc(struct hk_device *dev, struct hk_cs *cs,
                     struct agx_shader_info *info, uint32_t usc,
                     struct agx_grid grid, struct agx_workgroup local_size)
{
   struct agx_cdm_launch_word_0_packed launch;
   agx_pack(&launch, CDM_LAUNCH_WORD_0, cfg) {
      cfg.texture_state_register_count = info->texture_state_count;
      cfg.sampler_state_register_count =
         agx_translate_sampler_state_count(info->sampler_state_count, false);
      cfg.uniform_register_count = info->push_count;
      cfg.preshader_register_count = info->nr_preamble_gprs;
   }

   const bool non_compute = info->stage != MESA_SHADER_COMPUTE;
   const bool uses_images =
      non_compute || info->texture_state_count != 0 ||
      info->sampler_state_count != 0 || info->uses_sampler_heap ||
      info->uses_txf || info->uses_ray_traversal;
   const bool needs_full_barrier = uses_images || agx_is_indirect(grid);
   if (cs == cs->cmd->current_cs.cs && !HK_PERF(dev, FULLCDMBARRIER)) {
      if (non_compute) {
         cs->cmd->state.cs.cdm_barrier_full_needed = true;
         cs->cmd->state.cs.cdm_barrier_war_only = false;
      } else if (needs_full_barrier && cs->pending_ssbo_image_flush) {
         cs->cmd->state.cs.cdm_barrier_pending = true;
         cs->cmd->state.cs.cdm_barrier_full_needed = true;
         cs->cmd->state.cs.cdm_barrier_war_only = false;
      } else if (needs_full_barrier &&
                 !cs->cmd->state.cs.cdm_barrier_war_only) {
         cs->cmd->state.cs.cdm_barrier_full_needed = true;
      }
   }
   hk_dispatch_with_usc_launch(dev, cs, launch, usc, grid, local_size,
                               info->stage == MESA_SHADER_COMPUTE);
   if (uses_images && cs == cs->cmd->current_cs.cs &&
       cs->current != cs->strong_flush_end)
      cs->cmd->state.cs.cdm_stream_has_images = true;
}

static bool
hk_g17p_compute_shader_supported(const struct agx_device *adev,
                                 struct hk_shader *s,
                                 struct hk_linked_shader *linked, unsigned max_spill_B)
{
   const enum agx_chip chip = adev->chip;
   /* poly_nir_lower_gs preserves the API geometry stage on the main kernel,
    * even though Borealis has always launched that binary through CDM. */
   return s && linked &&
          (s->b.info.stage == MESA_SHADER_COMPUTE ||
           s->info.stage == MESA_SHADER_GEOMETRY ||
           s->info.stage == MESA_SHADER_TESS_CTRL) &&
          linked->b.bo && linked->b.bo->va && linked->b.size != 0 &&
          linked->b.size <= UINT32_MAX && linked->b.nr_gprs != 0 &&
          hk_agx3_compute_cprog_supported(chip, agx_dev_native_compute_preamble(adev),
                                          s->info.stage, &s->info,
                                          &s->b.info, max_spill_B) &&
          MAX2(s->b.info.scratch_size, s->b.info.agx3_spectpr_scratch_size) <=
             max_spill_B &&
          MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size) <=
             max_spill_B &&
          s->b.info.agx3_staging_known &&
          s->b.info.local_size <= 32768 &&
          s->b.info.texture_state_count == 0 &&
          (s->b.info.sampler_state_count == 0 ||
           ((s->info.agx3_txf_texture_valid ||
             s->info.agx3_storage_image_valid ||
             s->info.agx3_sampled_storage_valid ||
             s->info.agx3_indexed_storage_valid ||
             s->info.agx3_indexed_sampler_valid) &&
            s->b.info.sampler_state_count == 1)) &&
          !s->b.info.uses_sampler_heap &&
          (!linked->b.uses_txf || s->info.agx3_txf_texture_valid ||
           s->info.agx3_storage_image_valid ||
           s->info.agx3_sampled_storage_valid ||
           s->info.agx3_indexed_storage_valid ||
           s->info.agx3_indexed_sampler_valid) &&
          s->info.set_count <= HK_AGX3_G17P_MAX_ROOT_SETS;
}

/* Software VS adds an indexing-parameter range to the seven hardware-VS
 * ranges. Keep its eight-range collectors and exact-program cache together;
 * the compute composer independently bounds the generated load program. */

/* Uniform ABI for compute-emulated vertex work.  Geometry variants use the
 * ordinary root-at-zero compute ABI; the software vertex variant additionally
 * consumes the same VBO, draw-parameter and vertex-parameter ranges that the
 * legacy USC builder uploads.  Ioto copies these byte-identical ranges into
 * the uniform file before launching the compute-stage binary. */
struct hk_g17p_compute_range_meta {
   uint32_t root_range_mask;
   uint32_t push_range_mask;
   uint32_t set_range_mask;
   uint32_t buffer_range_mask;
   bool has_non_fast_dma;
   uint8_t set_ids[HK_G17P_COMPUTE_MAX_RANGES];
   uint16_t buf_desc_offsets[HK_G17P_COMPUTE_MAX_RANGES];
   uint32_t set_offsets[HK_G17P_COMPUTE_MAX_RANGES];
};

static bool
hk_g17p_compute_uniform_ranges(
   enum agx_chip chip, struct hk_cmd_buffer *cmd, struct hk_shader *s,
   uint64_t root_ptr, uint64_t texture_pointers,
   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES],
   size_t *range_count, struct hk_g17p_compute_range_meta *meta_out);

static bool
hk_g17p_internal_graphics_uniform_ranges(
   struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, uint64_t root_ptr,
   uint64_t texture_pointers,
   struct agx3_ioto_uniform_range
      ranges[HK_G17P_COMPUTE_MAX_RANGES],
   size_t *range_count)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   /* Uniform DMA is only enabled for hardware graphics stages;
    * this internal path cannot publish its span, so fail closed. */
   if (s->b.info.agx3_uniform_dma_count)
      return false;

   if (s->info.stage != MESA_SHADER_VERTEX)
      return hk_g17p_compute_uniform_ranges(dev->dev.chip, cmd, s, root_ptr,
                                             texture_pointers, ranges,
                                             range_count, NULL);

   if (!!texture_pointers != s->info.agx3_indexed_sampler_valid)
      return false;
   const unsigned uniform_base = (s->info.agx3_indexed_sampler_valid
      ? AGX_ABI_G17P_TEXTURE_POINTER_HALFS : 0) +
      (s->info.agx3_gen1_fragment_rq ? 168 : 0);

   const unsigned nr_vbos = DIV_ROUND_UP(
      BITSET_LAST_BIT(s->info.vs.attrib_components_read), 4);
   size_t count = 0;
   if (texture_pointers) {
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = 0,
         .size_halfs = uniform_base,
         .address = texture_pointers,
      };
   }
   if (nr_vbos) {
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = uniform_base + AGX_ABI_VUNI_VBO_BASE(0),
         .size_halfs = 4 * nr_vbos,
         .address = root_ptr + hk_root_descriptor_offset(draw.attrib_base),
      };
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = uniform_base + AGX_ABI_VUNI_VBO_CLAMP(nr_vbos, 0),
         .size_halfs = 2 * nr_vbos,
         .address = root_ptr + hk_root_descriptor_offset(draw.attrib_clamps),
      };
   }
   if (cmd->state.gfx.draw_params) {
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = uniform_base + AGX_ABI_VUNI_FIRST_VERTEX(nr_vbos),
         .size_halfs = 4,
         .address = cmd->state.gfx.draw_params,
      };
   }
   if (cmd->state.gfx.draw_id_ptr) {
      /* A uniform range is loaded in 32-bit dwords and an odd size_halfs is
       * rejected outright, so publish the containing dword. See the same
       * range in hk_cmd_buffer.c. */
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = uniform_base + AGX_ABI_VUNI_DRAW_ID(nr_vbos),
         .size_halfs = 2,
         .address = cmd->state.gfx.draw_id_ptr,
      };
   }
   if (linked->sw_indexing) {
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = uniform_base + AGX_ABI_VUNI_VERTEX_PARAMS(nr_vbos),
         .size_halfs = 4,
         .address = root_ptr + hk_root_descriptor_offset(draw.vertex_params),
      };
   }

   const unsigned root_uniform =
      uniform_base + AGX_ABI_VUNI_COUNT_VK(nr_vbos);
   if (s->info.agx3_uses_root || s->info.set_count) {
      if (count >= HK_G17P_COMPUTE_MAX_RANGES ||
          !hk_agx3_g17p_root_range(root_uniform, s->info.set_count, root_ptr,
                                   hk_shader_root_size(s), &ranges[count]))
         return false;
      count++;
   }

   if (s->b.info.rodata.size_16) {
      const struct agx_rodata *rodata = &s->b.info.rodata;
      if (count >= HK_G17P_COMPUTE_MAX_RANGES || !s->bo || !s->bo->va ||
          !hk_agx3_g17p_rodata_range(
             rodata->base_uniform, rodata->size_16, hk_shader_code_va(s),
             rodata->offset, s->b.info.binary_size, &ranges[count]))
         return false;
      count++;
   }

   *range_count = count;
   return true;
}

/* The uniform ranges of a compute-stage launch. cmd is NULL when a loader
 * is prepared ahead of recording: the span addresses are then placeholders,
 * which only the loader's layout and address shape retain. */
static bool
hk_g17p_compute_uniform_ranges_ex(
   enum agx_chip chip, struct hk_cmd_buffer *cmd, struct hk_shader *s,
   uint64_t root_ptr, uint64_t texture_pointers, bool include_dma,
   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES],
   size_t *range_count, struct hk_g17p_compute_range_meta *meta_out)
{
   if (meta_out)
      memset(meta_out, 0, sizeof(*meta_out));
   if (!s || !ranges || !range_count ||
       (!!texture_pointers != (s->info.agx3_txf_texture_valid ||
                               s->info.agx3_storage_image_valid ||
                               s->info.agx3_sampled_storage_valid ||
                               s->info.agx3_indexed_storage_valid ||
                               s->info.agx3_indexed_sampler_valid)))
      return false;

   /* Ordinary compute pipelines, including meta, publish their uniform DMA
    * spans here on chips with direct compute uniform DMA (native AGX3 and
    * AGX3D+HAL300). Geometry, tessellation and other compute-stage programs
    * of graphics never carry spans. Callers that resolve DMA spans from
    * another bind point (e.g. FS2CS on graphics) pass include_dma=false. */
   const unsigned dma_count =
      (include_dma && agx_chip_direct_compute_uniform_dma(chip))
         ? s->b.info.agx3_uniform_dma_count
         : 0;
   if (dma_count && s->info.stage != MESA_SHADER_COMPUTE)
      return false;

   /* A shader that reads neither the root descriptor nor any descriptor set
    * needs no preamble loads at all: agx3_uses_root records whether the
    * compiler emitted load_root_agx, and the program generator composes a
    * no-resource program when range_count == 0. */
   /* M5's caller appends its direct DMA spans after these ABI/rodata
    * ranges (hk_m5_compute_uniform_dma_ranges()); other chips publish them
    * here. */
   const struct agx_rodata *rodata_probe = &s->b.info.rodata;
   if (!texture_pointers && !s->info.agx3_uses_root && s->info.set_count == 0 &&
       rodata_probe->size_16 == 0 && dma_count == 0) {
      *range_count = 0;
      return true;
   }

   const unsigned root_uniform = s->info.agx3_root_uniform ? s->info.agx3_root_uniform :
      !agx_chip_g17_m5(chip) ? 0 :
      (s->info.agx3_storage_image_valid || s->info.agx3_sampled_storage_valid ||
       s->info.agx3_indexed_storage_valid) ? AGX_G17P_STORAGE_ROOT_HALFS :
      texture_pointers ? AGX_G17P_TXF_ROOT_HALFS : 0;
   if (!hk_agx3_g17p_root_range(root_uniform, s->info.set_count, root_ptr,
                                hk_shader_root_size(s), &ranges[0]))
      return false;

   uint32_t root_mask = BITFIELD_BIT(0);
   uint32_t push_mask = 0;
   uint32_t set_mask = 0;
   uint32_t buffer_mask = 0;
   bool has_non_fast_dma = false;
   size_t count = 1;
   if (texture_pointers) {
      const unsigned texture_uniform = agx_chip_g17_m5(chip) &&
         (root_uniform == 48 || root_uniform == 164 || root_uniform == 176) ? root_uniform - 8 :
         root_uniform >= 168 ? 168 : 0;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = texture_uniform,
         .size_halfs = root_uniform - texture_uniform,
         .address = texture_pointers,
      };
   }
   const struct agx_rodata *rodata = &s->b.info.rodata;
   if (rodata->size_16 != 0) {
      if (!s->bo || !s->bo->va ||
          !hk_agx3_g17p_rodata_range(
             rodata->base_uniform, rodata->size_16, hk_shader_code_va(s),
             rodata->offset, s->b.info.binary_size, &ranges[count]))
         return false;
      count++;
   }

   if (dma_count) {
      if (cmd) {
         uint8_t sources[HK_G17P_COMPUTE_MAX_RANGES];
         const size_t dma_start = count;
         if (!hk_g17p_dma_ranges(&cmd->state.cs.descriptors, s, root_ptr,
                                 ranges, HK_G17P_COMPUTE_MAX_RANGES, &count,
                                 meta_out ? sources : NULL))
            return false;
         if (meta_out) {
            for (size_t i = dma_start; i < count; ++i) {
               if (sources[i] == HK_G17P_RANGE_SOURCE_ROOT) {
                  root_mask |= BITFIELD_BIT(i);
               } else if (sources[i] == HK_G17P_RANGE_SOURCE_PUSH) {
                  root_mask |= BITFIELD_BIT(i);
                  push_mask |= BITFIELD_BIT(i);
               } else if (sources[i] == HK_G17P_RANGE_SOURCE_SET) {
                  set_mask |= BITFIELD_BIT(i);
               } else if (sources[i] == HK_G17P_RANGE_SOURCE_BUFFER) {
                  buffer_mask |= BITFIELD_BIT(i);
               } else {
                  has_non_fast_dma = true;
               }
            }
            if (!has_non_fast_dma && (set_mask != 0 || buffer_mask != 0)) {
               assert(count - dma_start == dma_count);
               const unsigned dma_root_uniform = s->info.agx3_root_uniform;
               for (unsigned k = 0; k < dma_count; ++k) {
                  const size_t idx = dma_start + k;
                  const uint32_t bit = BITFIELD_BIT(idx);
                  const struct agx3_uniform_dma_span *span =
                     &s->b.info.agx3_uniform_dma[k];
                  if (set_mask & bit) {
                     const unsigned set =
                        (span->pointer - dma_root_uniform - 4) / 4;
                     assert(set < HK_MAX_SETS);
                     meta_out->set_ids[idx] = (uint8_t)set;
                     meta_out->set_offsets[idx] = span->offset_B;
                  } else if (buffer_mask & bit) {
                     if (span->descriptor_B > UINT16_MAX) {
                        has_non_fast_dma = true;
                        buffer_mask = 0;
                        break;
                     }
                     const uint8_t set =
                        span->pointer == dma_root_uniform
                           ? HK_G17P_LAUNCH_ROOT_SET
                           : (uint8_t)((span->pointer - dma_root_uniform - 4) /
                                       4);
                     assert(set == HK_G17P_LAUNCH_ROOT_SET ||
                            set < HK_MAX_SETS);
                     meta_out->set_ids[idx] = set;
                     meta_out->set_offsets[idx] = span->offset_B;
                     meta_out->buf_desc_offsets[idx] =
                        (uint16_t)span->descriptor_B;
                  }
               }
            }
         }
      } else {
         /* Placeholder addresses with the alignment of real ones; a buffer
          * span is assumed to be covered by its buffer. */
         for (unsigned i = 0; i < dma_count; ++i) {
            const struct agx3_uniform_dma_span *span =
               &s->b.info.agx3_uniform_dma[i];
            if (count >= HK_G17P_COMPUTE_MAX_RANGES)
               return false;
            ranges[count++] = (struct agx3_ioto_uniform_range){
               .start_halfs = span->dest,
               .size_halfs = span->halfs,
               .address = root_ptr + 0x4000 + span->offset_B,
            };
         }
      }
   }

   if (meta_out) {
      meta_out->root_range_mask = root_mask;
      meta_out->push_range_mask = push_mask;
      meta_out->set_range_mask = set_mask;
      meta_out->buffer_range_mask = buffer_mask;
      meta_out->has_non_fast_dma = has_non_fast_dma;
   }
   *range_count = count;
   return true;
}

static bool
hk_g17p_compute_uniform_ranges(
   enum agx_chip chip, struct hk_cmd_buffer *cmd, struct hk_shader *s,
   uint64_t root_ptr, uint64_t texture_pointers,
   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES],
   size_t *range_count, struct hk_g17p_compute_range_meta *meta_out)
{
   return hk_g17p_compute_uniform_ranges_ex(chip, cmd, s, root_ptr,
                                            texture_pointers, true, ranges,
                                            range_count, meta_out);
}

void
hk_m5_compute_resources(struct hk_cs *cs, uint32_t scratch_B,
                        uint32_t secondary_B, uint32_t shared_B, uint32_t threads);

static uint32_t
hk_linked_spill_bytes(const struct hk_linked_shader *linked)
{
   return MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size);
}

static uint32_t
hk_shared_bytes(const struct hk_shader *s)
{
   return s->b.info.local_size ? MAX2(256u, ALIGN_POT(s->b.info.local_size, 64u))
                               : 0;
}

static void
hk_gen1_compute_resources(const struct hk_device *dev, struct hk_cs *cs,
                          const struct hk_shader *s,
                          const struct hk_linked_shader *linked,
                          struct agx_workgroup wg, bool grid_helper)
{
   if (!dev->gen1_native_rq || !hk_gen1_rq_resources(&dev->dev))
      return;

   /* The indirect helper receives the target shape but runs a single thread. */
   hk_m5_compute_resources(cs, hk_linked_spill_bytes(linked), 0,
                           hk_shared_bytes(s), grid_helper ? 1 : wg.x * wg.y * wg.z);
}

/* The launch description of a linked compute-stage program. */
static bool
hk_g17p_linked_program_desc(const struct hk_device *dev, struct hk_shader *s,
                            struct hk_linked_shader *linked,
                            enum agx_ioto_g17p_compute_ldshdr_f1 kind,
                            const struct agx3_ioto_uniform_range *ranges,
                            size_t range_count,
                            struct agx3_g17p_compute_program_desc *desc)
{
   struct agx3_cdm_direct_template_sources launch_sources;
   if (!agx3_cdm_direct_template_sources_compute(
          s->b.info.uses_resource_info_query &&
             agx_dev_query_ti_spill(&dev->dev),
          s->b.info.uses_ray_traversal,
          s->b.info.ray_traversal_depth_nonzero, &launch_sources))
      return false;

   struct agx_ioto_constant_program constant_program = {0};
   const struct agx3_cprog_inputs *cprog_inputs = NULL;
   if (s->b.info.has_preamble) {
      if (!s->bo || !s->bo->va ||
          !hk_agx3_g17p_constant_program_from_binary(
             s->code_ptr, s->code_size, s->b.info.preamble_offset,
             s->b.info.preamble_size, hk_shader_code_va(s),
             s->b.info.binary_size, &constant_program))
         return false;
      constant_program.force_external = true;
      constant_program.absolute_branch = true;
      constant_program.request_prelude = s->b.info.agx3_preamble_uniform_inputs;
      if (s->b.info.agx3_preamble_tps_inputs)
         cprog_inputs = &s->b.info.agx3_preamble_inputs;
      const unsigned cprog_frame =
         ALIGN_POT(MAX2((unsigned)s->b.info.agx3_preamble_inputs.storage_bytes,
                        s->b.info.preamble_scratch_size), 16);
      launch_sources.ti_spill_bytes =
         MAX2(launch_sources.ti_spill_bytes, cprog_frame);
      launch_sources.ti_largest_ipr_bytes =
         MAX2(launch_sources.ti_largest_ipr_bytes,
              (uint32_t)s->b.info.agx3_preamble_staging_halfs * 2u);
   }

   *desc = (struct agx3_g17p_compute_program_desc){
      .shader_va = linked->b.bo->va->addr + linked->b.entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
      .shader_binary_size = linked->b.size,
      .scratch_size =
         hk_linked_spill_bytes(linked),
      .nr_gprs = MAX2(linked->b.nr_gprs, s->b.info.nr_preamble_gprs),
      .compiler_d_valid = s->b.info.agx3_staging_known,
      .compiler_d = MAX2((uint32_t)s->b.info.agx3_staging_halfs * 2,
                         (uint32_t)s->b.info.agx3_preamble_staging_halfs * 2),
      .threadgroup_memory_size_B =
         hk_shared_bytes(s),
      .imageblock_stride_B = s->b.info.imageblock_stride,
      .launch_sources = launch_sources,
      .ldshdr_f1 = kind,
      .constant_program = constant_program,
      .cprog_inputs = cprog_inputs,
   };
   return true;
}

/* Emit the loader of a launch of desc's program into the command buffer.
 * head is the loader list of the program: its linked shader's, or the
 * device's for a precompiled kernel. */
static bool
hk_g17p_build_compute_program_raw(
   struct hk_cmd_buffer *cmd, void **head,
   const struct agx3_g17p_compute_program_desc *desc,
   uint64_t *program_va_out, struct hk_g17p_compute_program_ref *out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_g17p_loader *l = hk_g17p_loader_get(dev, head, desc);
   if (!l) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   return hk_g17p_loader_emit(cmd, l, desc->uniform_ranges, program_va_out,
                              out);
}

static bool
hk_g17p_build_compute_program(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                              struct hk_shader *s,
                              struct hk_linked_shader *linked,
                              uint64_t root_ptr, uint64_t texture_pointers,
                              struct agx_workgroup local_size,
                              bool internal_graphics,
                              enum agx_ioto_g17p_compute_ldshdr_f1 kind,
                              const char *trace,
                              struct agx3_ioto_uniform_range
                                 ranges[HK_G17P_COMPUTE_MAX_RANGES],
                              size_t *range_count_out,
                              uint64_t *program_va_out,
                              struct hk_g17p_compute_program_ref *out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   /* A stream can mix native ray queries with ordinary, cached launches. */
   hk_gen1_compute_resources(dev, cs, s, linked, local_size,
                             kind == AGX3_G17P_GRID_HELPER_LDSHDR_F1);
   const bool cache_eligible =
      !internal_graphics && !s->b.info.uses_ray_traversal &&
      kind != AGX3_G17P_GRID_HELPER_LDSHDR_F1 &&
      cmd->state.cs.descriptors.push_dirty == 0;
   struct hk_g17p_compute_launch_cache *cache = &cmd->g17p_cs_cache;
   const uint64_t np_gen = cmd->state.cs.descriptors.non_push_generation;

   const bool prev_same_shader =
      cache_eligible && cache->valid && cache->s == s &&
      cache->linked == linked && cache->kind == (uint8_t)kind &&
      cache->texture_pointers == texture_pointers;
   const bool prev_np_changed =
      prev_same_shader && cache->non_push_generation != np_gen;

   if (likely(prev_same_shader)) {
      const bool same_np = !prev_np_changed;
      if ((cache->root_ptr == root_ptr || cache->root_range_mask == 0) &&
          (same_np || (!cache->has_non_fast_dma && cache->set_range_mask == 0 &&
                       cache->buffer_range_mask == 0))) {
         cache->non_push_generation = np_gen;
         *range_count_out = cache->range_count;
         *program_va_out = cache->launch.program_va;
         *out = (struct hk_g17p_compute_program_ref){
            .bytes = cache->program_bytes,
            .length = cache->program_length,
            .launch = cache->launch,
         };
         return true;
      }

      if (same_np || !cache->has_non_fast_dma) {
         const uint64_t delta = root_ptr - cache->root_ptr;
         const struct hk_g17p_loader *l = cache->loader;
         const struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
         bool patch_ranges_ok = true;
         for (unsigned i = 0; i < cache->range_count; ++i) {
            ranges[i] = cache->ranges[i];
            if (cache->root_range_mask & BITFIELD_BIT(i)) {
               ranges[i].address += delta;
            } else if (!same_np && (cache->set_range_mask & BITFIELD_BIT(i))) {
               const uint64_t set_base = desc->root.sets[cache->set_ids[i]];
               const uint32_t off_B = cache->set_offsets[i];
               if (set_base > UINT64_MAX - off_B) {
                  patch_ranges_ok = false;
                  break;
               }
               const uint64_t addr =
                  set_base ? set_base + off_B : AGX_ZERO_PAGE_ADDRESS;
               if (addr & 3) {
                  patch_ranges_ok = false;
                  break;
               }
               ranges[i].address = addr;
            } else if (!same_np &&
                       (cache->buffer_range_mask & BITFIELD_BIT(i))) {
               struct hk_buffer_address buffer;
               const int set =
                  cache->set_ids[i] == HK_G17P_LAUNCH_ROOT_SET
                     ? -1
                     : (int)cache->set_ids[i];
               const uint32_t off_B = cache->set_offsets[i];
               const uint64_t req_B =
                  (uint64_t)off_B + 2u * (uint64_t)ranges[i].size_halfs;
               if (!hk_g17p_dma_buffer_in(desc, set,
                                          cache->buf_desc_offsets[i],
                                          &buffer) ||
                   ALIGN_POT((uint64_t)buffer.size, 4) < req_B ||
                   buffer.base_addr > UINT64_MAX - off_B) {
                  patch_ranges_ok = false;
                  break;
               }
               const uint64_t addr = buffer.base_addr + off_B;
               if (addr & 3) {
                  patch_ranges_ok = false;
                  break;
               }
               ranges[i].address = addr;
            }
         }
         if (likely(patch_ranges_ok &&
                    hk_g17p_patch_plan_fits(&l->plan, ranges))) {
            if (!hk_g17p_loader_emit(cmd, l, ranges, program_va_out, out))
               return false;
            cache->root_ptr = root_ptr;
            cache->non_push_generation = np_gen;
            cache->program_bytes = out->bytes;
            cache->program_length = out->length;
            cache->launch = out->launch;
            memcpy(cache->ranges, ranges, cache->range_count * sizeof(ranges[0]));
            *range_count_out = cache->range_count;
            return true;
         }
      }
   }

   size_t range_count;
   struct hk_g17p_compute_range_meta range_meta = {0};
   const bool ranges_ok = internal_graphics
      ? hk_g17p_internal_graphics_uniform_ranges(
           cmd, s, linked, root_ptr, texture_pointers, ranges, &range_count)
      : hk_g17p_compute_uniform_ranges(
           dev->dev.chip, cmd, s, root_ptr, texture_pointers, ranges,
           &range_count, cache_eligible ? &range_meta : NULL);
   if (!ranges_ok) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   if(s->b.info.uses_ray_traversal && hk_cmd_buffer_device(cmd)->gen1_native_rq) {
      struct hk_device *dev=hk_cmd_buffer_device(cmd);
      if((internal_graphics && !dev->gen1_native_graphics_rq) ||
         range_count>=HK_G17P_COMPUTE_MAX_RANGES) {
         vk_command_buffer_set_error(&cmd->vk,VK_ERROR_FEATURE_NOT_PRESENT);return false;
      }
      uint32_t context[28]={0,0,0x60000070,0x280000,0,0,0,0,0,64,1,1,
                             0,0,1,1,0,0x6f,0,0,0x2f8000,0,0,0,0,0,
                             0x00400040,0x7fff0005};
      const bool launch_shape = dev->gen1_native_graphics_rq &&
         s->b.info.workgroup_size[0] == 0 && s->b.info.workgroup_size[1] == 0 &&
         s->b.info.workgroup_size[2] == 0;
      if (!agx_rt_compute_gen1_context_local(context,
             launch_shape ? local_size.x : s->b.info.workgroup_size[0],
             launch_shape ? local_size.y : s->b.info.workgroup_size[1],
             launch_shape ? local_size.z : s->b.info.workgroup_size[2])) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return false;
      }
      const bool rq_compact =
         s->info.agx3b_gen1_rq_compact && dev->gen1_rq_instances;
      if (!cs || (cs->gen1_native_rq && cs->gen1_native_rq_compact != rq_compact)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return false;
      }
      if (!hk_gen1_upload_rq_uniforms_ex(cmd, context, ARRAY_SIZE(context),
                                         false, !rq_compact,
                                         &ranges[range_count]))
         return false;
      range_count++;
      cs->gen1_native_rq = true;
      cs->gen1_native_rq_compact = rq_compact;
   }
   struct agx3_g17p_compute_program_desc desc;
   if (!hk_g17p_linked_program_desc(dev, s, linked, kind, ranges, range_count,
                                    &desc)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   /* The recorded Ioto program dereferences these executable/constant BOs
    * after vkQueueSubmit returns. Their originating pipeline need not remain
    * alive after command recording, so the command buffer owns references. */
   hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
   if (s->b.info.rodata.size_16 != 0 || s->b.info.has_preamble)
      hk_cmd_buffer_retain_bo(cmd, s->bo);

   const bool promote_ind =
      prev_np_changed && !range_meta.has_non_fast_dma &&
      (range_meta.set_range_mask != 0 || range_meta.buffer_range_mask != 0) &&
      !hk_g17p_ranges_overlap(ranges, range_count);
   const struct hk_g17p_loader *l =
      hk_g17p_loader_get_ex(dev, &linked->g17p_compute_templates, &desc,
                            promote_ind);
   if (!l) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   const bool ok =
      hk_g17p_loader_emit(cmd, l, desc.uniform_ranges, program_va_out, out);
   if (ok) {
      *range_count_out = range_count;
      if (cache_eligible && range_count <= HK_G17P_COMPUTE_MAX_RANGES) {
         cache->valid = true;
         cache->has_non_fast_dma = range_meta.has_non_fast_dma;
         cache->kind = (uint8_t)kind;
         cache->range_count = (uint16_t)range_count;
         cache->program_length = out->length;
         cache->root_range_mask = range_meta.root_range_mask;
         cache->push_range_mask = range_meta.push_range_mask;
         cache->set_range_mask = range_meta.set_range_mask;
         cache->buffer_range_mask = range_meta.buffer_range_mask;
         cache->s = s;
         cache->linked = linked;
         cache->loader = l;
         cache->program_bytes = out->bytes;
         cache->root_ptr = root_ptr;
         cache->texture_pointers = texture_pointers;
         cache->non_push_generation = np_gen;
         cache->launch = out->launch;
         memcpy(cache->ranges, ranges, range_count * sizeof(ranges[0]));
         if (range_meta.set_range_mask || range_meta.buffer_range_mask) {
            memcpy(cache->set_ids, range_meta.set_ids,
                   range_count * sizeof(cache->set_ids[0]));
            memcpy(cache->set_offsets, range_meta.set_offsets,
                   range_count * sizeof(cache->set_offsets[0]));
            if (range_meta.buffer_range_mask) {
               memcpy(cache->buf_desc_offsets, range_meta.buf_desc_offsets,
                      range_count * sizeof(cache->buf_desc_offsets[0]));
            }
         }
         cmd->g17p_cs_cache_used = true;
      }
   }
   return ok;
}

static void
hk_g17p_prewarm_linked_compute_program_kind(
   struct hk_device *dev, struct hk_cmd_buffer *cmd, struct hk_shader *s,
   struct hk_linked_shader *linked, bool internal_graphics,
   enum agx_ioto_g17p_compute_ldshdr_f1 kind)
{
   if (!agx_chip_native_agx3(dev->dev.chip) ||
       !hk_g17p_compute_shader_supported(&dev->dev, s, linked,
                                         AGX3_G17P_MAX_COMPUTE_SPILL_B))
      return;

   /* Use ordinary full-width, aligned addresses so the cached template has
    * the same LDIMM encoding shape as command-buffer uploads. Only the range
    * layout is retained; every real address is relocated at lookup. */
   const uint64_t dummy_root = UINT64_C(0x5a89abcde0);
   const bool uses_texture_pointers =
      s->info.agx3_txf_texture_valid ||
      s->info.agx3_storage_image_valid ||
      s->info.agx3_sampled_storage_valid ||
      s->info.agx3_indexed_storage_valid ||
      s->info.agx3_indexed_sampler_valid;
   const uint64_t dummy_texture_pointers =
      uses_texture_pointers ? dummy_root + 0x2000 : 0;

   struct agx3_ioto_uniform_range
      ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t range_count;
   const bool vertex_graphics =
      internal_graphics && s->info.stage == MESA_SHADER_VERTEX;
   if (vertex_graphics && !cmd)
      return;

   const bool ranges_ok = vertex_graphics
      ? hk_g17p_internal_graphics_uniform_ranges(
           cmd, s, linked, dummy_root, dummy_texture_pointers, ranges,
           &range_count)
      : hk_g17p_compute_uniform_ranges(dev->dev.chip, NULL, s, dummy_root,
                                        dummy_texture_pointers, ranges,
                                        &range_count, NULL);
   struct agx3_g17p_compute_program_desc desc;
   if (!ranges_ok ||
       !hk_g17p_linked_program_desc(dev, s, linked, kind, ranges, range_count,
                                    &desc))
      return;

   hk_g17p_loader_get(dev, &linked->g17p_compute_templates, &desc);
}

void
hk_g17p_prewarm_linked_compute_shader(struct hk_device *dev,
                                       struct hk_shader *s,
                                       struct hk_linked_shader *linked)
{
   if (!s || s->info.stage == MESA_SHADER_VERTEX)
      return;

   const enum agx_ioto_g17p_compute_ldshdr_f1 kinds[] = {
      AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
      AGX3_G17P_INDIRECT_MAIN_LDSHDR_F1,
      AGX3_G17P_GRID_HELPER_LDSHDR_F1,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(kinds); ++i)
      hk_g17p_prewarm_linked_compute_program_kind(
         dev, NULL, s, linked, s->info.stage != MESA_SHADER_COMPUTE, kinds[i]);
}

/* Select the native indirect grid helper for an indirect-global dispatch.
 * An indirect-global grid holds threadgroup counts, which the grid helper
 * multiplies by the local size. An indirect-local grid already holds the
 * six-u32 launch geometry written by an earlier setup kernel and needs no
 * helper launch.
 */
static struct hk_shader *
hk_g17p_indirect_helper(struct hk_device *dev, struct agx_grid grid,
                        uint64_t sparse_map_addr)
{
   struct hk_api_shader *helper =
      grid.mode == AGX_CDM_MODE_INDIRECT_GLOBAL
         ? (sparse_map_addr ? dev->g17p_grid_helper_sparse
                            : dev->g17p_grid_helper)
         : NULL;

   return helper ? hk_only_variant(helper) : NULL;
}

static bool
hk_g17p_indirect_launch_supported(struct hk_device *dev, struct agx_grid grid,
                                  struct agx_workgroup local_size,
                                  uint64_t sparse_map_addr)
{
   if (grid.ptr == 0 || (grid.ptr & 3) != 0 ||
       grid.ptr > (UINT64_C(1) << 48) - AGX3_G17P_INDIRECT_GEOMETRY_SIZE)
      return false;

   /* An indirect-local grid already carries the six-u32 geometry block
    * {global[3], local[3]} produced and flushed by a prior kernel; the mode-2
    * indirect launch consumes grid.ptr directly without a copy helper. */
   if (grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL)
      return sparse_map_addr == 0;

   /* Without a helper program there is nothing to publish the geometry, so
    * refuse rather than record a launch whose dimensions never arrive. */
   struct hk_shader *helper =
      hk_g17p_indirect_helper(dev, grid, sparse_map_addr);
   if (!hk_g17p_compute_shader_supported(&dev->dev, helper,
                                         helper ? helper->only_linked : NULL,
                                         agx_chip_g17_m5(dev->dev.chip)
                                            ? AGX3_G17P_MAX_SPILL_B
                                            : AGX3_G17P_MAX_COMPUTE_SPILL_B))
      return false;

   /* The local size must be launchable at all: a zero component would make
    * the helper publish a zero global size, which is indistinguishable from a
    * geometry block it never wrote.  The product itself is the application's
    * responsibility -- the helper multiplies in wrapping 32-bit, exactly as
    * the AGX2 hardware indirect mode does, and Vulkan already bounds
    * groupCount by maxComputeWorkGroupCount. */
   return local_size.x != 0 && local_size.y != 0 && local_size.z != 0;
}

/*
 * Append an indirect launch of a built main program to `cs`: the helper
 * publishes the grid's launch geometry, and the main record consumes it. The
 * helper program is built for the same stream as the launch.
 */
static __attribute__((hot)) bool
hk_g17p_prepare_indirect_helper(
   struct hk_cmd_buffer *cmd, struct hk_cs *cs, struct agx_grid grid,
   struct agx_workgroup local_size, uint64_t sparse_map_addr,
   struct hk_g17p_compute_program_ref *helper_program, uint64_t *geometry_va)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_shader *helper_s =
      hk_g17p_indirect_helper(dev, grid, sparse_map_addr);

   /* The six-u32 block the helper publishes and the main record consumes.
    * It lives in the command buffer's own pool, so it is allocated per
    * dispatch and cannot be shared between two launches in flight. */
   const struct agx_ptr geometry =
      hk_pool_alloc(cmd, AGX3_G17P_INDIRECT_GEOMETRY_SIZE,
                    AGX3_G17P_INDIRECT_GEOMETRY_ALIGNMENT);
   if (!geometry.gpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   /* Zero it: an unwritten block must not read back as a launchable
    * geometry if the helper never ran. */
   memset(geometry.cpu, 0, AGX3_G17P_INDIRECT_GEOMETRY_SIZE);

   /* The helper gets its own root.  It shares the caller's descriptor
    * state -- it touches none of it -- but it needs the grid address, the
    * geometry address and the local size, and the caller's root must keep
    * describing the caller's dispatch. */
   struct hk_root_descriptor_table helper_root =
      cmd->state.cs.descriptors.root;
   helper_root.cs.group_count_addr = grid.ptr;
   helper_root.cs.grid_helper_geometry_addr = geometry.gpu;
   /* Authoritative here rather than whatever the copied root carries: an
    * internal or precompiled launch must never inherit an application
    * dispatch's residency bitmap. */
   helper_root.cs.grid_helper_sparse_map_addr = sparse_map_addr;
   helper_root.cs.grid_helper_local_size[0] = local_size.x;
   helper_root.cs.grid_helper_local_size[1] = local_size.y;
   helper_root.cs.grid_helper_local_size[2] = local_size.z;

   const struct agx_ptr helper_root_ptr =
      hk_pool_alloc(cmd, sizeof(helper_root), 8);
   if (!helper_root_ptr.gpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   helper_root.root_desc_addr = helper_root_ptr.gpu;
   memcpy(helper_root_ptr.cpu, &helper_root, sizeof(helper_root));

   struct agx3_ioto_uniform_range
      helper_ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t helper_range_count;
   uint64_t helper_program_va;
   if (!hk_g17p_build_compute_program(
          cmd, cs, helper_s, helper_s->only_linked,
          helper_root_ptr.gpu, 0,
          local_size, false,
          AGX3_G17P_GRID_HELPER_LDSHDR_F1, "grid-helper", helper_ranges,
          &helper_range_count, &helper_program_va, helper_program))
      return false;

   *geometry_va = geometry.gpu;
   return true;
}

static __attribute__((hot)) bool
hk_g17p_append_indirect_launch(
   struct hk_cmd_buffer *cmd, struct hk_cs *cs, struct agx_grid grid,
   struct agx_workgroup local_size, uint64_t sparse_map_addr,
   const struct hk_g17p_compute_program_ref *program,
   struct agx3_compute_dispatch_sink *sink)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_g17p_compute_program_ref helper_program;
   uint64_t geometry_va;
   if (!hk_g17p_prepare_indirect_helper(cmd, cs, grid, local_size,
                                        sparse_map_addr, &helper_program,
                                        &geometry_va))
      return false;

   const struct agx3_g17p_native_indirect_dispatch dispatch = {
      .helper_program = &helper_program.launch,
      .geometry_va = geometry_va,
   };
   if (!hk_agx3_g17p_native_indirect_compute_dispatch_append(
          &program->launch, &dispatch, agx_dev_g15_spill_launch(&dev->dev),
          sink)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   return true;
}

/* A batch of indirect launches ends where ordering needs it, or where its
 * main launches would no longer fit one fresh control-stream chunk:
 * hk_flush_pending_indirect() reserves them contiguously, so that no stream
 * link separates two bare launches. Each batch ends in a barrier that waits
 * for all of its launches, so a smaller limit only adds drains. */
#define HK_G17P_MAX_PENDING_INDIRECT                                          \
   ((HK_CS_CHUNK_SIZE - AGX_CDM_STREAM_LINK_LENGTH - HK_CS_SPACE_PADDING) /   \
    AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE)

void
hk_flush_pending_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   if (!cs || !cs->pending_indirect.size)
      return;

   const unsigned count =
      util_dynarray_num_elements(&cs->pending_indirect,
                                 struct hk_g17p_pending_indirect);
   assert(count <= HK_G17P_MAX_PENDING_INDIRECT);
   /* Clearing keeps the storage: nothing below appends to the batch. */
   const struct hk_g17p_pending_indirect *entries = cs->pending_indirect.data;
   util_dynarray_clear(&cs->pending_indirect);

   /* On G15, CDM fetch of an indirect geometry block needs a wide visibility
    * flush after the grid helpers that wrote them. Upgrade the single trailing
    * weak barrier after all K grid helpers once before the K mode-2 launches. */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (agx_chip_indirect_geometry_flush(dev->dev.chip)) {
      hk_ensure_cs_has_space(cmd, cs, AGX_CDM_BARRIER_LENGTH);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
      hk_cdm_cache_flush(dev, cs);
   }

   /* All K grid-helper dispatches have already been emitted and end in a
    * single ordering/visibility barrier, so every geometry
    * block is visible to CDM before the first mode-2 indirect launch below.
    * Reserve contiguous stream space for the entire batch so a stream link
    * never separates two bare overlapping launches. Adjacent overlap-eligible
    * indirect launches omit the weak barrier between them so small/sparse
    * dispatches overlap across cores. */
   hk_ensure_cs_has_space(cmd, cs, count * AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   for (unsigned k = 0; k < count; ++k) {
      struct agx3_compute_dispatch_sink sink = {
         .data = (uint8_t *)cs->current,
         .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
      };
      const bool elide_barrier =
         k + 1 < count && entries[k].can_overlap && entries[k + 1].can_overlap;
      const bool ok = elide_barrier
         ? agx3_g17p_native_indirect_compute_launch_append_bare(
              &entries[k].launch, entries[k].geometry_va, &sink)
         : agx3_g17p_native_indirect_compute_launch_append(
              &entries[k].launch, entries[k].geometry_va, 0, &sink);
      if (!ok) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
      if (!elide_barrier)
         cs->weak_barrier_end = cs->current;
      else
         cs->weak_barrier_end = NULL;
   }
   cs->app_dispatch_end = entries[count - 1].can_overlap ? cs->current : NULL;
   cs->overlap_precomp_end = NULL;
}

static bool
hk_g17p_get_precomp_program(struct hk_cmd_buffer *cmd,
                             struct agx_precompiled_shader *prog,
                             enum libagx_program idx, const void *data,
                             size_t data_size, bool indirect,
                             struct hk_g17p_compute_program_ref *program)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   size_t uniform_data_size;
   if (!hk_g17p_precompiled_uniform_data_size(prog, data_size,
                                               &uniform_data_size)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   const size_t printf_offset_B = prog->info.printf_uniform
      ? (size_t)(prog->info.printf_uniform - AGX_ABI_AGX3_PRECOMP_ARG_HALFS) * 2
      : 0;
   uint32_t uploaded_size;
   uint16_t uniform_size_halfs;
   if (!hk_agx3_g17p_precompiled_data_layout(
          uniform_data_size, &uploaded_size, &uniform_size_halfs)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   /* G17P Ioto resource loads operate on whole dwords. Packed argument
    * structs may end in a 16-bit member, so zero the unused padding half. */
   struct agx_ptr uploaded = hk_pool_alloc(cmd, uploaded_size, 4);
   if (!uploaded.cpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   memcpy(uploaded.cpu, data, data_size);
   memset((uint8_t *)uploaded.cpu + data_size, 0, uploaded_size - data_size);
   if (prog->info.printf_uniform) {
      memcpy((uint8_t *)uploaded.cpu + printf_offset_B,
             &dev->dev.printf_buffer_address, sizeof(uint64_t));
   }

   struct agx3_ioto_uniform_range ranges[2] = {{
      .start_halfs = AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
      .size_halfs = uniform_size_halfs,
      .address = uploaded.gpu,
   }};
   unsigned range_count = 1;
   if (prog->info.rodata.size_16) {
      ranges[range_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = prog->info.rodata.base_uniform,
         .size_halfs = prog->info.rodata.size_16,
         .address = prog->ptr + prog->rodata_offset,
      };
   }

   struct agx3_cdm_direct_template_sources launch_sources;
   if (!agx3_cdm_direct_template_sources_compute(false, false, false,
                                                  &launch_sources)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   const struct agx3_g17p_compute_program_desc desc = {
      .shader_va = prog->ptr + prog->entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
      .shader_binary_size = prog->info.main_size,
      .scratch_size = prog->info.agx3_tps_size,
      .nr_gprs = prog->info.nr_gprs,
      .compiler_d_valid = true,
      .compiler_d = (uint32_t)prog->info.agx3_staging_halfs * 2,
      .threadgroup_memory_size_B =
         prog->info.local_size
            ? MAX2(256u, ALIGN_POT(prog->info.local_size, 64u))
            : 0,
      .launch_sources = launch_sources,
      .ldshdr_f1 = indirect ? AGX3_G17P_INDIRECT_MAIN_LDSHDR_F1
                            : AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
   };

   uint64_t program_va;
   if (!hk_g17p_build_compute_program_raw(
          cmd, &dev->g17p_compute_program_cache.templates[idx], &desc,
          &program_va, program))
      return false;

   return true;
}

__attribute__((hot)) bool
hk_agx3_shader_needs_ssbo_flush_for_cdm(struct hk_cmd_buffer *cmd,
                                        const struct hk_shader *s,
                                        const struct hk_linked_shader *linked)
{
   const bool meta_blocks =
      cmd->in_meta && !(cmd->state.as_build_recording && !cmd->sync.xfer_depth);
   if (meta_blocks || !s || s->info.stage != MESA_SHADER_COMPUTE ||
       s->info.writes_images || s->info.reads_texel_buffers)
      return true;

   /* Ray traversal reads acceleration-structure memory through the RT unit,
    * which is not coherent with prior SSBO stores from an AS build in the same
    * CDM stream without a strong visibility flush. When no unflushed AS build
    * ran in the open stream, ray-query shaders only consume previously flushed
    * AS data plus coherent SSBO/UBO inputs, so they need not flush unless they
    * also read images/textures below. */
   if (s->b.info.uses_ray_traversal) {
      if (cmd->state.cs.cdm_stream_has_as_build ||
          cmd->state.as_build_recording)
         return true;
   }

   const bool reads_any_texture =
      s->info.reads_images || s->b.info.texture_state_count != 0 ||
      s->b.info.sampler_state_count != 0 || s->b.info.uses_sampler_heap ||
      s->b.info.uses_txf || (linked && linked->b.uses_txf);
   if (!reads_any_texture)
      return false;

   /* Optimal 1D/2D/3D/Cube texture reads cannot legally observe bytes written
    * via a VkBuffer SSBO store; only linear shader images can share memory
    * layout with a buffer without going through GLSL_SAMPLER_DIM_BUF. */
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (p_atomic_read(&dev->had_linear_shader_image))
      return true;

   /* Without host_alias.dynamic, post-record linear image creation cannot
    * patch previously recorded weak barriers, so stay conservative if
    * update-after-bind or descriptor buffers can bind a new linear image
    * after recording. */
   if (!dev->host_alias.dynamic) {
      if (dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind ||
          dev->vk.enabled_features.descriptorBindingStorageImageUpdateAfterBind ||
          dev->vk.enabled_extensions.EXT_descriptor_buffer)
         return true;
      return false;
   }

   cmd->linear_img_deferred_ro_tex = true;
   return false;
}

__attribute__((hot)) bool
hk_agx3_shader_writes_images_for_cdm(const struct hk_cmd_buffer *cmd,
                                     const struct hk_shader *s)
{
   if (cmd->in_meta && cmd->state.xfer_global_store_recording)
      return false;
   const bool meta_blocks =
      cmd->in_meta && !(cmd->state.as_build_recording && !cmd->sync.xfer_depth);
   return meta_blocks || !s || s->info.stage != MESA_SHADER_COMPUTE ||
          s->info.writes_images;
}

void
hk_agx3_prepare_cdm_dispatch_ex(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                bool needs_flush, bool writes_images)
{
   const bool flush_robust =
      cs->pending_robust_index_flush && !cmd->state.robust_index_recording;
   if (flush_robust) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (hk_cdm_visibility_flush_needed(dev, cs, false)) {
         hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, cs, false);
      }
      cs->pending_robust_index_flush = false;
   }
   const bool flush_indirect_vdm =
      cs->pending_indirect_vdm_flush && !cmd->state.indirect_vdm_recording;
   if (flush_indirect_vdm) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      const bool need_mem = hk_cdm_visible_completion(dev);
      if (hk_cdm_visibility_flush_needed(dev, cs, need_mem)) {
         hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, cs, need_mem);
      }
      cs->pending_indirect_vdm_flush = false;
   }
   const bool xfer_can_skip =
      cmd->state.xfer_upload_recording &&
      (!cs->pending_xfer_requires_global_store ||
       cmd->state.xfer_global_store_recording);
   const bool flush_xfer =
      cs->pending_xfer_visibility_flush && !xfer_can_skip;
   if (flush_xfer ||
       (needs_flush && (cs->current == cs->pending_ssbo_barrier_end ||
                        cs->pending_ssbo_image_flush))) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      const bool alias_scope = hk_cmd_alias_scope(cmd);
      if (hk_cdm_visibility_flush_needed(dev, cs, alias_scope)) {
         hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_visibility_flush(dev, cs, alias_scope);
      }
      if (!alias_scope)
         hk_cdm_note_alias_site(cmd, cs);
      cs->pending_ssbo_image_flush = false;
      cs->pending_xfer_visibility_flush = false;
      cs->pending_xfer_requires_global_store = false;
   }
   /* A transfer launch enters prepare() after hk_cmd_buffer_get_cs_general()
    * set has_unflushed_xfer_write. If the pre-launch flush above ran to flush
    * an earlier deferred SSBO barrier, hk_cdm_flush_impl() cleared
    * has_unflushed_xfer_write before this transfer launch was emitted; re-arm
    * it here so the transfer's own write stays tracked on this stream. */
   if (cmd->sync.xfer_depth && !cmd->sync.in_pass)
      cs->has_unflushed_xfer_write = true;
   if (cmd->state.as_build_recording && cs == cmd->current_cs.cs)
      cmd->state.cs.cdm_stream_has_as_build = true;
   if (writes_images && cs == cmd->current_cs.cs)
      cmd->state.cs.cdm_stream_has_images = true;
   cs->pending_ssbo_barrier_end = NULL;
}

void
hk_agx3_prepare_cdm_dispatch(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             bool uses_images)
{
   hk_agx3_prepare_cdm_dispatch_ex(cmd, cs, uses_images, uses_images);
}

/* On G17P/G16G, indirect compute launches run a 1-thread compute grid helper
 * that reads the indirect args buffer via a normal compute global load
 * (same coherency path as SSBO compute reads) and writes the mode-2 geometry
 * block, which CDM fetches coherently under the weak 0x60000160 ordering
 * record (!agx_chip_indirect_geometry_flush()). Skip forcing a strong CDM
 * flush before non-sparse indirect dispatches on pure-SSBO weak-barrier chips;
 * shader image/texel/ray consumers still flush via
 * hk_agx3_shader_uses_images_for_cdm(). */
bool
hk_g17p_indirect_needs_ssbo_flush(const struct hk_device *dev,
                                  uint64_t sparse_map_addr)
{
   return sparse_map_addr != 0 ||
          agx_chip_indirect_geometry_flush(dev->dev.chip) ||
          !agx_chip_cdm_pure_ssbo_weak(dev->dev.chip);
}

void
hk_dispatch_precomp_g17p(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                         enum agx_barrier barrier, enum libagx_program idx,
                         const void *data, size_t data_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if ((unsigned)idx >= LIBAGX_NUM_PROGRAMS) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   struct agx_precompiled_shader *prog =
      agx_get_precompiled(&dev->bg_eot, idx);
   if (!prog) {
      mesa_loge("no G17P precompiled program %u", (unsigned)idx);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (!agx_chip_native_agx3(dev->dev.chip) || !prog->bo ||
       !prog->info.main_size || !prog->info.nr_gprs ||
       prog->info.nr_preamble_gprs ||
       (prog->info.rodata.size_16 && !prog->rodata_offset) ||
       (prog->info.printf_uniform &&
        prog->info.printf_uniform < AGX_ABI_AGX3_PRECOMP_ARG_HALFS) ||
       !prog->info.agx3_staging_known ||
       !data || !data_size ||
       prog->entry_offset > UINT64_MAX - prog->ptr ||
       prog->b.workgroup.x == 0 || prog->b.workgroup.y == 0 ||
       prog->b.workgroup.z == 0) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   const bool indirect = agx_is_indirect(grid);
   const struct agx_workgroup local_size = {
      .x = prog->b.workgroup.x,
      .y = prog->b.workgroup.y,
      .z = prog->b.workgroup.z,
   };
   if (indirect &&
       !hk_g17p_indirect_launch_supported(dev, grid, local_size, 0)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   if (!indirect &&
       (grid.count[0] == 0 || grid.count[1] == 0 || grid.count[2] == 0))
      return;

   struct hk_cs **target = (barrier & AGX_POSTGFX)  ? &cmd->current_cs.post_gfx
                           : (barrier & AGX_PREGFX) ? &cmd->current_cs.pre_gfx
                                                    : &cmd->current_cs.cs;
   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(cmd, target, true);
   if (!cs)
      return;
   if (unlikely(cs->pending_indirect.size))
      hk_flush_pending_indirect(cmd, cs);
   if (!(barrier & (AGX_PREGFX | AGX_POSTGFX)))
      cs->render_pack_compute_internal = true;

   struct hk_g17p_compute_program_ref program;
   if (!hk_g17p_get_precomp_program(cmd, prog, idx, data, data_size,
                                    indirect, &program))
      return;
   if (dev->gen1_native_rq && hk_gen1_rq_resources(&dev->dev)) {
      const uint32_t shared = prog->info.local_size
         ? MAX2(256u, ALIGN_POT(prog->info.local_size, 64u)) : 0;
      hk_m5_compute_resources(cs, prog->info.agx3_tps_size, 0, shared,
                              local_size.x * local_size.y * local_size.z);
   }

   if (indirect) {
      hk_agx3_prepare_cdm_dispatch(cmd, cs, true);
      hk_ensure_cs_has_space(cmd, cs, 0x2000);
      struct agx3_compute_dispatch_sink sink = {
         .data = (uint8_t *)cs->current,
         .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
      };
      if (grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL) {
         if (!agx3_g17p_native_indirect_compute_launch_append(
                &program.launch, grid.ptr, 0, &sink)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
      } else if (!hk_g17p_append_indirect_launch(cmd, cs, grid, local_size, 0,
                                                 &program, &sink)) {
         return;
      }

      cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
      /* The indirect pair ends in the deferred launch's own weak ordering
       * barrier (agx3_g17p_native_indirect_compute_dispatch_append passes
       * flags 0).  Record it exactly as the direct path does, so a following
       * hk_cdm_cache_flush() strengthens that record in place instead of
       * appending a second barrier after it: two adjacent barriers with no
       * launch between them is a shape Apple's CDM emitter never produces and
       * the G17P stream oracle rejects. */
      cs->weak_barrier_end = cs->current;
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;
      /* The direct path below ends an AGX_BARRIER_ALL launch in the strong
       * flush its consumer relies on. Give the indirect launch the same:
       * strengthen its weak tail in place. */
      if (barrier & AGX_BARRIER_ALL)
         hk_cdm_cache_flush(dev, cs);
      if (unlikely(hk_cmd_buffer_device(cmd)->frame_anatomy))
         hk_frame_anatomy_note_precomp(cs, idx, grid);
      cs->stats.cmds++;
      return;
   }

   const struct agx3_compute_direct_grid direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {grid.count[0], grid.count[1], grid.count[2]},
      .local_size = {prog->b.workgroup.x, prog->b.workgroup.y,
                     prog->b.workgroup.z},
      .dimensions = grid.count[2] != 1 || prog->b.workgroup.z != 1
                       ? 3
                    : grid.count[1] != 1 || prog->b.workgroup.y != 1 ? 2 : 1,
   };

   hk_agx3_prepare_cdm_dispatch_ex(cmd, cs, true,
                                   !cmd->state.xfer_global_store_recording);
   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cs->current,
      .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
   };
   /* Internal helpers communicate through memory with their consumer. Match
    * the AGX2 flush-after-launch contract when the caller requests the common
    * all-memory barrier; HAL200 encodes Apple's witnessed strong value 5 in
    * the four-byte tail of this dispatch. */
   const uint8_t barrier_flags = (barrier & AGX_BARRIER_ALL) ? 0x5 : 0;
   const bool overlap =
      (barrier & AGX_BARRIER_OVERLAP) && barrier_flags == 0 &&
      agx_chip_elide_app_dispatch_barrier(dev->dev.chip);
   if (overlap && cs->overlap_precomp_end &&
       cs->current == cs->overlap_precomp_end &&
       cs->current == cs->weak_barrier_end) {
      cs->current = (uint32_t *)((uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE);
      sink.data = (uint8_t *)cs->current;
      sink.capacity += AGX3_CDM_BARRIER_SIZE;
   }
   if (!hk_agx3_g17p_native_compute_dispatch_append_with_barrier(
          &program.launch, &direct, barrier_flags,
             agx_dev_g15_spill_launch(&dev->dev), &sink)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
   if (barrier_flags == 0x5) {
      hk_cdm_note_g17p_inline_strong_tail(cmd, cs);
   } else {
      cs->weak_barrier_end = cs->current;
   }
   cs->app_dispatch_end = NULL;
   cs->overlap_precomp_end = overlap ? cs->current : NULL;
   if (unlikely(hk_cmd_buffer_device(cmd)->frame_anatomy))
      hk_frame_anatomy_note_precomp(cs, idx, grid);
   cs->stats.cmds++;
}


void
hk_m5_compute_resources(struct hk_cs *cs, uint32_t scratch_B,
                        uint32_t secondary_B, uint32_t shared_B, uint32_t threads)
{
   cs->m5_max_workgroup_threads = MAX2(cs->m5_max_workgroup_threads, threads);
   const struct drm_asahi_compute_program profile = {
      .primary_bytes = scratch_B, .secondary_bytes = secondary_B,
      .threadgroup_bytes = shared_B, .threads = threads,
   };
   /* The kernel folds every listed program into the submission's demand with
    * a per-field maximum, so the list is a set: identical profiles add
    * nothing. Deduplicate against the whole list, not just the last entry;
    * long streams that alternate a few dispatch shapes (software tessellation
    * prepasses, acceleration-structure builds) otherwise overflow the 16-bit
    * command size and lose the device. */
   util_dynarray_foreach(&cs->compute_resources,
                         struct drm_asahi_compute_program, entry) {
      if (!memcmp(entry, &profile, sizeof(profile)))
         return;
   }
   util_dynarray_append(&cs->compute_resources, profile);
}

void
hk_dispatch_precomp_m5(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                         enum agx_barrier barrier, enum libagx_program idx,
                         const void *data, size_t data_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!agx_chip_g17_m5(dev->dev.chip) ||
       (unsigned)idx >= LIBAGX_NUM_PROGRAMS) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   struct agx_precompiled_shader *prog = agx_get_precompiled(&dev->bg_eot, idx);
   if (!prog || !prog->bo || !prog->info.main_size || !prog->info.nr_gprs ||
       prog->info.nr_preamble_gprs ||
       (prog->info.agx3_tps_size && !(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES)) ||
       prog->info.local_size >
          dev->vk.physical->properties.maxComputeSharedMemorySize || !prog->info.agx3_staging_known ||
       (prog->info.rodata.size_16 && !prog->rodata_offset) ||
       !data || !data_size || prog->entry_offset > UINT64_MAX - prog->ptr ||
       !prog->b.workgroup.x || !prog->b.workgroup.y || !prog->b.workgroup.z ||
       (uint64_t)prog->b.workgroup.x * prog->b.workgroup.y *
          prog->b.workgroup.z > dev->vk.physical->properties.maxComputeWorkGroupInvocations) {
      mesa_loge("M5 precompiled helper %u: unsupported resources or grid", idx);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (!agx_is_indirect(grid) &&
       (!grid.count[0] || !grid.count[1] || !grid.count[2]))
      return;

   size_t uniform_data_size;
   uint32_t uploaded_size;
   uint16_t uniform_size_halfs;
   if (!hk_g17p_precompiled_uniform_data_size(prog, data_size,
                                               &uniform_data_size) ||
       !hk_agx3_g17p_precompiled_data_layout(
          uniform_data_size, &uploaded_size, &uniform_size_halfs)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   struct hk_cs **target = (barrier & AGX_POSTGFX) ? &cmd->current_cs.post_gfx
                         : (barrier & AGX_PREGFX) ? &cmd->current_cs.pre_gfx
                                                 : &cmd->current_cs.cs;
   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(cmd, target, true);
   if (!cs)
      return;
   cs = hk_cmd_buffer_m5_window_cs(cmd, target, cs, false,
                                   prog->b.workgroup.x * prog->b.workgroup.y *
                                      prog->b.workgroup.z);
   if (!cs)
      return;
   if (unlikely(cs->pending_indirect.size))
      hk_flush_pending_indirect(cmd, cs);
   if (!(barrier & (AGX_PREGFX | AGX_POSTGFX)))
      cs->render_pack_compute_internal = true;

   struct agx_ptr uploaded = hk_pool_alloc(cmd, uploaded_size, 4);
   if (!uploaded.cpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   memcpy(uploaded.cpu, data, data_size);
   memset((uint8_t *)uploaded.cpu + data_size, 0, uploaded_size - data_size);
   if (prog->info.printf_uniform) {
      const size_t offset =
         (prog->info.printf_uniform - AGX_ABI_AGX3_PRECOMP_ARG_HALFS) * 2;
      memcpy((uint8_t *)uploaded.cpu + offset, &dev->dev.printf_buffer_address,
             sizeof(uint64_t));
   }
   struct agx3_ioto_uniform_range ranges[2] = {{
      .start_halfs = AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
      .size_halfs = uniform_size_halfs, .address = uploaded.gpu,
   }};
   unsigned range_count = 1;
   if (prog->info.rodata.size_16) {
      ranges[range_count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = prog->info.rodata.base_uniform,
         .size_halfs = prog->info.rodata.size_16,
         .address = prog->ptr + prog->rodata_offset,
      };
   }
   size_t capacity;
   if (!agx3_g17g_graphics_program_bound(dev->dev.chip, ranges, range_count,
                                         &capacity)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   struct hk_ioto_reservation reservation;
   if (!hk_cmd_reserve_ioto_program(cmd, capacity, "M5 precompiled", &reservation))
      return;
   const uint64_t shader_va = prog->ptr + prog->entry_offset;
   struct agx3_g17p_graphics_program_desc desc = {
      .program_va = reservation.va, .shader_va = shader_va,
      .uniform_ranges = ranges, .uniform_range_count = range_count,
      .shader_binary_size = prog->info.main_size,
      .scratch_size = prog->info.agx3_tps_size,
      .nr_gprs = prog->info.nr_gprs,
      .compiler_d_valid = prog->info.agx3_staging_known,
      .compiler_d = (uint32_t)prog->info.agx3_staging_halfs * 2,
      .threadgroup_memory_size_B = prog->info.local_size
         ? MAX2(256u, ALIGN_POT(prog->info.local_size, 64u)) : 0,
   };
   struct agx3_g17p_graphics_program program;
   struct agx3_g17p_native_compute_program_desc launch_desc = {
      .program_va = reservation.va, .shader_va = shader_va,
   };
   struct agx3_compute_program launch;
   if (!hk_m5_compute_program_generate(dev, &desc, &program) ||
       !agx3_cdm_direct_template_sources_compute(
          false, false, false, &launch_desc.launch_sources) ||
       !hk_m5_compute_launch_bind(dev, &launch_desc, &launch)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   memcpy(reservation.map, program.bytes, program.length);
   if (!hk_cmd_publish_ioto_program(cmd, &reservation, program.length))
      return;
   hk_cmd_buffer_retain_bo(cmd, prog->bo);
   hk_agx3_prepare_cdm_dispatch_ex(cmd, cs, true,
                                   !cmd->state.xfer_global_store_recording);
   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cs->current,
      .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
   };
   const uint8_t flags = (barrier & AGX_BARRIER_ALL) ? 5 : 0;
   const uint32_t local[] = {
      prog->b.workgroup.x, prog->b.workgroup.y, prog->b.workgroup.z,
   };
   const struct agx3_compute_direct_grid direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {grid.count[0], grid.count[1], grid.count[2]},
      .local_size = {local[0], local[1], local[2]},
      .dimensions = grid.count[2] != 1 || local[2] != 1 ? 3
                  : grid.count[1] != 1 || local[1] != 1 ? 2 : 1,
   };
   const bool overlap =
      !agx_is_indirect(grid) && (barrier & AGX_BARRIER_OVERLAP) && flags == 0 &&
      agx_chip_elide_app_dispatch_barrier(dev->dev.chip);
   if (overlap && cs->overlap_precomp_end &&
       cs->current == cs->overlap_precomp_end &&
       cs->current == cs->weak_barrier_end) {
      cs->current = (uint32_t *)((uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE);
      sink.data = (uint8_t *)cs->current;
      sink.capacity += AGX3_CDM_BARRIER_SIZE;
   }
   const bool appended = agx_is_indirect(grid)
      ? agx3_m5_native_indirect_dispatch_append(
           &launch, grid.ptr,
           grid.mode == AGX_CDM_MODE_INDIRECT_GLOBAL ? local : NULL, flags, &sink)
      : agx3_m5_native_compute_dispatch_append(&launch, &direct, flags, &sink);
   if (!appended) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
   if (flags == 5) {
      /* M5's strong launch tail has memory scope. */
      cs->strong_flush_end = cs->current;
      cs->memory_flush_end = cs->current;
      cs->weak_barrier_end = NULL;
      cs->pending_ssbo_barrier_end = NULL;
      cs->pending_ssbo_image_flush = false;
      cs->has_unflushed_xfer_write = false;
      cs->pending_xfer_visibility_flush = false;
      cs->pending_xfer_requires_global_store = false;
      if (cs == cmd->current_cs.cs) {
         cmd->state.cs.cdm_stream_has_images = false;
         cmd->state.cs.cdm_stream_has_as_build = false;
      }
   } else {
      cs->weak_barrier_end = cs->current;
   }
   cs->app_dispatch_end = NULL;
   cs->overlap_precomp_end = overlap ? cs->current : NULL;
   hk_m5_compute_resources(cs, desc.scratch_size, 0, desc.threadgroup_memory_size_B,
                           local[0] * local[1] * local[2]);
   if (unlikely(dev->frame_anatomy))
      hk_frame_anatomy_note_precomp(cs, idx, grid);
   cs->stats.cmds++;
}

bool
hk_dispatch_preamble_cs(struct hk_cmd_buffer *cmd,
                        struct hk_shader *preamble_cs, uint64_t root_ptr,
                        uint64_t out_ptr)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_linked_shader *linked = preamble_cs ? preamble_cs->only_linked : NULL;
   if (!agx_chip_agx3_path(dev->dev.chip) ||
       !preamble_cs || !linked || !linked->b.bo || !linked->b.bo->va ||
       !linked->b.size || !linked->b.nr_gprs || !preamble_cs->b.info.agx3_staging_known ||
       preamble_cs->b.info.has_preamble ||
       (preamble_cs->b.info.rodata.size_16 &&
        (!preamble_cs->bo || !preamble_cs->bo->va)))
      return false;

   const uint32_t scratch_size =
      MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size);
   if (agx_chip_g17_m5(dev->dev.chip) && scratch_size &&
       !(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES))
      return false;
   if (agx_chip_is_agx3d(dev->dev.chip) && scratch_size &&
       !agx_g18_compute_resources(&dev->dev))
      return false;

   const uint32_t local_B = preamble_cs->b.info.local_size
      ? MAX2(256u, ALIGN_POT(preamble_cs->b.info.local_size, 64u))
      : 0;
   if (local_B > dev->vk.physical->properties.maxComputeSharedMemorySize ||
       (agx_chip_is_agx3d(dev->dev.chip) && local_B > 32768u))
      return false;

   struct agx_ptr uploaded = hk_pool_alloc(cmd, 2 * sizeof(uint64_t), 8);
   if (!uploaded.cpu)
      return false;
   const uint64_t args[2] = {root_ptr, out_ptr};
   memcpy(uploaded.cpu, args, sizeof(args));

   struct agx3_ioto_uniform_range ranges[2] = {{
      .start_halfs = AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
      .size_halfs = 8,
      .address = uploaded.gpu,
   }};
   unsigned range_count = 1;
   if (preamble_cs->b.info.rodata.size_16) {
      const struct agx_rodata *rodata = &preamble_cs->b.info.rodata;
      if (!hk_agx3_g17p_rodata_range(rodata->base_uniform, rodata->size_16,
                                     hk_shader_code_va(preamble_cs),
                                     rodata->offset,
                                     preamble_cs->b.info.binary_size,
                                     &ranges[range_count++]))
         return false;
   }

   struct agx3_cdm_direct_template_sources launch_sources;
   if (!agx3_cdm_direct_template_sources_compute(false, false, false,
                                                  &launch_sources))
      return false;

   const uint64_t shader_va = linked->b.bo->va->addr + linked->b.entry_offset;
   const struct agx3_compute_direct_grid direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {1, 1, 1},
      .local_size = {1, 1, 1},
      .dimensions = 1,
   };

   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
   if (!cs)
      return false;

   if (agx_chip_native_agx3(dev->dev.chip)) {
      const struct agx3_g17p_compute_program_desc desc = {
         .shader_va = shader_va,
         .uniform_ranges = ranges,
         .uniform_range_count = range_count,
         .shader_binary_size = linked->b.size,
         .scratch_size = scratch_size,
         .nr_gprs = linked->b.nr_gprs,
         .compiler_d_valid = true,
         .compiler_d = (uint32_t)preamble_cs->b.info.agx3_staging_halfs * 2,
         .threadgroup_memory_size_B = local_B,
         .launch_sources = launch_sources,
         .ldshdr_f1 = AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
      };
      uint64_t program_va;
      struct hk_g17p_compute_program_ref program;
      if (!hk_g17p_build_compute_program_raw(
             cmd, &linked->g17p_compute_templates, &desc, &program_va,
             &program))
         return false;

      hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
      if (preamble_cs->b.info.rodata.size_16)
         hk_cmd_buffer_retain_bo(cmd, preamble_cs->bo);

      hk_ensure_cs_has_space(cmd, cs, 0x2000);
      struct agx3_compute_dispatch_sink sink = {
         .data = (uint8_t *)cs->current,
         .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
      };
      if (!hk_agx3_g17p_native_compute_dispatch_append_with_barrier(
             &program.launch, &direct, 0,
             agx_dev_g15_spill_launch(&dev->dev), &sink))
         return false;

      cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
      /* Later CDM helpers can copy the address of the output into vertex
       * programs, but only VDM reads the values. Share their final flush,
       * or upgrade the stream's tail when no helper has flushed it. */
      cs->weak_barrier_end = cs->current;
      if (dev->gen1_native_rq && hk_gen1_rq_resources(&dev->dev))
         hk_m5_compute_resources(cs, scratch_size, 0, local_B, 1);
      cs->pre_gfx_writes_preamble = true;
      cs->stats.cmds++;
      return true;
   }

   if (agx_chip_is_agx3d(dev->dev.chip)) {
      if (linked->b.size > AGX_USC_WINDOW_SIZE - (shader_va - dev->dev.shader_base))
         return false;

      struct agx3_g17p_graphics_program program;
      struct hk_ioto_reservation reservation;
      if (!hk_cmd_reserve_ioto_program(cmd, sizeof(program.bytes),
                                       "G18G hoisted preamble", &reservation))
         return false;
      if (reservation.va & 63u)
         return false;

      struct agx3_g17p_graphics_program_desc desc = {
         .program_va = reservation.va,
         .shader_va = shader_va,
         .uniform_ranges = ranges,
         .uniform_range_count = range_count,
         .shader_binary_size = linked->b.size,
         .scratch_size = scratch_size,
         .nr_gprs = linked->b.nr_gprs,
         .compiler_d_valid = true,
         .compiler_d = (uint32_t)preamble_cs->b.info.agx3_staging_halfs * 2u,
         .threadgroup_memory_size_B = local_B,
      };
      hk_m5_compute_program_desc_set_device(dev, &desc);

      struct agx3_g17p_native_compute_program_desc launch_desc = {
         .chip = AGX_CHIP_G17G,
         .program_va = reservation.va,
         .shader_va = shader_va,
         .launch_sources = launch_sources,
      };
      struct agx3_compute_program launch;
      if (!agx3_g18g_compute_program_generate(&desc, &program) ||
          !agx3_g17g_native_compute_program_bind(&launch_desc, &launch))
         return false;

      struct util_dynarray code;
      util_dynarray_init(&code, NULL);
      void *dst = util_dynarray_grow_bytes(&code, 1, program.length);
      if (!dst) {
         util_dynarray_fini(&code);
         return false;
      }
      memcpy(dst, program.bytes, program.length);
      const struct agx3_transcode_ioto ioto = {
         .api_program = true,
         .shader_gprs = linked->b.nr_gprs,
      };
      const char *why = NULL;
      unsigned at = 0;
      const bool ok =
         agx3_transcode_agx3d_ioto(&code, 0, &ioto, &why, &at) &&
         code.size > 0 && code.size <= sizeof(program.bytes) &&
         agx_va_in_usc_window(&dev->dev, reservation.va + code.size - 1);
      if (!ok) {
         util_dynarray_fini(&code);
         return false;
      }
      memcpy(reservation.map, code.data, code.size);
      const size_t published_len = code.size;
      util_dynarray_fini(&code);
      if (!hk_cmd_publish_ioto_program(cmd, &reservation, published_len))
         return false;

      hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
      if (preamble_cs->b.info.rodata.size_16)
         hk_cmd_buffer_retain_bo(cmd, preamble_cs->bo);

      launch.launch_template.word0 &= UINT32_C(0xfff1ffff);
      if (preamble_cs->b.info.local_size)
         launch.launch_template.word0 |= UINT32_C(1) << 23;

      hk_ensure_cs_has_space(cmd, cs, 0x2000);
      struct agx3_compute_dispatch_sink sink = {
         .data = (uint8_t *)cs->current,
         .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
      };
      const bool flush_mem =
         hk_cdm_visible_completion(dev) || hk_cmd_alias_scope(cmd);
      if (!agx3_g17g_native_compute_dispatch_append_ex(&launch, &direct, 5,
                                                       flush_mem, &sink))
         return false;

      uint8_t *after_launch = (uint8_t *)cs->current + sink.length;
      if (cs->stats.cmds + 1 >= HK_G18_BATCH_LAUNCHES) {
         uint8_t terminate[AGX3_CDM_STREAM_TERMINATE_SIZE];
         if (!agx3_cdm_stream_terminate_pack(dev->dev.chip, terminate) ||
             sink.capacity - sink.length < sizeof(terminate))
            return false;
         memcpy(sink.data + sink.length, terminate, sizeof(terminate));
         sink.length += sizeof(terminate);
         cs->g18_dispatch_sealed = true;
      }

      cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
      cs->strong_flush_end = after_launch;
      cs->memory_flush_end = flush_mem ? after_launch : NULL;
      cs->weak_barrier_end = NULL;
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;
      cs->pre_gfx_writes_preamble = true;
      const struct drm_asahi_g18_compute_resources launch_res = {
         .version = 2,
         .flags = 1u,
         .registers_16 = linked->b.nr_gprs,
         .scratch_bytes =
            MAX2(preamble_cs->b.info.scratch_size, linked->b.scratch_size),
         .spectpr_scratch_bytes =
            MAX2(preamble_cs->b.info.agx3_spectpr_scratch_size,
                 linked->b.agx3_spectpr_scratch_size),
         .staging_16 = preamble_cs->b.info.agx3_staging_halfs,
         .local_bytes = preamble_cs->b.info.local_size,
         .imageblock_stride = preamble_cs->b.info.imageblock_stride,
         .local_size = {1u, 1u, 1u},
      };
      hk_g18_merge_compute_resources(&cs->g18_compute_resources, &launch_res);
      cs->stats.cmds++;
      return true;
   }

   size_t capacity;
   if (!agx3_g17g_graphics_program_bound(dev->dev.chip, ranges, range_count,
                                         &capacity))
      return false;
   struct hk_ioto_reservation reservation;
   if (!hk_cmd_reserve_ioto_program(cmd, capacity, "M5 hoisted preamble",
                                    &reservation))
      return false;

   struct agx3_g17p_graphics_program_desc desc = {
      .program_va = reservation.va,
      .shader_va = shader_va,
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
      .shader_binary_size = linked->b.size,
      .scratch_size = scratch_size,
      .nr_gprs = linked->b.nr_gprs,
      .compiler_d_valid = true,
      .compiler_d = (uint32_t)preamble_cs->b.info.agx3_staging_halfs * 2,
      .threadgroup_memory_size_B = local_B,
   };
   struct agx3_g17p_graphics_program program;
   struct agx3_g17p_native_compute_program_desc launch_desc = {
      .program_va = reservation.va,
      .shader_va = shader_va,
      .launch_sources = launch_sources,
   };
   struct agx3_compute_program launch;
   if (!hk_m5_compute_program_generate(dev, &desc, &program) ||
       !hk_m5_compute_launch_bind(dev, &launch_desc, &launch))
      return false;

   memcpy(reservation.map, program.bytes, program.length);
   if (!hk_cmd_publish_ioto_program(cmd, &reservation, program.length))
      return false;

   hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
   if (preamble_cs->b.info.rodata.size_16)
      hk_cmd_buffer_retain_bo(cmd, preamble_cs->bo);

   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cs->current,
      .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
   };
   if (!agx3_m5_native_compute_dispatch_append(&launch, &direct, 5, &sink))
      return false;

   cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
   cs->strong_flush_end = cs->current;
   cs->memory_flush_end = cs->current;
   cs->weak_barrier_end = NULL;
   hk_m5_compute_resources(cs, desc.scratch_size, 0,
                           desc.threadgroup_memory_size_B, 1);
   cs->stats.cmds++;
   return true;
}


__attribute__((hot)) void
hk_dispatch_m5_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                      struct hk_shader *s, struct agx_grid grid,
                      struct agx_workgroup local_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_linked_shader *linked = s ? s->only_linked : NULL;
   if (s && !linked && s->info.stage == MESA_SHADER_VERTEX)
      linked = cmd->state.gfx.linked[MESA_SHADER_VERTEX];
   if (!agx_chip_g17_m5(dev->dev.chip) || cs->type != HK_CS_CDM ||
       /* Static TPS addresses are 15-bit halfword offsets. */
       !hk_g17p_compute_shader_supported(&dev->dev, s, linked, 1u << 16) ||
       ((s->b.info.scratch_size || linked->b.scratch_size) &&
        !hk_compute_launch_takes_scratch(&dev->dev)) ||
       (s->b.info.uses_ray_traversal && !dev->m5_rt.enabled) ||
       s->info.agx3_txf_texture_valid ||
       s->info.agx3_storage_image_valid || s->info.agx3_sampled_storage_valid ||
       s->info.agx3_indexed_storage_valid ||
       !local_size.x || !local_size.y || !local_size.z ||
       (uint64_t)local_size.x * local_size.y * local_size.z >
          dev->vk.physical->properties.maxComputeWorkGroupInvocations)
      goto refused;
   if (!agx_is_indirect(grid) &&
       (!grid.count[0] || !grid.count[1] || !grid.count[2]))
      return;

   if (s->b.info.uses_matrix16) {
      if (!(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_MATRIX))
         goto refused;
      cs->m5_matrix_ops = true;
   }
   const bool internal = s->info.stage != MESA_SHADER_COMPUTE;
   if (internal && s->info.stage != MESA_SHADER_VERTEX && s->data_size)
      goto refused;
   if (!internal) {
      const uint64_t constant_data =
         hk_cmd_upload_constants(cmd, s, MESA_SHADER_COMPUTE);
      if (s->data_size && !constant_data)
         return;
      if (cmd->state.cs.descriptors.root.cs.constant_data_addr != constant_data) {
         cmd->state.cs.descriptors.root.cs.constant_data_addr = constant_data;
         hk_root_mark_dirty(&cmd->state.cs.descriptors);
      }
   }
   const uint64_t root = internal ? cmd->state.gfx.root :
      hk_cmd_buffer_upload_compute_root(cmd, s);
   if (!root)
      return;
   const uint64_t texture_pointers = s->info.agx3_indexed_sampler_valid
      ? dev->rodata.indexed_heap_pointers : 0;
   if (s->info.agx3_indexed_sampler_valid && !texture_pointers)
      goto refused;
   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t count = 0;
   const bool collected = internal
      ? hk_g17p_internal_graphics_uniform_ranges(cmd, s, linked, root, texture_pointers, ranges, &count)
      : hk_g17p_compute_uniform_ranges(dev->dev.chip, cmd, s, root, texture_pointers, ranges, &count, NULL);
   if (!collected)
      goto refused;
   if (!internal && s->b.info.agx3_uniform_dma_count &&
       !hk_m5_compute_uniform_dma_ranges(cmd, s, root, ranges,
                                         ARRAY_SIZE(ranges), &count))
      goto refused;
   if (s->b.info.uses_ray_traversal && dev->m5_rt.enabled) {
      if (!dev->m5_rt.as_table_uniform || count >= ARRAY_SIZE(ranges))
         goto refused;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = HK_M5_RT_UNIFORM_BASE,
         .size_halfs = HK_M5_RT_UNIFORM_HALFS,
         .address = dev->m5_rt.as_table_uniform->va->addr,
      };
      hk_cmd_buffer_retain_bo(cmd, dev->m5_rt.as_table_uniform);
   }
   size_t capacity;
   if (!agx3_g17g_graphics_program_bound(dev->dev.chip, ranges, count, &capacity))
      goto refused;
   if (s->b.info.has_preamble)
      capacity = AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE;
   struct hk_ioto_reservation reservation;
   if (!hk_cmd_reserve_ioto_program(cmd, capacity, "M5 compute", &reservation))
      return;
   const uint64_t shader_va = linked->b.bo->va->addr + linked->b.entry_offset;
   struct agx3_g17p_graphics_program_desc desc = {
      .program_va = reservation.va, .shader_va = shader_va,
      .uniform_ranges = ranges, .uniform_range_count = count,
      .shader_binary_size = linked->b.size,
      .nr_gprs = MAX2(linked->b.nr_gprs, s->b.info.nr_preamble_gprs),
      /* The constant program's TPS frame is the launch's thread-invariant
       * spill buffer (below), not the main program's per-thread frame. */
      .scratch_size = MAX3(s->b.info.scratch_size, linked->b.scratch_size,
                           linked->b.agx3_spectpr_scratch_size),
      .compiler_d_valid = s->b.info.agx3_staging_known,
      .compiler_d = MAX2((uint32_t)s->b.info.agx3_staging_halfs * 2,
                         (uint32_t)s->b.info.agx3_preamble_staging_halfs * 2),
      .threadgroup_memory_size_B = s->b.info.local_size
         ? MAX2(256u, ALIGN_POT(s->b.info.local_size, 64u)) : 0,
   };
   if (s->b.info.has_preamble) {
      if (internal || !s->bo || !s->bo->va ||
          !hk_agx3_g17p_constant_program_from_binary(
             s->code_ptr, s->code_size, s->b.info.preamble_offset,
             s->b.info.preamble_size, hk_shader_code_va(s),
             s->b.info.binary_size, &desc.constant_program))
         goto refused;
      desc.constant_program.force_external = true;
      desc.constant_program.absolute_branch = true;
      desc.constant_program.request_prelude = s->b.info.agx3_preamble_uniform_inputs;
      if (s->b.info.agx3_preamble_tps_inputs)
         desc.cprog_inputs = &s->b.info.agx3_preamble_inputs;
   }
   hk_m5_compute_program_desc_set_device(dev, &desc);
   struct agx3_g17p_graphics_program program;
   const struct hk_m5_compute_loader *loader =
      hk_m5_loader_get(dev, linked, &desc);
   struct agx3_g17p_native_compute_program_desc launch_desc = {
      .program_va = reservation.va, .shader_va = shader_va,
   };
   struct agx3_compute_program launch;
   if (loader) {
      program.length = loader->length;
      memcpy(program.bytes, loader->bytes, loader->length);
      hk_g17p_patch_plan_apply(&loader->plan, ranges, program.bytes);
      if (dev->dev.debug & AGX_DBG_VERIFY) {
         struct agx3_g17p_graphics_program fresh;
         if (!hk_m5_compute_program_generate(dev, &desc, &fresh) ||
             fresh.length != program.length ||
             memcmp(fresh.bytes, program.bytes, program.length)) {
            mesa_loge("M5 cached compute launch differs from fresh composition");
            goto refused;
         }
      }
   } else if (!hk_m5_compute_program_generate(dev, &desc, &program)) {
      goto refused;
   }
   if (!agx3_cdm_direct_template_sources_compute(s->b.info.uses_resource_info_query,
                                                 s->b.info.uses_ray_traversal,
                                                 s->b.info.ray_traversal_depth_nonzero,
                                                 &launch_desc.launch_sources))
      goto refused;
   /* A constant program's TPS frame is the launch's thread-invariant spill
    * buffer (word 1 bits 3..20): the loader publishes the CProg's inputs to
    * TPS from half 8 and the CProg's RLDs read them back from that frame.
    * With a zero-sized frame the RLDs never write their destinations. Native
    * M5 launches of TPS-importing CProgs size it as the 16-byte-aligned input
    * frame (32 B for 4 and 8 input halves, 48 B for 16 halves), which is
    * agx3_cprog_inputs::storage_bytes; the CProg's own TPS spills share the
    * frame, so cover preamble_scratch_size too. */
   if (s->b.info.has_preamble) {
      const unsigned cprog_frame =
         ALIGN_POT(MAX2((unsigned)s->b.info.agx3_preamble_inputs.storage_bytes,
                        s->b.info.preamble_scratch_size), 16);
      launch_desc.launch_sources.ti_spill_bytes =
         MAX2(launch_desc.launch_sources.ti_spill_bytes, cprog_frame);
   }
   if (!hk_m5_compute_launch_bind(dev, &launch_desc, &launch))
      goto refused;
   memcpy(reservation.map, program.bytes, program.length);
   if (!hk_cmd_publish_ioto_program(cmd, &reservation, program.length))
      return;
   hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
   if (s->b.info.rodata.size_16 || s->b.info.has_preamble)
      hk_cmd_buffer_retain_bo(cmd, s->bo);

   if (!cmd->m5_rt_capture) {
      const bool needs_flush =
         agx_is_indirect(grid) || internal ||
         hk_agx3_shader_needs_ssbo_flush_for_cdm(cmd, s, linked);
      const bool writes_images =
         internal || hk_agx3_shader_writes_images_for_cdm(cmd, s);
      hk_agx3_prepare_cdm_dispatch_ex(cmd, cs, needs_flush, writes_images);
   }
   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cs->current,
      .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
   };
   const struct agx3_compute_direct_grid direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {grid.count[0], grid.count[1], grid.count[2]},
      .local_size = {local_size.x, local_size.y, local_size.z},
      .dimensions = grid.count[2] != 1 || local_size.z != 1 ? 3
                  : grid.count[1] != 1 || local_size.y != 1 ? 2 : 1,
   };
   const uint32_t local[3] = {local_size.x, local_size.y, local_size.z};
   if (cmd->m5_rt_capture) {
      /* Single-kick vkCmdTraceRays* (hk_cmd_trace_rays.c): produce this
       * kernel's direct launch plus its trailing barrier as a template the
       * select kernel copies into the stream slot, instead of appending it
       * here. Template it as a multi-dimensional grid so word 0 keeps the
       * 2D/3D bits; the select kernel clears them for a 1D launch exactly
       * as agx3_g17p_native_compute_launch_pack does, and writes the sizes. */
      const struct agx3_compute_direct_grid tmpl = {
         .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
         .size = {local[0], 2 * local[1], 2 * local[2]},
         .local_size = {local[0], local[1], local[2]},
         .dimensions = 3,
      };
      struct agx3_compute_dispatch_sink capture = {
         .data = cmd->m5_rt_capture,
         .capacity = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE,
      };
      if (!agx3_m5_native_compute_dispatch_append(&launch, &tmpl, 0, &capture) ||
          capture.length != AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE)
         goto refused;
      if (unlikely(!internal && !cmd->in_meta && cmd->state.cs.shader &&
                   cmd->state.cs.shader->late_desc_lazy_twin &&
                   (cmd->state.cs.shader->border_source ||
                    cmd->state.cs.shader->minmax_source ||
                    cmd->state.cs.shader->min_lod_source ||
                    cmd->state.cs.shader->lod_bias_source ||
                    cmd->state.cs.shader->long_texel_source) &&
                   s == hk_only_variant(cmd->state.cs.shader))) {
         struct hk_api_shader *api = cmd->state.cs.shader;
         struct hk_lazy_twin_site site = {
            .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT,
            .ref = api->lazy_twin_ref,
            .cs = cs,
            .record = capture.data,
            .needs_border = api->border_source != NULL,
            .needs_minmax = api->minmax_source != NULL,
            .lod_bias_trigger_mask = api->lod_bias_source ? api->lod_bias_trigger_mask : 0,
            .needs_long_texel = api->long_texel_source != NULL,
            .min_lod_unemulated_mask =
               api->min_lod_source
                  ? (api->min_lod_candidate_mask & ~api->min_lod_emulated_mask)
                  : 0,
            .root_gpu = root,
            .root_cpu = cmd->state.cs.descriptors.uploaded_root.cpu,
            .root_size = cmd->state.cs.descriptors.uploaded_root_size,
            .comp = {
               .texture_pointers = texture_pointers,
               .global_size = {tmpl.size[0], tmpl.size[1], tmpl.size[2]},
               .local_size = {local[0], local[1], local[2]},
            },
         };
         hk_cmd_lazy_twin_site_init_minmax(
            cmd, &site, &cmd->state.cs.descriptors, api->minmax_set_mask);
         hk_cmd_buffer_note_lazy_twin_site(cmd, &site);
      }
      cmd->m5_rt_captured = true;
      hk_m5_compute_resources(cs, desc.scratch_size, 0,
                              desc.threadgroup_memory_size_B,
                              local[0] * local[1] * local[2]);
      cs->m5_native_rq |= s->b.info.uses_ray_traversal;
      cs->stats.cmds++;
      return;
   }
   /* Two application dispatches in a row need no barrier between them: drop
    * the previous one's weak tail, which nothing else has followed or
    * strengthened, and let this launch's own tail end the stream instead.
    * The two then run side by side; a barrier recorded after them waits for
    * both. M5 indirect dispatches are single hardware records with the same
    * weak tail and obey the same Vulkan barrier rules, so they can overlap
    * with adjacent application dispatches too. A kernel with a large per-thread
    * scratch frame keeps its barrier: it runs slower the more of its threads are
    * in flight, so it stays alone (and ray-tracing pipelines with continuation
    * or large scratch stay isolated through that cap or a global stack).
    * Ray-query and low-scratch
    * ray-tracing pipeline dispatches overlap too: enter_query gives each
    * warp a clique of its own, whose query descriptor and s3/s6/s10 headers
    * the warp writes before it launches traversal, and the per-USC
    * traversal context every workgroup writes holds only the device's one
    * SCS layout (hk_m5_rt), so a workgroup of the next dispatch rewrites it
    * with the same bytes. An acceleration-structure build orders every launch
    * that depends on another with a pipeline barrier (which clears
    * app_dispatch_end and keeps the preceding ordering record in place), so
    * independent launches within one build phase run side by side as well.
    * Unlike G17P (which emits a grid-helper launch ahead of indirect dispatches
    * and batches a build's indirect launches like an application's, through
    * pending_indirect), M5 indirect launches are single hardware records whose
    * argument buffers are written before the preceding phase barrier,
    * consistent with M5 indirect application dispatches. Explicit API barriers
    * always force a full CDM barrier. */
   const bool is_trace_rays =
      cmd->state.cs.descriptors.root.cs.trace_rays_addr != 0;
   const bool overlap_trace_rays = is_trace_rays && !cs->rt_global_stack_bo;
   const bool overlap_meta =
      cmd->state.meta_overlap && !internal &&
      desc.scratch_size <= HK_M5_OVERLAP_MAX_SCRATCH_B &&
      agx_chip_elide_app_dispatch_barrier(dev->dev.chip);
   const bool app_dispatch =
      (!cmd->in_meta || cmd->state.as_build_recording ||
       cmd->state.meta_overlap) && !internal &&
      (cmd->state.meta_overlap || overlap_trace_rays || !is_trace_rays) &&
      desc.scratch_size <= HK_M5_OVERLAP_MAX_SCRATCH_B &&
      agx_chip_elide_app_dispatch_barrier(dev->dev.chip);
   const bool elide_prev =
      (app_dispatch && cs->app_dispatch_end &&
       cs->current == cs->app_dispatch_end) ||
      (overlap_meta && cs->overlap_precomp_end &&
       cs->current == cs->overlap_precomp_end);
   if (elide_prev && cs->current == cs->weak_barrier_end) {
      cs->current = (uint32_t *)((uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE);
      sink.data = (uint8_t *)cs->current;
      sink.capacity += AGX3_CDM_BARRIER_SIZE;
   }
   const bool appended = agx_is_indirect(grid)
      ? agx3_m5_native_indirect_dispatch_append(
           &launch, grid.ptr,
           grid.mode == AGX_CDM_MODE_INDIRECT_GLOBAL ? local : NULL, 0, &sink)
      : agx3_m5_native_compute_dispatch_append(&launch, &direct, 0, &sink);
   if (!appended)
      goto refused;
   if (unlikely(!internal && !cmd->in_meta && cmd->state.cs.shader &&
                cmd->state.cs.shader->late_desc_lazy_twin &&
                (cmd->state.cs.shader->border_source ||
                 cmd->state.cs.shader->minmax_source ||
                 cmd->state.cs.shader->min_lod_source ||
                 cmd->state.cs.shader->lod_bias_source ||
                 cmd->state.cs.shader->long_texel_source) &&
                s == hk_only_variant(cmd->state.cs.shader))) {
      struct hk_api_shader *api = cmd->state.cs.shader;
      struct hk_lazy_twin_site site = {
         .kind = agx_is_indirect(grid) ? HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT
                                       : HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT,
         .ref = api->lazy_twin_ref,
         .cs = cs,
         .record = sink.data,
         .needs_border = api->border_source != NULL,
         .needs_minmax = api->minmax_source != NULL,
         .lod_bias_trigger_mask = api->lod_bias_source ? api->lod_bias_trigger_mask : 0,
         .needs_long_texel = api->long_texel_source != NULL,
         .min_lod_unemulated_mask =
            api->min_lod_source ? (api->min_lod_candidate_mask & ~api->min_lod_emulated_mask) : 0,
         .root_gpu = root,
         .root_cpu = cmd->state.cs.descriptors.uploaded_root.cpu,
         .root_size = cmd->state.cs.descriptors.uploaded_root_size,
         .comp = {
            .texture_pointers = texture_pointers,
            .global_size = {grid.count[0], grid.count[1], grid.count[2]},
            .local_size = {
               cmd->state.cs.lazy_unsplit_local[0]
                  ? cmd->state.cs.lazy_unsplit_local[0]
                  : local_size.x,
               cmd->state.cs.lazy_unsplit_local[0]
                  ? cmd->state.cs.lazy_unsplit_local[1]
                  : local_size.y,
               cmd->state.cs.lazy_unsplit_local[0]
                  ? cmd->state.cs.lazy_unsplit_local[2]
                  : local_size.z,
            },
            .coalesced_local = cmd->state.cs.lazy_coalesced_local,
            .split_local = cmd->state.cs.lazy_split_local,
            .in_threads = cmd->state.cs.lazy_in_threads,
         },
      };
      hk_cmd_lazy_twin_site_init_minmax(cmd, &site, &cmd->state.cs.descriptors,
                                        api->minmax_set_mask);
      hk_cmd_buffer_note_lazy_twin_site(cmd, &site);
   }
   cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
   cs->weak_barrier_end = cs->current;
   cs->app_dispatch_end = app_dispatch ? cs->current : NULL;
   cs->overlap_precomp_end = overlap_meta ? cs->current : NULL;
   hk_m5_compute_resources(cs, desc.scratch_size, 0,
                           desc.threadgroup_memory_size_B,
                           local[0] * local[1] * local[2]);
   cs->m5_native_rq |= s->b.info.uses_ray_traversal;
   cs->stats.cmds++;
   return;
refused:
   mesa_loge_once("M5 compute launch exceeds the current resource profile");
   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
}

/* Per-thread cache of re-encoded G18G compute Ioto programs (same TLS pattern
 * as hk_g18_gfx_cache_get in hk_cmd_buffer.c so initial-exec TLS stays tiny). */
static tss_t hk_g18_cs_cache_key;
static once_flag hk_g18_cs_cache_once = ONCE_FLAG_INIT;
static bool hk_g18_cs_cache_key_valid;
static _Thread_local void *hk_g18_cs_cache_tls;
static uint64_t hk_g18_cs_cache_instance_seq;

static void
hk_g18_cs_cache_key_init(void)
{
   hk_g18_cs_cache_key_valid =
      tss_create(&hk_g18_cs_cache_key, free) == thrd_success;
}

struct g18_cs_cache_key {
   uint64_t shader_va;
   uint32_t shader_binary_size;
   uint32_t scratch_size;
   uint32_t compiler_d;
   uint32_t threadgroup_memory_size_B;
   uint32_t usc_clusters;
   uint16_t nr_gprs;
   uint8_t flags;
   uint8_t range_count;
   uint16_t start_halfs[AGX3D_IOTO_PATCH_MAX_RANGES];
   uint16_t size_halfs[AGX3D_IOTO_PATCH_MAX_RANGES];
   uint32_t hi[AGX3D_IOTO_PATCH_MAX_RANGES];
};

struct g18_cs_cache_entry {
   struct g18_cs_cache_key key;
   struct agx3d_ioto_range_patch patch;
   uint64_t gen;
   uint16_t len;
   uint8_t valid;
};

struct g18_cs_cache {
   uint64_t instance_id;
   uint64_t gen_counter;
   struct g18_cs_cache_entry entries[32];
   uint8_t bytes[32][4096];
   unsigned next;
   uint8_t last;
};

static ATTRIBUTE_NOINLINE void
hk_g18_cs_patch_uncached(void *dst, const uint8_t *src, uint16_t len,
                         const struct agx3d_ioto_range_patch *patch,
                         const uint64_t *addrs)
{
   uint8_t patched[4096];
   memcpy(patched, src, len);
   agx3d_ioto_apply_range_patch(patched, patch, addrs);
   memcpy(dst, patched, len);
}

static void *
hk_g18_cs_cache_get(size_t size)
{
   void *cache = hk_g18_cs_cache_tls;
   if (cache)
      return cache;
   call_once(&hk_g18_cs_cache_once, hk_g18_cs_cache_key_init);
   if (!hk_g18_cs_cache_key_valid)
      return NULL;
   cache = calloc(1, size);
   if (cache && tss_set(hk_g18_cs_cache_key, cache) != thrd_success) {
      free(cache);
      cache = NULL;
   }
   hk_g18_cs_cache_tls = cache;
   return cache;
}

bool
hk_fs2cs_build_uniform_ranges(struct hk_cmd_buffer *cmd,
                              const struct hk_root_descriptor_table *root_copy,
                              struct hk_shader *s, uint64_t root_gpu,
                              uint64_t texture_pointers,
                              struct agx3_ioto_uniform_range *ranges,
                              size_t max_ranges, size_t *count_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   size_t count = 0;

   /* Skip compute-bind-point DMA spans here while preserving dev->dev.chip
    * layout rules; graphics-bind-point DMA spans are appended once below via
    * hk_m5_compute_uniform_dma_ranges_for_bind_point(). */
   if (!hk_g17p_compute_uniform_ranges_ex(dev->dev.chip, cmd, s, root_gpu,
                                          texture_pointers, false, ranges,
                                          &count, NULL))
      return false;

   if (s->b.info.agx3_uniform_dma_count &&
       !hk_m5_compute_uniform_dma_ranges_for_bind_point(
          cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, root_copy, s, root_gpu, ranges,
          max_ranges, &count))
      return false;

   *count_out = count;
   return true;
}

bool
hk_fs2cs_dispatch_m5(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                     struct hk_shader *s,
                     const struct hk_root_descriptor_table *root_copy,
                     uint64_t root_gpu, uint32_t tiles_x, uint32_t tiles_y,
                     uint32_t wg_sz, void **record_out)
{
   if (record_out)
      *record_out = NULL;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_linked_shader *linked = s ? s->only_linked : NULL;
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);
   if (!agx_chip_hal300_path(dev->dev.chip) || !cs || !s || !linked ||
       !linked->b.bo || !linked->b.bo->va || !linked->b.size ||
       !linked->b.nr_gprs || !root_gpu || !tiles_x || !tiles_y ||
       (wg_sz != 8u && wg_sz != 16u) || (g18 && cs->g18_dispatch_sealed))
      return false;

   if (!hk_g17p_compute_shader_supported(&dev->dev, s, linked, 1u << 16) ||
       ((s->b.info.scratch_size || linked->b.scratch_size) &&
        !hk_compute_launch_takes_scratch(&dev->dev)) ||
       s->b.info.uses_ray_traversal || s->b.info.uses_matrix16 ||
       s->info.agx3_txf_texture_valid || s->info.agx3_storage_image_valid ||
       s->info.agx3_sampled_storage_valid || s->info.agx3_indexed_storage_valid)
      return false;

   const uint64_t texture_pointers =
      s->info.agx3_indexed_sampler_valid ? dev->rodata.indexed_heap_pointers : 0;
   if (s->info.agx3_indexed_sampler_valid && !texture_pointers)
      return false;

   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t count = 0;
   if (!hk_fs2cs_build_uniform_ranges(cmd, root_copy, s, root_gpu,
                                      texture_pointers, ranges,
                                      ARRAY_SIZE(ranges), &count))
      return false;

   size_t capacity;
   if (!agx3_g17g_graphics_program_bound(g18 ? AGX_CHIP_G17G : dev->dev.chip,
                                         ranges, count, &capacity))
      return false;
   if (s->b.info.has_preamble)
      capacity = AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE;
   const size_t reserve_capacity =
      g18 ? MIN2(2 * capacity, (size_t)AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE)
          : capacity;

   struct hk_ioto_reservation reservation;
   if (!hk_cmd_reserve_ioto_program(cmd, reserve_capacity, "HAL300 FS2CS",
                                    &reservation))
      return false;

   const uint64_t shader_va = linked->b.bo->va->addr + linked->b.entry_offset;
   if (g18 && (!agx_va_in_usc_window(&dev->dev, reservation.va) ||
               !agx_va_in_usc_window(&dev->dev, shader_va)))
      return false;

   struct agx3_g17p_graphics_program_desc desc = {
      .program_va = reservation.va,
      .shader_va = shader_va,
      .uniform_ranges = ranges,
      .uniform_range_count = count,
      .shader_binary_size = linked->b.size,
      .nr_gprs = MAX2(linked->b.nr_gprs, s->b.info.nr_preamble_gprs),
      .scratch_size = MAX3(s->b.info.scratch_size, linked->b.scratch_size,
                           linked->b.agx3_spectpr_scratch_size),
      .compiler_d_valid = s->b.info.agx3_staging_known,
      .compiler_d = MAX2((uint32_t)s->b.info.agx3_staging_halfs * 2,
                         (uint32_t)s->b.info.agx3_preamble_staging_halfs * 2),
      .threadgroup_memory_size_B =
         s->b.info.local_size
            ? MAX2(256u, ALIGN_POT(s->b.info.local_size, 64u))
            : 0,
   };

   if (s->b.info.has_preamble) {
      if (!s->bo || !s->bo->va ||
          !hk_agx3_g17p_constant_program_from_binary(
             s->code_ptr, s->code_size, s->b.info.preamble_offset,
             s->b.info.preamble_size, hk_shader_code_va(s),
             s->b.info.binary_size, &desc.constant_program))
         return false;
      desc.constant_program.force_external = true;
      desc.constant_program.absolute_branch = true;
      desc.constant_program.request_prelude =
         s->b.info.agx3_preamble_uniform_inputs;
      if (s->b.info.agx3_preamble_tps_inputs)
         desc.cprog_inputs = &s->b.info.agx3_preamble_inputs;
   }

   hk_m5_compute_program_desc_set_device(dev, &desc);
   struct agx3_g17p_graphics_program program;
   struct agx3_g17p_native_compute_program_desc launch_desc = {
      .chip = g18 ? AGX_CHIP_G17G : dev->dev.chip,
      .program_va = reservation.va,
      .shader_va = shader_va,
   };
   struct agx3_compute_program launch;
   size_t published_len = 0;

   if (g18) {
      struct g18_cs_cache *g18_cs_cache = NULL;
      uint64_t range_addrs[AGX3D_IOTO_PATCH_MAX_RANGES];
      uint16_t range_sizes[AGX3D_IOTO_PATCH_MAX_RANGES];
      bool ccache_eligible = !desc.cprog_inputs &&
                             desc.constant_program.code_size == 0 &&
                             count <= AGX3D_IOTO_PATCH_MAX_RANGES;
      if (ccache_eligible) {
         for (unsigned r = 0; r < count; ++r) {
            range_addrs[r] = ranges[r].address;
            range_sizes[r] = ranges[r].size_halfs;
         }
         ccache_eligible =
            agx3d_ioto_ranges_patch_eligible(range_addrs, range_sizes, count);
      }
      if (ccache_eligible) {
         g18_cs_cache = hk_g18_cs_cache_get(sizeof(*g18_cs_cache));
         if (g18_cs_cache && g18_cs_cache->instance_id == 0)
            g18_cs_cache->instance_id =
               p_atomic_inc_return(&hk_g18_cs_cache_instance_seq);
         ccache_eligible = g18_cs_cache != NULL;
      }
      const uint8_t ckey_flags = (desc.compiler_d_valid ? 1u : 0u) |
                                 (desc.patchable ? 2u : 0u);
      int hit_slot = -1;
      if (ccache_eligible) {
         const unsigned start = g18_cs_cache->last & 31u;
         for (unsigned step = 0; step < 32; ++step) {
            const unsigned e = (start + step) & 31u;
            const struct g18_cs_cache_entry *ce = &g18_cs_cache->entries[e];
            if (!ce->valid || ce->len > reserve_capacity ||
                ce->key.shader_va != desc.shader_va ||
                ce->key.range_count != (uint8_t)count ||
                ce->key.shader_binary_size != desc.shader_binary_size ||
                ce->key.scratch_size != desc.scratch_size ||
                ce->key.compiler_d != desc.compiler_d ||
                ce->key.threadgroup_memory_size_B !=
                   desc.threadgroup_memory_size_B ||
                ce->key.usc_clusters != desc.usc_clusters ||
                ce->key.nr_gprs != desc.nr_gprs ||
                ce->key.flags != ckey_flags)
               continue;
            bool match = true;
            for (unsigned r = 0; r < count; ++r) {
               if (ce->key.start_halfs[r] != ranges[r].start_halfs ||
                   ce->key.size_halfs[r] != range_sizes[r] ||
                   ce->key.hi[r] != (uint32_t)(range_addrs[r] >> 32)) {
                  match = false;
                  break;
               }
            }
            if (!match ||
                !agx3d_ioto_ranges_match_patch(&ce->patch, range_addrs, count))
               continue;
            g18_cs_cache->last = (uint8_t)e;
            hit_slot = (int)e;
            break;
         }
      }

      if (!agx3_cdm_direct_template_sources_compute(
             s->b.info.uses_resource_info_query, false, false,
             &launch_desc.launch_sources))
         return false;
      if (s->b.info.has_preamble) {
         const unsigned cprog_frame =
            ALIGN_POT(MAX2((unsigned)s->b.info.agx3_preamble_inputs.storage_bytes,
                           s->b.info.preamble_scratch_size),
                      16);
         launch_desc.launch_sources.ti_spill_bytes =
            MAX2(launch_desc.launch_sources.ti_spill_bytes, cprog_frame);
      }
      if (!agx3_g17g_native_compute_program_bind(&launch_desc, &launch))
         return false;

      if (hit_slot >= 0) {
         const struct g18_cs_cache_entry *ce = &g18_cs_cache->entries[hit_slot];
         if (likely(cmd->uploader.usc.cpu_cached)) {
            memcpy(reservation.map, g18_cs_cache->bytes[hit_slot], ce->len);
            agx3d_ioto_apply_range_patch((uint8_t *)reservation.map, &ce->patch,
                                         range_addrs);
         } else {
            hk_g18_cs_patch_uncached(reservation.map,
                                     g18_cs_cache->bytes[hit_slot], ce->len,
                                     &ce->patch, range_addrs);
         }
         published_len = ce->len;
      } else {
         struct agx3_g17p_graphics_program_template *g18_tmpl =
            ccache_eligible ? malloc(sizeof(*g18_tmpl)) : NULL;
         bool generated;
         if (g18_tmpl) {
            struct agx3_g17p_graphics_program_desc tmpl_desc = desc;
            tmpl_desc.patchable = true;
            generated =
               agx3_g18g_compute_program_template_generate(&tmpl_desc, g18_tmpl);
         } else {
            generated = agx3_g18g_compute_program_generate(&desc, &program);
         }
         if (!generated) {
            free(g18_tmpl);
            return false;
         }
         const struct agx3_g17p_graphics_program *src_prog =
            g18_tmpl ? &g18_tmpl->program : &program;
         struct util_dynarray code;
         util_dynarray_init(&code, NULL);
         memcpy(util_dynarray_grow_bytes(&code, 1, src_prog->length),
                src_prog->bytes, src_prog->length);
         const struct agx3_transcode_ioto ioto = {
            .api_program = true,
            .shader_gprs = linked->b.nr_gprs,
         };
         unsigned reloc_offsets[AGX3D_IOTO_PATCH_MAX_SITES];
         const bool use_relocs =
            g18_tmpl && g18_tmpl->relocation_count <= AGX3D_IOTO_PATCH_MAX_SITES;
         if (use_relocs) {
            for (unsigned k = 0; k < g18_tmpl->relocation_count; ++k)
               reloc_offsets[k] = (unsigned)g18_tmpl->relocations[k].offset;
         }
         const bool transcoded = use_relocs
            ? agx3_transcode_agx3d_ioto_with_offsets(
                 &code, 0, &ioto, reloc_offsets, g18_tmpl->relocation_count,
                 NULL, NULL)
            : agx3_transcode_agx3d_ioto(&code, 0, &ioto, NULL, NULL);
         const bool ok = transcoded && code.size <= reserve_capacity &&
                         code.size <= sizeof(program.bytes);
         if (!ok) {
            util_dynarray_fini(&code);
            free(g18_tmpl);
            return false;
         }
         if (ccache_eligible && code.size <= sizeof(g18_cs_cache->bytes[0])) {
            struct agx3d_ioto_range_patch patch;
            const bool patch_ok = use_relocs
               ? agx3d_ioto_build_reloc_patch(
                    code.data, code.size, reloc_offsets, g18_tmpl->relocations,
                    g18_tmpl->relocation_count, range_addrs, range_sizes, count,
                    &patch)
               : agx3d_ioto_build_range_patch(code.data, code.size, range_addrs,
                                              range_sizes, count, &patch);
            if (patch_ok) {
               const unsigned slot = g18_cs_cache->next++ & 31u;
               struct g18_cs_cache_entry *ce = &g18_cs_cache->entries[slot];
               memset(&ce->key, 0, sizeof(ce->key));
               ce->key.shader_va = desc.shader_va;
               ce->key.shader_binary_size = desc.shader_binary_size;
               ce->key.scratch_size = desc.scratch_size;
               ce->key.compiler_d = desc.compiler_d;
               ce->key.threadgroup_memory_size_B =
                  desc.threadgroup_memory_size_B;
               ce->key.usc_clusters = desc.usc_clusters;
               ce->key.nr_gprs = desc.nr_gprs;
               ce->key.flags = ckey_flags;
               ce->key.range_count = (uint8_t)count;
               for (unsigned r = 0; r < count; ++r) {
                  ce->key.start_halfs[r] = ranges[r].start_halfs;
                  ce->key.size_halfs[r] = range_sizes[r];
                  ce->key.hi[r] = (uint32_t)(range_addrs[r] >> 32);
               }
               ce->patch = patch;
               ce->len = (uint16_t)code.size;
               ce->gen = ++g18_cs_cache->gen_counter;
               if (ce->gen == 0)
                  ce->gen = ++g18_cs_cache->gen_counter;
               memcpy(g18_cs_cache->bytes[slot], code.data, code.size);
               ce->valid = 1;
               g18_cs_cache->last = (uint8_t)slot;
            }
         }
         memcpy(reservation.map, code.data, code.size);
         published_len = code.size;
         util_dynarray_fini(&code);
         free(g18_tmpl);
      }

      if (!hk_cmd_publish_ioto_program(cmd, &reservation, published_len))
         return false;

      hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
      if (s->b.info.rodata.size_16 || s->b.info.has_preamble)
         hk_cmd_buffer_retain_bo(cmd, s->bo);

      hk_ensure_cs_has_space(cmd, cs, 0x2000);
      struct agx3_compute_dispatch_sink sink = {
         .data = (uint8_t *)cs->current,
         .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
      };
      const struct agx3_compute_direct_grid direct = {
         .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
         .size = {tiles_x * wg_sz, tiles_y * wg_sz, 1u},
         .local_size = {wg_sz, wg_sz, 1u},
         .dimensions = 2,
      };
      if (direct.size[1] < 2 && direct.size[2] < 2)
         launch.launch_template.word0 &= UINT32_C(0xfff1ffff);
      if (s->b.info.local_size)
         launch.launch_template.word0 |= UINT32_C(1) << 23;

      const bool can_overlap =
         agx_chip_elide_app_dispatch_barrier(dev->dev.chip) &&
         !HK_PERF(dev, FULLCDMBARRIER) && !s->b.info.uses_ray_traversal &&
         desc.scratch_size <= HK_M5_OVERLAP_MAX_SCRATCH_B;
      void *saved_cur = NULL;
      void *saved_mem_flush_end = cs->memory_flush_end;
      if (can_overlap && cs->stats.cmds &&
          cs->app_dispatch_end == cs->current &&
          cs->current == cs->strong_flush_end &&
          cs->current != cs->alias_pin) {
         saved_cur = cs->current;
         cs->current =
            (uint32_t *)((uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE);
         sink.data = (uint8_t *)cs->current;
         sink.capacity += AGX3_CDM_BARRIER_SIZE;
         cs->strong_flush_end = NULL;
         cs->memory_flush_end = NULL;
      }

      const bool flush_mem = hk_cmd_alias_scope(cmd);
      if (!agx3_g17g_native_compute_dispatch_append_ex(&launch, &direct, 5,
                                                       flush_mem, &sink)) {
         if (saved_cur) {
            cs->current = saved_cur;
            cs->strong_flush_end = saved_cur;
            cs->memory_flush_end = saved_mem_flush_end;
         }
         return false;
      }

      uint8_t *after_launch = (uint8_t *)cs->current + sink.length;
      if (cs->stats.cmds + 1 >= HK_G18_BATCH_LAUNCHES) {
         uint8_t terminate[AGX3_CDM_STREAM_TERMINATE_SIZE];
         if (!agx3_cdm_stream_terminate_pack(dev->dev.chip, terminate) ||
             sink.capacity - sink.length < sizeof(terminate)) {
            if (saved_cur) {
               cs->current = saved_cur;
               cs->strong_flush_end = saved_cur;
               cs->memory_flush_end = saved_mem_flush_end;
            }
            return false;
         }
         memcpy(sink.data + sink.length, terminate, sizeof(terminate));
         sink.length += sizeof(terminate);
         cs->g18_dispatch_sealed = true;
      }

      if (record_out)
         *record_out = sink.data;
      cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
      cs->strong_flush_end = after_launch;
      cs->memory_flush_end = flush_mem ? after_launch : NULL;
      cs->weak_barrier_end = NULL;
      cs->app_dispatch_end =
         (can_overlap && cs->stats.cmds + 1 < HK_G18_BATCH_LAUNCHES)
            ? after_launch
            : NULL;
      cs->overlap_precomp_end = NULL;
      const struct drm_asahi_g18_compute_resources launch_res = {
         .version = 2,
         .flags = 1u,
         .registers_16 = linked->b.nr_gprs,
         .scratch_bytes = MAX2(s->b.info.scratch_size, linked->b.scratch_size),
         .spectpr_scratch_bytes =
            MAX2(s->b.info.agx3_spectpr_scratch_size,
                 linked->b.agx3_spectpr_scratch_size),
         .staging_16 = s->b.info.agx3_staging_halfs,
         .local_bytes = s->b.info.local_size,
         .imageblock_stride = s->b.info.imageblock_stride,
         .local_size = {wg_sz, wg_sz, 1u},
      };
      hk_g18_merge_compute_resources(&cs->g18_compute_resources, &launch_res);
      cs->stats.cmds++;
      if (cs == cmd->current_cs.cs)
         cmd->state.cs.cdm_stream_has_images = true;
      return true;
   }

   const struct hk_m5_compute_loader *loader =
      hk_m5_loader_get(dev, linked, &desc);
   if (loader) {
      program.length = loader->length;
      memcpy(program.bytes, loader->bytes, loader->length);
      hk_g17p_patch_plan_apply(&loader->plan, ranges, program.bytes);
   } else if (!hk_m5_compute_program_generate(dev, &desc, &program)) {
      return false;
   }

   if (!agx3_cdm_direct_template_sources_compute(
          s->b.info.uses_resource_info_query, false, false,
          &launch_desc.launch_sources))
      return false;

   if (s->b.info.has_preamble) {
      const unsigned cprog_frame =
         ALIGN_POT(MAX2((unsigned)s->b.info.agx3_preamble_inputs.storage_bytes,
                        s->b.info.preamble_scratch_size),
                   16);
      launch_desc.launch_sources.ti_spill_bytes =
         MAX2(launch_desc.launch_sources.ti_spill_bytes, cprog_frame);
   }
   if (!hk_m5_compute_launch_bind(dev, &launch_desc, &launch))
      return false;

   memcpy(reservation.map, program.bytes, program.length);
   if (!hk_cmd_publish_ioto_program(cmd, &reservation, program.length))
      return false;

   hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
   if (s->b.info.rodata.size_16 || s->b.info.has_preamble)
      hk_cmd_buffer_retain_bo(cmd, s->bo);

   hk_agx3_prepare_cdm_dispatch_ex(cmd, cs, true, true);
   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   const bool can_overlap =
      agx_chip_elide_app_dispatch_barrier(dev->dev.chip) &&
      !HK_PERF(dev, FULLCDMBARRIER) && !s->b.info.uses_ray_traversal &&
      desc.scratch_size <= HK_M5_OVERLAP_MAX_SCRATCH_B;
   void *saved_cur = NULL;
   if (can_overlap && cs->stats.cmds && cs->app_dispatch_end == cs->current &&
       cs->current == cs->weak_barrier_end && cs->current != cs->alias_pin) {
      saved_cur = cs->current;
      cs->current = (uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE;
      cs->weak_barrier_end = NULL;
   }
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cs->current,
      .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
   };
   const struct agx3_compute_direct_grid direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {tiles_x * wg_sz, tiles_y * wg_sz, 1u},
      .local_size = {wg_sz, wg_sz, 1u},
      .dimensions = 2,
   };
   if (!agx3_m5_native_compute_dispatch_append(&launch, &direct, 0, &sink)) {
      if (saved_cur) {
         cs->current = saved_cur;
         cs->weak_barrier_end = saved_cur;
      }
      return false;
   }

   if (record_out)
      *record_out = sink.data;
   cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
   cs->weak_barrier_end = cs->current;
   cs->app_dispatch_end = can_overlap ? cs->current : NULL;
   cs->overlap_precomp_end = NULL;
   hk_m5_compute_resources(cs, desc.scratch_size, 0,
                           desc.threadgroup_memory_size_B, wg_sz * wg_sz);
   cs->stats.cmds++;
   if (cs == cmd->current_cs.cs)
      cmd->state.cs.cdm_stream_has_images = true;
   return true;
}

bool
hk_fs2cs_dispatch_g17p(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       struct hk_shader *s,
                       const struct hk_root_descriptor_table *root_copy,
                       uint64_t root_gpu, uint32_t tiles_x, uint32_t tiles_y,
                       uint32_t wg_sz, void **record_out)
{
   if (record_out)
      *record_out = NULL;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_linked_shader *linked = s ? s->only_linked : NULL;
   if (!agx_chip_native_agx3(dev->dev.chip) || !cs || cs->type != HK_CS_CDM ||
       !s || !linked || !linked->b.bo || !linked->b.bo->va || !linked->b.size ||
       !linked->b.nr_gprs || !root_gpu || !tiles_x || !tiles_y ||
       (wg_sz != 8u && wg_sz != 16u))
      return false;

   if (!hk_g17p_compute_shader_supported(&dev->dev, s, linked,
                                         AGX3_G17P_MAX_COMPUTE_SPILL_B) ||
       ((s->b.info.scratch_size || linked->b.scratch_size) &&
        !hk_compute_launch_takes_scratch(&dev->dev)) ||
       s->b.info.uses_ray_traversal || s->b.info.uses_matrix16 ||
       s->info.agx3_txf_texture_valid || s->info.agx3_storage_image_valid ||
       s->info.agx3_sampled_storage_valid ||
       s->info.agx3_indexed_storage_valid ||
       s->info.agx3_combined_sampler_valid)
      return false;

   const uint64_t texture_pointers =
      s->info.agx3_indexed_sampler_valid ? dev->rodata.indexed_heap_pointers : 0;
   if (s->info.agx3_indexed_sampler_valid && !texture_pointers)
      return false;

   /* Build base uniform ranges without pulling compute descriptor-state DMA
    * ranges, then resolve direct uniform DMA spans against the graphics
    * descriptor state + FS2CS root snapshot (root_copy). */
   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t count = 0;
   const unsigned root_uniform = s->info.agx3_root_uniform;
   const struct agx_rodata *rodata = &s->b.info.rodata;
   const unsigned dma_count =
      agx_chip_direct_compute_uniform_dma(dev->dev.chip)
         ? s->b.info.agx3_uniform_dma_count
         : 0;
   if (texture_pointers || s->info.agx3_uses_root || s->info.set_count != 0 ||
       rodata->size_16 != 0 || dma_count != 0) {
      if (!hk_agx3_g17p_root_range(root_uniform, s->info.set_count, root_gpu,
                                   hk_shader_root_size(s), &ranges[0]))
         return false;
      count = 1;
      if (texture_pointers) {
         const unsigned texture_uniform = root_uniform >= 168 ? 168 : 0;
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = texture_uniform,
            .size_halfs = root_uniform - texture_uniform,
            .address = texture_pointers,
         };
      }
      if (rodata->size_16 != 0) {
         if (!s->bo || !s->bo->va ||
             !hk_agx3_g17p_rodata_range(
                rodata->base_uniform, rodata->size_16, hk_shader_code_va(s),
                rodata->offset, s->b.info.binary_size, &ranges[count]))
            return false;
         count++;
      }
      if (dma_count &&
          !hk_g17p_dma_ranges_with_root(&cmd->state.gfx.descriptors, root_copy, s,
                                        root_gpu, ranges, ARRAY_SIZE(ranges),
                                        &count, NULL))
         return false;
   }

   struct agx3_g17p_compute_program_desc desc;
   if (!hk_g17p_linked_program_desc(
          dev, s, linked, AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3, ranges,
          count, &desc))
      return false;

   const struct hk_g17p_loader *loader =
      hk_g17p_loader_get_ex(dev, &linked->g17p_compute_templates, &desc, false);
   if (!loader)
      return false;

   uint64_t program_va = 0;
   struct hk_g17p_compute_program_ref program;
   if (!hk_g17p_loader_emit(cmd, loader, desc.uniform_ranges, &program_va,
                            &program))
      return false;

   hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
   if (s->b.info.rodata.size_16 || s->b.info.has_preamble)
      hk_cmd_buffer_retain_bo(cmd, s->bo);

   if (unlikely(cs->pending_indirect.size))
      hk_flush_pending_indirect(cmd, cs);

   hk_agx3_prepare_cdm_dispatch_ex(cmd, cs, true, true);
   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   const bool can_overlap =
      agx_chip_elide_app_dispatch_barrier(dev->dev.chip) &&
      !HK_PERF(dev, FULLCDMBARRIER) && !s->b.info.uses_ray_traversal &&
      desc.scratch_size <= HK_M5_OVERLAP_MAX_SCRATCH_B;
   void *saved_cur = NULL;
   if (can_overlap && cs->stats.cmds && cs->app_dispatch_end == cs->current &&
       cs->current == cs->weak_barrier_end && cs->current != cs->alias_pin) {
      saved_cur = cs->current;
      cs->current = (uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE;
      cs->weak_barrier_end = NULL;
   }
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cs->current,
      .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
   };
   const struct agx3_compute_direct_grid direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {tiles_x * wg_sz, tiles_y * wg_sz, 1u},
      .local_size = {wg_sz, wg_sz, 1u},
      .dimensions = 2,
   };
   if (!hk_agx3_g17p_native_compute_dispatch_append_with_barrier(
          &program.launch, &direct, 0, agx_dev_g15_spill_launch(&dev->dev),
          &sink)) {
      if (saved_cur) {
         cs->current = saved_cur;
         cs->weak_barrier_end = saved_cur;
      }
      return false;
   }

   if (record_out)
      *record_out = sink.data;
   cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
   cs->weak_barrier_end = cs->current;
   cs->app_dispatch_end = can_overlap ? cs->current : NULL;
   cs->overlap_precomp_end = NULL;
   hk_gen1_compute_resources(dev, cs, s, linked,
                             (struct agx_workgroup){wg_sz, wg_sz, 1u}, false);
   cs->stats.cmds++;
   if (cs == cmd->current_cs.cs)
      cmd->state.cs.cdm_stream_has_images = true;
   return true;
}

bool
hk_fs2cs_dispatch_agx2(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       struct hk_shader *s, uint64_t root_gpu,
                       uint32_t tiles_x, uint32_t tiles_y, uint32_t wg_sz)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_linked_shader *linked = s ? s->only_linked : NULL;
   if (!agx_chip_is_agx2(dev->dev.chip) || !cs || !s || !linked ||
       !linked->b.bo || !linked->b.bo->va || !linked->b.size ||
       !linked->usc.size || !root_gpu || !tiles_x || !tiles_y ||
       (wg_sz != 8u && wg_sz != 16u))
      return false;

   /* Single USC uniform loads 4 * (1 + set_count) halfs (max 64 halfs). */
   if (s->info.set_count + 1 > 16)
      return false;

   const size_t usc_size = AGX_USC_UNIFORM_LENGTH + linked->usc.size;
   struct agx_ptr t = hk_pool_usc_alloc(cmd, usc_size, 64);
   if (!t.cpu)
      return false;

   struct agx_usc_builder b = agx_usc_builder(t.cpu, usc_size);
   agx_usc_uniform(&b, 0, 4 * (1 + s->info.set_count), root_gpu);
   agx_usc_push_blob(&b, linked->usc.data, linked->usc.size);
   const uint32_t usc = agx_usc_addr(&dev->dev, t.gpu);

   hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
   if (s->b.info.rodata.size_16 || s->b.info.has_preamble)
      hk_cmd_buffer_retain_bo(cmd, s->bo);

   cmd->used_cs = true;
   hk_reserve_scratch(cmd, cs, s);

   if (cs == cmd->current_cs.cs && !HK_PERF(dev, FULLCDMBARRIER)) {
      if (cs->pending_ssbo_image_flush) {
         cmd->state.cs.cdm_barrier_pending = true;
         cmd->state.cs.cdm_barrier_full_needed = true;
         cmd->state.cs.cdm_barrier_war_only = false;
      } else if (!cmd->state.cs.cdm_barrier_war_only) {
         cmd->state.cs.cdm_barrier_full_needed = true;
      }
   }

   struct agx_cdm_launch_word_0_packed launch;
   agx_pack(&launch, CDM_LAUNCH_WORD_0, cfg) {
      cfg.texture_state_register_count = s->b.info.texture_state_count;
      cfg.sampler_state_register_count =
         agx_translate_sampler_state_count(s->b.info.sampler_state_count, false);
      cfg.uniform_register_count = s->b.info.push_count;
      cfg.preshader_register_count = s->b.info.nr_preamble_gprs;
   }

   const struct agx_grid grid =
      agx_3d(tiles_x * wg_sz, tiles_y * wg_sz, 1u);
   const struct agx_workgroup wg = agx_workgroup(wg_sz, wg_sz, 1u);
   hk_dispatch_with_usc_launch(dev, cs, launch, usc, grid, wg, true);

   if (cs == cmd->current_cs.cs && cs->current != cs->strong_flush_end)
      cmd->state.cs.cdm_stream_has_images = true;
   cs->app_dispatch_end = cs->current;
   return true;
}

bool
hk_fs2cs_dispatch_precomp_agx2(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                               uint32_t grid_x, uint32_t grid_y,
                               uint32_t grid_z, unsigned idx,
                               const void *data, size_t data_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!agx_chip_is_agx2(dev->dev.chip) || !cs || cs->type != HK_CS_CDM ||
       (data_size && !data))
      return false;
   if (!grid_x || !grid_y || !grid_z)
      return true;

   struct agx_precompiled_shader *prog =
      agx_get_precompiled(&dev->bg_eot, (enum libagx_program)idx);
   if (!prog)
      return false;

   struct agx_ptr t = hk_pool_usc_alloc(cmd, agx_usc_size(15), 64);
   uint64_t uploaded_data =
      data_size ? hk_pool_upload(cmd, data, data_size, 4) : 0;
   if (!t.cpu || (data_size && !uploaded_data))
      return false;

   agx_usc_words_precomp(t.cpu, &prog->b, uploaded_data, data_size);
   cmd->used_cs = true;
   if (cs == cmd->current_cs.cs) {
      cmd->state.cs.cdm_barrier_full_needed = true;
      cmd->state.cs.cdm_barrier_war_only = false;
      cmd->state.cs.cdm_stream_has_images = true;
   }
   hk_dispatch_with_usc_launch(dev, cs, prog->b.launch,
                               agx_usc_addr(&dev->dev, t.gpu),
                               agx_3d(grid_x, grid_y, grid_z),
                               prog->b.workgroup, false);
   return true;
}

bool
hk_gen1_trace_rays_indirect_setup_info_valid(
   const struct agx_precompiled_kernel_info *info)
{
   /* AGX3 precompiled kernels reserve AGX_ABI_AGX3_PRECOMP_ARG_HALFS uniform
    * half-registers before their packed argument block. When constant folding
    * eliminates rodata, push_count shrinks to the exact argument footprint. */
   const uint32_t min_push_count =
      AGX_ABI_AGX3_PRECOMP_ARG_HALFS +
      sizeof(struct libagx_trace_rays_indirect_setup_args) / 2;

   return info && info->main_size && info->nr_gprs &&
          info->agx3_staging_known && info->push_count >= min_push_count &&
          info->workgroup_size[0] == 1 && info->workgroup_size[1] == 1 &&
          info->workgroup_size[2] == 1 && info->nr_preamble_gprs == 0 &&
          info->preamble_size == 0 && info->local_size == 0 &&
          info->agx3_tps_size == 0 && info->printf_uniform == 0;
}

void
hk_dispatch_g17p_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_shader *s, struct agx_grid grid,
                        struct agx_workgroup local_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_linked_shader *linked = s ? s->only_linked : NULL;
   if (s && !linked && s->info.stage == MESA_SHADER_VERTEX)
      linked = cmd->state.gfx.linked[MESA_SHADER_VERTEX];
   static_assert(HK_MAX_SETS == HK_AGX3_G17P_MAX_ROOT_SETS,
                 "G17P root range must cover every Honeykrisp set");

   if (!agx_chip_native_agx3(dev->dev.chip) || cs->type != HK_CS_CDM ||
       !hk_g17p_compute_shader_supported(&dev->dev, s, linked,
                                         AGX3_G17P_MAX_COMPUTE_SPILL_B)) {
      /* Once per command buffer: it fails at vkEndCommandBuffer anyway. */
      if (s && !vk_command_buffer_has_error(&cmd->vk)) {
         mesa_loge("hk: G17P compute dispatch refused: stage=%s cs=%u "
                   "linked=%u local=%uB (max %uB) scratch=%uB (max %uB) "
                   "staging_known=%u textures=%u samplers=%u "
                   "sampler_heap=%u sets=%u",
                   _mesa_shader_stage_to_abbrev(s->info.stage),
                   (unsigned)cs->type, linked != NULL, s->b.info.local_size,
                   dev->vk.physical->properties.maxComputeSharedMemorySize,
                   MAX3(s->b.info.scratch_size,
                        s->b.info.agx3_spectpr_scratch_size,
                        linked ? MAX2(linked->b.scratch_size,
                                      linked->b.agx3_spectpr_scratch_size)
                               : 0),
                   AGX3_G17P_MAX_COMPUTE_SPILL_B, s->b.info.agx3_staging_known,
                   s->b.info.texture_state_count, s->b.info.sampler_state_count,
                   s->b.info.uses_sampler_heap, s->info.set_count);
      }
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   const bool internal_graphics = s->info.stage != MESA_SHADER_COMPUTE;
   if (s->b.info.uses_ray_traversal && dev->gen1_native_rq) {
      bool valid = !internal_graphics || dev->gen1_native_graphics_rq;
      const bool rq_compact =
         !internal_graphics && s->info.agx3b_gen1_rq_compact &&
         dev->gen1_rq_instances;
      const uint64_t scs_layout =
         hk_gen1_ray_query_scs_layout_for(dev, !rq_compact);
      struct hk_gen1_rt_indirect_contract contract;
      if (agx_is_indirect(grid) && internal_graphics &&
          s->info.stage == MESA_SHADER_TESS_EVAL) {
         /* Poly's TES-before-GS kernel (hk_launch_gs_prerast()) always has
          * a driver-written indirect grid, since the tessellator decides its
          * size. It is an ordinary 64x1x1 graphics kernel: its query context
          * is the direct one and SCS slots are addressed by resident
          * warp/lane, independent of the grid. */
         valid = valid && dev->gen1_rq_instances && dev->gen1_rq_candidates &&
            grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL &&
            local_size.x == 64 && local_size.y == 1 && local_size.z == 1 &&
            hk_gen1_rt_indirect_contract_init(scs_layout, &contract);
      } else if (agx_is_indirect(grid) && !internal_graphics &&
                 cmd->state.cs.descriptors.root.cs.trace_rays_addr == 0) {
         /* Application indirect dispatches (vkCmdDispatchIndirect, and
          * vkCmdDispatch under conditional rendering) use the direct query
          * context, which agx_rt_compute_gen1_context_local() sizes from the
          * workgroup, and address SCS slots by resident warp/lane: nothing
          * depends on the grid. The shared indirect grid helper launches
          * them, including its variant for sparse argument buffers. */
         valid = valid && dev->gen1_rq_instances &&
            (rq_compact ? dev->gen1_rq_compact_state != NULL
                        : dev->gen1_rq_candidates) &&
            grid.mode == AGX_CDM_MODE_INDIRECT_GLOBAL &&
            hk_gen1_rt_indirect_contract_init(scs_layout, &contract);
      } else if (agx_is_indirect(grid)) {
         struct agx_precompiled_shader *setup = NULL;
         /* The shared native indirect helper already publishes a private
          * six-u32 geometry block. Admit only RT's 32x1x1 profile and the
          * validated Gen1 resident window under an explicit diagnostic. */
         valid = valid &&
            dev->gen1_rq_instances &&
            (rq_compact ? dev->gen1_rq_compact_state != NULL
                        : dev->gen1_rq_candidates) &&
            grid.mode == AGX_CDM_MODE_INDIRECT_GLOBAL &&
            local_size.x == 32 && local_size.y == 1 && local_size.z == 1 &&
            cmd->state.cs.descriptors.root.cs.trace_rays_addr != 0 &&
            cmd->state.cs.descriptors.root.cs.grid_helper_sparse_map_addr == 0 &&
            hk_gen1_rt_indirect_contract_init(scs_layout, &contract);
         if (valid)
            setup = agx_get_precompiled(&dev->bg_eot, LIBAGX_TRACE_RAYS_INDIRECT_SETUP);
         valid = valid && setup &&
            hk_gen1_trace_rays_indirect_setup_info_valid(&setup->info);
      } else {
         valid = valid && grid.count[0] && grid.count[1] && grid.count[2];
      }
      if (!valid) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
   }

   /* Only an application compute dispatch can name a sparse argument buffer;
    * an internal graphics kernel's indirect grid is a driver record. */
   const uint64_t sparse_map_addr =
      internal_graphics
         ? 0
         : cmd->state.cs.descriptors.root.cs.grid_helper_sparse_map_addr;

   const bool indirect = agx_is_indirect(grid);
   if (indirect) {
      if (!hk_g17p_indirect_launch_supported(dev, grid, local_size,
                                             sparse_map_addr)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
   } else if (grid.count[0] == 0 || grid.count[1] == 0 ||
              grid.count[2] == 0) {
      return;
   }

   if (!internal_graphics && s->data_size != 0) {
      const uint64_t constant_data =
         hk_cmd_upload_constants(cmd, s, MESA_SHADER_COMPUTE);
      if (!constant_data) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }

      cmd->state.cs.descriptors.root.cs.constant_data_addr = constant_data;
   } else if (!internal_graphics) {
      cmd->state.cs.descriptors.root.cs.constant_data_addr = 0;
   }

   const uint64_t root_ptr = internal_graphics
      ? cmd->state.gfx.root
      : hk_cmd_buffer_upload_compute_root(cmd, s);
   if (!root_ptr) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   uint64_t texture_pointers = 0;
   /* Poly geometry kernels use graphics descriptor roots but execute through
    * CDM. Their indexed samples consume the same device-global texture and
    * sampler heap pair as compute. Other internal-graphics resource profiles
    * still need their own root contracts. */
   if (internal_graphics &&
       (s->info.agx3_txf_texture_valid || s->info.agx3_storage_image_valid ||
        s->info.agx3_sampled_storage_valid ||
        s->info.agx3_indexed_storage_valid)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (s->info.agx3_txf_texture_valid || s->info.agx3_storage_image_valid ||
       s->info.agx3_sampled_storage_valid ||
       s->info.agx3_indexed_storage_valid ||
       s->info.agx3_indexed_sampler_valid) {
      const struct hk_descriptor_state *descriptors = internal_graphics
         ? &cmd->state.gfx.descriptors
         : &cmd->state.cs.descriptors;

      if (s->info.agx3_indexed_sampler_valid) {
         if (!dev->sampled_images.base_va ||
             !dev->samplers.table.bo || !dev->samplers.table.bo->va) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         if (!s->info.agx3_indexed_storage_valid &&
             dev->rodata.indexed_heap_pointers) {
            texture_pointers = dev->rodata.indexed_heap_pointers;
         } else {
            uint64_t pointers[4] = {
               dev->sampled_images.base_va,
               dev->samplers.table.bo->va->addr,
            };
            unsigned pointer_count = 2;
            if (s->info.agx3_indexed_storage_valid) {
               const struct agx_g17p_indexed_storage_binding *binding =
                  &s->info.agx3_indexed_storage;
               if (binding->pbe_set >= HK_MAX_SETS) {
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_FEATURE_NOT_PRESENT);
                  return;
               }
               const uint64_t set_address =
                  descriptors->root.sets[binding->pbe_set];
               const uint32_t set_size =
                  descriptors->set_sizes[binding->pbe_set];
               if (!set_address || binding->pbe_offset_B > set_size ||
                   set_size - binding->pbe_offset_B < 32) {
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_FEATURE_NOT_PRESENT);
                  return;
               }
               const uint64_t write_control =
                  hk_g17p_cs_upload_write_control(cmd, true);
               if (!write_control) {
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_OUT_OF_DEVICE_MEMORY);
                  return;
               }
               const struct hk_agx3_g17p_indexed_storage_heap heap = {
                  .texture_heap_va = pointers[0],
                  .sampler_heap_va = pointers[1],
                  .pbe_descriptor_set_va = set_address,
                  .write_control_va = write_control,
                  .pbe_offset_B = binding->pbe_offset_B,
               };
               if (!hk_agx3_g17p_indexed_storage_pointers(&heap, pointers)) {
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_FEATURE_NOT_PRESENT);
                  return;
               }
               pointer_count = 4;
            }
            texture_pointers =
               hk_g17p_cs_upload_tex_pointers(cmd, pointers, pointer_count);
            if (!texture_pointers) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_DEVICE_MEMORY);
               return;
            }
         }
      } else if (s->info.agx3_sampled_storage_valid) {
         const struct agx_g17p_sampled_storage_binding *binding =
            &s->info.agx3_sampled_storage;
         if (binding->texture_set >= HK_MAX_SETS ||
             binding->pbe_set >= HK_MAX_SETS) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         const uint64_t texture_set_address =
            descriptors->root.sets[binding->texture_set];
         const uint64_t pbe_set_address =
            descriptors->root.sets[binding->pbe_set];
         const uint32_t texture_set_size =
            descriptors->set_sizes[binding->texture_set];
         const uint32_t pbe_set_size =
            descriptors->set_sizes[binding->pbe_set];
         struct hk_descriptor_set *texture_set =
            descriptors->sets[binding->texture_set];
         if (!texture_set_address || !pbe_set_address || !texture_set ||
             !texture_set->mapped_ptr ||
             binding->texture_offset_B > texture_set_size ||
             texture_set_size - binding->texture_offset_B < 32 ||
             binding->sampler_index_offset_B > texture_set->size ||
             texture_set->size - binding->sampler_index_offset_B <
                sizeof(uint16_t) ||
             binding->pbe_offset_B > pbe_set_size ||
             pbe_set_size - binding->pbe_offset_B < 32 ||
             !dev->samplers.table.bo || !dev->samplers.table.bo->va) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }

         uint16_t sampler_index;
         memcpy(&sampler_index,
                (const uint8_t *)texture_set->mapped_ptr +
                   binding->sampler_index_offset_B,
                sizeof(sampler_index));
         sampler_index = hk_sampler_heap_index(
            texture_set->layout->native_sampler_indices, sampler_index);
         const uint64_t write_control =
            hk_g17p_cs_upload_write_control(cmd, true);
         if (!write_control) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
         const struct hk_agx3_g17p_sampled_storage_heap heap = {
            .sampled = {
               .descriptor_set_va = texture_set_address,
               .sampler_heap_va = dev->samplers.table.bo->va->addr,
               .texture_offset_B = binding->texture_offset_B,
               .sampler_index = sampler_index,
               .sampler_count = dev->samplers.table.alloc,
               .sampler_element_size_B =
                  agx_chip_sampler_heap_element_size(dev->dev.chip),
            },
            .pbe_descriptor_set_va = pbe_set_address,
            .write_control_va = write_control,
            .pbe_offset_B = binding->pbe_offset_B,
         };
         uint64_t pointers[4] = {0};
         if (!hk_agx3_g17p_sampled_storage_pointers(&heap, pointers)) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         /* See hk_g17p_texture_state_pointer(). */
         pointers[0] = hk_g17p_texture_state_pointer(
            cmd, pointers[0],
            (const uint8_t *)texture_set->mapped_ptr +
               binding->texture_offset_B,
            texture_set->size > binding->texture_offset_B
               ? texture_set->size - binding->texture_offset_B
               : 0);
         if (!pointers[0]) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }

         texture_pointers =
            hk_g17p_cs_upload_tex_pointers(cmd, pointers, ARRAY_SIZE(pointers));
         if (!texture_pointers) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
      } else {
      const uint64_t set_address = descriptors->root.sets[0];
      const uint32_t set_size = descriptors->set_sizes[0];
      const uint32_t offset = s->info.agx3_storage_image_valid
         ? s->info.agx3_storage_image.texture_offset_B
         : s->info.agx3_txf_texture.texture_offset_B;
      if (!set_address || offset > set_size ||
          set_size - offset <
             (s->info.agx3_storage_image_valid ? 64 : 32) ||
          !dev->rodata.bo ||
          !dev->rodata.bo->va) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      uint64_t pointers[4] = {0};
      if (s->info.agx3_combined_sampler_valid) {
         struct hk_descriptor_set *set = descriptors->sets[0];
         const struct agx_g17p_combined_sampler_binding *binding =
            &s->info.agx3_combined_sampler;
         if (!set || !set->mapped_ptr ||
             binding->sampler_index_offset_B > set->size ||
             set->size - binding->sampler_index_offset_B < sizeof(uint16_t)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }

         uint16_t sampler_index;
         memcpy(&sampler_index,
                (const uint8_t *)set->mapped_ptr +
                   binding->sampler_index_offset_B,
                sizeof(sampler_index));
         sampler_index = hk_sampler_heap_index(
            set->layout->native_sampler_indices, sampler_index);
         if (!dev->samplers.table.bo || !dev->samplers.table.bo->va) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         const struct hk_agx3_g17p_combined_sampler_heap heap = {
            .descriptor_set_va = set_address,
            .sampler_heap_va = dev->samplers.table.bo->va->addr,
            .texture_offset_B = binding->texture_offset_B,
            .sampler_index = sampler_index,
            .sampler_count = dev->samplers.table.alloc,
            .sampler_element_size_B =
               agx_chip_sampler_heap_element_size(dev->dev.chip),
         };
         if (!hk_agx3_g17p_combined_sampler_pointers(&heap, pointers)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         /* See hk_g17p_texture_state_pointer(). */
         pointers[0] = hk_g17p_texture_state_pointer(
            cmd, pointers[0],
            (const uint8_t *)set->mapped_ptr + binding->texture_offset_B,
            set->size > binding->texture_offset_B
               ? set->size - binding->texture_offset_B
               : 0);
         if (!pointers[0]) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
      } else if (s->info.agx3_storage_image_valid) {
         /* Exact access controls from native G17P Tier-2 argument buffers.
          * A write-only resource is a PBE pointer followed by write-control;
          * read_write instead starts with texture/PBE and points at the
          * paired read/write controls in its third slot. */
         const bool write_only = s->info.agx3_storage_image.write_only;
         const uint64_t access_control =
            hk_g17p_cs_upload_write_control(cmd, write_only);
         if (!access_control) {
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }

         /* A read/write image's read takes sampler 0 from halves 4..7:
          * the texel-fetch sampler, as a read-only texel fetch does. */
         if (!hk_g17p_storage_image_pointers(
                set_address, s->info.agx3_storage_image.texture_offset_B,
                s->info.agx3_storage_image.pbe_offset_B, write_only,
                access_control, dev->rodata.bo->va->addr, pointers)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
      } else {
         /* Native G17P compute read() uses table pointers in uniform
          * halves0..7, with ordinary buffer arguments beginning at half8. */
         pointers[0] = set_address + offset;
         pointers[1] = dev->rodata.bo->va->addr;

         /* Unlike the indexed ABI, direct txf publishes the descriptor-set
          * texture word itself.  G17P ignores the low five pointer bits, so
          * snapshot an unaligned record just as the combined-sampler paths do.
          * The shader selector admits such a snapshot only when sampled-image
          * update-after-bind is disabled; an aligned live set pointer is safe
          * with either feature state. */
         if (pointers[0] & (HK_G17P_TEXTURE_STATE_ALIGN - 1)) {
            struct hk_descriptor_set *set = descriptors->sets[0];
            const void *set_map = set ? set->mapped_ptr : NULL;
            uint32_t mapped_size = set ? set->size : 0;
            if (!set && descriptors->push[0] &&
                !(descriptors->buffer_active & BITFIELD_BIT(0))) {
               set_map = descriptors->push[0]->data;
               mapped_size = sizeof(descriptors->push[0]->data);
            }

            if (dev->vk.enabled_features
                   .descriptorBindingSampledImageUpdateAfterBind ||
                !set_map || offset > mapped_size) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FEATURE_NOT_PRESENT);
               return;
            }

            pointers[0] = hk_g17p_texture_state_pointer(
               cmd, pointers[0], (const uint8_t *)set_map + offset,
               mapped_size - offset);
            if (!pointers[0]) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_DEVICE_MEMORY);
               return;
            }
         }
      }
      const size_t pointer_count =
         s->info.agx3_storage_image_valid ? 4 : 2;
      texture_pointers =
         hk_g17p_cs_upload_tex_pointers(cmd, pointers, (unsigned)pointer_count);
      if (!texture_pointers) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      }
   }

   struct agx3_ioto_uniform_range
      ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t range_count;
   uint64_t program_va;
   struct hk_g17p_compute_program_ref program;
   if (!hk_g17p_build_compute_program(
          cmd, cs, s, linked, root_ptr, texture_pointers, local_size,
          internal_graphics,
          indirect ? AGX3_G17P_INDIRECT_MAIN_LDSHDR_F1
                   : AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
          "main", ranges, &range_count, &program_va, &program))
      return;

   /* Indirect-local launches consume grid.ptr directly without a helper and
    * need no helper batching. An acceleration-structure build orders every
    * launch that depends on another with a pipeline barrier, which flushes
    * the batch, so its indirect-global launches batch like an application's
    * (one step of several builds: node encoding, refit levels). */
   const bool late_lazy =
      !internal_graphics && !cmd->in_meta && cmd->state.cs.shader &&
      cmd->state.cs.shader->late_desc_lazy_twin &&
      (cmd->state.cs.shader->border_source ||
       (cmd->state.cs.shader->minmax_source &&
        hk_descriptor_state_may_need_late_minmax(
           &cmd->state.cs.descriptors,
           cmd->state.cs.shader->minmax_set_mask)) ||
       cmd->state.cs.shader->min_lod_source ||
       cmd->state.cs.shader->lod_bias_source ||
       cmd->state.cs.shader->long_texel_source) &&
      s == hk_only_variant(cmd->state.cs.shader);
   const bool batch_indirect =
      indirect && grid.mode == AGX_CDM_MODE_INDIRECT_GLOBAL &&
      hk_agx3_can_batch_indirect_compute(dev->dev.chip) &&
      (!cmd->in_meta || cmd->state.as_build_recording) && !internal_graphics &&
      !cmd->m5_rt_capture && !HK_PERF(dev, FULLCDMBARRIER) && !late_lazy;
   if (unlikely(cs->pending_indirect.size) &&
       (!batch_indirect ||
        util_dynarray_num_elements(&cs->pending_indirect,
                                   struct hk_g17p_pending_indirect) >=
           HK_G17P_MAX_PENDING_INDIRECT))
      hk_flush_pending_indirect(cmd, cs);

   if (!cmd->m5_rt_capture) {
      const bool indirect_needs_flush =
         indirect && hk_g17p_indirect_needs_ssbo_flush(dev, sparse_map_addr);
      hk_agx3_prepare_cdm_dispatch_ex(
         cmd, cs,
         indirect_needs_flush || internal_graphics ||
            hk_agx3_shader_needs_ssbo_flush_for_cdm(cmd, s, linked),
         internal_graphics || hk_agx3_shader_writes_images_for_cdm(cmd, s));
   }

   if (batch_indirect) {
      struct hk_g17p_compute_program_ref helper_program;
      uint64_t geometry_va;
      if (!hk_g17p_prepare_indirect_helper(cmd, cs, grid, local_size,
                                           sparse_map_addr, &helper_program,
                                           &geometry_va))
         return;

      hk_ensure_cs_has_space(cmd, cs, 0x2000);
      if (cs->pending_indirect.size && cs->current == cs->weak_barrier_end) {
         /* Elide the previous queued grid-helper's weak barrier so all K
          * 1-thread grid helpers execute in parallel before a single barrier. */
         cs->current =
            (uint32_t *)((uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE);
      }
      struct agx3_compute_dispatch_sink hsink = {
         .data = (uint8_t *)cs->current,
         .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
      };
      const struct agx3_compute_direct_grid helper_grid = {
         .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
         .size = {1, 1, 1},
         .local_size = {1, 1, 1},
         .dimensions = 1,
      };
      if (!hk_agx3_g17p_native_compute_dispatch_append_with_barrier(
             &helper_program.launch, &helper_grid, 0,
             agx_dev_g15_spill_launch(&dev->dev), &hsink)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      cs->current = (uint32_t *)((uint8_t *)cs->current + hsink.length);
      cs->weak_barrier_end = cs->current;
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;

      const bool can_overlap =
         s && s->info.stage == MESA_SHADER_COMPUTE && linked &&
         !cmd->state.cs.descriptors.root.cs.trace_rays_addr &&
         MAX3(s->b.info.scratch_size, linked->b.scratch_size,
              linked->b.agx3_spectpr_scratch_size) <=
            HK_M5_OVERLAP_MAX_SCRATCH_B &&
         agx_chip_elide_app_dispatch_barrier(dev->dev.chip);
      struct hk_g17p_pending_indirect entry = {
         .launch = program.launch,
         .geometry_va = geometry_va,
         .can_overlap = can_overlap,
      };
      util_dynarray_append(&cs->pending_indirect, entry);
      cs->stats.cmds++;
      return;
   }

   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cs->current,
      .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
   };

   if (indirect) {
      if (grid.mode == AGX_CDM_MODE_INDIRECT_LOCAL) {
         if (!agx3_g17p_native_indirect_compute_launch_append(
                &program.launch, grid.ptr, 0, &sink)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
      } else if (!hk_g17p_append_indirect_launch(cmd, cs, grid, local_size,
                                                 sparse_map_addr, &program,
                                                 &sink)) {
         return;
      }

      if (unlikely(late_lazy)) {
         struct hk_api_shader *api = cmd->state.cs.shader;
         assert(sink.length >= AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);
         struct hk_lazy_twin_site site = {
            .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT,
            .ref = api->lazy_twin_ref,
            .cs = cs,
            .record =
               sink.data + sink.length - AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE,
            .needs_border = api->border_source != NULL,
            .needs_minmax = api->minmax_source != NULL,
            .lod_bias_trigger_mask = api->lod_bias_source ? api->lod_bias_trigger_mask : 0,
            .needs_long_texel = api->long_texel_source != NULL,
            .min_lod_unemulated_mask =
               api->min_lod_source ? (api->min_lod_candidate_mask & ~api->min_lod_emulated_mask) : 0,
            .root_gpu = root_ptr,
            .root_cpu = cmd->state.cs.descriptors.uploaded_root.cpu,
            .root_size = cmd->state.cs.descriptors.uploaded_root_size,
            .comp = {
               .texture_pointers = texture_pointers,
               .local_size = {local_size.x, local_size.y, local_size.z},
               .g15_hal200_launch = agx_dev_g15_spill_launch(&dev->dev),
            },
         };
         hk_cmd_lazy_twin_site_init_minmax(
            cmd, &site, &cmd->state.cs.descriptors, api->minmax_set_mask);
         hk_cmd_buffer_note_lazy_twin_site(cmd, &site);
      }
      cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
      /* The indirect pair ends in the deferred launch's own weak ordering
       * barrier (agx3_g17p_native_indirect_compute_dispatch_append passes
       * flags 0).  Record it exactly as the direct path does, so a following
       * hk_cdm_cache_flush() strengthens that record in place instead of
       * appending a second barrier after it: two adjacent barriers with no
       * launch between them is a shape Apple's CDM emitter never produces and
       * the G17P stream oracle rejects. */
      cs->weak_barrier_end = cs->current;
      cs->app_dispatch_end = NULL;
      cs->overlap_precomp_end = NULL;
      cs->stats.cmds++;
      return;
   }

   if (cmd->m5_rt_capture) {
      /* Single-kick vkCmdTraceRays* (hk_cmd_trace_rays.c): capture each
       * kernel's 44-byte direct launch + trailing barrier as a template the
       * select kernel copies into the linked stream slot. Template it as a 3D
       * grid so word 0 preserves the 2D/3D bits; the select kernel clears them
       * for 1D launches and fills the sizes. */
      const struct agx3_compute_direct_grid tmpl = {
         .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
         .size = {local_size.x, 2 * local_size.y, 2 * local_size.z},
         .local_size = {local_size.x, local_size.y, local_size.z},
         .dimensions = 3,
      };
      struct agx3_compute_dispatch_sink capture = {
         .data = cmd->m5_rt_capture,
         .capacity = AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE,
      };
      if (!hk_agx3_g17p_native_compute_dispatch_append_with_barrier(
             &program.launch, &tmpl, 0,
             agx_dev_g15_spill_launch(&dev->dev), &capture) ||
          capture.length != AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      if (unlikely(late_lazy)) {
         struct hk_api_shader *api = cmd->state.cs.shader;
         struct hk_lazy_twin_site site = {
            .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT,
            .ref = api->lazy_twin_ref,
            .cs = cs,
            .record = capture.data,
            .needs_border = api->border_source != NULL,
            .needs_minmax = api->minmax_source != NULL,
            .lod_bias_trigger_mask = api->lod_bias_source ? api->lod_bias_trigger_mask : 0,
            .needs_long_texel = api->long_texel_source != NULL,
            .min_lod_unemulated_mask =
               api->min_lod_source
                  ? (api->min_lod_candidate_mask & ~api->min_lod_emulated_mask)
                  : 0,
            .root_gpu = root_ptr,
            .root_cpu = cmd->state.cs.descriptors.uploaded_root.cpu,
            .root_size = cmd->state.cs.descriptors.uploaded_root_size,
            .comp = {
               .texture_pointers = texture_pointers,
               .global_size = {tmpl.size[0], tmpl.size[1], tmpl.size[2]},
               .local_size = {local_size.x, local_size.y, local_size.z},
               .g15_hal200_launch = agx_dev_g15_spill_launch(&dev->dev),
            },
         };
         hk_cmd_lazy_twin_site_init_minmax(
            cmd, &site, &cmd->state.cs.descriptors, api->minmax_set_mask);
         hk_cmd_buffer_note_lazy_twin_site(cmd, &site);
      }
      cmd->m5_rt_captured = true;
      return;
   }

   const uint8_t dimensions =
      grid.count[2] != 1 || local_size.z != 1
         ? 3
         : grid.count[1] != 1 || local_size.y != 1 ? 2 : 1;
   const struct agx3_compute_direct_grid direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {grid.count[0], grid.count[1], grid.count[2]},
      .local_size = {local_size.x, local_size.y, local_size.z},
      .dimensions = dimensions,
   };

   /* Every launch already ends in a barrier record; the only open question is
    * its flags. This path passes 0, a barrier that orders the launches but
    * does not make the producer's writes visible to the consumer. Every other
    * compute path in the driver flushes: hk_dispatch_with_usc_launch() calls
    * hk_cdm_cache_flush() after each AGX2 launch (or defers it until the next
    * barrier, non-deferred launch, or stream close on AGX_CAP_CDM_DEFER_FLUSH
    * chips), and hk_dispatch_precomp_g17p()
    * passes Apple's witnessed strong value 5 for AGX_BARRIER_ALL. So the
    * "flush after every launch" policy hk_cdm_cache_flush() documents is not
    * actually held on the one path every API dispatch and every vk_meta copy,
    * fill and buffer update on G17P goes through.
    *
    * A missing write->read dependency here is invisible until two dispatches
    * in one CDM stream are producer and consumer, which is exactly the shape
    * of the G17P meta copy paths: the compressed copies emit one dispatch per
    * block with nothing in between, and merge_control_streams() concatenates
    * adjacent CDM streams at hk_EndCommandBuffer, so independent copies share
    * a stream too.
    *
    * Whether this weak shape explains the Hyprland GMMU read fault that
    * ZINK_DEBUG=sync cures is unproven.
    */
   const uint8_t barrier_flags = 0;

   /* Two application dispatches in a row need no barrier between them: drop
    * the previous one's weak tail, which nothing else has followed or
    * strengthened, and let this launch's own tail end the stream instead.
    * Indirect launches (which use a separate grid-helper launch on G17P,
    * unlike M5's single-record hardware indirect launch in
    * hk_dispatch_m5_native()), ray-tracing pipeline launches, and kernels
    * with a large per-thread scratch frame keep their barrier.
    *
    * Ray-query kernels overlap like any other: nothing a Gen1 native query
    * writes is shared between launches. Its traversal state goes to the SCS
    * stacks the kernel allocates for the kick, whose slots are addressed by
    * resident warp/lane, so two resident warps never share one. Its launch
    * context is in a uniform block each launch uploads for itself
    * (hk_gen1_upload_rq_uniforms()), and the state image and AS table it
    * reads are the same for every launch and never written by a query. */
   const bool overlap_meta =
      cmd->state.meta_overlap && linked &&
      MAX3(s->b.info.scratch_size, linked->b.scratch_size,
           linked->b.agx3_spectpr_scratch_size) <=
         HK_M5_OVERLAP_MAX_SCRATCH_B &&
      agx_chip_elide_app_dispatch_barrier(dev->dev.chip);
   const bool app_dispatch =
      s && s->info.stage == MESA_SHADER_COMPUTE &&
      (overlap_meta ||
       (!cmd->state.cs.descriptors.root.cs.trace_rays_addr &&
        ((!cmd->in_meta && linked &&
          MAX3(s->b.info.scratch_size, linked->b.scratch_size,
               linked->b.agx3_spectpr_scratch_size) <=
             HK_M5_OVERLAP_MAX_SCRATCH_B &&
          agx_chip_elide_app_dispatch_barrier(dev->dev.chip)) ||
         /* An acceleration-structure build orders every launch that depends on
          * another with a pipeline barrier, which strengthens the earlier
          * launch's tail; launches with none between them (one step of several
          * builds, the fills after the leaves) run side by side. */
         cmd->state.as_build_recording)));
   const bool elide_prev =
      (app_dispatch && cs->app_dispatch_end &&
       cs->current == cs->app_dispatch_end) ||
      (overlap_meta && cs->overlap_precomp_end &&
       cs->current == cs->overlap_precomp_end);
   if (elide_prev && cs->current == cs->weak_barrier_end) {
      cs->current = (uint32_t *)((uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE);
      sink.data = (uint8_t *)cs->current;
      sink.capacity += AGX3_CDM_BARRIER_SIZE;
   }

   if (!hk_agx3_g17p_native_compute_dispatch_append_with_barrier(
          &program.launch, &direct, barrier_flags,
             agx_dev_g15_spill_launch(&dev->dev), &sink)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   if (unlikely(late_lazy)) {
      struct hk_api_shader *api = cmd->state.cs.shader;
      struct hk_lazy_twin_site site = {
         .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT,
         .ref = api->lazy_twin_ref,
         .cs = cs,
         .record = sink.data,
         .needs_border = api->border_source != NULL,
         .needs_minmax = api->minmax_source != NULL,
         .lod_bias_trigger_mask = api->lod_bias_source ? api->lod_bias_trigger_mask : 0,
         .needs_long_texel = api->long_texel_source != NULL,
         .min_lod_unemulated_mask =
            api->min_lod_source ? (api->min_lod_candidate_mask & ~api->min_lod_emulated_mask) : 0,
         .root_gpu = root_ptr,
         .root_cpu = cmd->state.cs.descriptors.uploaded_root.cpu,
         .root_size = cmd->state.cs.descriptors.uploaded_root_size,
         .comp = {
            .texture_pointers = texture_pointers,
            .global_size = {grid.count[0], grid.count[1], grid.count[2]},
            .local_size = {
               cmd->state.cs.lazy_unsplit_local[0]
                  ? cmd->state.cs.lazy_unsplit_local[0]
                  : local_size.x,
               cmd->state.cs.lazy_unsplit_local[0]
                  ? cmd->state.cs.lazy_unsplit_local[1]
                  : local_size.y,
               cmd->state.cs.lazy_unsplit_local[0]
                  ? cmd->state.cs.lazy_unsplit_local[2]
                  : local_size.z,
            },
            .coalesced_local = cmd->state.cs.lazy_coalesced_local,
            .split_local = cmd->state.cs.lazy_split_local,
            .in_threads = cmd->state.cs.lazy_in_threads,
            .g15_hal200_launch = agx_dev_g15_spill_launch(&dev->dev),
         },
      };
      hk_cmd_lazy_twin_site_init_minmax(cmd, &site, &cmd->state.cs.descriptors,
                                        api->minmax_set_mask);
      hk_cmd_buffer_note_lazy_twin_site(cmd, &site);
   }

   cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
   if (barrier_flags == 0x5) {
      hk_cdm_note_g17p_inline_strong_tail(cmd, cs);
   } else {
      cs->weak_barrier_end = cs->current;
   }
   cs->app_dispatch_end = app_dispatch ? cs->current : NULL;
   cs->overlap_precomp_end = overlap_meta ? cs->current : NULL;
   cs->stats.cmds++;
}

bool
hk_g18g_descriptor_set_slice(enum agx_chip chip,
                             const struct hk_descriptor_state *descriptors,
                             unsigned set_idx, uint32_t offset_B,
                             uint32_t size_B, const uint8_t **out_ptr,
                             bool *out_native_sampler_indices)
{
   if (set_idx >= HK_MAX_SETS ||
       (descriptors->buffer_active & BITFIELD_BIT(set_idx)))
      return false;

   const uint8_t *base = NULL;
   uint32_t total_size = 0;
   bool native_sampler_indices = false;

   if ((descriptors->push_active & BITFIELD_BIT(set_idx)) &&
       descriptors->push[set_idx]) {
      const struct hk_push_descriptor_set *push = descriptors->push[set_idx];
      if (push->layout_flags &
          VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT)
         return false;
      base = push->data;
      total_size = MIN2(push->size, (uint32_t)sizeof(push->data));
      native_sampler_indices = agx_chip_agx3_path(chip);
   } else if (descriptors->sets[set_idx]) {
      const struct hk_descriptor_set *set = descriptors->sets[set_idx];
      if (!set->mapped_ptr || !set->layout ||
          (set->layout->vk.flags &
           VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT))
         return false;
      base = set->mapped_ptr;
      total_size = set->size;
      native_sampler_indices = set->layout->native_sampler_indices;
   } else {
      return false;
   }

   if (offset_B > total_size || total_size - offset_B < size_B)
      return false;

   *out_ptr = base + offset_B;
   if (out_native_sampler_indices)
      *out_native_sampler_indices = native_sampler_indices;
   return true;
}

void
hk_dispatch_g17g_native(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_shader *s, struct agx_grid grid,
                        struct agx_workgroup local_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_linked_shader *linked = s ? s->only_linked : NULL;
   if (s && !linked && s->info.stage == MESA_SHADER_VERTEX)
      linked = cmd->state.gfx.linked[MESA_SHADER_VERTEX];
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);
   const bool internal = s && s->info.stage != MESA_SHADER_COMPUTE;
   const uint32_t scratch_bytes =
      (s && linked)
         ? MAX3(s->b.info.scratch_size, linked->b.scratch_size,
                MAX2(s->b.info.agx3_spectpr_scratch_size,
                     linked->b.agx3_spectpr_scratch_size))
         : 0;
   const uint32_t max_spill = g18 ? (1u << 16) : AGX3_G17P_MAX_SPILL_B;
   const bool g18_indirect = g18 && agx_is_indirect(grid);
   const bool sparse_indirect =
      g18_indirect && !internal &&
      cmd->state.cs.descriptors.root.cs.grid_helper_sparse_map_addr != 0;
   if (!agx_chip_m5_paths(dev->dev.chip) || cs->type != HK_CS_CDM ||
       (g18 && cs->g18_dispatch_sealed) ||
       !hk_g17p_compute_shader_supported(&dev->dev, s, linked, max_spill) ||
       (!g18 && (internal || s->b.info.local_size)) ||
       (internal && s->info.stage != MESA_SHADER_VERTEX && s->data_size) ||
       (!g18 && agx_is_indirect(grid)) ||
       (g18_indirect && (!grid.ptr || sparse_indirect)) ||
       s->b.info.uses_ray_traversal ||
       (g18 && (s->b.info.nr_preamble_gprs ||
                (scratch_bytes && !agx_g18_compute_resources(&dev->dev)) ||
                scratch_bytes > max_spill ||
                s->b.info.local_size > 32768u)) ||
       (g18 && s->info.g18_unlowered_image) ||
       s->info.agx3_txf_texture_valid ||
       (s->info.agx3_storage_image_valid && !g18) ||
       s->info.agx3_sampled_storage_valid || s->info.agx3_indexed_storage_valid ||
       (grid.mode != AGX_CDM_MODE_INDIRECT_LOCAL &&
        (!local_size.x || !local_size.y || !local_size.z ||
         (uint64_t)local_size.x * local_size.y * local_size.z > 1024))) {
      mesa_loge(
         "AGX3 native compute: unsupported shader or indirect/shared-memory launch"
         " (stage=%u indirect=%u scratch %u/%u, spectpr scratch %u, preamble GPRs %u,"
         " unlowered image access %d, shared memory %u B)",
         s ? s->info.stage : 0, agx_is_indirect(grid),
         s ? s->b.info.scratch_size : 0, linked ? linked->b.scratch_size : 0,
         s ? s->b.info.agx3_spectpr_scratch_size : 0,
         s ? s->b.info.nr_preamble_gprs : 0,
         s ? s->info.g18_unlowered_image : 0, s ? s->b.info.local_size : 0);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (!agx_is_indirect(grid) &&
       (!grid.count[0] || !grid.count[1] || !grid.count[2]))
      return;

   struct hk_descriptor_state *descriptors =
      internal ? &cmd->state.gfx.descriptors : &cmd->state.cs.descriptors;
   if (!internal) {
      descriptors->root.cs.constant_data_addr = s->data_size
         ? hk_pool_upload(cmd, s->data_ptr, s->data_size, HK_MIN_UBO_ALIGNMENT)
         : 0;
      if (s->data_size && !descriptors->root.cs.constant_data_addr) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
   }
   const uint64_t root = internal
      ? cmd->state.gfx.root
      : hk_cmd_buffer_upload_compute_root(cmd, s);
   uint64_t texture_pointers = 0;
   if (s->info.agx3_indexed_sampler_valid) {
      /* The sampled-image heap may be a chunked table (no single BO): its
       * fixed base_va is the heap address, as on the M5 path. */
      if (!dev->sampled_images.base_va ||
          !dev->samplers.table.bo || !dev->samplers.table.bo->va) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      const uint64_t pointers[] = {
         dev->sampled_images.base_va,
         dev->samplers.table.bo->va->addr,
      };
      texture_pointers = hk_pool_upload(cmd, pointers, sizeof(pointers), 8);
      if (dev->sampled_images.bo)
         hk_cmd_buffer_retain_bo(cmd, dev->sampled_images.bo);
      hk_cmd_buffer_retain_bo(cmd, dev->samplers.table.bo);
   }
   if (g18 && s->info.agx3_storage_image_valid &&
       s->info.agx3_g18_tables_valid) {
      /* Textures + storage images: build the texture-state and sampler
       * tables from the bound sets (agx_nir_lower_g18g_combined_tables).
       * Entry 0 of the sampler table is the Gen5 texel-fetch sampler
       * (clamp-to-border transparent black) so out-of-bounds image_load and
       * texture_load return (0, 0, 0, 1) instead of clamping to edge. */
      const struct agx_g18g_table_binding *t = &s->info.agx3_g18_tables;
      uint8_t tex[AGX_G18G_TABLE_MAX_TEXTURES][32];
      uint8_t smp[AGX_G18G_TABLE_MAX_SAMPLERS][32];
      struct hk_native_sampler_descriptor txf;
      if (!hk_pack_native_txf_sampler(dev->dev.chip, &txf)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      STATIC_ASSERT(sizeof(txf) == sizeof(smp[0]));
      memset(smp, 0, sizeof(smp));
      memcpy(smp[0], &txf, sizeof(txf));
      bool ok =
         t->texture_count && t->texture_count <= AGX_G18G_TABLE_MAX_TEXTURES &&
         t->sampler_count < AGX_G18G_TABLE_MAX_SAMPLERS &&
         (!t->sampler_count ||
          (dev->samplers.table.map && dev->samplers.table.desc_size == 32));
      for (unsigned i = 0; ok && i < t->texture_count; ++i) {
         const struct agx_g18g_table_entry *e = &t->textures[i];
         const uint8_t *src;
         /* The tables snapshot set memory when the dispatch is recorded:
          * accept bound sets (non-UAB) and inline push descriptor sets,
          * refusing sets that may legally change after binding. */
         if (!hk_g18g_descriptor_set_slice(dev->dev.chip, descriptors, e->set,
                                           e->offset_B, 32, &src, NULL))
            ok = false;
         else
            memcpy(tex[i], src, 32);
      }
      for (unsigned i = 0; ok && i < t->sampler_count; ++i) {
         const struct agx_g18g_table_entry *e = &t->samplers[i];
         const uint8_t *src;
         bool native_sampler_indices;
         uint16_t published;
         const uint32_t slice_size =
            e->alt_border == AGX_G18G_ALT_BORDER_UNBIASED ? 16
            : e->alt_border == AGX_G18G_ALT_BORDER_BIASED ? 6
                                                          : sizeof(published);
         if (!hk_g18g_descriptor_set_slice(dev->dev.chip, descriptors, e->set,
                                           e->offset_B, slice_size, &src,
                                           &native_sampler_indices)) {
            ok = false;
            break;
         }
         memcpy(&published, src, sizeof(published));
         if (e->alt_border != AGX_G18G_ALT_BORDER_NONE) {
            STATIC_ASSERT(offsetof(struct hk_sampled_image_descriptor_sw,
                                   g17p.unbiased_sampler_index) == 0 &&
                          offsetof(struct hk_sampled_image_descriptor_sw,
                                   sampler_index) == 8 &&
                          offsetof(struct hk_sampled_image_descriptor_sw,
                                   clamp_0_sampler_index_or_negative) == 10 &&
                          offsetof(struct hk_sampled_image_descriptor_sw,
                                   lod_bias_fp16) == 12 &&
                          offsetof(struct hk_sampled_image_descriptor_sw,
                                   min_lod_fp16) == 14);
            const uint32_t flags_off =
               e->alt_border == AGX_G18G_ALT_BORDER_UNBIASED ? 10 : 2;
            const uint32_t alt_off =
               e->alt_border == AGX_G18G_ALT_BORDER_UNBIASED ? 14 : 4;
            uint16_t flags;
            memcpy(&flags, src + flags_off, sizeof(flags));
            if ((flags & (0x8000u | HK_BORDER_CLAMP_1_ALT_BIT)) ==
                HK_BORDER_CLAMP_1_ALT_BIT)
               memcpy(&published, src + alt_off, sizeof(published));
         }
         if (e->clamp_0) {
            if ((int16_t)published < 0)
               continue;
            published &= HK_BORDER_INDEX_MASK;
         }
         const uint16_t native =
            hk_sampler_heap_index(native_sampler_indices, published);
         if (native >= dev->samplers.table.alloc) {
            ok = false;
            break;
         }
         memcpy(smp[1 + i],
                (const uint8_t *)dev->samplers.table.map + native * 32u, 32);
      }
      if (!ok) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      const uint64_t tex_va =
         hk_pool_upload(cmd, tex, 32u * t->texture_count, 64);
      const uint64_t smp_va =
         hk_pool_upload(cmd, smp, 32u * (1u + t->sampler_count), 64);
      const uint64_t pointers[2] = {tex_va, smp_va};
      texture_pointers = tex_va && smp_va
                            ? hk_pool_upload(cmd, pointers, sizeof(pointers), 8)
                            : 0;
      if (!texture_pointers) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
   } else if (g18 && s->info.agx3_storage_image_valid) {
      /* One image, or several in one set: the table in the descriptor set
       * (the resolved PBE, or {texture, PBE} pairs) and the G18G
       * write-state record. */
      const unsigned table_set = s->info.agx3_storage_image.set;
      if (table_set >= HK_MAX_SETS) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      const uint64_t set_address = descriptors->root.sets[table_set];
      const uint32_t set_size = descriptors->set_sizes[table_set];
      /* Read-write: the {texture, PBE} pair as Gallium's two-entry table. */
      const uint32_t pbe_offset =
         s->info.agx3_storage_image.write_only
            ? s->info.agx3_storage_image.pbe_offset_B
            : s->info.agx3_storage_image.texture_offset_B;
      const uint32_t table_size =
         s->info.agx3_storage_image.table_size_B
            ? s->info.agx3_storage_image.table_size_B
            : (s->info.agx3_storage_image.write_only ? 32 : 64);
      if (!set_address || pbe_offset > set_size ||
          set_size - pbe_offset < table_size) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      /* Use the Gen5 texel-fetch sampler (clamp-to-border transparent black)
       * for shaders that perform image loads so out-of-bounds reads return
       * (0, 0, 0, 1) rather than clamping to the edge texel; write-only
       * storage images retain the native write-state record. */
      struct hk_native_sampler_descriptor txf;
      const void *state1 = hk_g18g_write_state1;
      size_t state1_size = sizeof(hk_g18g_write_state1);
      if (!s->info.agx3_storage_image.write_only) {
         if (!hk_pack_native_txf_sampler(dev->dev.chip, &txf)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         state1 = &txf;
         state1_size = sizeof(txf);
      }
      const uint64_t write_state = hk_pool_upload(cmd, state1, state1_size, 32);
      const uint64_t pointers[2] = {set_address + pbe_offset, write_state};
      texture_pointers =
         write_state ? hk_pool_upload(cmd, pointers, sizeof(pointers), 8) : 0;
      if (!texture_pointers) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
   }
   if (!root || (s->info.agx3_indexed_sampler_valid && !texture_pointers)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   const uint64_t shader_va = linked->b.bo->va->addr + linked->b.entry_offset;
   const uint32_t threadgroup_bytes =
      s->b.info.local_size ? MAX2(256u, ALIGN_POT(s->b.info.local_size, 64u))
                           : 0;
   const uint32_t compiler_d = (uint32_t)s->b.info.agx3_staging_halfs * 2;
   const uint8_t ckey_flags = s->b.info.agx3_staging_known ? 1u : 0u;
   struct agx_ptr program_t = {0};
   struct agx3_compute_program launch;
   struct agx3_g17p_native_compute_program_desc launch_desc = {
      .chip = AGX_CHIP_G17G,
      .shader_va = shader_va,
   };
   bool g18_fast_hit = false;
   struct g18_cs_cache *g18_cs_cache = NULL;
   struct hk_rt_stack_replay *rt_replay = NULL;

   if (g18 && !internal && !texture_pointers && !cmd->rt_stack_replay_size &&
       cmd->g17p_cs_cache.valid && cmd->g17p_cs_cache.s == s &&
       cmd->g17p_cs_cache.linked == linked &&
       cmd->g17p_cs_cache.texture_pointers == 0 &&
       cmd->g17p_cs_cache.non_push_generation ==
          cmd->state.cs.descriptors.non_push_generation &&
       cmd->state.cs.descriptors.push_dirty == 0) {
      g18_cs_cache = hk_g18_cs_cache_get(sizeof(*g18_cs_cache));
      if (g18_cs_cache && g18_cs_cache->instance_id == 0)
         g18_cs_cache->instance_id =
            p_atomic_inc_return(&hk_g18_cs_cache_instance_seq);
      const struct hk_g17p_compute_launch_cache *fcache = &cmd->g17p_cs_cache;
      if (g18_cs_cache && fcache->loader == g18_cs_cache &&
          fcache->g18_cache_instance_id != 0 &&
          g18_cs_cache->instance_id == fcache->g18_cache_instance_id) {
         const unsigned fslot = fcache->kind & 31u;
         const struct g18_cs_cache_entry *ce = &g18_cs_cache->entries[fslot];
         const unsigned rc = fcache->range_count;
         if (ce->valid && ce->gen == fcache->g18_entry_gen &&
             ce->key.shader_va == shader_va &&
             ce->key.shader_binary_size == linked->b.size &&
             ce->key.scratch_size == scratch_bytes &&
             ce->key.compiler_d == compiler_d &&
             ce->key.threadgroup_memory_size_B == threadgroup_bytes &&
             ce->key.nr_gprs == linked->b.nr_gprs &&
             ce->key.flags == ckey_flags &&
             ce->key.range_count == rc && rc <= AGX3D_IOTO_PATCH_MAX_RANGES &&
             ce->len > 0 && ce->len <= sizeof(g18_cs_cache->bytes[0])) {
            const uint64_t delta = root - fcache->root_ptr;
            const uint32_t rmask = fcache->root_range_mask;
            uint64_t fast_addrs[AGX3D_IOTO_PATCH_MAX_RANGES];
            bool ok = true;
            for (unsigned r = 0; r < rc; ++r) {
               const bool is_root = (rmask & BITFIELD_BIT(r)) != 0;
               const uint64_t addr =
                  fcache->ranges[r].address + (is_root ? delta : 0);
               fast_addrs[r] = addr;
               if ((uint32_t)(addr >> 32) != ce->key.hi[r]) {
                  ok = false;
                  break;
               }
               if (is_root) {
                  const uint32_t lo = (uint32_t)addr;
                  const uint32_t bytes = (uint32_t)ce->key.size_halfs[r] * 2u;
                  if (lo <= 0xffffu || bytes > UINT32_MAX - lo) {
                     ok = false;
                     break;
                  }
               }
            }
            if (ok)
               ok = agx3d_ioto_ranges_match_patch(&ce->patch, fast_addrs, rc);
            if (ok) {
               program_t = hk_pool_usc_alloc(cmd, ce->len,
                                             AGX_IOTO_PROGRAM_ALIGNMENT);
               if (!program_t.cpu) {
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_OUT_OF_DEVICE_MEMORY);
                  return;
               }
               if (!agx_va_in_usc_window(&dev->dev, program_t.gpu) ||
                   !agx_va_in_usc_window(&dev->dev, shader_va) ||
                   linked->b.size >
                      AGX_USC_WINDOW_SIZE - (shader_va - dev->dev.shader_base)) {
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_FEATURE_NOT_PRESENT);
                  return;
               }
               if (likely(cmd->uploader.usc.cpu_cached)) {
                  uint8_t *dst = program_t.cpu;
                  memcpy(dst, g18_cs_cache->bytes[fslot], ce->len);
                  agx3d_ioto_apply_range_patch(dst, &ce->patch, fast_addrs);
               } else {
                  hk_g18_cs_patch_uncached(program_t.cpu,
                                           g18_cs_cache->bytes[fslot], ce->len,
                                           &ce->patch, fast_addrs);
               }
               launch_desc.program_va = program_t.gpu;
               if (!agx3_cdm_direct_template_sources_compute(
                      s->b.info.uses_resource_info_query, false, false,
                      &launch_desc.launch_sources) ||
                   !agx3_g17g_native_compute_program_bind(&launch_desc,
                                                          &launch)) {
                  vk_command_buffer_set_error(&cmd->vk,
                                              VK_ERROR_FEATURE_NOT_PRESENT);
                  return;
               }
               g18_fast_hit = true;
            }
         }
      }
   }

   if (!g18_fast_hit) {
      struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
      struct hk_g17p_compute_range_meta range_meta;
      size_t range_count;
      const bool ranges_ok = internal
         ? hk_g17p_internal_graphics_uniform_ranges(cmd, s, linked, root,
                                                    texture_pointers, ranges,
                                                    &range_count)
         : hk_g17p_compute_uniform_ranges(dev->dev.chip, cmd, s, root,
                                          texture_pointers, ranges,
                                          &range_count,
                                          g18 ? &range_meta : NULL);
      if (!ranges_ok) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      struct agx3_g17p_graphics_program_desc desc = {
         .shader_va = shader_va,
         .uniform_ranges = ranges, .uniform_range_count = range_count,
         .shader_binary_size = linked->b.size,
         .scratch_size = g18 ? scratch_bytes : 0,
         .nr_gprs = linked->b.nr_gprs,
         .compiler_d_valid = s->b.info.agx3_staging_known,
         .compiler_d = compiler_d,
         .threadgroup_memory_size_B = threadgroup_bytes,
      };
      struct agx3_g17p_graphics_program program;
      bool generated = false;
      bool g18_cached_hit = false;
      unsigned g18_cache_slot = 0;
      uint64_t g18_cache_gen = 0;
      uint64_t range_addrs[AGX3D_IOTO_PATCH_MAX_RANGES];
      uint16_t range_sizes[AGX3D_IOTO_PATCH_MAX_RANGES];
      bool ccache_eligible = false;

      if (g18) {
         hk_m5_compute_program_desc_set_device(dev, &desc);
         ccache_eligible = !desc.cprog_inputs &&
                           desc.constant_program.code_size == 0 &&
                           range_count <= AGX3D_IOTO_PATCH_MAX_RANGES;
         if (ccache_eligible) {
            for (unsigned r = 0; r < range_count; ++r) {
               const uint64_t addr = ranges[r].address;
               const uint16_t sz = ranges[r].size_halfs;
               const uint32_t lo = (uint32_t)addr;
               const uint32_t bytes = (uint32_t)sz * 2u;
               if (sz == 0 || (sz & 1u) != 0 || lo <= 0xffffu ||
                   bytes > UINT32_MAX - lo) {
                  ccache_eligible = false;
                  break;
               }
               range_addrs[r] = addr;
               range_sizes[r] = sz;
            }
         }
         if (ccache_eligible) {
            if (!g18_cs_cache) {
               g18_cs_cache = hk_g18_cs_cache_get(sizeof(*g18_cs_cache));
               if (g18_cs_cache && g18_cs_cache->instance_id == 0)
                  g18_cs_cache->instance_id =
                     p_atomic_inc_return(&hk_g18_cs_cache_instance_seq);
            }
            ccache_eligible = g18_cs_cache != NULL;
         }
         if (ccache_eligible) {
            const unsigned start = g18_cs_cache->last & 31u;
            for (unsigned step = 0; step < 32; ++step) {
               const unsigned e = (start + step) & 31u;
               const struct g18_cs_cache_entry *ce = &g18_cs_cache->entries[e];
               if (!ce->valid || ce->len > sizeof(program.bytes) ||
                   ce->key.shader_va != desc.shader_va ||
                   ce->key.range_count != (uint8_t)range_count ||
                   ce->key.shader_binary_size != desc.shader_binary_size ||
                   ce->key.scratch_size != desc.scratch_size ||
                   ce->key.compiler_d != desc.compiler_d ||
                   ce->key.threadgroup_memory_size_B != desc.threadgroup_memory_size_B ||
                   ce->key.usc_clusters != desc.usc_clusters ||
                   ce->key.nr_gprs != desc.nr_gprs ||
                   ce->key.flags != ckey_flags)
                  continue;
               bool ranges_match = true;
               for (unsigned r = 0; r < range_count; ++r) {
                  if (ce->key.start_halfs[r] != ranges[r].start_halfs ||
                      ce->key.size_halfs[r] != range_sizes[r] ||
                      ce->key.hi[r] != (uint32_t)(range_addrs[r] >> 32)) {
                     ranges_match = false;
                     break;
                  }
               }
               if (!ranges_match ||
                   !agx3d_ioto_ranges_match_patch(&ce->patch, range_addrs,
                                                  range_count))
                  continue;
               g18_cs_cache->last = (uint8_t)e;
               g18_cache_slot = e;
               g18_cache_gen = ce->gen;
               generated = true;
               g18_cached_hit = true;
               break;
            }
         }
         if (g18 && cmd->rt_stack_replay_size) {
            if (range_count > HK_G17P_COMPUTE_MAX_RANGES) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_FEATURE_NOT_PRESENT);
               return;
            }
            rt_replay = calloc(1, sizeof(*rt_replay));
            if (!rt_replay) {
               vk_command_buffer_set_error(&cmd->vk,
                                           VK_ERROR_OUT_OF_HOST_MEMORY);
               return;
            }
            rt_replay->stack_bytes = cmd->rt_stack_replay_size;
            rt_replay->orig_root_va = root;
            rt_replay->root = descriptors->root;
            memcpy(rt_replay->ranges, ranges,
                   range_count * sizeof(ranges[0]));
            rt_replay->range_count = (uint8_t)range_count;
            rt_replay->root_range_mask = range_meta.root_range_mask;
            rt_replay->shader_va = desc.shader_va;
            rt_replay->shader_binary_size = desc.shader_binary_size;
            rt_replay->scratch_size = desc.scratch_size;
            rt_replay->nr_gprs = desc.nr_gprs;
            rt_replay->compiler_d_valid = desc.compiler_d_valid;
            rt_replay->compiler_d = desc.compiler_d;
            rt_replay->threadgroup_memory_size_B =
               desc.threadgroup_memory_size_B;
            rt_replay->usc_clusters = desc.usc_clusters;
            rt_replay->uses_resource_info_query =
               s->b.info.uses_resource_info_query;
         }
      }

      /* Pool the Ioto program: the command buffer's USC pool sub-allocates
       * (bump pointer, no kernel ioctl) instead of creating a BO per dispatch.
       * Cached G18G hits know their exact byte length up front; misses reserve
       * the worst-case bound and reclaim the unused tail after copying so
       * CPU-cached USC publication does not clean kilobytes of untouched tail. */
      const uint32_t alloc_size = g18_cached_hit
         ? g18_cs_cache->entries[g18_cache_slot].len
         : AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE;
      program_t = hk_pool_usc_alloc(cmd, alloc_size,
                                    AGX_IOTO_PROGRAM_ALIGNMENT);
      if (!program_t.cpu) {
         free(rt_replay);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      if (!agx_va_in_usc_window(&dev->dev, program_t.gpu) ||
          !agx_va_in_usc_window(&dev->dev, shader_va) ||
          linked->b.size > AGX_USC_WINDOW_SIZE - (shader_va - dev->dev.shader_base)) {
         free(rt_replay);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      desc.program_va = program_t.gpu;
      launch_desc.program_va = program_t.gpu;

      struct agx3_g17p_graphics_program_template *g18_tmpl = NULL;
      if (g18) {
         if (!g18_cached_hit) {
            if (ccache_eligible)
               g18_tmpl = malloc(sizeof(*g18_tmpl));
            if (g18_tmpl) {
               struct agx3_g17p_graphics_program_desc tmpl_desc = desc;
               tmpl_desc.patchable = true;
               generated = agx3_g18g_compute_program_template_generate(
                  &tmpl_desc, g18_tmpl);
            } else {
               generated = agx3_g18g_compute_program_generate(&desc, &program);
            }
         }
      } else {
         generated = hk_m5_compute_program_generate(dev, &desc, &program);
      }
      if (!generated ||
          !agx3_cdm_direct_template_sources_compute(s->b.info.uses_resource_info_query,
                                                    false, false, &launch_desc.launch_sources) ||
          !agx3_g17g_native_compute_program_bind(&launch_desc, &launch)) {
         free(g18_tmpl);
         free(rt_replay);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      if (g18 && !g18_cached_hit) {
         const struct agx3_g17p_graphics_program *src_prog =
            g18_tmpl ? &g18_tmpl->program : &program;
         struct util_dynarray code;
         util_dynarray_init(&code, NULL);
         memcpy(util_dynarray_grow_bytes(&code, 1, src_prog->length),
                src_prog->bytes, src_prog->length);
         const struct agx3_transcode_ioto ioto = {
            .api_program = true,
            .shader_gprs = linked->b.nr_gprs,
         };
         const char *why = NULL;
         unsigned at = 0;
         unsigned reloc_offsets[AGX3D_IOTO_PATCH_MAX_SITES];
         const bool use_relocs =
            g18_tmpl && g18_tmpl->relocation_count <= AGX3D_IOTO_PATCH_MAX_SITES;
         if (use_relocs) {
            for (unsigned k = 0; k < g18_tmpl->relocation_count; ++k)
               reloc_offsets[k] = (unsigned)g18_tmpl->relocations[k].offset;
         }
         const bool transcoded = use_relocs
            ? agx3_transcode_agx3d_ioto_with_offsets(
                 &code, 0, &ioto, reloc_offsets, g18_tmpl->relocation_count,
                 &why, &at)
            : agx3_transcode_agx3d_ioto(&code, 0, &ioto, &why, &at);
         const bool ok = transcoded && code.size <= sizeof(program.bytes);
         if (ok) {
            memcpy(program.bytes, code.data, code.size);
            program.length = code.size;
         }
         util_dynarray_fini(&code);
         if (!ok) {
            free(g18_tmpl);
            free(rt_replay);
            mesa_loge("G18G compute Ioto not re-encoded: %s at +0x%x",
                      why ? why : "too long", at);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         if (ccache_eligible &&
             program.length <= sizeof(g18_cs_cache->bytes[0])) {
            struct agx3d_ioto_range_patch patch;
            const bool patch_ok = use_relocs
               ? agx3d_ioto_build_reloc_patch(
                    program.bytes, program.length, reloc_offsets,
                    g18_tmpl->relocations, g18_tmpl->relocation_count,
                    range_addrs, range_sizes, range_count, &patch)
               : agx3d_ioto_build_range_patch(program.bytes, program.length,
                                              range_addrs, range_sizes,
                                              range_count, &patch);
            if (patch_ok) {
               const unsigned slot = g18_cs_cache->next++ & 31u;
               struct g18_cs_cache_entry *ce = &g18_cs_cache->entries[slot];
               memset(&ce->key, 0, sizeof(ce->key));
               ce->key.shader_va = desc.shader_va;
               ce->key.shader_binary_size = desc.shader_binary_size;
               ce->key.scratch_size = desc.scratch_size;
               ce->key.compiler_d = desc.compiler_d;
               ce->key.threadgroup_memory_size_B = desc.threadgroup_memory_size_B;
               ce->key.usc_clusters = desc.usc_clusters;
               ce->key.nr_gprs = desc.nr_gprs;
               ce->key.flags = ckey_flags;
               ce->key.range_count = (uint8_t)range_count;
               for (unsigned r = 0; r < range_count; ++r) {
                  ce->key.start_halfs[r] = ranges[r].start_halfs;
                  ce->key.size_halfs[r] = range_sizes[r];
                  ce->key.hi[r] = (uint32_t)(range_addrs[r] >> 32);
               }
               ce->patch = patch;
               ce->len = (uint16_t)program.length;
               ce->gen = ++g18_cs_cache->gen_counter;
               if (ce->gen == 0)
                  ce->gen = ++g18_cs_cache->gen_counter;
               memcpy(g18_cs_cache->bytes[slot], program.bytes, program.length);
               ce->valid = 1;
               g18_cs_cache->last = (uint8_t)slot;
               g18_cache_slot = slot;
               g18_cache_gen = ce->gen;
            }
         }
         free(g18_tmpl);
      }
      if (g18_cached_hit) {
         const struct g18_cs_cache_entry *ce =
            &g18_cs_cache->entries[g18_cache_slot];
         if (likely(cmd->uploader.usc.cpu_cached)) {
            memcpy(program_t.cpu, g18_cs_cache->bytes[g18_cache_slot], ce->len);
            agx3d_ioto_apply_range_patch(program_t.cpu, &ce->patch, range_addrs);
         } else {
            hk_g18_cs_patch_uncached(program_t.cpu,
                                     g18_cs_cache->bytes[g18_cache_slot],
                                     ce->len, &ce->patch, range_addrs);
         }
      } else {
         memcpy(program_t.cpu, program.bytes, program.length);
         struct hk_uploader *usc_up = &cmd->uploader.usc;
         if (usc_up->map && program.length < alloc_size &&
             usc_up->offset >= alloc_size &&
             (uint8_t *)program_t.cpu + alloc_size ==
                usc_up->map + usc_up->offset) {
            usc_up->offset -= (alloc_size - (uint32_t)program.length);
         }
      }
      if (g18 && !internal && !texture_pointers && g18_cache_gen != 0 &&
          cmd->state.cs.descriptors.push_dirty == 0) {
         struct hk_g17p_compute_launch_cache *fcache = &cmd->g17p_cs_cache;
         fcache->valid = true;
         fcache->kind = (uint8_t)g18_cache_slot;
         fcache->range_count = (uint16_t)range_count;
         fcache->root_range_mask = range_meta.root_range_mask;
         fcache->g18_cache_instance_id = g18_cs_cache->instance_id;
         fcache->g18_entry_gen = g18_cache_gen;
         fcache->s = s;
         fcache->linked = linked;
         fcache->loader = g18_cs_cache;
         fcache->root_ptr = root;
         fcache->texture_pointers = 0;
         fcache->non_push_generation =
            cmd->state.cs.descriptors.non_push_generation;
         memcpy(fcache->ranges, ranges, range_count * sizeof(ranges[0]));
         cmd->g17p_cs_cache_used = true;
      }
   }
   if (!g18_fast_hit) {
      hk_cmd_buffer_retain_bo(cmd, linked->b.bo);
      if (s->b.info.rodata.size_16)
         hk_cmd_buffer_retain_bo(cmd, s->bo);
   }

   if (g18_indirect) {
      free(rt_replay);
      if (s->b.info.local_size)
         launch.launch_template.word0 |= UINT32_C(1) << 23;
      const uint32_t main_scratch =
         MAX2(s->b.info.scratch_size, linked->b.scratch_size);
      const uint32_t spectpr_scratch =
         MAX2(s->b.info.agx3_spectpr_scratch_size,
              linked->b.agx3_spectpr_scratch_size);
      const struct drm_asahi_g18_compute_resources target_res = {
         .version = 2,
         .flags = 1u,
         .registers_16 = linked->b.nr_gprs,
         .scratch_bytes = main_scratch,
         .spectpr_scratch_bytes = spectpr_scratch,
         .staging_16 = s->b.info.agx3_staging_halfs,
         .local_bytes = s->b.info.local_size,
         .imageblock_stride = s->b.info.imageblock_stride,
         .local_size = {local_size.x, local_size.y, local_size.z},
      };
      struct hk_cs **target =
         cs == cmd->current_cs.pre_gfx    ? &cmd->current_cs.pre_gfx
         : cs == cmd->current_cs.post_gfx ? &cmd->current_cs.post_gfx
                                          : &cmd->current_cs.cs;
      void *tmpl_cpu = NULL;
      if (hk_g18_emit_indirect_launch(cmd, target, &launch, grid, local_size,
                                      &target_res, &tmpl_cpu) &&
          unlikely(tmpl_cpu && !internal && !cmd->in_meta &&
                   cmd->state.cs.shader &&
                   cmd->state.cs.shader->late_desc_lazy_twin &&
                   (cmd->state.cs.shader->border_source ||
                    cmd->state.cs.shader->minmax_source ||
                    cmd->state.cs.shader->min_lod_source ||
                    cmd->state.cs.shader->lod_bias_source ||
                    cmd->state.cs.shader->long_texel_source) &&
                   s == hk_only_variant(cmd->state.cs.shader))) {
         struct hk_api_shader *api = cmd->state.cs.shader;
         struct hk_lazy_twin_site site = {
            .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT,
            .ref = api->lazy_twin_ref,
            .cs = *target,
            .record = tmpl_cpu,
            .needs_border = api->border_source != NULL,
            .needs_minmax = api->minmax_source != NULL,
            .lod_bias_trigger_mask = api->lod_bias_source ? api->lod_bias_trigger_mask : 0,
            .needs_long_texel = api->long_texel_source != NULL,
            .min_lod_unemulated_mask =
               api->min_lod_source
                  ? (api->min_lod_candidate_mask & ~api->min_lod_emulated_mask)
                  : 0,
            .root_gpu = root,
            .root_cpu = cmd->state.cs.descriptors.uploaded_root.cpu,
            .root_size = cmd->state.cs.descriptors.uploaded_root_size,
            .comp = {
               .texture_pointers = texture_pointers,
               .local_size = {
                  cmd->state.cs.lazy_unsplit_local[0]
                     ? cmd->state.cs.lazy_unsplit_local[0]
                     : local_size.x,
                  cmd->state.cs.lazy_unsplit_local[0]
                     ? cmd->state.cs.lazy_unsplit_local[1]
                     : local_size.y,
                  cmd->state.cs.lazy_unsplit_local[0]
                     ? cmd->state.cs.lazy_unsplit_local[2]
                     : local_size.z,
               },
               .cdm_mode = (uint8_t)grid.mode,
               .coalesced_local = cmd->state.cs.lazy_coalesced_local,
               .split_local = cmd->state.cs.lazy_split_local,
               .in_threads = cmd->state.cs.lazy_in_threads,
            },
         };
         hk_cmd_lazy_twin_site_init_minmax(
            cmd, &site, &cmd->state.cs.descriptors, api->minmax_set_mask);
         hk_cmd_buffer_note_lazy_twin_site(cmd, &site);
      }
      return;
   }

   /* (rel28b: the native-path homogeneity seal is REVERTED — batching mixed
 * descriptors is where the 3.4x came from; only the precomp helper is
 * sealed away now, in hk_dispatch_precomp.) */
   hk_ensure_cs_has_space(cmd, cs, 0x2000);
   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cs->current,
      .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
   };
   const struct agx3_compute_direct_grid direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {grid.count[0], grid.count[1], grid.count[2]},
      .local_size = {local_size.x, local_size.y, local_size.z},
      .dimensions = grid.count[2] != 1 || local_size.z != 1 ? 3
                  : grid.count[1] != 1 || local_size.y != 1 ? 2 : 1,
   };
   /* flags=5 (strong flush) between dependent launches: the weak 0x60000160
    * tail barrier does not give write visibility on G18G (hk_cdm_cache_flush
    * notes), and flag-free chained launches hung the CDM (rel24 run 1).
    * The flags=5 chaining is grounded on hardware (rel24b+), unlike the
    * standalone flush word in hk_cdm_cache_flush, whose only grounded G18G
    * encoding is the flag-free tail. */
   if (g18) {
      const uint32_t word0_and =
         (direct.size[1] < 2 && direct.size[2] < 2) ? UINT32_C(0xfff1ffff)
                                                    : UINT32_MAX;
      const uint32_t word0_or = s->b.info.local_size ? (UINT32_C(1) << 23) : 0;
      launch.launch_template.word0 &= word0_and;
      launch.launch_template.word0 |= word0_or;
      if (rt_replay) {
         rt_replay->direct = direct;
         rt_replay->word0_and = word0_and;
         rt_replay->word0_or = word0_or;
      }
   }
   const bool is_trace_rays =
      cmd->state.cs.descriptors.root.cs.trace_rays_addr != 0;
   const uint32_t scratch =
      MAX3(s->b.info.scratch_size, linked->b.scratch_size,
           linked->b.agx3_spectpr_scratch_size);
   const bool overlap_meta =
      g18 && !rt_replay && !internal && cmd->state.meta_overlap &&
      !is_trace_rays && !HK_PERF(dev, FULLCDMBARRIER) &&
      scratch <= HK_M5_OVERLAP_MAX_SCRATCH_B &&
      agx_chip_elide_app_dispatch_barrier(dev->dev.chip);
   const bool app_dispatch =
      g18 && !rt_replay && !internal &&
      (!cmd->in_meta || cmd->state.as_build_recording ||
       cmd->state.meta_overlap) &&
      !is_trace_rays && !HK_PERF(dev, FULLCDMBARRIER) &&
      scratch <= HK_M5_OVERLAP_MAX_SCRATCH_B &&
      agx_chip_elide_app_dispatch_barrier(dev->dev.chip);
   const bool elide_prev =
      (app_dispatch && cs->app_dispatch_end &&
       cs->current == cs->app_dispatch_end) ||
      (overlap_meta && cs->overlap_precomp_end &&
       cs->current == cs->overlap_precomp_end);
   void *saved_cur = NULL;
   if (elide_prev && cs->current == cs->strong_flush_end &&
       cs->current != cs->alias_pin) {
      saved_cur = cs->current;
      cs->current =
         (uint32_t *)((uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE);
      sink.data = (uint8_t *)cs->current;
      sink.capacity += AGX3_CDM_BARRIER_SIZE;
      cs->strong_flush_end = NULL;
   }
   const bool flush_mem = g18 && hk_cmd_alias_scope(cmd);
   if (!agx3_g17g_native_compute_dispatch_append_ex(&launch, &direct, 5,
                                                    flush_mem, &sink)) {
      if (saved_cur) {
         cs->current = saved_cur;
         cs->strong_flush_end = saved_cur;
      }
      free(rt_replay);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   uint8_t *after_launch = (uint8_t *)cs->current + sink.length;
   if (g18) {
      /* Every G18G native launch ends in an inline flags=5 strong cache
       * flush. Record strong_flush_end so submit packing and visibility-flush
       * checks see the trailing strong barrier, and app_dispatch_end /
       * overlap_precomp_end so a following independent dispatch can elide it. */
      cs->strong_flush_end = after_launch;
      cs->memory_flush_end = flush_mem ? after_launch : NULL;
      cs->weak_barrier_end = NULL;
      /* Dependent dispatches share one stream (the strong barrier between
       * launches orders them) and hk_EndCommandBuffer appends the final
       * terminate: N dispatches become 1 submit + 1 fence. The stream is
       * capped at HK_G18_BATCH_LAUNCHES launches (see its definition); at
       * the cap the stream terminates and seals, and the next dispatch
       * rotates to a fresh stream (dispatch_grid's g18_dispatch_sealed
       * check). */
      const uint32_t batch_limit = HK_G18_BATCH_LAUNCHES;
      cs->app_dispatch_end =
         (app_dispatch && cs->stats.cmds + 1 < batch_limit) ? after_launch
                                                            : NULL;
      cs->overlap_precomp_end =
         (overlap_meta && cs->stats.cmds + 1 < batch_limit) ? after_launch
                                                            : NULL;
      /* rel31 (w7C's plan rule + w7P's validator semantics): the kernel
       * sizes the stream's compute plan (pool/SMA/counters) from these
       * resource words alone, and last-wins under-sizes a stream whose
       * big launches precede a small last launch (job 131: 1024-thread
       * launches + the small helper last = small plan = stall). Every
       * scalar field takes the running max; local dims come from the launch
       * with the LARGEST x*y*z product (a per-axis max can exceed the
       * validator's 1024-thread bound, w7P check c). */
      const struct drm_asahi_g18_compute_resources launch_res = {
         .version = 2,
         .flags = 1u,
         .registers_16 = linked->b.nr_gprs,
         .scratch_bytes = MAX2(s->b.info.scratch_size, linked->b.scratch_size),
         .spectpr_scratch_bytes =
            MAX2(s->b.info.agx3_spectpr_scratch_size,
                 linked->b.agx3_spectpr_scratch_size),
         .staging_16 = s->b.info.agx3_staging_halfs,
         .local_bytes = s->b.info.local_size,
         .imageblock_stride = s->b.info.imageblock_stride,
         .local_size = {local_size.x, local_size.y, local_size.z},
      };
      hk_g18_merge_compute_resources(&cs->g18_compute_resources, &launch_res);
      /* Launch-count cap only (the rel30 code cap is retired: the gate
       * showed generation streams never approach the code boundary).
       * Simultaneous-use RT global-stack launches also seal into a dedicated
       * single-launch stream so vkQueueSubmit() can materialize a fresh stack
       * and launch without sharing across concurrent submissions. */
      if (cs->stats.cmds + 1 >= batch_limit || rt_replay) {
         uint8_t terminate[AGX3_CDM_STREAM_TERMINATE_SIZE];
         if (!agx3_cdm_stream_terminate_pack(dev->dev.chip, terminate) ||
             sink.capacity - sink.length < sizeof(terminate)) {
            free(rt_replay);
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         memcpy(sink.data + sink.length, terminate, sizeof(terminate));
         sink.length += sizeof(terminate);
         cs->g18_dispatch_sealed = true;
      }
      if (rt_replay) {
         assert(!cs->rt_stack_replay);
         cs->rt_stack_replay = rt_replay;
         cmd->has_rt_stack_replay = true;
      } else if (unlikely(!internal && !cmd->in_meta && cmd->state.cs.shader &&
                          cmd->state.cs.shader->late_desc_lazy_twin &&
                          (cmd->state.cs.shader->border_source ||
                           cmd->state.cs.shader->minmax_source ||
                           cmd->state.cs.shader->min_lod_source ||
                           cmd->state.cs.shader->lod_bias_source ||
                           cmd->state.cs.shader->long_texel_source) &&
                          s == hk_only_variant(cmd->state.cs.shader))) {
         struct hk_api_shader *api = cmd->state.cs.shader;
         struct hk_lazy_twin_site site = {
            .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT,
            .ref = api->lazy_twin_ref,
            .cs = cs,
            .record = sink.data,
            .needs_border = api->border_source != NULL,
            .needs_minmax = api->minmax_source != NULL,
            .lod_bias_trigger_mask = api->lod_bias_source ? api->lod_bias_trigger_mask : 0,
            .needs_long_texel = api->long_texel_source != NULL,
            .min_lod_unemulated_mask =
               api->min_lod_source
                  ? (api->min_lod_candidate_mask & ~api->min_lod_emulated_mask)
                  : 0,
            .root_gpu = root,
            .root_cpu = cmd->state.cs.descriptors.uploaded_root.cpu,
            .root_size = cmd->state.cs.descriptors.uploaded_root_size,
            .comp = {
               .texture_pointers = texture_pointers,
               .global_size = {grid.count[0], grid.count[1], grid.count[2]},
               .local_size = {
                  cmd->state.cs.lazy_unsplit_local[0]
                     ? cmd->state.cs.lazy_unsplit_local[0]
                     : local_size.x,
                  cmd->state.cs.lazy_unsplit_local[0]
                     ? cmd->state.cs.lazy_unsplit_local[1]
                     : local_size.y,
                  cmd->state.cs.lazy_unsplit_local[0]
                     ? cmd->state.cs.lazy_unsplit_local[2]
                     : local_size.z,
               },
               .coalesced_local = cmd->state.cs.lazy_coalesced_local,
               .split_local = cmd->state.cs.lazy_split_local,
               .in_threads = cmd->state.cs.lazy_in_threads,
            },
         };
         hk_cmd_lazy_twin_site_init_minmax(
            cmd, &site, &cmd->state.cs.descriptors, api->minmax_set_mask);
         hk_cmd_buffer_note_lazy_twin_site(cmd, &site);
      }
   } else {
      free(rt_replay);
   }
   cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
   cs->stats.cmds++;
}

bool
hk_g18_materialize_rt_stack_launch(
   struct hk_device *dev, const struct hk_rt_stack_replay *replay,
   uint64_t stack_va, uint8_t *root_cpu, uint64_t root_va,
   uint8_t *ioto_cpu, uint64_t ioto_va, size_t ioto_cap,
   size_t *ioto_len_out, uint8_t *stream_cpu, size_t stream_cap,
   size_t *stream_len_out)
{
   if (!dev || !replay || !stack_va || !root_cpu || !root_va ||
       !ioto_cpu || !ioto_va || !stream_cpu || !ioto_len_out ||
       !stream_len_out ||
       replay->range_count > HK_G17P_COMPUTE_MAX_RANGES ||
       !agx_va_in_usc_window(&dev->dev, ioto_va) ||
       !agx_va_in_usc_window(&dev->dev, replay->shader_va))
      return false;

   struct hk_root_descriptor_table root = replay->root;
   root.root_desc_addr = root_va;
   root.cs.rt_stack_addr = stack_va;
   memcpy(root_cpu, &root, sizeof(root));

   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
   for (unsigned r = 0; r < replay->range_count; ++r) {
      ranges[r] = replay->ranges[r];
      if (replay->root_range_mask & BITFIELD_BIT(r)) {
         if (ranges[r].address < replay->orig_root_va)
            return false;
         const uint64_t off = ranges[r].address - replay->orig_root_va;
         if (off > UINT64_MAX - root_va)
            return false;
         ranges[r].address = root_va + off;
      }
   }

   struct agx3_g17p_graphics_program_desc desc = {
      .program_va = ioto_va,
      .shader_va = replay->shader_va,
      .uniform_ranges = ranges,
      .uniform_range_count = replay->range_count,
      .shader_binary_size = replay->shader_binary_size,
      .scratch_size = replay->scratch_size,
      .nr_gprs = replay->nr_gprs,
      .compiler_d_valid = replay->compiler_d_valid,
      .compiler_d = replay->compiler_d,
      .threadgroup_memory_size_B = replay->threadgroup_memory_size_B,
      .usc_clusters = replay->usc_clusters,
   };
   struct agx3_g17p_graphics_program program;
   if (!agx3_g18g_compute_program_generate(&desc, &program))
      return false;

   struct util_dynarray code;
   util_dynarray_init(&code, NULL);
   memcpy(util_dynarray_grow_bytes(&code, 1, program.length),
          program.bytes, program.length);
   const struct agx3_transcode_ioto ioto = {
      .api_program = true,
      .shader_gprs = replay->nr_gprs,
   };
   const char *why = NULL;
   unsigned at = 0;
   const bool ok = agx3_transcode_agx3d_ioto(&code, 0, &ioto, &why, &at) &&
                   code.size <= ioto_cap &&
                   code.size <= sizeof(program.bytes) &&
                   agx_va_in_usc_window(&dev->dev, ioto_va + code.size - 1);
   if (ok) {
      memcpy(ioto_cpu, code.data, code.size);
      *ioto_len_out = code.size;
   }
   util_dynarray_fini(&code);
   if (!ok)
      return false;

   struct agx3_g17p_native_compute_program_desc launch_desc = {
      .chip = AGX_CHIP_G17G,
      .program_va = ioto_va,
      .shader_va = replay->shader_va,
   };
   struct agx3_compute_program launch;
   if (!agx3_cdm_direct_template_sources_compute(
          replay->uses_resource_info_query, false, false,
          &launch_desc.launch_sources) ||
       !agx3_g17g_native_compute_program_bind(&launch_desc, &launch))
      return false;

   launch.launch_template.word0 &= replay->word0_and;
   launch.launch_template.word0 |= replay->word0_or;

   struct agx3_compute_dispatch_sink sink = {
      .data = stream_cpu,
      .capacity = stream_cap,
   };
   if (!agx3_g17g_native_compute_dispatch_append_ex(
          &launch, &replay->direct, 5, hk_cdm_alias_scope(dev), &sink))
      return false;

   uint8_t terminate[AGX3_CDM_STREAM_TERMINATE_SIZE];
   if (!agx3_cdm_stream_terminate_pack(dev->dev.chip, terminate) ||
       sink.capacity - sink.length < sizeof(terminate))
      return false;
   memcpy(sink.data + sink.length, terminate, sizeof(terminate));
   *stream_len_out = sink.length + sizeof(terminate);
   return true;
}

static bool
hk_compute_shader_overlap_safe(const struct hk_shader *s,
                               const struct hk_descriptor_state *desc)
{
   const struct hk_linked_shader *linked = s ? s->only_linked : NULL;
   return s && linked && s->info.stage == MESA_SHADER_COMPUTE &&
          !s->b.info.uses_ray_traversal &&
          !s->b.info.uses_global_atomics &&
          !desc->root.cs.trace_rays_addr &&
          MAX3(s->b.info.scratch_size, linked->b.scratch_size,
               linked->b.agx3_spectpr_scratch_size) <=
             HK_M5_OVERLAP_MAX_SCRATCH_B;
}

static void
hk_record_compute_pair(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       const struct hk_api_shader *api,
                       const struct hk_shader *selected,
                       enum hk_compute_pair_alt_kind alt_kind,
                       const uint64_t pack_loop_params[HK_PACK_LOOP_PARAM_COUNT],
                       const uint32_t orig_groups[3], struct agx_grid exec_grid)
{
   const struct hk_compute_pair_info *info = api ? api->compute_pair : NULL;
   if (!info || cs->compute_pair || cs->stats.cmds != 1 || cs->stream_linked ||
       vk_command_buffer_has_error(&cmd->vk) || cmd->in_meta ||
       exec_grid.mode != AGX_CDM_MODE_DIRECT ||
       cmd->state.compute_pair_simultaneous ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return;

   const struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (!hk_nir_dispatch_zero_base(desc->root.cs.base_group))
      return;

   const bool is_producer = info->role == HK_COMPUTE_PAIR_DEPTHWISE ||
                            info->role == HK_COMPUTE_PAIR_GEMM;
   if (is_producer && (!api->compute_pair_producer || !desc->uploaded_root.gpu ||
                       selected->data_size != 0))
      return;

   const struct hk_nir_clamp_buffer *bindings[4];
   unsigned count;
   bool has_bias_binding = true;
   if (info->role == HK_COMPUTE_PAIR_DEPTHWISE) {
      count = 4;
      for (unsigned i = 0; i < 3; ++i)
         bindings[i] = &info->depthwise.reads[i];
      bindings[3] = &info->depthwise.output;
      has_bias_binding = info->depthwise.has_bias_buffer;
   } else if (info->role == HK_COMPUTE_PAIR_GEMM) {
      count = 4;
      for (unsigned i = 0; i < 3; ++i)
         bindings[i] = &info->gemm.reads[i];
      bindings[3] = &info->gemm.output;
      has_bias_binding = info->gemm.has_bias_buffer;
   } else {
      count = 2;
      bindings[0] = &info->clamp.input;
      bindings[1] = &info->clamp.output;
   }

   struct hk_compute_pair_dispatch record = {.info = *info};
   for (unsigned i = 0; i < count; ++i) {
      if (is_producer && i == 2 && !has_bias_binding) {
         record.bindings[i] = (struct hk_storage_backing){0};
         continue;
      }
      const unsigned set = bindings[i]->set;
      if (set >= HK_MAX_SETS ||
          ((desc->buffer_active | desc->push_active) & BITFIELD_BIT(set)))
         return;
      if (!hk_descriptor_set_storage_backing(desc->sets[set], bindings[i]->binding,
                                             &record.bindings[i])) {
         if (info->role == HK_COMPUTE_PAIR_GEMM && i == 2) {
            record.bindings[i] = (struct hk_storage_backing){0};
            continue;
         }
         return;
      }
   }

   memcpy(record.groups, orig_groups, sizeof(record.groups));
   memcpy(record.exec_threads, exec_grid.count, sizeof(record.exec_threads));
   memcpy(record.exec_local, selected->b.info.workgroup_size,
          sizeof(record.exec_local));
   record.root_va = desc->uploaded_root.gpu;
   record.root_size = desc->uploaded_root.gpu ? desc->uploaded_root_size : 0;
   memcpy(record.root_sets, desc->root.sets, sizeof(record.root_sets));
   memcpy(record.push, desc->root.push, sizeof(record.push));
   record.cs_group_count_addr = desc->root.cs.group_count_addr;
   memcpy(record.cs_base_group, desc->root.cs.base_group,
          sizeof(record.cs_base_group));
   record.printf_buffer_address = desc->root.printf_buffer_address;
   record.alt_kind = alt_kind;
   record.overlap_safe = hk_compute_shader_overlap_safe(selected, desc);
   if (pack_loop_params)
      memcpy(record.pack_loop_params, pack_loop_params,
             sizeof(record.pack_loop_params));

   cs->compute_pair = hk_compute_pair_arena_alloc(&cmd->compute_pair_arena);
   if (!cs->compute_pair)
      return;
   if (is_producer)
      record.producer = hk_compute_pair_producer_ref(api->compute_pair_producer);
   *cs->compute_pair = record;
}

/* Records a tiled Sobel that has a fused Sobel + NMS variant, or a tiled
 * Canny NMS, alone in its command buffer, so the queue may run the two as
 * one dispatch when the NMS comes right after the Sobel in a submission
 * (hk_compute_pair_canny_match()). */
static void
hk_record_canny_pair(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                     const struct hk_api_shader *api,
                     const struct hk_shader *selected,
                     const uint32_t orig_groups[3], struct agx_grid exec_grid,
                     struct agx_workgroup local)
{
   if (!api || cs->compute_pair || cs->stats.cmds != 1 || cs->stream_linked ||
       vk_command_buffer_has_error(&cmd->vk) || cmd->in_meta ||
       exec_grid.mode != AGX_CDM_MODE_DIRECT ||
       cmd->state.compute_pair_simultaneous ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return;

   const struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (!hk_nir_dispatch_zero_base(desc->root.cs.base_group) ||
       !desc->uploaded_root.gpu)
      return;

   struct hk_compute_pair_dispatch record = {0};
   struct hk_compute_pair_canny *canny = &record.extra.canny;
   uint32_t sets[3], bindings[3];
   uint16_t w_off, h_off;
   if (api->stencil_2d && selected == &api->stencil_2d->shader &&
       api->stencil_2d->plan.kind == HK_2D_STENCIL_SOBEL_3X3_U8 &&
       api->stencil_2d->sobel_nms) {
      /* The fused kernel takes the Sobel's grid and workgroup. */
      if (selected->data_size != 0 ||
          local.x != selected->b.info.workgroup_size[0] ||
          local.y != selected->b.info.workgroup_size[1] ||
          local.z != selected->b.info.workgroup_size[2])
         return;
      const struct hk_2d_stencil_plan *plan = &api->stencil_2d->plan;
      record.info.role = HK_COMPUTE_PAIR_SOBEL3X3;
      for (unsigned i = 0; i < 3; ++i) {
         sets[i] = plan->bufs[i].set;
         bindings[i] = plan->bufs[i].binding;
      }
      w_off = plan->width_pc_offset_B;
      h_off = plan->height_pc_offset_B;
      memcpy(&canny->stride, desc->root.push + plan->stride_pc_offset_B, 4);
   } else if (api->compute_opt && selected == &api->compute_opt->shader &&
              api->compute_opt->plan.kind == HK_COMPUTE_OPT_CANNY_NMS_U8) {
      const struct hk_compute_opt_plan *plan = &api->compute_opt->plan;
      record.info.role = HK_COMPUTE_PAIR_CANNY_NMS;
      for (unsigned i = 0; i < 3; ++i) {
         sets[i] = plan->bufs[i].set;
         bindings[i] = plan->bufs[i].binding;
      }
      w_off = plan->pc_off[0];
      h_off = plan->pc_off[1];
      memcpy(canny->params, plan->params, sizeof(canny->params));
   } else {
      return;
   }
   memcpy(&canny->width, desc->root.push + w_off, 4);
   memcpy(&canny->height, desc->root.push + h_off, 4);

   for (unsigned i = 0; i < 3; ++i) {
      if (sets[i] >= HK_MAX_SETS ||
          ((desc->buffer_active | desc->push_active) & BITFIELD_BIT(sets[i])) ||
          !hk_descriptor_set_storage_backing(desc->sets[sets[i]], bindings[i],
                                             &record.bindings[i]))
         return;
   }

   memcpy(record.groups, orig_groups, sizeof(record.groups));
   memcpy(record.exec_threads, exec_grid.count, sizeof(record.exec_threads));
   memcpy(record.exec_local, selected->b.info.workgroup_size,
          sizeof(record.exec_local));
   record.root_va = desc->uploaded_root.gpu;
   memcpy(record.root_sets, desc->root.sets, sizeof(record.root_sets));
   memcpy(record.push, desc->root.push, sizeof(record.push));
   record.cs_group_count_addr = desc->root.cs.group_count_addr;
   memcpy(record.cs_base_group, desc->root.cs.base_group,
          sizeof(record.cs_base_group));
   record.printf_buffer_address = desc->root.printf_buffer_address;
   record.overlap_safe = hk_compute_shader_overlap_safe(selected, desc);

   cs->compute_pair = hk_compute_pair_arena_alloc(&cmd->compute_pair_arena);
   if (!cs->compute_pair)
      return;
   if (record.info.role == HK_COMPUTE_PAIR_SOBEL3X3)
      record.producer = hk_compute_pair_producer_ref(api->stencil_2d->sobel_nms);
   *cs->compute_pair = record;
}

static bool
hk_fused_compute_uniform_ranges(
   enum agx_chip chip, const struct hk_shader *s,
   const struct hk_compute_pair_dispatch *p,
   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES],
   size_t *range_count)
{
   if (!s || !p || !p->root_va || !ranges || !range_count || s->data_size != 0 ||
       s->b.info.uses_ray_traversal || s->b.info.uses_global_atomics ||
       s->info.stage != MESA_SHADER_COMPUTE ||
       s->info.agx3_txf_texture_valid || s->info.agx3_storage_image_valid ||
       s->info.agx3_sampled_storage_valid || s->info.agx3_indexed_storage_valid ||
       s->info.agx3_indexed_sampler_valid)
      return false;

   const unsigned dma_count = s->b.info.agx3_uniform_dma_count;
   const struct agx_rodata *rodata = &s->b.info.rodata;
   if (!s->info.agx3_uses_root && s->info.set_count == 0 &&
       rodata->size_16 == 0 && dma_count == 0) {
      *range_count = 0;
      return true;
   }

   const unsigned root_uniform = s->info.agx3_root_uniform;
   if (!hk_agx3_g17p_root_range(root_uniform, s->info.set_count, p->root_va,
                                hk_shader_root_size(s), &ranges[0]))
      return false;

   size_t count = 1;
   if (rodata->size_16 != 0) {
      if (!s->bo || !s->bo->va ||
          !hk_agx3_g17p_rodata_range(rodata->base_uniform, rodata->size_16,
                                     hk_shader_code_va(s), rodata->offset,
                                     s->b.info.binary_size, &ranges[count]))
         return false;
      count++;
   }

   for (unsigned i = 0; i < dma_count; ++i) {
      const struct agx3_uniform_dma_span *span = &s->b.info.agx3_uniform_dma[i];
      if (span->source == AGX3_UNIFORM_DMA_BUFFER)
         return false;
      const unsigned pointer = span->pointer;
      const int set = pointer == root_uniform ? -1
                      : pointer >= root_uniform + 4 &&
                            (pointer - root_uniform - 4) % 4 == 0 &&
                            (pointer - root_uniform - 4) / 4 < HK_MAX_SETS
                         ? (int)(pointer - root_uniform - 4) / 4
                         : -2;
      if (count >= HK_G17P_COMPUTE_MAX_RANGES || set == -2 ||
          (span->dest & 1) || (span->halfs & 1) || (span->offset_B & 3))
         return false;
      const uint64_t base = set < 0 ? p->root_va : p->root_sets[set];
      const uint64_t address = base ? base + span->offset_B : AGX_ZERO_PAGE_ADDRESS;
      if (address & 3)
         return false;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = span->dest,
         .size_halfs = span->halfs,
         .address = address,
      };
   }

   *range_count = count;
   return true;
}

static struct agx_workgroup
hk_fused_launch_local(const struct hk_shader *s)
{
   if (s->b.info.launch_size[0])
      return agx_workgroup(s->b.info.launch_size[0], s->b.info.launch_size[1],
                           s->b.info.launch_size[2]);
   return agx_workgroup(s->b.info.workgroup_size[0], s->b.info.workgroup_size[1],
                        s->b.info.workgroup_size[2]);
}

static bool
hk_fused_compute_shader_eligible_ranges(
   const struct hk_device *dev, struct hk_shader *s,
   const struct hk_compute_pair_dispatch *p,
   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES],
   size_t *range_count)
{
   if (!dev || !s || !p || !agx_chip_agx3_path(dev->dev.chip))
      return false;
   const bool is_g18 = agx_chip_is_agx3d(dev->dev.chip);
   struct hk_linked_shader *linked = s->only_linked;
   const bool is_m5 = agx_chip_g17_m5(dev->dev.chip);
   const unsigned max_spill_B =
      agx_chip_hal300_path(dev->dev.chip) ? (1u << 16)
                                          : AGX3_G17P_MAX_COMPUTE_SPILL_B;
   if (!hk_g17p_compute_shader_supported(&dev->dev, s, linked, max_spill_B))
      return false;
   if (memcmp(s->b.info.workgroup_size, p->exec_local, sizeof(p->exec_local)))
      return false;
   const size_t required_root =
      s->root_descriptor_size ? s->root_descriptor_size
                              : sizeof(struct hk_root_descriptor_table);
   if (p->root_size < required_root)
      return false;
   if (!p->exec_threads[0] || !p->exec_threads[1] || !p->exec_threads[2])
      return false;

   const struct agx_workgroup local = hk_fused_launch_local(s);
   if (!local.x || !local.y || !local.z ||
       (uint64_t)local.x * local.y * local.z >
          dev->vk.physical->properties.maxComputeWorkGroupInvocations ||
       (p->exec_threads[0] % local.x) || (p->exec_threads[1] % local.y) ||
       (p->exec_threads[2] % local.z))
      return false;

   if (s->b.info.has_preamble && (!s->bo || !s->bo->va))
      return false;

   if (is_g18) {
      const uint32_t scratch_bytes =
         MAX3(s->b.info.scratch_size, linked->b.scratch_size,
              MAX2(s->b.info.agx3_spectpr_scratch_size,
                   linked->b.agx3_spectpr_scratch_size));
      if (s->b.info.has_preamble || s->b.info.nr_preamble_gprs ||
          (scratch_bytes && !agx_g18_compute_resources(&dev->dev)) ||
          scratch_bytes > max_spill_B || (scratch_bytes & 15u) ||
          linked->b.nr_gprs > 256u ||
          (uint32_t)s->b.info.agx3_staging_halfs * 2u > 256u ||
          s->b.info.local_size > 32768u || s->info.g18_unlowered_image)
         return false;
   } else if (is_m5) {
      if ((s->b.info.scratch_size || linked->b.scratch_size) &&
          !(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES))
         return false;
      if (s->b.info.uses_matrix16 &&
          !(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_MATRIX))
         return false;
   }

   return hk_fused_compute_uniform_ranges(dev->dev.chip, s, p, ranges,
                                          range_count);
}

/* AGX2 (G13/G14) fused launch: the USC words hk_agx2_upload_usc_words()
 * builds for a compute dispatch (root and set pointers at u0, then the linked
 * shader's baked words) written into the submission's low-VA executable
 * buffer, and the CDM launch plus flush hk_dispatch_with_usc_launch() emits.
 * Each packed AGX2 member ends with that same launch and flush, so the fused
 * dispatch keeps the member's ordering contract. */
static bool
hk_fused_compute_agx2(const struct hk_device *dev)
{
   return agx_chip_command_stream_generation(dev->dev.chip) ==
          AGX_CS_GENERATION_AGX2;
}

#define HK_AGX2_FUSED_DISPATCH_SIZE                                            \
   (AGX_CDM_LAUNCH_WORD_0_LENGTH + AGX_CDM_LAUNCH_WORD_1_LENGTH +             \
    AGX_CDM_UNK_G14X_LENGTH + AGX_CDM_GLOBAL_SIZE_LENGTH +                     \
    AGX_CDM_LOCAL_SIZE_LENGTH + AGX_CDM_BARRIER_LENGTH)

/* hk_pack_runs() reserves the AGX3 launch size for a fused member. */
static_assert(HK_AGX2_FUSED_DISPATCH_SIZE <=
                 AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE,
              "AGX2 fused launch fits the reserved member size");

static size_t
hk_fused_compute_agx2_usc_size(const struct hk_linked_shader *linked)
{
   return AGX_USC_UNIFORM_LENGTH + linked->usc.size;
}

static bool
hk_fused_compute_agx2_eligible(const struct hk_device *dev, struct hk_shader *s,
                               const struct hk_compute_pair_dispatch *p)
{
   struct hk_linked_shader *linked = s->only_linked;
   if (s->info.stage != MESA_SHADER_COMPUTE ||
       s->b.info.stage != MESA_SHADER_COMPUTE || !linked || !linked->b.bo ||
       !linked->b.bo->va || linked->b.size == 0 || linked->usc.size == 0 ||
       s->info.set_count + 1 > 16 /* 64 halfs in one USC uniform */)
      return false;

   /* What hk_dispatch_with_local_size() does around an AGX2 launch and the
    * queue cannot: reserve scratch, upload constant data into the root, or
    * widen the stream's barrier for image and sampler state. */
   if (s->b.info.scratch_size || s->b.info.preamble_scratch_size ||
       linked->b.scratch_size || s->data_size ||
       hk_agx2_shader_uses_images(s, linked))
      return false;
   if (s->b.info.has_preamble && (!s->bo || !s->bo->va))
      return false;

   if (memcmp(s->b.info.workgroup_size, p->exec_local, sizeof(p->exec_local)))
      return false;
   const size_t required_root =
      s->root_descriptor_size ? s->root_descriptor_size
                              : sizeof(struct hk_root_descriptor_table);
   if (!p->root_va || p->root_size < required_root)
      return false;
   if (!p->exec_threads[0] || !p->exec_threads[1] || !p->exec_threads[2])
      return false;

   const struct agx_workgroup local = hk_fused_launch_local(s);
   return local.x && local.y && local.z &&
          (uint64_t)local.x * local.y * local.z <=
             dev->vk.physical->properties.maxComputeWorkGroupInvocations &&
          !(p->exec_threads[0] % local.x) && !(p->exec_threads[1] % local.y) &&
          !(p->exec_threads[2] % local.z);
}

static bool
hk_emit_fused_compute_dispatch_agx2(struct hk_device *dev, struct hk_cs *cs,
                                    struct hk_shader *s,
                                    const struct hk_compute_pair_dispatch *p,
                                    uint8_t *ioto_map, uint64_t ioto_va,
                                    size_t ioto_cap, size_t *ioto_used_out)
{
   if (!cs || !s || !p || !ioto_map || !ioto_va || !ioto_used_out ||
       !hk_cs_space_fits((uint8_t *)cs->end - (uint8_t *)cs->current,
                         HK_AGX2_FUSED_DISPATCH_SIZE,
                         AGX_CDM_STREAM_LINK_LENGTH) ||
       !hk_fused_compute_agx2_eligible(dev, s, p))
      return false;

   struct hk_linked_shader *linked = s->only_linked;
   const size_t usc_size = hk_fused_compute_agx2_usc_size(linked);
   /* CDM Launch Word 1 takes the USC words in 64-byte units, a USC uniform
    * its buffer in 4-byte units. */
   if (usc_size > ioto_cap || (ioto_va & 63) || (p->root_va & 3) ||
       !agx_va_in_usc_window(&dev->dev, ioto_va) ||
       !agx_va_in_usc_window(&dev->dev, ioto_va + usc_size - 1))
      return false;

   struct agx_usc_builder b = agx_usc_builder(ioto_map, ioto_cap);
   agx_usc_uniform(&b, 0, 4 * (1 + s->info.set_count), p->root_va);
   agx_usc_push_blob(&b, linked->usc.data, linked->usc.size);
   assert((size_t)(b.head - ioto_map) == usc_size);

   struct agx_cdm_launch_word_0_packed launch;
   agx_pack(&launch, CDM_LAUNCH_WORD_0, cfg) {
      cfg.texture_state_register_count = s->b.info.texture_state_count;
      cfg.sampler_state_register_count =
         agx_translate_sampler_state_count(s->b.info.sampler_state_count, false);
      cfg.uniform_register_count = s->b.info.push_count;
      cfg.preshader_register_count = s->b.info.nr_preamble_gprs;
   }

   const struct agx_workgroup local = hk_fused_launch_local(s);
   uint32_t *out = agx_cdm_launch(
      cs->current, dev->dev.chip,
      agx_3d(p->exec_threads[0], p->exec_threads[1], p->exec_threads[2]),
      local, launch, agx_usc_addr(&dev->dev, ioto_va));

   /* hk_cdm_cache_flush() after the launch, with the device default word.
    * The word is chosen at submit time, so the sparse upgrade a recorded
    * word takes later (hk_cdm_note_sparse_site()) is already applied. */
   const uint32_t mask = agx2_cdm_barrier_emit_word(
      dev->cdm_barrier_default_mask, p_atomic_read(&dev->sparse_used),
      HK_PERF(dev, FULLCDMBARRIER));
   *out++ = mask | (AGX_CDM_BLOCK_TYPE_BARRIER << 29);

   cs->current = out;
   cs->cdm_flush_pending = false;
   cs->strong_flush_end = cs->current;
   cs->weak_barrier_end = NULL;
   cs->memory_flush_end = NULL;
   cs->app_dispatch_end = NULL;
   cs->overlap_precomp_end = NULL;
   cs->stats.cmds++;
   cs->stats.calls++;
   cs->stats.flushes++;
   cs->pack_dispatches++;
   if (unlikely(dev->frame_anatomy)) {
      hk_frame_anatomy_note_fs(cs, s);
      const uint64_t wg = agx_workgroup_threads(local);
      const uint64_t threads =
         (uint64_t)p->exec_threads[0] * p->exec_threads[1] * p->exec_threads[2];
      hk_frame_anatomy_note_grid(cs, s, threads, wg ? threads / wg : 0, false);
   }
   *ioto_used_out = usc_size;
   return true;
}

bool
hk_fused_compute_shader_eligible(const struct hk_device *dev,
                                 struct hk_shader *s,
                                 const struct hk_compute_pair_dispatch *p)
{
   if (dev && s && p && hk_fused_compute_agx2(dev))
      return hk_fused_compute_agx2_eligible(dev, s, p);

   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t range_count = 0;
   return hk_fused_compute_shader_eligible_ranges(dev, s, p, ranges,
                                                  &range_count);
}

size_t
hk_fused_compute_ioto_bound(const struct hk_device *dev, struct hk_shader *s,
                            const struct hk_compute_pair_dispatch *p)
{
   const size_t fallback = ALIGN_POT(
      MAX2(HK_AGX3_G17P_COMPUTE_PROGRAM_MAX_SIZE,
           HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE),
      64u);
   if (dev && s && p && s->only_linked && hk_fused_compute_agx2(dev))
      return ALIGN_POT(hk_fused_compute_agx2_usc_size(s->only_linked), 64u);
   if (!dev || !s || !p || !agx_chip_agx3_path(dev->dev.chip))
      return fallback;
   const bool is_g18 = agx_chip_is_agx3d(dev->dev.chip);

   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t range_count = 0;
   if (!hk_fused_compute_uniform_ranges(dev->dev.chip, s, p, ranges,
                                        &range_count))
      return fallback;

   const enum agx_chip bound_chip = is_g18 ? AGX_CHIP_G17G : dev->dev.chip;
   size_t body_bound = 0, chunk_count = 0;
   if (range_count) {
      const struct agx3_ioto_uniform_program_desc bound_desc = {
         .ranges = ranges,
         .range_count = range_count,
         .cprog_inputs =
            !is_g18 && s->b.info.has_preamble && s->b.info.agx3_preamble_tps_inputs
               ? &s->b.info.agx3_preamble_inputs
               : NULL,
      };
      if (!agx3_ioto_uniform_program_desc_body_bound(
             bound_chip, &bound_desc, &body_bound, &chunk_count))
         return fallback;
   }

   /* Include state tail, profile suffix, external constant-program branch,
    * potential independent-base relocation overhead, and AGX3D transcode
    * expansion on G18G. */
   const size_t fixed_overhead =
      (agx_chip_g17_m5(dev->dev.chip) || is_g18) ? 512u : 256u;
   size_t est = body_bound + fixed_overhead;
   if (is_g18)
      est = est > fallback / 2u ? fallback : est * 2u;
   est = ALIGN_POT(est, 64u);
   return MIN2(est, fallback);
}

bool
hk_emit_fused_compute_dispatch(struct hk_device *dev, struct hk_cs *cs,
                               struct hk_shader *s,
                               const struct hk_compute_pair_dispatch *p,
                               uint8_t *ioto_map, uint64_t ioto_va,
                               size_t ioto_cap, size_t *ioto_used_out)
{
   if (dev && hk_fused_compute_agx2(dev))
      return hk_emit_fused_compute_dispatch_agx2(dev, cs, s, p, ioto_map,
                                                 ioto_va, ioto_cap,
                                                 ioto_used_out);

   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t range_count = 0;
   if (!cs || !ioto_map || !ioto_va || !ioto_used_out ||
       !hk_cs_space_fits((uint8_t *)cs->end - (uint8_t *)cs->current,
                         AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE,
                         AGX_CDM_STREAM_LINK_LENGTH) ||
       !hk_fused_compute_shader_eligible_ranges(dev, s, p, ranges,
                                                &range_count))
      return false;

   struct hk_linked_shader *linked = s->only_linked;
   const uint64_t shader_va = linked->b.bo->va->addr + linked->b.entry_offset;
   if (!agx_va_in_usc_window(&dev->dev, ioto_va) ||
       !agx_va_in_usc_window(&dev->dev, shader_va))
      return false;

   const struct agx_workgroup local = hk_fused_launch_local(s);
   const struct agx3_compute_direct_grid direct = {
      .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
      .size = {p->exec_threads[0], p->exec_threads[1], p->exec_threads[2]},
      .local_size = {local.x, local.y, local.z},
      .dimensions = p->exec_threads[2] != 1 || local.z != 1 ? 3
                  : p->exec_threads[1] != 1 || local.y != 1 ? 2 : 1,
   };

   struct agx3_compute_dispatch_sink sink = {
      .data = (uint8_t *)cs->current,
      .capacity = (uint8_t *)cs->end - (uint8_t *)cs->current,
   };
   size_t ioto_used = 0;

   const bool is_g18 = agx_chip_is_agx3d(dev->dev.chip);
   if (is_g18) {
      if ((ioto_va & 63u) ||
          linked->b.size > AGX_USC_WINDOW_SIZE - (shader_va - dev->dev.shader_base))
         return false;

      const uint32_t main_scratch =
         MAX2(s->b.info.scratch_size, linked->b.scratch_size);
      const uint32_t spectpr_scratch =
         MAX2(s->b.info.agx3_spectpr_scratch_size,
              linked->b.agx3_spectpr_scratch_size);
      const uint32_t scratch_bytes = MAX2(main_scratch, spectpr_scratch);
      const uint32_t threadgroup_bytes = s->b.info.local_size
         ? MAX2(256u, ALIGN_POT(s->b.info.local_size, 64u)) : 0;

      struct agx3_g17p_graphics_program_desc desc = {
         .program_va = ioto_va,
         .shader_va = shader_va,
         .uniform_ranges = ranges,
         .uniform_range_count = range_count,
         .shader_binary_size = linked->b.size,
         .scratch_size = scratch_bytes,
         .nr_gprs = linked->b.nr_gprs,
         .compiler_d_valid = s->b.info.agx3_staging_known,
         .compiler_d = (uint32_t)s->b.info.agx3_staging_halfs * 2u,
         .threadgroup_memory_size_B = threadgroup_bytes,
      };
      hk_m5_compute_program_desc_set_device(dev, &desc);

      struct agx3_compute_program launch;
      struct agx3_g17p_native_compute_program_desc launch_desc = {
         .chip = AGX_CHIP_G17G,
         .program_va = ioto_va,
         .shader_va = shader_va,
      };
      if (!agx3_cdm_direct_template_sources_compute(
             s->b.info.uses_resource_info_query, false, false,
             &launch_desc.launch_sources) ||
          !agx3_g17g_native_compute_program_bind(&launch_desc, &launch))
         return false;

      if (direct.size[1] < 2 && direct.size[2] < 2)
         launch.launch_template.word0 &= UINT32_C(0xfff1ffff);
      if (s->b.info.local_size)
         launch.launch_template.word0 |= UINT32_C(1) << 23;

      const uint8_t ckey_flags = s->b.info.agx3_staging_known ? 1u : 0u;
      uint64_t range_addrs[AGX3D_IOTO_PATCH_MAX_RANGES];
      uint16_t range_sizes[AGX3D_IOTO_PATCH_MAX_RANGES];
      bool ccache_eligible = range_count <= AGX3D_IOTO_PATCH_MAX_RANGES;
      if (ccache_eligible) {
         for (unsigned r = 0; r < range_count; ++r) {
            range_addrs[r] = ranges[r].address;
            range_sizes[r] = ranges[r].size_halfs;
         }
         ccache_eligible = agx3d_ioto_ranges_patch_eligible(
            range_addrs, range_sizes, range_count);
      }

      struct g18_cs_cache *g18_cs_cache = NULL;
      if (ccache_eligible) {
         g18_cs_cache = hk_g18_cs_cache_get(sizeof(*g18_cs_cache));
         if (g18_cs_cache && g18_cs_cache->instance_id == 0)
            g18_cs_cache->instance_id =
               p_atomic_inc_return(&hk_g18_cs_cache_instance_seq);
         ccache_eligible = g18_cs_cache != NULL;
      }

      unsigned g18_cache_slot = 0;
      bool g18_cached_hit = false;
      if (ccache_eligible) {
         const unsigned start = g18_cs_cache->last & 31u;
         for (unsigned step = 0; step < 32; ++step) {
            const unsigned e = (start + step) & 31u;
            const struct g18_cs_cache_entry *ce = &g18_cs_cache->entries[e];
            if (!ce->valid || ce->len == 0 || ce->len > ioto_cap ||
                ce->key.shader_va != desc.shader_va ||
                ce->key.range_count != (uint8_t)range_count ||
                ce->key.shader_binary_size != desc.shader_binary_size ||
                ce->key.scratch_size != desc.scratch_size ||
                ce->key.compiler_d != desc.compiler_d ||
                ce->key.threadgroup_memory_size_B !=
                   desc.threadgroup_memory_size_B ||
                ce->key.usc_clusters != desc.usc_clusters ||
                ce->key.nr_gprs != desc.nr_gprs ||
                ce->key.flags != ckey_flags)
               continue;
            bool ranges_match = true;
            for (unsigned r = 0; r < range_count; ++r) {
               if (ce->key.start_halfs[r] != ranges[r].start_halfs ||
                   ce->key.size_halfs[r] != range_sizes[r] ||
                   ce->key.hi[r] != (uint32_t)(range_addrs[r] >> 32)) {
                  ranges_match = false;
                  break;
               }
            }
            if (!ranges_match ||
                !agx3d_ioto_ranges_match_patch(&ce->patch, range_addrs,
                                               range_count))
               continue;
            g18_cs_cache->last = (uint8_t)e;
            g18_cache_slot = e;
            g18_cached_hit = true;
            break;
         }
      }

      if (g18_cached_hit) {
         const struct g18_cs_cache_entry *ce =
            &g18_cs_cache->entries[g18_cache_slot];
         if (!agx_va_in_usc_window(&dev->dev, ioto_va + ce->len - 1) ||
             !agx3_g17g_native_compute_dispatch_append_ex(
                &launch, &direct, 5, hk_cdm_alias_scope(dev), &sink))
            return false;
         hk_g18_cs_patch_uncached(ioto_map, g18_cs_cache->bytes[g18_cache_slot],
                                  ce->len, &ce->patch, range_addrs);
         ioto_used = ce->len;
      } else {
         struct agx3_g17p_graphics_program program;
         struct agx3_g17p_graphics_program_template *g18_tmpl =
            ccache_eligible ? malloc(sizeof(*g18_tmpl)) : NULL;
         bool gen_ok;
         if (g18_tmpl) {
            struct agx3_g17p_graphics_program_desc tmpl_desc = desc;
            tmpl_desc.patchable = true;
            gen_ok = agx3_g18g_compute_program_template_generate(&tmpl_desc,
                                                                 g18_tmpl);
         } else {
            gen_ok = agx3_g18g_compute_program_generate(&desc, &program);
         }
         if (!gen_ok) {
            free(g18_tmpl);
            return false;
         }

         const struct agx3_g17p_graphics_program *src_prog =
            g18_tmpl ? &g18_tmpl->program : &program;
         struct util_dynarray code;
         util_dynarray_init(&code, NULL);
         void *dst = util_dynarray_grow_bytes(&code, 1, src_prog->length);
         if (!dst) {
            util_dynarray_fini(&code);
            free(g18_tmpl);
            return false;
         }
         memcpy(dst, src_prog->bytes, src_prog->length);
         const struct agx3_transcode_ioto ioto = {
            .api_program = true,
            .shader_gprs = linked->b.nr_gprs,
         };
         const char *why = NULL;
         unsigned at = 0;
         unsigned reloc_offsets[AGX3D_IOTO_PATCH_MAX_SITES];
         const bool use_relocs =
            g18_tmpl && g18_tmpl->relocation_count <= AGX3D_IOTO_PATCH_MAX_SITES;
         if (use_relocs) {
            for (unsigned k = 0; k < g18_tmpl->relocation_count; ++k)
               reloc_offsets[k] = (unsigned)g18_tmpl->relocations[k].offset;
         }
         const bool transcoded = use_relocs
            ? agx3_transcode_agx3d_ioto_with_offsets(
                 &code, 0, &ioto, reloc_offsets, g18_tmpl->relocation_count,
                 &why, &at)
            : agx3_transcode_agx3d_ioto(&code, 0, &ioto, &why, &at);
         const bool ok =
            transcoded && code.size > 0 && code.size <= sizeof(program.bytes) &&
            code.size <= ioto_cap &&
            agx_va_in_usc_window(&dev->dev, ioto_va + code.size - 1);
         if (!ok) {
            util_dynarray_fini(&code);
            free(g18_tmpl);
            return false;
         }

         if (!agx3_g17g_native_compute_dispatch_append_ex(
                &launch, &direct, 5, hk_cdm_alias_scope(dev), &sink)) {
            util_dynarray_fini(&code);
            free(g18_tmpl);
            return false;
         }

         if (ccache_eligible &&
             code.size <= sizeof(g18_cs_cache->bytes[0])) {
            struct agx3d_ioto_range_patch patch;
            const bool patch_ok = use_relocs
               ? agx3d_ioto_build_reloc_patch(
                    code.data, code.size, reloc_offsets, g18_tmpl->relocations,
                    g18_tmpl->relocation_count, range_addrs, range_sizes,
                    range_count, &patch)
               : agx3d_ioto_build_range_patch(code.data, code.size, range_addrs,
                                              range_sizes, range_count, &patch);
            if (patch_ok) {
               const unsigned slot = g18_cs_cache->next++ & 31u;
               struct g18_cs_cache_entry *ce = &g18_cs_cache->entries[slot];
               memset(&ce->key, 0, sizeof(ce->key));
               ce->key.shader_va = desc.shader_va;
               ce->key.shader_binary_size = desc.shader_binary_size;
               ce->key.scratch_size = desc.scratch_size;
               ce->key.compiler_d = desc.compiler_d;
               ce->key.threadgroup_memory_size_B =
                  desc.threadgroup_memory_size_B;
               ce->key.usc_clusters = desc.usc_clusters;
               ce->key.nr_gprs = desc.nr_gprs;
               ce->key.flags = ckey_flags;
               ce->key.range_count = (uint8_t)range_count;
               for (unsigned r = 0; r < range_count; ++r) {
                  ce->key.start_halfs[r] = ranges[r].start_halfs;
                  ce->key.size_halfs[r] = range_sizes[r];
                  ce->key.hi[r] = (uint32_t)(range_addrs[r] >> 32);
               }
               ce->patch = patch;
               ce->len = (uint16_t)code.size;
               ce->gen = ++g18_cs_cache->gen_counter;
               if (ce->gen == 0)
                  ce->gen = ++g18_cs_cache->gen_counter;
               memcpy(g18_cs_cache->bytes[slot], code.data, code.size);
               ce->valid = 1;
               g18_cs_cache->last = (uint8_t)slot;
            }
         }
         free(g18_tmpl);

         memcpy(ioto_map, code.data, code.size);
         ioto_used = code.size;
         util_dynarray_fini(&code);
      }

      const struct drm_asahi_g18_compute_resources launch_res = {
         .version = 2,
         .flags = 1u,
         .registers_16 = linked->b.nr_gprs,
         .scratch_bytes = main_scratch,
         .spectpr_scratch_bytes = spectpr_scratch,
         .staging_16 = s->b.info.agx3_staging_halfs,
         .local_bytes = s->b.info.local_size,
         .imageblock_stride = s->b.info.imageblock_stride,
         .local_size = {local.x, local.y, local.z},
      };
      hk_g18_merge_compute_resources(&cs->g18_compute_resources, &launch_res);
   } else if (agx_chip_g17_m5(dev->dev.chip)) {
      struct agx3_g17p_graphics_program_desc desc = {
         .program_va = ioto_va,
         .shader_va = shader_va,
         .uniform_ranges = ranges,
         .uniform_range_count = range_count,
         .shader_binary_size = linked->b.size,
         .nr_gprs = MAX2(linked->b.nr_gprs, s->b.info.nr_preamble_gprs),
         .scratch_size = MAX3(s->b.info.scratch_size, linked->b.scratch_size,
                              linked->b.agx3_spectpr_scratch_size),
         .compiler_d_valid = s->b.info.agx3_staging_known,
         .compiler_d = MAX2((uint32_t)s->b.info.agx3_staging_halfs * 2,
                            (uint32_t)s->b.info.agx3_preamble_staging_halfs * 2),
         .threadgroup_memory_size_B = s->b.info.local_size
            ? MAX2(256u, ALIGN_POT(s->b.info.local_size, 64u)) : 0,
      };
      if (s->b.info.has_preamble) {
         if (!s->bo || !s->bo->va ||
             !hk_agx3_g17p_constant_program_from_binary(
                s->code_ptr, s->code_size, s->b.info.preamble_offset,
                s->b.info.preamble_size, hk_shader_code_va(s),
                s->b.info.binary_size, &desc.constant_program))
            return false;
         desc.constant_program.force_external = true;
         desc.constant_program.absolute_branch = true;
         desc.constant_program.request_prelude =
            s->b.info.agx3_preamble_uniform_inputs;
         if (s->b.info.agx3_preamble_tps_inputs)
            desc.cprog_inputs = &s->b.info.agx3_preamble_inputs;
      }

      struct agx3_g17p_native_compute_program_desc launch_desc = {
         .program_va = ioto_va,
         .shader_va = shader_va,
      };
      if (!agx3_cdm_direct_template_sources_compute(
             s->b.info.uses_resource_info_query, false, false,
             &launch_desc.launch_sources))
         return false;
      if (s->b.info.has_preamble) {
         const unsigned cprog_frame =
            ALIGN_POT(MAX2((unsigned)s->b.info.agx3_preamble_inputs.storage_bytes,
                           s->b.info.preamble_scratch_size), 16);
         launch_desc.launch_sources.ti_spill_bytes =
            MAX2(launch_desc.launch_sources.ti_spill_bytes, cprog_frame);
      }

      const struct hk_m5_compute_loader *ml = hk_m5_loader_get(dev, linked, &desc);
      if (ml) {
         if (ml->length > ioto_cap)
            return false;
         struct agx3_compute_program launch;
         if (!hk_m5_compute_launch_bind(dev, &launch_desc, &launch) ||
             !agx3_m5_native_compute_dispatch_append(&launch, &direct, 0, &sink))
            return false;
         memcpy(ioto_map, ml->bytes, ml->length);
         hk_g17p_patch_plan_apply(&ml->plan, ranges, ioto_map);
         ioto_used = ml->length;
      } else {
         struct agx3_g17p_graphics_program program;
         if (!hk_m5_compute_program_generate(dev, &desc, &program) ||
             program.length > ioto_cap)
            return false;
         struct agx3_compute_program launch;
         if (!hk_m5_compute_launch_bind(dev, &launch_desc, &launch) ||
             !agx3_m5_native_compute_dispatch_append(&launch, &direct, 0, &sink))
            return false;
         memcpy(ioto_map, program.bytes, program.length);
         ioto_used = program.length;
      }
      cs->m5_matrix_ops |= s->b.info.uses_matrix16;
      hk_m5_compute_resources(cs, desc.scratch_size, 0,
                              desc.threadgroup_memory_size_B,
                              (uint32_t)local.x * local.y * local.z);
   } else {
      struct agx3_g17p_compute_program_desc desc = {0};
      if (!agx3_cdm_direct_template_sources_compute(
             s->b.info.uses_resource_info_query &&
                agx_dev_query_ti_spill(&dev->dev),
             false, false, &desc.launch_sources))
         return false;
      if (s->b.info.has_preamble) {
         if (!s->bo || !s->bo->va ||
             !hk_agx3_g17p_constant_program_from_binary(
                s->code_ptr, s->code_size, s->b.info.preamble_offset,
                s->b.info.preamble_size, hk_shader_code_va(s),
                s->b.info.binary_size, &desc.constant_program))
            return false;
         desc.constant_program.force_external = true;
         desc.constant_program.absolute_branch = true;
         desc.constant_program.request_prelude =
            s->b.info.agx3_preamble_uniform_inputs;
         if (s->b.info.agx3_preamble_tps_inputs)
            desc.cprog_inputs = &s->b.info.agx3_preamble_inputs;
         const unsigned cprog_frame =
            ALIGN_POT(MAX2((unsigned)s->b.info.agx3_preamble_inputs.storage_bytes,
                           s->b.info.preamble_scratch_size), 16);
         desc.launch_sources.ti_spill_bytes =
            MAX2(desc.launch_sources.ti_spill_bytes, cprog_frame);
         desc.launch_sources.ti_largest_ipr_bytes =
            MAX2(desc.launch_sources.ti_largest_ipr_bytes,
                 (uint32_t)s->b.info.agx3_preamble_staging_halfs * 2u);
      }
      desc.shader_va = shader_va;
      desc.uniform_ranges = ranges;
      desc.uniform_range_count = range_count;
      desc.shader_binary_size = linked->b.size;
      desc.scratch_size =
         MAX2(linked->b.scratch_size, linked->b.agx3_spectpr_scratch_size);
      desc.nr_gprs = MAX2(linked->b.nr_gprs, s->b.info.nr_preamble_gprs);
      desc.compiler_d_valid = s->b.info.agx3_staging_known;
      desc.compiler_d = MAX2((uint32_t)s->b.info.agx3_staging_halfs * 2,
                             (uint32_t)s->b.info.agx3_preamble_staging_halfs * 2);
      desc.threadgroup_memory_size_B = s->b.info.local_size
         ? MAX2(256u, ALIGN_POT(s->b.info.local_size, 64u)) : 0;
      desc.ldshdr_f1 = AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3;

      const struct hk_g17p_loader *l =
         hk_g17p_loader_get(dev, &linked->g17p_compute_templates, &desc);
      if (!l || l->length > ioto_cap)
         return false;

      struct agx3_compute_program launch = l->launch;
      launch.program_va = ioto_va;
      if (!hk_agx3_g17p_native_compute_dispatch_append_with_barrier(
             &launch, &direct, 0,
             agx_dev_g15_spill_launch(&dev->dev), &sink))
         return false;

      memcpy(ioto_map, l->bytes, l->length);
      hk_g17p_patch_plan_apply(&l->plan, ranges, ioto_map);
      hk_gen1_compute_resources(dev, cs, s, linked, local, false);
      ioto_used = l->length;
   }

   cs->current = (uint32_t *)((uint8_t *)cs->current + sink.length);
   if (is_g18) {
      cs->strong_flush_end = cs->current;
      cs->weak_barrier_end = NULL;
   } else {
      cs->weak_barrier_end = cs->current;
      cs->strong_flush_end = NULL;
   }
   cs->memory_flush_end = NULL;
   cs->app_dispatch_end = NULL;
   cs->overlap_precomp_end = NULL;
   cs->stats.cmds++;
   cs->stats.calls++;
   if (is_g18)
      cs->stats.flushes++;
   cs->pack_dispatches++;
   if (unlikely(dev->frame_anatomy)) {
      hk_frame_anatomy_note_fs(cs, s);
      const uint64_t wg = agx_workgroup_threads(local);
      const uint64_t threads =
         (uint64_t)p->exec_threads[0] * p->exec_threads[1] * p->exec_threads[2];
      hk_frame_anatomy_note_grid(cs, s, threads, wg ? threads / wg : 0, false);
   }
   *ioto_used_out = ioto_used;
   return true;
}

static bool
hk_read_push_i32(const struct hk_descriptor_state *desc, uint32_t off, int32_t *out)
{
   if (off + 4 > HK_COMPUTE_OPT_PUSH_BYTES)
      return false;
   const uint64_t mask = BITFIELD64_MASK(4) << off;
   if ((desc->identity_copy4_push_mask & mask) != mask)
      return false;
   memcpy(out, desc->root.push + off, sizeof(*out));
   return true;
}

static bool
hk_identity_copy4_required_bytes(const struct hk_descriptor_state *desc,
                                 const struct hk_identity_copy4 *info,
                                 struct agx_grid grid, const uint16_t local[3],
                                 uint64_t *bytes, uint32_t *k_out)
{
   const bool has_border = info->border_width_offset != UINT16_MAX;
   int32_t bw = 0, bh = 0, iw = 0, ih = 0, kw = 0, k = 0, m = 0, sw = 0, sh = 0, channels = 0;
   if ((has_border &&
        (!hk_read_push_i32(desc, info->border_width_offset, &bw) ||
         !hk_read_push_i32(desc, info->border_height_offset, &bh) ||
         !hk_read_push_i32(desc, info->input_height_offset, &ih))) ||
       !hk_read_push_i32(desc, info->input_width_offset, &iw) ||
       !hk_read_push_i32(desc, info->kernel_width_offset, &kw) ||
       !hk_read_push_i32(desc, info->patches_width_offset, &k) ||
       !hk_read_push_i32(desc, info->patches_height_offset, &m) ||
       !hk_read_push_i32(desc, info->stride_width_offset, &sw) ||
       !hk_read_push_i32(desc, info->stride_height_offset, &sh) ||
       !hk_read_push_i32(desc, info->channels_offset, &channels))
      return false;

   if (bw || bh || sw != 1 || sh != 1 ||
       iw <= 0 || channels <= 0 || kw != channels || k != channels ||
       k % 4 || iw % channels || m <= 0 ||
       (has_border && (ih <= 0 || (uint64_t)(iw / channels) * ih != (uint64_t)m)))
      return false;

   if (grid.count[0] != DIV_ROUND_UP((uint32_t)k, local[0]) ||
       grid.count[1] != DIV_ROUND_UP((uint32_t)m, local[1]) || grid.count[2] != 1)
      return false;

   const uint64_t extent = (uint64_t)m * k * sizeof(uint32_t);
   if (extent > (uint64_t)INT32_MAX + 1)
      return false;
   *bytes = extent;
   *k_out = (uint32_t)k;
   return true;
}

static bool
hk_intervals_disjoint(const struct hk_storage_backing *a, uint64_t a_start, uint64_t a_bytes,
                      const struct hk_storage_backing *b, uint64_t b_start, uint64_t b_bytes)
{
   if (!a_bytes || !b_bytes)
      return true;
   const uint64_t a_bo0 = a->offset + a_start, a_bo1 = a_bo0 + a_bytes;
   const uint64_t b_bo0 = b->offset + b_start, b_bo1 = b_bo0 + b_bytes;
   const uint64_t a_va0 = a->address + a_start, a_va1 = a_va0 + a_bytes;
   const uint64_t b_va0 = b->address + b_start, b_va1 = b_va0 + b_bytes;
   const bool bo_overlap =
      a->handle == b->handle && a_bo0 < b_bo1 && b_bo0 < a_bo1;
   const bool va_overlap = a_va0 < b_va1 && b_va0 < a_va1;
   return !bo_overlap && !va_overlap;
}

static bool
hk_check_storage_backing(const struct hk_descriptor_state *desc,
                         unsigned set, unsigned binding,
                         uint64_t start, uint64_t bytes, unsigned align,
                         struct hk_storage_backing *backing)
{
   if (set >= HK_MAX_SETS || ((desc->buffer_active | desc->push_active) & BITFIELD_BIT(set)))
      return false;
   if (!hk_descriptor_set_storage_backing(desc->sets[set], binding, backing))
      return false;
   if (desc->root.sets[set] != hk_descriptor_set_addr(desc->sets[set]))
      return false;
   if (!backing->address || (backing->address | backing->offset) % align)
      return false;
   const uint64_t end = start + bytes;
   if (end < bytes || backing->size < end ||
       backing->address > UINT64_MAX - end ||
       backing->offset > UINT64_MAX - end)
      return false;
   return true;
}

struct hk_copy4_dispatch_cert {
   enum hk_compute_pair_role role;
   struct hk_storage_backing bindings[3];
   union {
      struct hk_compute_pair_copy4 copy4;
      struct hk_compute_pair_pad4 pad4;
      struct hk_compute_pair_im2col im2col;
   } extra;
};

static bool
hk_compute_alt_supported(const struct hk_device *dev, struct hk_shader *s)
{
   if (!s)
      return false;
   if (agx_chip_isa_encoding(dev->dev.chip) == AGX_ISA_ENCODING_AGX2)
      return s->only_linked != NULL;
   if (agx_chip_is_agx3d(dev->dev.chip)) {
      struct hk_linked_shader *linked = s->only_linked;
      if (!linked ||
          !hk_g17p_compute_shader_supported(&dev->dev, s, linked, 1u << 16))
         return false;
      const uint32_t scratch_bytes =
         MAX3(s->b.info.scratch_size, linked->b.scratch_size,
              MAX2(s->b.info.agx3_spectpr_scratch_size,
                   linked->b.agx3_spectpr_scratch_size));
      return !s->b.info.nr_preamble_gprs &&
             (!scratch_bytes || agx_g18_compute_resources(&dev->dev)) &&
             s->b.info.local_size <= 32768u &&
             !s->info.g18_unlowered_image &&
             !s->info.agx3_txf_texture_valid &&
             !s->info.agx3_sampled_storage_valid &&
             !s->info.agx3_indexed_storage_valid;
   }
   return agx_chip_agx3bc_path(dev->dev.chip) &&
          hk_g17p_compute_shader_supported(&dev->dev, s, s->only_linked,
                                           1u << 16);
}

static struct hk_shader *
hk_select_im2col_vec4(struct hk_cmd_buffer *cmd, struct hk_api_shader *api,
                      struct hk_shader *normal, struct agx_grid *grid,
                      struct hk_copy4_dispatch_cert *cert_out,
                      uint64_t *loop_bound_out,
                      bool *im2col_push_valid_out,
                      uint32_t *im2col_push_off_out,
                      struct hk_im2col_push *im2col_push_out)
{
   struct hk_shader *alt = api->im2col_vec4;
   const struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_identity_copy4 *info = &api->identity_copy4_info;
   if (!alt || !info->im2col_vec4_ok ||
       info->push_bytes > HK_COMPUTE_OPT_PUSH_BYTES ||
       hk_im2col_push_offset(info->push_bytes) + sizeof(struct hk_im2col_push) > HK_MAX_PUSH_SIZE ||
       !hk_compute_alt_supported(dev, alt) ||
       alt->b.info.workgroup_size[0] == 0 || alt->b.info.workgroup_size[1] == 0 ||
       alt->b.info.workgroup_size[2] == 0)
      return normal;

   const bool has_border = info->border_width_offset != UINT16_MAX;
   int32_t bw = 0, bh = 0, iw = 0, ih = 0, kw = 0, pw = 0, ph = 0, sw = 0, sh = 0, ch = 0;
   if ((has_border &&
        (!hk_read_push_i32(desc, info->border_width_offset, &bw) ||
         !hk_read_push_i32(desc, info->border_height_offset, &bh) ||
         !hk_read_push_i32(desc, info->input_height_offset, &ih))) ||
       !hk_read_push_i32(desc, info->input_width_offset, &iw) ||
       !hk_read_push_i32(desc, info->kernel_width_offset, &kw) ||
       !hk_read_push_i32(desc, info->patches_width_offset, &pw) ||
       !hk_read_push_i32(desc, info->patches_height_offset, &ph) ||
       !hk_read_push_i32(desc, info->stride_width_offset, &sw) ||
       !hk_read_push_i32(desc, info->stride_height_offset, &sh) ||
       !hk_read_push_i32(desc, info->channels_offset, &ch))
      return normal;
   if ((has_border && (bw < 0 || bh < 0 || ih <= 0)) ||
       iw <= 0 || kw <= 0 || pw <= 0 || ph <= 0 || sw <= 0 || sh <= 0 || ch <= 0)
      return normal;
   if ((iw % ch) != 0 || (kw % ch) != 0 || (pw % kw) != 0)
      return normal;
   const bool use_vec4 =
      ((ch % 4) == 0 && (iw % 4) == 0 && (kw % 4) == 0 && (pw % 4) == 0);
   uint64_t bordered_iw = (uint32_t)iw;
   if (has_border) {
      const bool unit = (sw == 1 && sh == 1);
      const uint64_t pad_x = (uint64_t)(uint32_t)bw * (uint32_t)ch;
      const uint64_t pad_x_tot = unit ? pad_x * 2 : pad_x;
      if (pad_x_tot > (uint64_t)INT32_MAX - (uint32_t)iw ||
          (uint32_t)bh > 0x3fffffffu || pad_x > 0x3fffffffu)
         return normal;
      bordered_iw = (uint32_t)iw + pad_x_tot;
   }
   if (bordered_iw < (uint32_t)kw)
      return normal;
   const uint64_t diff =
      bordered_iw / (uint32_t)ch - (uint32_t)kw / (uint32_t)ch;
   const uint64_t cols = diff / (uint32_t)sw + 1;
   if (cols == 0 || ((uint32_t)ph % cols) != 0)
      return normal;
   const uint64_t rows_y = (uint32_t)ph / cols;
   const uint64_t kh = (uint32_t)pw / (uint32_t)kw;
   const uint64_t step_x = (uint64_t)(uint32_t)sw * (uint32_t)ch;
   if (rows_y == 0 || kh == 0 || step_x == 0 || step_x > (uint64_t)INT32_MAX ||
       (cols - 1) > ((uint64_t)INT32_MAX - (uint32_t)kw) / step_x ||
       (rows_y - 1) > ((uint64_t)INT32_MAX - kh) / (uint32_t)sh)
      return normal;
   const uint64_t max_x = (cols - 1) * step_x + (uint32_t)kw;
   const uint64_t req_ih = (rows_y - 1) * (uint32_t)sh + kh;

   if (grid->count[2] != 1 ||
       grid->count[0] < DIV_ROUND_UP((uint32_t)pw, info->local[0]) ||
       grid->count[1] < DIV_ROUND_UP((uint32_t)ph, info->local[1]) ||
       (uint64_t)grid->count[0] * info->local[0] > (uint64_t)INT32_MAX ||
       (uint64_t)grid->count[1] * info->local[1] > (uint64_t)INT32_MAX)
      return normal;

   uint64_t src_bytes = 0;
   if (has_border) {
      src_bytes = (uint64_t)(uint32_t)iw * (uint32_t)ih * sizeof(uint32_t);
   } else {
      if (max_x > (uint64_t)(uint32_t)iw)
         return normal;
      src_bytes = req_ih * (uint32_t)iw * sizeof(uint32_t);
   }
   const uint64_t dst_bytes = (uint64_t)(uint32_t)pw * (uint32_t)ph * sizeof(uint32_t);
   if (src_bytes > (uint64_t)INT32_MAX + 1 || dst_bytes > (uint64_t)INT32_MAX + 1)
      return normal;

   const uint32_t align_B = use_vec4 ? 16 : 4;
   struct hk_storage_backing src_b, dst_b;
   if (!hk_check_storage_backing(desc, info->src_set, info->src_binding, 0, src_bytes, align_B, &src_b) ||
       !hk_check_storage_backing(desc, info->dst_set, info->dst_binding, 0, dst_bytes, align_B, &dst_b))
      return normal;

   /* Reject overlap between source and destination buffers. */
   if (!hk_intervals_disjoint(&src_b, 0, src_bytes, &dst_b, 0, dst_bytes))
      return normal;

   const uint32_t x_units = DIV_ROUND_UP((uint32_t)kw, 4u);
   const uint64_t gx = DIV_ROUND_UP(x_units, alt->b.info.workgroup_size[0]);
   const uint64_t gy = DIV_ROUND_UP(cols, alt->b.info.workgroup_size[1]);
   const uint64_t gz = DIV_ROUND_UP(DIV_ROUND_UP(rows_y, 4u), alt->b.info.workgroup_size[2]);
   if (gx > 65535 || gy > 65535 || gz > 65535)
      return normal;

   grid->count[0] = (uint32_t)gx;
   grid->count[1] = (uint32_t)gy;
   grid->count[2] = (uint32_t)gz;
   if (im2col_push_valid_out && im2col_push_off_out && im2col_push_out) {
      *im2col_push_valid_out = true;
      *im2col_push_off_out = hk_im2col_push_offset(info->push_bytes);
      *im2col_push_out = (struct hk_im2col_push){
         .cols = (uint32_t)cols,
         .rows_y = (uint32_t)rows_y,
         .kh = (uint32_t)kh,
      };
   }
   if (loop_bound_out) {
      uint64_t params[HK_PACK_LOOP_PARAM_COUNT] = {0};
      params[HK_PACK_LOOP_PARAM_IM2COL_KH] = kh;
      hk_pack_eval_effective_instrs(&alt->pack_loop_bound,
                                    alt->b.info.stats.instrs, params,
                                    loop_bound_out);
   }
   if (cert_out) {
      const bool unit = (sw == 1 && sh == 1);
      cert_out->role = HK_COMPUTE_PAIR_IM2COL;
      cert_out->bindings[0] = src_b;
      cert_out->bindings[1] = dst_b;
      cert_out->extra.im2col = (struct hk_compute_pair_im2col){
         .src_bytes = src_bytes,
         .dst_bytes = dst_bytes,
         .iw = (uint32_t)iw,
         .ih = has_border ? (uint32_t)ih : (uint32_t)req_ih,
         .kw = (uint32_t)kw,
         .cols = (uint32_t)cols,
         .step_x = (uint32_t)step_x,
         .sh = (uint32_t)sh,
         .pad_x = (has_border && unit)
                     ? (uint32_t)((uint64_t)(uint32_t)bw * (uint32_t)ch)
                     : 0u,
         .pad_y = (has_border && unit) ? (uint32_t)bh : 0u,
         .pw = (uint32_t)pw,
         .ph = (uint32_t)ph,
      };
   }
   return alt;
}

static void
hk_record_copy4_pair(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                     const struct hk_api_shader *api,
                     const struct hk_shader *selected,
                     const struct hk_copy4_dispatch_cert *cert,
                     const uint32_t orig_groups[3], struct agx_grid exec_grid)
{
   if (!cert || cert->role == HK_COMPUTE_PAIR_NONE || cs->compute_pair ||
       cs->stats.cmds != 1 || cs->stream_linked ||
       vk_command_buffer_has_error(&cmd->vk) || cmd->in_meta ||
       exec_grid.mode != AGX_CDM_MODE_DIRECT ||
       cmd->state.compute_pair_simultaneous ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return;

   const struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (desc->root.cs.base_group[0] || desc->root.cs.base_group[1] ||
       desc->root.cs.base_group[2])
      return;

   if (cert->role == HK_COMPUTE_PAIR_FADD &&
       (!api || !api->compute_pair_producer ||
        api->compute_pair_producer->info.role != HK_COMPUTE_PAIR_FADD ||
        !desc->uploaded_root.gpu || !selected || selected->data_size != 0))
      return;

   struct hk_compute_pair_dispatch *record =
      hk_compute_pair_arena_alloc(&cmd->compute_pair_arena);
   if (!record)
      return;
   memset(record, 0, sizeof(*record));
   record->info.role = cert->role;
   if (cert->role == HK_COMPUTE_PAIR_PAD4) {
      record->extra.pad4 = cert->extra.pad4;
      memcpy(record->bindings, cert->bindings, 3 * sizeof(record->bindings[0]));
   } else if (cert->role == HK_COMPUTE_PAIR_IM2COL) {
      record->extra.im2col = cert->extra.im2col;
      memcpy(record->bindings, cert->bindings, 2 * sizeof(record->bindings[0]));
   } else if (cert->role == HK_COMPUTE_PAIR_FADD) {
      record->info.fadd.push_bytes = api->identity_copy4_info.push_bytes;
      record->info.fadd.fp_math_ctrl = api->identity_copy4_info.fadd_fp_math_ctrl;
      record->info.fadd.float_controls_execution_mode =
         api->identity_copy4_info.fadd_float_controls_execution_mode;
      record->info.fadd.meta_valid = api->identity_copy4_info.fadd_meta_valid;
      record->extra.copy4 = cert->extra.copy4;
      memcpy(record->bindings, cert->bindings, 3 * sizeof(record->bindings[0]));
      memcpy(record->exec_local, selected->b.info.workgroup_size,
             sizeof(record->exec_local));
      record->root_va = desc->uploaded_root.gpu;
      record->root_size = desc->uploaded_root.gpu ? desc->uploaded_root_size : 0;
      memcpy(record->root_sets, desc->root.sets, sizeof(record->root_sets));
      memcpy(record->push, desc->root.push, sizeof(record->push));
      record->cs_group_count_addr = desc->root.cs.group_count_addr;
      memcpy(record->cs_base_group, desc->root.cs.base_group,
             sizeof(record->cs_base_group));
      record->printf_buffer_address = desc->root.printf_buffer_address;
      record->alt_kind = HK_COMPUTE_PAIR_ALT_LINEAR_FADD;
      record->producer = hk_compute_pair_producer_ref(api->compute_pair_producer);
   } else {
      record->extra.copy4 = cert->extra.copy4;
      memcpy(record->bindings, cert->bindings, 2 * sizeof(record->bindings[0]));
   }
   memcpy(record->groups, orig_groups, sizeof(record->groups));
   memcpy(record->exec_threads, exec_grid.count, sizeof(record->exec_threads));
   record->overlap_safe = hk_compute_shader_overlap_safe(selected, desc);
   cs->compute_pair = record;
}

static struct hk_shader *
hk_select_tensor_op(struct hk_cmd_buffer *cmd, struct hk_api_shader *api,
                    struct hk_shader *normal, struct agx_grid *grid)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   const struct hk_tensor_op_info *info = &api->tensor_op_info;

   if (!api->tensor_op_primary ||
       !hk_compute_alt_chip(dev->dev.chip) ||
       cmd->in_meta || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       grid->mode != AGX_CDM_MODE_DIRECT ||
       !hk_nir_dispatch_zero_base(desc->root.cs.base_group) ||
       !hk_identity_copy4_supported_local(info->local) ||
       memcmp(info->local, normal->b.info.workgroup_size, sizeof(info->local)) ||
       grid->count[2] != 1)
      return normal;

   if ((uint64_t)grid->count[0] * info->local[0] > (uint64_t)INT32_MAX ||
       (uint64_t)grid->count[1] * info->local[1] > (uint64_t)INT32_MAX)
      return normal;

   struct hk_shader *alt = NULL;
   uint32_t new_grid[3] = {0, 0, 0};
   uint64_t src_bytes = 0, dst_start = 0, dst_bytes = 0;
   unsigned align = 4;

   if (info->kind == HK_TENSOR_OP_CONCAT_X) {
      int32_t dim_n = 1, dim_h = 0, dim_q = 0, dim_c = 0;
      int32_t dst_sy = 0, dst_sq = 0, dst_ox = 0;
      if ((info->dim_n_off != UINT16_MAX &&
           !hk_read_push_i32(desc, info->dim_n_off, &dim_n)) ||
          !hk_read_push_i32(desc, info->dim_h_off, &dim_h) ||
          !hk_read_push_i32(desc, info->dim_q_off, &dim_q) ||
          !hk_read_push_i32(desc, info->dim_c_off, &dim_c) ||
          !hk_read_push_i32(desc, info->dst_stride_y_off, &dst_sy) ||
          !hk_read_push_i32(desc, info->dst_stride_q_off, &dst_sq) ||
          (info->dst_off_x_off != UINT16_MAX &&
           !hk_read_push_i32(desc, info->dst_off_x_off, &dst_ox)))
         return normal;

      if (dim_n <= 0 || dim_h <= 0 || dim_q <= 0 || dim_c <= 0 ||
          dst_sy < 0 || dst_sq < 0 || dst_ox < 0)
         return normal;

      uint64_t x_lim = 0, y_lim = 0, src_elems = 0;
      if (__builtin_mul_overflow((uint64_t)(uint32_t)dim_q, (uint64_t)(uint32_t)dim_c, &x_lim) ||
          __builtin_mul_overflow((uint64_t)(uint32_t)dim_n, (uint64_t)(uint32_t)dim_h, &y_lim) ||
          x_lim > (uint64_t)INT32_MAX || y_lim > (uint64_t)INT32_MAX ||
          __builtin_mul_overflow(y_lim, x_lim, &src_elems) ||
          src_elems > (uint64_t)INT32_MAX / 4u)
         return normal;

      if (grid->count[0] < DIV_ROUND_UP((uint32_t)x_lim, info->local[0]) ||
          grid->count[1] < DIV_ROUND_UP((uint32_t)y_lim, info->local[1]))
         return normal;

      /* Require distinct destination elements so vectorized stores match scalar order. */
      uint64_t q_span = 0, y_span = 0;
      if (__builtin_mul_overflow((uint64_t)(uint32_t)(dim_q - 1), (uint64_t)(uint32_t)dst_sq, &q_span) ||
          __builtin_mul_overflow(y_lim - 1, (uint64_t)(uint32_t)dst_sy, &y_span))
         return normal;
      const bool non_overlap_qy =
         (dim_q == 1 || (uint64_t)(uint32_t)dst_sq >= (uint64_t)(uint32_t)dim_c) &&
         (y_lim == 1 || (uint64_t)(uint32_t)dst_sy >= q_span + (uint64_t)(uint32_t)dim_c);
      const bool non_overlap_yq =
         (y_lim == 1 || (uint64_t)(uint32_t)dst_sy >= (uint64_t)(uint32_t)dim_c) &&
         (dim_q == 1 || (uint64_t)(uint32_t)dst_sq >= y_span + (uint64_t)(uint32_t)dim_c);
      if (!non_overlap_qy && !non_overlap_yq)
         return normal;

      uint64_t dst_max = 0;
      if (__builtin_add_overflow(q_span, y_span, &dst_max) ||
          __builtin_add_overflow(dst_max, (uint64_t)(uint32_t)dst_ox, &dst_max) ||
          __builtin_add_overflow(dst_max, (uint64_t)(uint32_t)(dim_c - 1), &dst_max) ||
          dst_max >= (uint64_t)INT32_MAX / 4u)
         return normal;

      const bool contig = (dst_sq == dim_c);
      if (contig || dim_c == 1 || dim_c == 2 || dim_c == 4) {
         alt = api->tensor_op_primary;
         const uint32_t or_row = (uint32_t)x_lim | (uint32_t)dst_ox | (uint32_t)dst_sy;
         const uint32_t or_str = (uint32_t)dst_ox | (uint32_t)dst_sy | (uint32_t)dst_sq;
         const bool is_v4 = contig ? ((or_row & 3u) == 0) : (dim_c == 4 && (or_str & 3u) == 0);
         const bool is_v2 = contig ? ((or_row & 1u) == 0) : (dim_c == 2 && (or_str & 1u) == 0);
         const unsigned vec = is_v4 ? 4u : (is_v2 ? 2u : 1u);
         align = vec * 4u;
         const uint32_t x_cnt = contig ? (uint32_t)(x_lim / vec) : (uint32_t)dim_q;
         if (!alt->b.info.workgroup_size[0] || !alt->b.info.workgroup_size[1] ||
             alt->b.info.workgroup_size[2] != 1)
            return normal;
         new_grid[0] = DIV_ROUND_UP(x_cnt, alt->b.info.workgroup_size[0]);
         new_grid[1] = DIV_ROUND_UP((uint32_t)y_lim, alt->b.info.workgroup_size[1]);
         new_grid[2] = 1;
      } else {
         alt = api->tensor_op_secondary;
         if (!alt || !alt->b.info.workgroup_size[0] || !alt->b.info.workgroup_size[1] ||
             !alt->b.info.workgroup_size[2])
            return normal;
         const uint32_t or_all =
            (uint32_t)dim_c | (uint32_t)dst_ox | (uint32_t)dst_sy | (uint32_t)dst_sq;
         const unsigned vec = ((or_all & 3u) == 0) ? 4u : (((or_all & 1u) == 0) ? 2u : 1u);
         align = vec * 4u;
         const uint32_t c_units = (uint32_t)dim_c / vec;
         new_grid[0] = DIV_ROUND_UP(c_units, alt->b.info.workgroup_size[0]);
         new_grid[1] = DIV_ROUND_UP((uint32_t)dim_q, alt->b.info.workgroup_size[1]);
         new_grid[2] = DIV_ROUND_UP((uint32_t)y_lim, alt->b.info.workgroup_size[2]);
      }

      src_bytes = src_elems * sizeof(uint32_t);
      dst_start = (uint64_t)(uint32_t)dst_ox * sizeof(uint32_t);
      dst_bytes = (dst_max - (uint64_t)(uint32_t)dst_ox + 1u) * sizeof(uint32_t);
   } else if (info->kind == HK_TENSOR_OP_CONCAT_Y) {
      int32_t dim_n = 0, dim_h = 0, dim_w = 1, dim_c = 0;
      int32_t dst_sn = 0, dst_yo = 0;
      if (!hk_read_push_i32(desc, info->dim_n_off, &dim_n) ||
          !hk_read_push_i32(desc, info->dim_h_off, &dim_h) ||
          (info->dim_q_off != UINT16_MAX &&
           !hk_read_push_i32(desc, info->dim_q_off, &dim_w)) ||
          !hk_read_push_i32(desc, info->dim_c_off, &dim_c) ||
          !hk_read_push_i32(desc, info->dst_stride_y_off, &dst_sn) ||
          (info->dst_off_x_off != UINT16_MAX &&
           !hk_read_push_i32(desc, info->dst_off_x_off, &dst_yo)))
         return normal;

      if (dim_n <= 0 || dim_h <= 0 || dim_w <= 0 || dim_c <= 0 ||
          dst_sn < 0 || dst_yo < 0 || (dim_n > 1 && dst_sn < dim_h))
         return normal;

      uint64_t x_lim = 0, y_lim = 0, src_elems = 0;
      if (__builtin_mul_overflow((uint64_t)(uint32_t)dim_w, (uint64_t)(uint32_t)dim_c, &x_lim) ||
          __builtin_mul_overflow((uint64_t)(uint32_t)dim_n, (uint64_t)(uint32_t)dim_h, &y_lim) ||
          x_lim > (uint64_t)INT32_MAX || y_lim > (uint64_t)INT32_MAX ||
          __builtin_mul_overflow(y_lim, x_lim, &src_elems) ||
          src_elems > (uint64_t)INT32_MAX / 4u)
         return normal;

      if (grid->count[0] < DIV_ROUND_UP((uint32_t)x_lim, info->local[0]) ||
          grid->count[1] < DIV_ROUND_UP((uint32_t)y_lim, info->local[1]))
         return normal;

      uint64_t dst_row_max = 0, dst_min_el = 0, dst_end_el = 0;
      if (__builtin_mul_overflow((uint64_t)(uint32_t)(dim_n - 1), (uint64_t)(uint32_t)dst_sn, &dst_row_max) ||
          __builtin_add_overflow(dst_row_max, (uint64_t)(uint32_t)dst_yo, &dst_row_max) ||
          __builtin_add_overflow(dst_row_max, (uint64_t)(uint32_t)(dim_h - 1), &dst_row_max) ||
          __builtin_mul_overflow((uint64_t)(uint32_t)dst_yo, x_lim, &dst_min_el) ||
          __builtin_mul_overflow(dst_row_max + 1u, x_lim, &dst_end_el) ||
          dst_end_el > (uint64_t)INT32_MAX / 4u)
         return normal;

      bool use_1d = false;
      if (dim_n == 1 && ((src_elems & 3u) == 0) && ((dst_min_el & 3u) == 0) &&
          api->tensor_op_primary->b.info.workgroup_size[0] > 0 &&
          api->tensor_op_primary->b.info.workgroup_size[1] == 1 &&
          api->tensor_op_primary->b.info.workgroup_size[2] == 1) {
         const uint64_t total4 = src_elems / 4u;
         const uint64_t wg_chunk =
            (uint64_t)api->tensor_op_primary->b.info.workgroup_size[0] * 4u;
         const uint64_t gx_1d = DIV_ROUND_UP(total4, wg_chunk);
         if (gx_1d > 0 && gx_1d <= 65535u) {
            alt = api->tensor_op_primary;
            align = 16;
            new_grid[0] = (uint32_t)gx_1d;
            new_grid[1] = 1;
            new_grid[2] = 1;
            use_1d = true;
         }
      }
      if (!use_1d) {
         alt = api->tensor_op_secondary;
         if (!alt || !alt->b.info.workgroup_size[0] || !alt->b.info.workgroup_size[1] ||
             !alt->b.info.workgroup_size[2])
            return normal;
         const unsigned vec = ((x_lim & 3u) == 0) ? 4u : (((x_lim & 1u) == 0) ? 2u : 1u);
         align = vec * 4u;
         const uint32_t x_units = (uint32_t)(x_lim / vec);
         new_grid[0] = DIV_ROUND_UP(x_units, alt->b.info.workgroup_size[0]);
         new_grid[1] = DIV_ROUND_UP((uint32_t)dim_h, alt->b.info.workgroup_size[1]);
         new_grid[2] = DIV_ROUND_UP((uint32_t)dim_n, alt->b.info.workgroup_size[2]);
      }

      src_bytes = src_elems * sizeof(uint32_t);
      dst_start = dst_min_el * sizeof(uint32_t);
      dst_bytes = (dst_end_el - dst_min_el) * sizeof(uint32_t);
   } else if (info->kind == HK_TENSOR_OP_RESAMPLE_NEAREST) {
      int32_t out_w = 0, out_h = 0, ch = 0, in_w = 0;
      int32_t sx_bits = 0, sy_bits = 0;
      if (!hk_read_push_i32(desc, info->dim_q_off, &out_w) ||
          !hk_read_push_i32(desc, info->dim_h_off, &out_h) ||
          !hk_read_push_i32(desc, info->dim_c_off, &ch) ||
          !hk_read_push_i32(desc, info->dst_stride_y_off, &in_w) ||
          !hk_read_push_i32(desc, info->dst_stride_q_off, &sx_bits) ||
          !hk_read_push_i32(desc, info->scale_y_off, &sy_bits))
         return normal;

      float scale_x = 0.0f, scale_y = 0.0f;
      memcpy(&scale_x, &sx_bits, sizeof(scale_x));
      memcpy(&scale_y, &sy_bits, sizeof(scale_y));
      if (out_w <= 0 || out_h <= 0 || ch <= 0 || in_w <= 0 ||
          !isfinite(scale_x) || !isfinite(scale_y) ||
          scale_x < 0.0f || scale_y < 0.0f)
         return normal;

      const float max_sx_f = floorf((float)(out_w - 1) * scale_x);
      const float max_sy_f = floorf((float)(out_h - 1) * scale_y);
      if (!isfinite(max_sx_f) || !isfinite(max_sy_f) ||
          max_sx_f < 0.0f || max_sx_f >= (float)in_w ||
          max_sy_f < 0.0f || max_sy_f > (float)(INT32_MAX / 4))
         return normal;

      uint64_t x_lim = 0, dst_elems = 0, src_px = 0, src_elems = 0;
      const uint64_t max_sx = (uint64_t)(int32_t)max_sx_f;
      const uint64_t max_sy = (uint64_t)(int32_t)max_sy_f;
      if (__builtin_mul_overflow((uint64_t)(uint32_t)out_w, (uint64_t)(uint32_t)ch, &x_lim) ||
          x_lim > (uint64_t)INT32_MAX ||
          __builtin_mul_overflow((uint64_t)(uint32_t)out_h, x_lim, &dst_elems) ||
          dst_elems > (uint64_t)INT32_MAX / 4u ||
          __builtin_mul_overflow(max_sy, (uint64_t)(uint32_t)in_w, &src_px) ||
          __builtin_add_overflow(src_px, max_sx + 1u, &src_px) ||
          __builtin_mul_overflow(src_px, (uint64_t)(uint32_t)ch, &src_elems) ||
          src_elems > (uint64_t)INT32_MAX / 4u)
         return normal;

      if (grid->count[0] < DIV_ROUND_UP((uint32_t)x_lim, info->local[0]) ||
          grid->count[1] < DIV_ROUND_UP((uint32_t)out_h, info->local[1]))
         return normal;

      alt = api->tensor_op_primary;
      if (!alt->b.info.workgroup_size[0] || !alt->b.info.workgroup_size[1] ||
          !alt->b.info.workgroup_size[2])
         return normal;
      const unsigned vec = ((ch & 3) == 0) ? 4u : (((ch & 1) == 0) ? 2u : 1u);
      align = vec * 4u;
      const uint32_t c_units = (uint32_t)ch / vec;
      new_grid[0] = DIV_ROUND_UP(c_units, alt->b.info.workgroup_size[0]);
      new_grid[1] = DIV_ROUND_UP((uint32_t)out_w, alt->b.info.workgroup_size[1]);
      new_grid[2] = DIV_ROUND_UP((uint32_t)out_h, alt->b.info.workgroup_size[2]);

      src_bytes = src_elems * sizeof(uint32_t);
      dst_start = 0;
      dst_bytes = dst_elems * sizeof(uint32_t);
   } else {
      return normal;
   }

   if (!hk_compute_alt_supported(dev, alt) ||
       !new_grid[0] || new_grid[0] > 65535u ||
       !new_grid[1] || new_grid[1] > 65535u ||
       !new_grid[2] || new_grid[2] > 65535u)
      return normal;

   struct hk_storage_backing src_b, dst_b;
   if (!hk_check_storage_backing(desc, info->src_set, info->src_binding, 0, src_bytes, align, &src_b) ||
       !hk_check_storage_backing(desc, info->dst_set, info->dst_binding, dst_start, dst_bytes, align, &dst_b) ||
       !hk_intervals_disjoint(&src_b, 0, src_bytes, &dst_b, dst_start, dst_bytes))
      return normal;

   grid->count[0] = new_grid[0];
   grid->count[1] = new_grid[1];
   grid->count[2] = new_grid[2];
   return alt;
}

static struct hk_shader *
hk_select_identity_copy4(struct hk_cmd_buffer *cmd, struct hk_api_shader *api,
                         struct hk_shader *normal, struct agx_grid *grid,
                         struct hk_copy4_dispatch_cert *cert_out,
                         uint64_t *loop_bound_out,
                         bool *im2col_push_valid_out,
                         uint32_t *im2col_push_off_out,
                         struct hk_im2col_push *im2col_push_out)
{
   struct hk_shader *copy = api->identity_copy4;
   const struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!copy)
      return normal;
   if (!hk_compute_alt_chip(dev->dev.chip) ||
       cmd->in_meta || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return normal;
   if (grid->mode != AGX_CDM_MODE_DIRECT || desc->root.cs.base_group[0] ||
       desc->root.cs.base_group[1] || desc->root.cs.base_group[2])
      return normal;
   if (!hk_compute_alt_supported(dev, copy))
      return normal;

   const struct hk_identity_copy4 *info = &api->identity_copy4_info;
   if (!hk_identity_copy4_supported_local(info->local) ||
       memcmp(info->local, normal->b.info.workgroup_size, sizeof(info->local)) ||
       copy->b.info.workgroup_size[0] == 0 ||
       copy->b.info.workgroup_size[1] == 0 ||
       copy->b.info.workgroup_size[2] != 1)
      return normal;

   if (info->kind == HK_IDENTITY_COPY4_PAD4) {
      int32_t in_s[4], out_s[4];
      for (unsigned d = 0; d < 4; ++d) {
         if (!hk_read_push_i32(desc, info->in_shape_off[d], &in_s[d]) ||
             !hk_read_push_i32(desc, info->out_shape_off[d], &out_s[d]) ||
             in_s[d] <= 0 || out_s[d] <= 0)
            return normal;
      }
      if ((in_s[3] % 4) != 0 || (out_s[3] % 4) != 0)
         return normal;
      uint64_t in_elems = 1, out_elems = 1;
      for (unsigned d = 0; d < 4; ++d) {
         if (__builtin_mul_overflow(in_elems, (uint64_t)(uint32_t)in_s[d], &in_elems) ||
             __builtin_mul_overflow(out_elems, (uint64_t)(uint32_t)out_s[d], &out_elems))
            return normal;
      }
      const uint64_t in_bytes = in_elems * sizeof(uint32_t);
      const uint64_t out_bytes = out_elems * sizeof(uint32_t);
      if (in_elems > (uint64_t)INT32_MAX / 4 || out_elems > (uint64_t)INT32_MAX / 4)
         return normal;
      const uint64_t orig_x = (uint64_t)(uint32_t)out_s[2] * (uint32_t)out_s[3];
      const uint64_t orig_y = (uint64_t)(uint32_t)out_s[0] * (uint32_t)out_s[1];
      if (grid->count[2] != 1 ||
          orig_x > (uint64_t)INT32_MAX || orig_y > (uint64_t)INT32_MAX ||
          grid->count[0] < DIV_ROUND_UP((uint32_t)orig_x, info->local[0]) ||
          grid->count[1] < DIV_ROUND_UP((uint32_t)orig_y, info->local[1]) ||
          (uint64_t)grid->count[0] * info->local[0] > (uint64_t)INT32_MAX ||
          (uint64_t)grid->count[1] * info->local[1] > (uint64_t)INT32_MAX)
         return normal;
      uint32_t max_pad_idx = 0;
      for (unsigned d = 0; d < 4; ++d)
         max_pad_idx = MAX2(max_pad_idx, info->pad_idx[d]);
      const uint64_t pad_bytes = ((uint64_t)max_pad_idx + 1) * sizeof(uint32_t);
      struct hk_storage_backing src_b, pad_b, dst_b;
      if (!hk_check_storage_backing(desc, info->src_set, info->src_binding, 0, in_bytes, 16, &src_b) ||
          !hk_check_storage_backing(desc, info->pad_set, info->pad_binding, 0, pad_bytes, 4, &pad_b) ||
          !hk_check_storage_backing(desc, info->dst_set, info->dst_binding, 0, out_bytes, 16, &dst_b))
         return normal;
      if (!hk_intervals_disjoint(&src_b, 0, in_bytes, &dst_b, 0, out_bytes) ||
          !hk_intervals_disjoint(&pad_b, 0, pad_bytes, &dst_b, 0, out_bytes))
         return normal;

      const uint64_t out_x = (uint64_t)(uint32_t)out_s[2] * ((uint32_t)out_s[3] / 4);
      const uint64_t out_y = (uint64_t)(uint32_t)out_s[0] * (uint32_t)out_s[1];
      if (out_x > UINT32_MAX || out_y > UINT32_MAX)
         return normal;
      if (cert_out) {
         *cert_out = (struct hk_copy4_dispatch_cert){
            .role = HK_COMPUTE_PAIR_PAD4,
            .bindings = {src_b, pad_b, dst_b},
            .extra.pad4 = {
               .in_shape = {(uint32_t)in_s[0], (uint32_t)in_s[1],
                            (uint32_t)in_s[2], (uint32_t)in_s[3]},
               .out_shape = {(uint32_t)out_s[0], (uint32_t)out_s[1],
                             (uint32_t)out_s[2], (uint32_t)out_s[3]},
               .pad_idx = {info->pad_idx[0], info->pad_idx[1],
                           info->pad_idx[2], info->pad_idx[3]},
               .in_bytes = in_bytes,
               .out_bytes = out_bytes,
               .pad_bytes = pad_bytes,
            },
         };
      }
      grid->count[0] = DIV_ROUND_UP((uint32_t)out_x, copy->b.info.workgroup_size[0]);
      grid->count[1] = DIV_ROUND_UP((uint32_t)out_y, copy->b.info.workgroup_size[1]);
      grid->count[2] = 1;
      return copy;
   }

   if (copy->b.info.workgroup_size[1] != 1)
      return normal;

   uint64_t bytes = 0;
   uint64_t src_start = 0, dst_start = 0;
   if (info->kind == HK_IDENTITY_COPY4_IM2COL_1X1) {
      uint32_t k;
      if (!hk_identity_copy4_required_bytes(desc, info, *grid, info->local, &bytes, &k))
         return hk_select_im2col_vec4(cmd, api, normal, grid, cert_out,
                                      loop_bound_out, im2col_push_valid_out,
                                      im2col_push_off_out, im2col_push_out);
   } else if (info->kind == HK_IDENTITY_COPY4_LINEAR_COPY ||
              info->kind == HK_IDENTITY_COPY4_LINEAR_OFFSET ||
              info->kind == HK_IDENTITY_COPY4_LINEAR_FADD) {
      int32_t count = 0;
      if (!hk_read_push_i32(desc, info->count_offset, &count))
         return normal;
      if (count <= 0 || (count % 4) != 0)
         return normal;
      if (grid->count[1] != 1 || grid->count[2] != 1 ||
          grid->count[0] < DIV_ROUND_UP((uint32_t)count, info->local[0]) ||
          (uint64_t)grid->count[0] * info->local[0] > (uint64_t)INT32_MAX)
         return normal;
      bytes = (uint64_t)(uint32_t)count * sizeof(uint32_t);
      if (bytes > (uint64_t)INT32_MAX + 1)
         return normal;
      if (info->kind == HK_IDENTITY_COPY4_LINEAR_OFFSET) {
         int32_t so = 0, doff = 0;
         if (!hk_read_push_i32(desc, info->src_offset_offset, &so) ||
             !hk_read_push_i32(desc, info->dst_offset_offset, &doff))
            return normal;
         if (so < 0 || doff < 0 || (so % 4) != 0 || (doff % 4) != 0 ||
             (uint64_t)(uint32_t)so + (uint32_t)count > (uint64_t)INT32_MAX ||
             (uint64_t)(uint32_t)doff + (uint32_t)count > (uint64_t)INT32_MAX)
            return normal;
         src_start = (uint64_t)(uint32_t)so * sizeof(uint32_t);
         dst_start = (uint64_t)(uint32_t)doff * sizeof(uint32_t);
      }
   } else {
      return normal;
   }

   const unsigned nsrc = info->src_count ? info->src_count : 1;
   if (nsrc > 2)
      return normal;
   const uint8_t sets[3] = {info->src_set, info->src1_set, info->dst_set};
   const uint16_t bindings[3] = {info->src_binding, info->src1_binding, info->dst_binding};
   const uint64_t starts[3] = {src_start, src_start, dst_start};
   struct hk_storage_backing backings[3];
   for (unsigned i = 0; i < 3; i++) {
      if (i == 1 && nsrc < 2)
         continue;
      if (!hk_check_storage_backing(desc, sets[i], bindings[i], starts[i], bytes, 16, &backings[i]))
         return normal;
   }

   const bool kind_allows_inplace =
      info->kind == HK_IDENTITY_COPY4_LINEAR_COPY ||
      info->kind == HK_IDENTITY_COPY4_LINEAR_FADD;
   bool same_src0_dst = false;
   if (!hk_copy4_classify_intervals(kind_allows_inplace, nsrc, backings, src_start,
                                    dst_start, bytes, &same_src0_dst))
      return normal;

   if (cert_out && nsrc == 1) {
      *cert_out = (struct hk_copy4_dispatch_cert){
         .role = same_src0_dst ? HK_COMPUTE_PAIR_SELF_COPY : HK_COMPUTE_PAIR_COPY4,
         .bindings = {backings[0], backings[2]},
         .extra.copy4 = {
            .src_start = src_start,
            .dst_start = dst_start,
            .bytes = bytes,
         },
      };
   } else if (cert_out && info->kind == HK_IDENTITY_COPY4_LINEAR_FADD &&
              nsrc == 2 && api->compute_pair_producer &&
              api->compute_pair_producer->info.role == HK_COMPUTE_PAIR_FADD) {
      *cert_out = (struct hk_copy4_dispatch_cert){
         .role = HK_COMPUTE_PAIR_FADD,
         .bindings = {backings[0], backings[1], backings[2]},
         .extra.copy4 = {
            .src_start = src_start,
            .dst_start = dst_start,
            .bytes = bytes,
         },
      };
   }

   /* Flattened 1D vec4 grid: each invocation transfers up to 4 coalesced vec4s. */
   const uint32_t total_vec4 = (uint32_t)(bytes / 16);
   const uint32_t wg_vec4 = (uint32_t)copy->b.info.workgroup_size[0] * 4;
   grid->count[0] = DIV_ROUND_UP(total_vec4, wg_vec4);
   grid->count[1] = 1;
   grid->count[2] = 1;
   return copy;
}

static struct hk_shader *
hk_select_depthwise_vec4(struct hk_cmd_buffer *cmd, struct hk_api_shader *api,
                         struct hk_shader *normal, struct agx_grid *grid,
                         uint64_t pack_loop_params[HK_PACK_LOOP_PARAM_COUNT],
                         uint64_t *loop_bound_out)
{
   struct hk_shader *alt = api->depthwise_vec4;
   const struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!alt || !api->compute_pair ||
       api->compute_pair->role != HK_COMPUTE_PAIR_DEPTHWISE)
      return normal;
   if (!hk_compute_alt_chip(dev->dev.chip) ||
       cmd->in_meta || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return normal;
   if (grid->mode != AGX_CDM_MODE_DIRECT ||
       !hk_nir_dispatch_zero_base(desc->root.cs.base_group))
      return normal;
   if (!hk_compute_alt_supported(dev, alt) ||
       alt->b.info.workgroup_size[0] == 0 || alt->b.info.workgroup_size[1] == 0 ||
       alt->b.info.workgroup_size[2] == 0)
      return normal;

   const struct hk_nir_depthwise_output *dw = &api->compute_pair->depthwise;
   if (!dw->vec4_valid || dw->push_bytes > HK_COMPUTE_OPT_PUSH_BYTES)
      return normal;
   if (dw->local_size[0] != normal->b.info.workgroup_size[0] ||
       dw->local_size[1] != normal->b.info.workgroup_size[1] ||
       dw->local_size[2] != normal->b.info.workgroup_size[2])
      return normal;

   int32_t iw, ih, ow, oh, kw, kh, sx, sy, dx, dy, px, py, ch, has_bias = 0;
   if (!hk_read_push_i32(desc, dw->input_width_offset_B, &iw) ||
       !hk_read_push_i32(desc, dw->input_height_offset_B, &ih) ||
       !hk_read_push_i32(desc, dw->width_offset_B, &ow) ||
       !hk_read_push_i32(desc, dw->height_offset_B, &oh) ||
       !hk_read_push_i32(desc, dw->kernel_width_offset_B, &kw) ||
       !hk_read_push_i32(desc, dw->kernel_height_offset_B, &kh) ||
       !hk_read_push_i32(desc, dw->stride_x_offset_B, &sx) ||
       !hk_read_push_i32(desc, dw->stride_y_offset_B, &sy) ||
       !hk_read_push_i32(desc, dw->dil_x_offset_B, &dx) ||
       !hk_read_push_i32(desc, dw->dil_y_offset_B, &dy) ||
       !hk_read_push_i32(desc, dw->pad_x_offset_B, &px) ||
       !hk_read_push_i32(desc, dw->pad_y_offset_B, &py) ||
       !hk_read_push_i32(desc, dw->channels_offset_B, &ch))
      return normal;
   if (dw->has_bias_buffer) {
      if (dw->has_bias_offset_B == UINT32_MAX)
         has_bias = 1;
      else if (!hk_read_push_i32(desc, dw->has_bias_offset_B, &has_bias))
         return normal;
   }

   if (iw <= 0 || ih <= 0 || ow <= 0 || oh <= 0 || kw <= 0 || kh <= 0 ||
       sx <= 0 || sy <= 0 || dx <= 0 || dy <= 0 ||
       px < -1048576 || px > 1048576 || py < -1048576 || py > 1048576 ||
       (uint64_t)ow * (uint32_t)sx + (uint64_t)kw * (uint32_t)dx > 0x3fffffffu ||
       (uint64_t)oh * (uint32_t)sy + (uint64_t)kh * (uint32_t)dy > 0x3fffffffu ||
       ch <= 0 || (ch % 4) != 0 || (has_bias != 0 && has_bias != 1))
      return normal;

   const uint64_t orig_x = (uint64_t)(uint32_t)ow * (uint32_t)ch;
   if (orig_x > (uint64_t)INT32_MAX ||
       grid->count[2] != 1 ||
       grid->count[0] < DIV_ROUND_UP((uint32_t)orig_x, dw->local_size[0]) ||
       grid->count[1] < DIV_ROUND_UP((uint32_t)oh, dw->local_size[1]) ||
       (uint64_t)grid->count[0] * dw->local_size[0] > (uint64_t)INT32_MAX ||
       (uint64_t)grid->count[1] * dw->local_size[1] > (uint64_t)INT32_MAX)
      return normal;

   const uint64_t in_bytes = (uint64_t)(uint32_t)iw * (uint32_t)ih * (uint32_t)ch * sizeof(uint32_t);
   const uint64_t wt_bytes = (uint64_t)(uint32_t)kw * (uint32_t)kh * (uint32_t)ch * sizeof(uint32_t);
   const uint64_t bs_bytes = has_bias ? (uint64_t)(uint32_t)ch * sizeof(uint32_t) : 0;
   const uint64_t out_bytes = orig_x * (uint32_t)oh * sizeof(uint32_t);
   if (in_bytes > (uint64_t)INT32_MAX + 1 || wt_bytes > (uint64_t)INT32_MAX + 1 ||
       out_bytes > (uint64_t)INT32_MAX + 1)
      return normal;

   if ((dw->reads[0].offset_B | dw->reads[1].offset_B |
        (has_bias ? dw->reads[2].offset_B : 0) | dw->output.offset_B) % 16)
      return normal;

   struct hk_storage_backing in_b, wt_b, bs_b, out_b;
   if (!hk_check_storage_backing(desc, dw->reads[0].set, dw->reads[0].binding,
                                 dw->reads[0].offset_B, in_bytes, 16, &in_b) ||
       !hk_check_storage_backing(desc, dw->reads[1].set, dw->reads[1].binding,
                                 dw->reads[1].offset_B, wt_bytes, 16, &wt_b) ||
       !hk_check_storage_backing(desc, dw->output.set, dw->output.binding,
                                 dw->output.offset_B, out_bytes, 16, &out_b))
      return normal;
   if (has_bias &&
       !hk_check_storage_backing(desc, dw->reads[2].set, dw->reads[2].binding,
                                 dw->reads[2].offset_B, bs_bytes, 16, &bs_b))
      return normal;

   if (!hk_intervals_disjoint(&in_b, dw->reads[0].offset_B, in_bytes,
                              &out_b, dw->output.offset_B, out_bytes) ||
       !hk_intervals_disjoint(&wt_b, dw->reads[1].offset_B, wt_bytes,
                              &out_b, dw->output.offset_B, out_bytes) ||
       (has_bias &&
        !hk_intervals_disjoint(&bs_b, dw->reads[2].offset_B, bs_bytes,
                               &out_b, dw->output.offset_B, out_bytes)))
      return normal;

   const uint64_t out_pairs = DIV_ROUND_UP((uint64_t)(uint32_t)ow, 2);
   if (out_pairs > UINT32_MAX)
      return normal;
   const uint32_t gx = DIV_ROUND_UP((uint32_t)ch / 4, alt->b.info.workgroup_size[0]);
   const uint32_t gy = DIV_ROUND_UP((uint32_t)out_pairs, alt->b.info.workgroup_size[1]);
   const uint32_t gz = DIV_ROUND_UP((uint32_t)oh, alt->b.info.workgroup_size[2]);
   if (gx > 65535 || gy > 65535 || gz > 65535)
      return normal;
   grid->count[0] = gx;
   grid->count[1] = gy;
   grid->count[2] = gz;
   if (pack_loop_params) {
      pack_loop_params[HK_PACK_LOOP_PARAM_DW_KH] = (uint32_t)kh;
      pack_loop_params[HK_PACK_LOOP_PARAM_DW_KW] = (uint32_t)kw;
   }
   if (loop_bound_out) {
      uint64_t params[HK_PACK_LOOP_PARAM_COUNT] = {0};
      params[HK_PACK_LOOP_PARAM_DW_KH] = (uint32_t)kh;
      params[HK_PACK_LOOP_PARAM_DW_KW] = (uint32_t)kw;
      hk_pack_eval_effective_instrs(&alt->pack_loop_bound,
                                    alt->b.info.stats.instrs, params,
                                    loop_bound_out);
   }
   return alt;
}

static struct hk_shader *
hk_select_gemm_cmat(struct hk_cmd_buffer *cmd, struct hk_api_shader *api,
                    struct hk_shader *normal, struct agx_grid *grid,
                    enum hk_compute_pair_alt_kind *alt_kind_out,
                    uint64_t pack_loop_params[HK_PACK_LOOP_PARAM_COUNT],
                    uint64_t *loop_bound_out)
{
   const struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if ((!api->gemm_cmat16 && !api->gemm_cmat32 && !api->gemm_cmat64) ||
       !api->compute_pair ||
       api->compute_pair->role != HK_COMPUTE_PAIR_GEMM)
      return normal;
   if (!hk_compute_alt_chip(dev->dev.chip) ||
       !agx_chip_cooperative_matrix_supported(dev->dev.chip) ||
       cmd->in_meta || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return normal;
   if (grid->mode != AGX_CDM_MODE_DIRECT || desc->root.cs.base_group[0] ||
       desc->root.cs.base_group[1] || desc->root.cs.base_group[2] ||
       grid->count[2] != 1)
      return normal;

   const struct hk_nir_gemm_output *gemm = &api->compute_pair->gemm;
   if (!gemm->cmat_valid || gemm->push_bytes > HK_COMPUTE_OPT_PUSH_BYTES ||
       gemm->local_size[0] != normal->b.info.workgroup_size[0] ||
       gemm->local_size[1] != normal->b.info.workgroup_size[1] ||
       gemm->local_size[2] != normal->b.info.workgroup_size[2])
      return normal;

   int32_t m_i = 0, n_i = 0, k_i = 0, bias_mode = 2;
   if (!hk_read_push_i32(desc, gemm->n_offset_B, &n_i) ||
       !hk_read_push_i32(desc, gemm->k_offset_B, &k_i))
      return normal;
   if (n_i <= 0 || k_i <= 0)
      return normal;

   if (gemm->has_bias_mode) {
      if (!hk_read_push_i32(desc, gemm->bias_mode_offset_B, &bias_mode))
         return normal;
      if (bias_mode < 0 || bias_mode > 2 ||
          !(gemm->bias_mode_mask & (1u << bias_mode)))
         return normal;
   } else if (gemm->has_bias_buffer) {
      if (gemm->bias_mode_mask == (1u << 0))
         bias_mode = 0;
      else if (gemm->bias_mode_mask == (1u << 1))
         bias_mode = 1;
      else
         return normal;
   }

   uint64_t m_u = 0;
   if (gemm->is_guarded) {
      if (!hk_read_push_i32(desc, gemm->m_offset_B, &m_i) || m_i <= 0)
         return normal;
      m_u = (uint32_t)m_i;
   } else {
      m_u = (uint64_t)grid->count[1] * 32;
   }
   if (!hk_gemm_cmat_dispatch_dims_ok(gemm->is_guarded, m_u, (uint32_t)n_i,
                                      (uint32_t)k_i, grid->count))
      return normal;

   /* Tile-width selection (all 128t, 4 KiB shared A): see
    * hk_gemm_cmat_select_tile_n(). Exact N multiples pick the widest exact
    * tile so guarded dispatches can specialize to unguarded variants when
    * M%tile_m==0 and K%8==0; small-grid high-K shapes favor cmat16. */
   uint32_t tile_n = hk_gemm_cmat_select_tile_n(
      m_u, (uint32_t)n_i, (uint32_t)k_i,
      api->gemm_cmat16 != NULL, api->gemm_cmat32 != NULL,
      api->gemm_cmat64 != NULL);
   struct hk_shader *alt =
      tile_n == 16 ? api->gemm_cmat16 :
      tile_n == 32 ? api->gemm_cmat32 :
      tile_n == 64 ? api->gemm_cmat64 : NULL;
   if (!alt ||
       !hk_compute_alt_supported(dev, alt))
      return normal;

   const uint64_t n_u = (uint32_t)n_i;
   const uint64_t k_u = (uint32_t)k_i;
   uint64_t a_elems = 0, b_elems = 0, c_elems = 0;
   if (__builtin_mul_overflow(m_u, k_u, &a_elems) ||
       __builtin_mul_overflow(k_u, n_u, &b_elems) ||
       __builtin_mul_overflow(m_u, n_u, &c_elems))
      return normal;
   const uint64_t a_bytes = a_elems * sizeof(uint32_t);
   const uint64_t b_bytes = b_elems * sizeof(uint32_t);
   const uint64_t c_bytes = c_elems * sizeof(uint32_t);
   const uint64_t bias_bytes =
      (bias_mode == 0) ? m_u * sizeof(uint32_t) :
      (bias_mode == 1) ? n_u * sizeof(uint32_t) : 0;
   if (a_bytes > (uint64_t)INT32_MAX + 1 ||
       b_bytes > (uint64_t)INT32_MAX + 1 ||
       c_bytes > (uint64_t)INT32_MAX + 1 ||
       bias_bytes > (uint64_t)INT32_MAX + 1)
      return normal;

   const uint32_t a_align = gemm->is_guarded ? 4 : 16;
   if ((gemm->reads[0].offset_B % a_align) || (gemm->reads[1].offset_B % 4) ||
       (bias_bytes && (gemm->reads[2].offset_B % 4)) || (gemm->output.offset_B % 4))
      return normal;

   struct hk_storage_backing a_b, b_b, bs_b, c_b;
   if (!hk_check_storage_backing(desc, gemm->reads[0].set, gemm->reads[0].binding,
                                 gemm->reads[0].offset_B, a_bytes, a_align, &a_b) ||
       !hk_check_storage_backing(desc, gemm->reads[1].set, gemm->reads[1].binding,
                                 gemm->reads[1].offset_B, b_bytes, 4, &b_b) ||
       !hk_check_storage_backing(desc, gemm->output.set, gemm->output.binding,
                                 gemm->output.offset_B, c_bytes, 4, &c_b))
      return normal;
   if (bias_bytes &&
       !hk_check_storage_backing(desc, gemm->reads[2].set, gemm->reads[2].binding,
                                 gemm->reads[2].offset_B, bias_bytes, 4, &bs_b))
      return normal;

   if (!hk_intervals_disjoint(&a_b, gemm->reads[0].offset_B, a_bytes,
                              &c_b, gemm->output.offset_B, c_bytes) ||
       !hk_intervals_disjoint(&b_b, gemm->reads[1].offset_B, b_bytes,
                              &c_b, gemm->output.offset_B, c_bytes) ||
       (bias_bytes &&
        !hk_intervals_disjoint(&bs_b, gemm->reads[2].offset_B, bias_bytes,
                               &c_b, gemm->output.offset_B, c_bytes)))
      return normal;

   enum hk_compute_pair_alt_kind chosen_kind =
      tile_n == 16 ? HK_COMPUTE_PAIR_ALT_GEMM_CMAT16 :
      tile_n == 32 ? HK_COMPUTE_PAIR_ALT_GEMM_CMAT32 :
                     HK_COMPUTE_PAIR_ALT_GEMM_CMAT64;

   /* When an unguarded or exact-multiple guarded GEMM dispatch has sufficient
    * grid parallelism, specialize to wider/taller unguarded cmat tiles:
    * - 64x64 (K_step=16, 4x4 accs/SG, staggered pipe_b) when M%64==0, N%64==0,
    *   K%16==0, and (M/64)*(N/64) >= 25: halves B traffic, WGs, and barriers.
    * - 64x48 (K_step=16, 4x3 accs/SG, staggered pipe_b) when M%64==0, N%48==0,
    *   N%64!=0, K%8==0, and (M/64)*(N/48) >= 25: cuts A traffic 33-50% on N=96/144.
    * - 64x24 (K_step=16, 2x3 accs/SG, pipe_b) for remaining N%24==0.
    * - Otherwise specialize exact-multiple guarded dispatches to *_UNGUARDED. */
   if (api->compute_pair_producer) {
      const bool a_align16 = (gemm->reads[0].offset_B % 16u) == 0 &&
                             ((a_b.address | a_b.offset) % 16ull) == 0;
      const bool can_64x64 =
         (m_u % 64u) == 0 && (n_u % 64u) == 0 && (k_u % 8u) == 0 &&
         k_u >= 64u && (m_u / 64u) * (n_u / 64u) >= 48u && a_align16;
      const bool can_64x48 =
         !can_64x64 && (m_u % 64u) == 0 && (n_u % 48u) == 0 &&
         n_u >= 96u && (n_u % 64u) != 0 && (k_u % 8u) == 0 &&
         (m_u / 64u) * (n_u / 48u) >= 25u && a_align16;
      /* High-K K_step=32 tiles for narrow N (16/32) or non-32-aligned M%16==0:
       * halve K-loop barriers, double/quadruple workgroup parallelism on wide
       * GPUs, and enable unguarded specialization when M%16==0 (e.g. M=400).
       * Keep 32x32 gated to small-grid M (< 48 WGs at 64x32) so wide grids do
       * not double B reads. */
      const bool can_16x32 =
         !can_64x64 && !can_64x48 &&
         (m_u % 32u) != 0 && (m_u % 16u) == 0 && (n_u % 32u) == 0 &&
         k_u >= 32u && (k_u % 8u) == 0 && a_align16;
      const bool can_16x16 =
         !can_64x64 && !can_64x48 && !can_16x32 &&
         (m_u % 32u) != 0 && (m_u % 16u) == 0 && (n_u % 16u) == 0 &&
         k_u >= 32u && (k_u % 8u) == 0 && a_align16;
      const bool can_32x32 =
         !can_64x64 && !can_64x48 && !can_16x32 && !can_16x16 &&
         (m_u % 32u) == 0 && (n_u % 32u) == 0 && (n_u % 64u) != 0 &&
         k_u >= 64u && (k_u % 32u) == 0 &&
         (m_u / 64u) * (n_u / 32u) < 48u && a_align16;
      const bool can_32x16 =
         !can_64x64 && !can_64x48 && !can_16x32 && !can_16x16 && !can_32x32 &&
         (m_u % 32u) == 0 && (n_u % 16u) == 0 && (n_u % 32u) != 0 &&
         k_u >= 32u && (k_u % 16u) == 0 &&
         ((k_u % 32u) == 0 || (m_u / 32u) <= 200u) && a_align16;
      if (can_64x64) {
         const enum hk_compute_pair_alt_kind k64 =
            gemm->is_guarded ? HK_COMPUTE_PAIR_ALT_GEMM_CMAT64X64_UNGUARDED
                             : HK_COMPUTE_PAIR_ALT_GEMM_CMAT64X64;
         struct hk_shader *s64 = hk_compute_pair_get_or_compile_fused(
            dev, api->compute_pair_producer, NULL, k64,
            HK_COMPUTE_PAIR_DUAL_NONE, NULL, false, NULL, NULL);
         if (s64 &&
             hk_compute_alt_supported(dev, s64)) {
            alt = s64;
            tile_n = 64u;
            chosen_kind = k64;
         }
      } else if (can_64x48) {
         struct hk_shader *s48 = hk_compute_pair_get_or_compile_fused(
            dev, api->compute_pair_producer, NULL,
            HK_COMPUTE_PAIR_ALT_GEMM_CMAT48_UNGUARDED,
            HK_COMPUTE_PAIR_DUAL_NONE, NULL, false, NULL, NULL);
         if (s48 &&
             hk_compute_alt_supported(dev, s48)) {
            alt = s48;
            tile_n = 48u;
            chosen_kind = HK_COMPUTE_PAIR_ALT_GEMM_CMAT48_UNGUARDED;
         }
      } else if (can_16x32 || can_16x16 || can_32x32 || can_32x16) {
         const enum hk_compute_pair_alt_kind k_small =
            can_16x32 ? HK_COMPUTE_PAIR_ALT_GEMM_CMAT16X32_UNGUARDED :
            can_16x16 ? HK_COMPUTE_PAIR_ALT_GEMM_CMAT16X16_UNGUARDED :
            can_32x32 ? HK_COMPUTE_PAIR_ALT_GEMM_CMAT32X32_UNGUARDED :
                        HK_COMPUTE_PAIR_ALT_GEMM_CMAT32X16_UNGUARDED;
         struct hk_shader *s_sm = hk_compute_pair_get_or_compile_fused(
            dev, api->compute_pair_producer, NULL, k_small,
            HK_COMPUTE_PAIR_DUAL_NONE, NULL, false, NULL, NULL);
         if (s_sm &&
             hk_compute_alt_supported(dev, s_sm)) {
            alt = s_sm;
            tile_n = hk_compute_pair_alt_gemm_tile_n(k_small);
            chosen_kind = k_small;
         }
      } else if ((n_u % 24u) == 0 && (n_u % 32u) != 0 && (n_u % 64u) != 0 &&
                 hk_gemm_cmat_can_specialize_unguarded(gemm->is_guarded, m_u, n_u, k_u,
                                                       24u, gemm->reads[0].offset_B,
                                                       a_b.address, a_b.offset)) {
         struct hk_shader *ug24 = hk_compute_pair_get_or_compile_fused(
            dev, api->compute_pair_producer, NULL,
            HK_COMPUTE_PAIR_ALT_GEMM_CMAT24_UNGUARDED,
            HK_COMPUTE_PAIR_DUAL_NONE, NULL, false, NULL, NULL);
         if (ug24 &&
             hk_compute_alt_supported(dev, ug24)) {
            alt = ug24;
            tile_n = 24u;
            chosen_kind = HK_COMPUTE_PAIR_ALT_GEMM_CMAT24_UNGUARDED;
         }
      } else if (hk_gemm_cmat_can_specialize_unguarded(
                    gemm->is_guarded, m_u, n_u, k_u, tile_n,
                    gemm->reads[0].offset_B, a_b.address, a_b.offset)) {
         enum hk_compute_pair_alt_kind ug_kind =
            tile_n == 16 ? HK_COMPUTE_PAIR_ALT_GEMM_CMAT16_UNGUARDED :
            tile_n == 32 ? HK_COMPUTE_PAIR_ALT_GEMM_CMAT32_UNGUARDED :
                           HK_COMPUTE_PAIR_ALT_GEMM_CMAT64_UNGUARDED;
         struct hk_shader *ug = hk_compute_pair_get_or_compile_fused(
            dev, api->compute_pair_producer, NULL, ug_kind,
            HK_COMPUTE_PAIR_DUAL_NONE, NULL, false, NULL, NULL);
         if (ug && hk_compute_alt_supported(dev, ug)) {
            alt = ug;
            chosen_kind = ug_kind;
         }
      }
   }

   const uint32_t tile_m = hk_compute_pair_alt_gemm_tile_m(chosen_kind);
   const uint64_t gx = DIV_ROUND_UP(n_u, tile_n);
   const uint64_t gy = DIV_ROUND_UP(m_u, tile_m);
   if (gx > 65535 || gy > 65535)
      return normal;

   grid->count[0] = (uint32_t)gx;
   grid->count[1] = (uint32_t)gy;
   grid->count[2] = 1;
   if (alt_kind_out)
      *alt_kind_out = chosen_kind;
   if (pack_loop_params) {
      const uint32_t k_step = hk_compute_pair_alt_gemm_k_step(chosen_kind);
      pack_loop_params[HK_PACK_LOOP_PARAM_GEMM_K_ITERS] =
         DIV_ROUND_UP(k_u, k_step);
   }
   if (loop_bound_out && pack_loop_params)
      hk_pack_eval_effective_instrs(&alt->pack_loop_bound,
                                    alt->b.info.stats.instrs, pack_loop_params,
                                    loop_bound_out);
   return alt;
}

static bool
hk_g17p_cs_loader_has_patch_conflict(const struct hk_g17p_loader *l,
                                     uint32_t group_a_mask,
                                     uint32_t group_b_mask,
                                     uint32_t indep_mask)
{
   if (!l->plan.shared)
      return false;
   for (unsigned i = 0; i < l->plan.range_count; ++i) {
      const unsigned leader = l->plan.leader[i];
      if ((indep_mask & BITFIELD_BIT(i)) && leader != i)
         return true;
      if ((indep_mask & BITFIELD_BIT(leader)) && i != leader)
         return true;
      if (((group_a_mask & BITFIELD_BIT(i)) != 0) !=
          ((group_a_mask & BITFIELD_BIT(leader)) != 0))
         return true;
      if (((group_b_mask & BITFIELD_BIT(i)) != 0) !=
          ((group_b_mask & BITFIELD_BIT(leader)) != 0))
         return true;
   }
   return false;
}

static const struct hk_g17p_loader *
hk_g17p_cs_loader_for_fast(struct hk_device *dev, struct hk_shader *s,
                           struct hk_linked_shader *linked,
                           const struct hk_g17p_compute_launch_cache *cache,
                           const struct hk_g17p_loader *l,
                           uint32_t group_a_mask, uint32_t group_b_mask,
                           uint32_t indep_mask)
{
   if (hk_g17p_cs_loader_has_patch_conflict(l, group_a_mask, group_b_mask,
                                            indep_mask)) {
      struct agx3_g17p_compute_program_desc ind_desc;
      if (!hk_g17p_linked_program_desc(
             dev, s, linked, AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
             cache->ranges, cache->range_count, &ind_desc))
         return NULL;
      const struct hk_g17p_loader *ind = hk_g17p_loader_get_ex(
         dev, &linked->g17p_compute_templates, &ind_desc, true);
      if (!ind || ind->plan.shared || !ind->length ||
          ind->length > HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE)
         return NULL;
      l = ind;
   }
   if (!l->length || l->length > HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE ||
       !hk_g17p_patch_plan_fits(&l->plan, cache->ranges))
      return NULL;
   return l;
}

static bool
hk_g17p_cs_collect_set_relocs(const struct hk_g17p_loader *l,
                              const struct hk_g17p_compute_launch_cache *cache,
                              uint32_t set_mask,
                              struct hk_agx3_set_ioto_reloc out[HK_G17P_PATCH_MAX_RELOCS],
                              uint8_t *count_out)
{
   uint8_t count = 0;
   for (unsigned r = 0; r < l->plan.reloc_count; ++r) {
      const struct hk_g17p_patch_reloc *rel = &l->plan.relocs[r];
      if (!(set_mask & BITFIELD_BIT(rel->range)))
         continue;
      const uint8_t set = cache->set_ids[rel->range];
      if (set >= HK_MAX_SETS || count >= HK_G17P_PATCH_MAX_RELOCS)
         return false;
      out[count++] = (struct hk_agx3_set_ioto_reloc){
         .dest = {rel->dest[0], rel->dest[1]},
         .span_offset_B = cache->set_offsets[rel->range],
         .delta = rel->delta,
         .offset = rel->offset,
         .set = set,
         .short_mask = rel->short_mask,
      };
   }
   *count_out = count;
   return count > 0;
}

static void
dispatch_grid_shader_impl(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                          struct agx_grid grid, bool in_threads);

static void
dispatch_grid_shader(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                     struct agx_grid grid, bool in_threads)
{
   /* An application's shader writes through the buffers and storage images
    * it is given and nothing else (hk_zclear_write_shader()). The driver's
    * own shaders, which run inside a meta operation or a transfer, keep the
    * default. */
   const bool app = !cmd->in_meta && !cmd->sync.xfer_depth;
   if (!cmd->in_meta && hk_cmd_buffer_device(cmd)->g17p_storage_decomp.enabled) {
      if (unlikely(s->info.writes_external_memory))
         cmd->g17p_storage.writes_buffer_mem = true;
      if (unlikely(hk_shader_uses_storage_images(s) ||
                   s->b.info.uses_ray_traversal))
         hk_g17p_storage_flush_dirty_compute(cmd);
   }
   if (app)
      cmd->zclear.shader_depth++;
   dispatch_grid_shader_impl(cmd, s, grid, in_threads);
   if (app)
      cmd->zclear.shader_depth--;
}

static void
dispatch_grid_shader_impl(struct hk_cmd_buffer *cmd, struct hk_shader *s,
                          struct agx_grid grid, bool in_threads)
{
   if (agx_is_shader_empty(&s->b))
      return;

   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (hk_conditional_render_is_active(&cmd->state.conditional, cmd->in_meta,
                                        cmd->conditional_meta)) {
      const uint64_t patched = hk_apply_conditional_rendering(
         cmd, desc->root.cs.group_count_addr, 3, AGX_BARRIER_ALL);
      if (!patched)
         return;

      /* All API dispatch forms already publish their three group counts in
       * the root. Point both the shader-visible count and the command-stream
       * indirect launch at the predicated copy, so skipped commands also
       * contribute zero pipeline-stat invocations. */
      desc->root.cs.group_count_addr = patched;
      hk_root_mark_dirty(desc);
      grid = agx_grid_indirect(patched);
   }

   /* Keep a batch of indirect launches open (hk_dispatch_g17p_native()). */
   const bool indirect_batch_acquire =
      agx_is_indirect(grid) && (!cmd->in_meta || cmd->state.as_build_recording);
   if (indirect_batch_acquire)
      cmd->state.pending_indirect_recording = true;
   struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true /* compute */);
   if (indirect_batch_acquire)
      cmd->state.pending_indirect_recording = false;
   if (!cs)
      return;

   if (cs->compute_pair)
      hk_cs_invalidate_compute_pair(cs);

   struct hk_api_shader *api = cmd->state.cs.shader;
   const bool late_lazy =
      !cmd->in_meta && api && api->late_desc_lazy_twin &&
      (api->border_source ||
       (api->minmax_source &&
        hk_descriptor_state_may_need_late_minmax(&cmd->state.cs.descriptors,
                                                 api->minmax_set_mask)) ||
       api->min_lod_source || api->lod_bias_source ||
       api->long_texel_source) &&
      s == hk_only_variant(api);
   const uint32_t orig_groups[3] = {grid.count[0], grid.count[1], grid.count[2]};

   struct agx_workgroup local_size =
      agx_workgroup(s->b.info.workgroup_size[0], s->b.info.workgroup_size[1],
                    s->b.info.workgroup_size[2]);

   bool invocation_stat = false;
   /* Internal compute work must not contribute to the application's active
    * pipeline query. This also honours hk_pipeline_stat_addr's !in_meta
    * contract in debug builds; graphics meta pauses its own counters. */
   if (!cmd->in_meta) {
      uint64_t stat = hk_pipeline_stat_addr(
         cmd, VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT);

      if (hk_stat_enabled(stat)) {
         invocation_stat = true;
         perf_debug(cmd, "CS invocation statistic");
         uint64_t grid = cmd->state.cs.descriptors.root.cs.group_count_addr;

         libagx_increment_cs_invocations(cmd, agx_1d(1), AGX_BARRIER_ALL, grid,
                                         stat, agx_workgroup_threads(local_size));
      }
   }

   struct hk_shader *selected = s;
   struct hk_copy4_dispatch_cert copy4_cert = {.role = HK_COMPUTE_PAIR_NONE};
   enum hk_compute_pair_alt_kind selected_alt_kind = HK_COMPUTE_PAIR_ALT_NONE;
   uint64_t pack_loop_params[HK_PACK_LOOP_PARAM_COUNT] = {0};
   uint64_t loop_bound = 0;
   bool has_im2col_push = false;
   uint32_t im2col_push_off = 0;
   struct hk_im2col_push im2col_push = {0};
   if (!late_lazy && api && api->identity_copy4 && !api->compute_pair && !in_threads && !invocation_stat) {
      selected = hk_select_identity_copy4(cmd, api, s, &grid, &copy4_cert, &loop_bound,
                                          &has_im2col_push, &im2col_push_off, &im2col_push);
      /* Record-time no-op self-copy elision: runs after
       * hk_cs_invalidate_compute_pair() and is skipped whenever pipeline stats
       * (invocation_stat), conditional rendering (indirect grid), base_group,
       * or secondary CBs are active. Any preceding/following barriers remain in
       * the stream; cs->stats.calls++ and frame-anatomy accounting are skipped
       * here by design since no CDM dispatch is emitted. */
      if (copy4_cert.role == HK_COMPUTE_PAIR_SELF_COPY && cs->stats.cmds > 0)
         return;
      local_size = agx_workgroup(selected->b.info.workgroup_size[0],
                                 selected->b.info.workgroup_size[1],
                                 selected->b.info.workgroup_size[2]);
   } else if (!late_lazy && api && api->tensor_op_primary && !api->identity_copy4 &&
              !api->compute_pair && !in_threads && !invocation_stat) {
      selected = hk_select_tensor_op(cmd, api, s, &grid);
      local_size = agx_workgroup(selected->b.info.workgroup_size[0],
                                 selected->b.info.workgroup_size[1],
                                 selected->b.info.workgroup_size[2]);
   } else if (!late_lazy && api && api->depthwise_vec4 && api->compute_pair &&
              api->compute_pair->role == HK_COMPUTE_PAIR_DEPTHWISE &&
              !in_threads && !invocation_stat) {
      selected = hk_select_depthwise_vec4(cmd, api, s, &grid, pack_loop_params, &loop_bound);
      if (selected == api->depthwise_vec4)
         selected_alt_kind = HK_COMPUTE_PAIR_ALT_DEPTHWISE_VEC4;
      local_size = agx_workgroup(selected->b.info.workgroup_size[0],
                                 selected->b.info.workgroup_size[1],
                                 selected->b.info.workgroup_size[2]);
   } else if (!late_lazy && api && (api->gemm_cmat16 || api->gemm_cmat32 || api->gemm_cmat64) &&
              api->compute_pair &&
              api->compute_pair->role == HK_COMPUTE_PAIR_GEMM &&
              !in_threads && !invocation_stat) {
      selected = hk_select_gemm_cmat(cmd, api, s, &grid, &selected_alt_kind,
                                     pack_loop_params, &loop_bound);
      local_size = agx_workgroup(selected->b.info.workgroup_size[0],
                                 selected->b.info.workgroup_size[1],
                                 selected->b.info.workgroup_size[2]);
   }

   if (!agx_is_indirect(grid) && !in_threads) {
      grid.count[0] *= local_size.x;
      grid.count[1] *= local_size.y;
      grid.count[2] *= local_size.z;
   }

   /* The grid in threads is the same for any workgroup shape: a direct
    * launch of a shader whose builtins do not depend on the hardware
    * workgroup uses its smaller hardware workgroup
    * (agx_nir_lower_workgroup_split). */
   const struct agx_workgroup unsplit_local = local_size;
   bool coalesced_local = false;
   bool split_local = false;
   if (!agx_is_indirect(grid) && !in_threads && selected->b.info.launch_size[0]) {
      local_size = agx_workgroup(selected->b.info.launch_size[0],
                                 selected->b.info.launch_size[1],
                                 selected->b.info.launch_size[2]);
      split_local = true;
   } else if (!agx_is_indirect(grid) && !in_threads &&
              hk_chip_coalesces_workgroups(hk_cmd_buffer_device(cmd)->dev.chip) &&
              (selected->info.agx3_root_reads & HK_ROOT_PROVEN_WG_COALESCE_SAFE) &&
              !selected->b.info.uses_ray_traversal && !selected->b.info.local_size &&
              !selected->b.info.scratch_size &&
              !selected->b.info.agx3_spectpr_scratch_size &&
              !selected->b.info.uses_matrix16 &&
              !desc->root.cs.trace_rays_addr &&
              hk_nir_dispatch_zero_base(desc->root.cs.base_group)) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      const uint32_t eff_gprs = MAX2((uint32_t)selected->b.info.nr_gprs,
                                     (uint32_t)selected->b.info.nr_preamble_gprs);
      uint32_t max_wg =
         dev->vk.physical->properties.maxComputeWorkGroupInvocations;
      if (selected->b.info.stats.threads)
         max_wg = MIN2(max_wg, selected->b.info.stats.threads);
      if (eff_gprs > 256u)
         max_wg = 0;
      else if (eff_gprs)
         max_wg = MIN2(max_wg,
                       agx_occupancy_for_register_count(eff_gprs).max_threads);
      /* Short, low-register, loop-free pure-global shaders still hit AGX3's
       * per-WG CDM launch floor at wg=256 on massive grids; coalesce them up
       * to 512 threads (>= 1024 WGs). Account for native constant-program
       * register usage when preambles are active. General pure-global shaders
       * cap at 256 (>= 256 WGs, and always >= 4 * num_cores so wide GPUs
       * never lose core saturation); never 1024, which regresses on AGX3. */
      const uint32_t target_wg =
         (!selected->b.info.has_loops && selected->b.info.stats.instrs <= 64u &&
          eff_gprs <= 24u)
            ? 512u
            : 256u;
      const uint64_t min_wgs =
         MAX2(256ull, 4ull * agx_get_num_cores(&dev->dev));
      /* Larger multi-row workgroups on HAL200 can save compute time while
       * delaying the next render. Keep the launch granularity for tiled
       * dispatches with a recorded dependency on an earlier render. */
      const bool render_dependent =
         agx_chip_native_agx3(dev->dev.chip) && local_size.y > 1 &&
         cs->sync.dep[HK_SYNC_VDM].cut;
      uint16_t reshaped[3];
      if ((!render_dependent &&
           hk_coalesce_workgroup_size_ex(
              selected->b.info.workgroup_size, grid.count,
              dev->vk.physical->properties.maxComputeWorkGroupSize, max_wg,
              target_wg, min_wgs, reshaped)) ||
          hk_split_workgroup_size_ex(
             selected->b.info.workgroup_size, grid.count,
             2ull * agx_get_num_cores(&dev->dev), reshaped)) {
         local_size = agx_workgroup(reshaped[0], reshaped[1], reshaped[2]);
         coalesced_local = true;
      }
   }
   cmd->state.cs.lazy_unsplit_local[0] = unsplit_local.x;
   cmd->state.cs.lazy_unsplit_local[1] = unsplit_local.y;
   cmd->state.cs.lazy_unsplit_local[2] = unsplit_local.z;
   cmd->state.cs.lazy_coalesced_local = coalesced_local;
   cmd->state.cs.lazy_split_local = split_local;
   cmd->state.cs.lazy_in_threads = in_threads;

   if (cs->g18_dispatch_sealed) {
      cs = hk_cmd_buffer_get_cs(cmd, true);
      if (!cs) {
         cmd->state.cs.lazy_unsplit_local[0] = 0;
         cmd->state.cs.lazy_unsplit_local[1] = 0;
         cmd->state.cs.lazy_unsplit_local[2] = 0;
         cmd->state.cs.lazy_coalesced_local = false;
         cmd->state.cs.lazy_split_local = false;
         cmd->state.cs.lazy_in_threads = false;
         return;
      }
   }
   cs = hk_cmd_buffer_agx3b_rq_profile_cs(
      cmd, &cmd->current_cs.cs, cs, selected->b.info.uses_ray_traversal,
      selected->info.agx3b_gen1_rq_compact);
   if (!cs) {
      cmd->state.cs.lazy_unsplit_local[0] = 0;
      cmd->state.cs.lazy_unsplit_local[1] = 0;
      cmd->state.cs.lazy_unsplit_local[2] = 0;
      cmd->state.cs.lazy_coalesced_local = false;
      cmd->state.cs.lazy_split_local = false;
      cmd->state.cs.lazy_in_threads = false;
      return;
   }
   /* A single-kick trace (hk_trace_rays_single_kick()) launches whichever
    * of its kernels the GPU selects from the one stream that names them all,
    * so every kernel's resource profile must land in that stream. Take each
    * captured kernel as driving the intersector: a split then comes before
    * the first kernel, never between two. */
   const uint32_t m5_window_threads =
      unlikely(late_lazy) ? MAX2(agx_workgroup_threads(local_size),
                                 agx_workgroup_threads(unsplit_local))
                          : agx_workgroup_threads(local_size);
   cs = hk_cmd_buffer_m5_window_cs(cmd, &cmd->current_cs.cs, cs,
                                   selected->b.info.uses_ray_traversal ||
                                      cmd->m5_rt_capture,
                                   m5_window_threads);
   if (!cs) {
      cmd->state.cs.lazy_unsplit_local[0] = 0;
      cmd->state.cs.lazy_unsplit_local[1] = 0;
      cmd->state.cs.lazy_unsplit_local[2] = 0;
      cmd->state.cs.lazy_coalesced_local = false;
      cmd->state.cs.lazy_split_local = false;
      cmd->state.cs.lazy_in_threads = false;
      return;
   }
   uint8_t saved_im2col_push[sizeof(struct hk_im2col_push)];
   if (has_im2col_push) {
      memcpy(saved_im2col_push, desc->root.push + im2col_push_off, sizeof(saved_im2col_push));
      memcpy(desc->root.push + im2col_push_off, &im2col_push, sizeof(im2col_push));
      hk_root_mark_dirty(desc);
   }
   cs->last_agx2_cdm_launch = NULL;
   hk_dispatch_with_local_size(cmd, cs, selected, grid, local_size);
   cmd->state.cs.lazy_unsplit_local[0] = 0;
   cmd->state.cs.lazy_unsplit_local[1] = 0;
   cmd->state.cs.lazy_unsplit_local[2] = 0;
   cmd->state.cs.lazy_coalesced_local = false;
   cmd->state.cs.lazy_split_local = false;
   cmd->state.cs.lazy_in_threads = false;
   if (unlikely(late_lazy && selected == s && cs->last_agx2_cdm_launch &&
                agx_chip_is_agx2(hk_cmd_buffer_device(cmd)->dev.chip))) {
      struct hk_lazy_twin_site site = {
         .kind = HK_LAZY_TWIN_SITE_AGX2_CDM,
         .ref = api->lazy_twin_ref,
         .cs = cs,
         .record = cs->last_agx2_cdm_launch,
         .needs_border = api->border_source != NULL,
         .needs_minmax = api->minmax_source != NULL,
         .lod_bias_trigger_mask = api->lod_bias_source ? api->lod_bias_trigger_mask : 0,
         .needs_long_texel = api->long_texel_source != NULL,
         .min_lod_unemulated_mask =
            api->min_lod_source ? (api->min_lod_candidate_mask & ~api->min_lod_emulated_mask) : 0,
         .root_gpu = desc->uploaded_root.gpu,
         .root_cpu = desc->uploaded_root.cpu,
         .root_size = desc->uploaded_root_size,
         .comp = {
            .global_size = {grid.count[0], grid.count[1], grid.count[2]},
            .local_size = {unsplit_local.x, unsplit_local.y, unsplit_local.z},
            .cdm_mode = (uint8_t)grid.mode,
            .coalesced_local = coalesced_local,
            .split_local = split_local,
            .in_threads = in_threads,
         },
      };
      hk_cmd_lazy_twin_site_init_minmax(cmd, &site, &cmd->state.cs.descriptors,
                                        api->minmax_set_mask);
      hk_cmd_buffer_note_lazy_twin_site(cmd, &site);
   }
   if (has_im2col_push) {
      memcpy(desc->root.push + im2col_push_off, saved_im2col_push, sizeof(saved_im2col_push));
      hk_root_mark_dirty(desc);
   }
   const bool pair_chip =
      !late_lazy &&
      hk_compute_pair_fusion_chip(hk_cmd_buffer_device(cmd)->dev.chip);
   if (pair_chip && !in_threads && !invocation_stat && api && api->compute_pair &&
       (selected == s || selected_alt_kind != HK_COMPUTE_PAIR_ALT_NONE))
      hk_record_compute_pair(cmd, cs, api, selected, selected_alt_kind,
                             pack_loop_params, orig_groups, grid);
   else if (pair_chip && !in_threads && !invocation_stat &&
            copy4_cert.role != HK_COMPUTE_PAIR_NONE)
      hk_record_copy4_pair(cmd, cs, api, selected, &copy4_cert, orig_groups,
                           grid);
   else if (pair_chip && !in_threads && !invocation_stat && api && selected == s &&
            (api->stencil_2d || api->compute_opt))
      hk_record_canny_pair(cmd, cs, api, selected, orig_groups, grid,
                           local_size);
   cs->uses_global_atomics |= selected->b.info.uses_global_atomics;
   if (agx_is_indirect(grid)) {
      cs->pack_loops |= selected->b.info.has_loops;
      cs->sib_indirect = true;
   } else {
      const uint64_t threads =
         (uint64_t)grid.count[0] * grid.count[1] * grid.count[2];
      if (hk_cmd_buffer_device(cmd)->dev.compute_placement) {
         const struct agx_shader_info *info = &selected->b.info;
         cs->placement_ops = hk_placement_ops(
            info->stats.instrs, info->device_loads, info->stats.texture_operations,
            info->has_loops, selected->info.sibling_loop_ops);
      }
      cs->sib_threads = threads > UINT64_MAX - cs->sib_threads
                           ? UINT64_MAX : cs->sib_threads + threads;

      if (selected->b.info.has_loops && loop_bound == 0 && !in_threads &&
          selected->pack_loop_bound.valid &&
          desc->root.cs.base_group[0] == 0 &&
          desc->root.cs.base_group[1] == 0 &&
          desc->root.cs.base_group[2] == 0 &&
          grid.count[0] <= (uint32_t)INT32_MAX &&
          grid.count[1] <= (uint32_t)INT32_MAX &&
          grid.count[2] <= (uint32_t)INT32_MAX) {
         hk_pack_eval_effective_instrs_dispatch(
            &selected->pack_loop_bound, selected->b.info.stats.instrs,
            pack_loop_params, desc->root.push, sizeof(desc->root.push),
            orig_groups, &loop_bound);
      }

      uint64_t work = 0;
      cs->pack_loops |= hk_pack_account_dispatch_work_eff_limit(
         threads, selected->b.info.stats.instrs, selected->b.info.has_loops,
         loop_bound, hk_pack_max_static_work(hk_cmd_buffer_device(cmd)), &work);
      cs->pack_threads = threads > UINT64_MAX - cs->pack_threads
                            ? UINT64_MAX : cs->pack_threads + threads;
      cs->pack_static_work = work > UINT64_MAX - cs->pack_static_work
                                ? UINT64_MAX : cs->pack_static_work + work;
      cs->pack_dispatches++;
   }
   if (unlikely(hk_cmd_buffer_device(cmd)->frame_anatomy) &&
       !cmd->m5_rt_capture) {
      struct hk_device *fa_dev = hk_cmd_buffer_device(cmd);
      hk_frame_anatomy_note_fs(cs, selected);
      const uint64_t threads = agx_is_indirect(grid) ? 0 :
         (uint64_t)grid.count[0] * grid.count[1] * grid.count[2];
      const uint64_t wgs =
         agx_is_indirect(grid) || !local_size.x || !local_size.y || !local_size.z
            ? 0
            : (uint64_t)DIV_ROUND_UP(grid.count[0], local_size.x) *
                 DIV_ROUND_UP(grid.count[1], local_size.y) *
                 DIV_ROUND_UP(grid.count[2], local_size.z);
      hk_frame_anatomy_note_grid(cs, selected, threads, wgs,
                                 agx_is_indirect(grid));
      hk_frame_anatomy_note_m5_rt(
         cs, desc->root.cs.trace_rays_addr != 0,
         selected->b.info.uses_ray_traversal && fa_dev->m5_rt.enabled,
         cmd->state.anatomy_as_mode);
   }
   cs->stats.calls++;
   if (cmd->in_meta)
      cs->render_pack_compute_internal = true;

   /* Arm the native AGX3 steady-state direct-dispatch fast path when the
    * launch landed through hk_dispatch_g17p_native() with an elidable weak
    * trailing barrier and a valid g17p_cs_cache entry. */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_agx3_direct_dispatch_fast *fast = &cmd->g17p_cs_fast;
   fast->valid = false;
   if (agx_chip_native_agx3(dev->dev.chip) &&
       (!agx_chip_native_g15(dev->dev.chip) ||
        agx_dev_g15_spill_launch(&dev->dev)) &&
       !cmd->in_meta && !cmd->m5_rt_capture && !agx_is_indirect(grid) &&
       !in_threads &&
       !invocation_stat &&
       !hk_conditional_render_is_active(&cmd->state.conditional, cmd->in_meta,
                                        cmd->conditional_meta) &&
       !dev->frame_anatomy && api && selected == s &&
       s == hk_only_variant(api) && s->only_linked &&
       !api->byte_stencil && !api->stencil_2d && !api->compute_opt &&
       !api->identity_copy4 && !api->tensor_op_primary && !api->compute_pair &&
       !s->b.info.uses_ray_traversal && !desc->root.cs.trace_rays_addr &&
       !(s->b.info.has_loops && s->pack_loop_bound.valid) &&
       hk_nir_dispatch_zero_base(desc->root.cs.base_group) &&
       cs->app_dispatch_end == cs->current &&
       cs->weak_barrier_end == cs->current &&
       !cs->g18_dispatch_sealed &&
       cmd->g17p_cs_cache.valid && cmd->g17p_cs_cache.s == s &&
       cmd->g17p_cs_cache.linked == s->only_linked &&
       cmd->g17p_cs_cache.kind == AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3 &&
       cmd->g17p_cs_cache.non_push_generation == desc->non_push_generation &&
       desc->push_dirty == 0) {
      struct hk_g17p_compute_launch_cache *cache = &cmd->g17p_cs_cache;
      struct hk_linked_shader *linked = s->only_linked;
      const struct hk_g17p_loader *l =
         (const struct hk_g17p_loader *)cache->loader;
      uint8_t barrier_bytes[AGX3_CDM_BARRIER_SIZE];
      const struct agx3_cdm_barrier_info weak_info = {
         .chip = dev->dev.chip,
         .flags = 0,
         .wide_visibility = false,
      };
      if (l && agx3_cdm_barrier_pack(&weak_info, barrier_bytes)) {
         fast->api_shader = api;
         fast->s = s;
         fast->linked = linked;
         fast->cs = cs;
         fast->loader = l;
         fast->cs_chunk_gpu = cs->chunk.gpu;
         fast->expected_cs_current = cs->current;
         fast->sync_epoch = cmd->sync.epoch;
         fast->non_push_generation = desc->non_push_generation;
         fast->root_generation = desc->generation;
         fast->last_root_ptr = cache->root_ptr;
         fast->last_root_cpu = desc->uploaded_root.cpu;
         fast->last_root_size = desc->uploaded_root_size;
         fast->last_push_cpu = NULL;
         fast->program_va = cache->launch.program_va;
         fast->word0_base = cache->launch.launch_template.word0;
         fast->word1_base = cache->launch.launch_template.word1;
         memcpy(&fast->weak_barrier_word, barrier_bytes,
                sizeof(fast->weak_barrier_word));
         fast->last_groups[0] = orig_groups[0];
         fast->last_groups[1] = orig_groups[1];
         fast->last_groups[2] = orig_groups[2];
         fast->last_global[0] = grid.count[0];
         fast->last_global[1] = grid.count[1];
         fast->last_global[2] = grid.count[2];
         fast->api_local[0] = s->b.info.workgroup_size[0];
         fast->api_local[1] = s->b.info.workgroup_size[1];
         fast->api_local[2] = s->b.info.workgroup_size[2];
         if (s->b.info.launch_size[0]) {
            fast->launch_local[0] = s->b.info.launch_size[0];
            fast->launch_local[1] = s->b.info.launch_size[1];
            fast->launch_local[2] = s->b.info.launch_size[2];
         } else {
            fast->launch_local[0] = fast->api_local[0];
            fast->launch_local[1] = fast->api_local[1];
            fast->launch_local[2] = fast->api_local[2];
         }
         fast->last_local[0] = local_size.x;
         fast->last_local[1] = local_size.y;
         fast->last_local[2] = local_size.z;
         fast->no_group_count =
            (s->info.agx3_root_reads & HK_ROOT_PROVEN_CS_NO_GROUP_COUNT) != 0;
         fast->has_twin_sources = api->sparse_bda_source != NULL ||
                                  api->min_lod_source != NULL ||
                                  api->minmax_source != NULL ||
                                  api->border_source != NULL ||
                                  api->lod_bias_source != NULL ||
                                  api->long_texel_source != NULL;
         fast->cached_cmd_mem = hk_g17p_cached_cmd_memory(&dev->dev);
         fast->instrs = s->b.info.stats.instrs;
         fast->has_loops = s->b.info.has_loops;
         fast->max_static_work = hk_pack_max_static_work(dev);
         fast->uses_global_atomics = s->b.info.uses_global_atomics;
         fast->uses_storage_images =
            hk_shader_uses_storage_images(s) || s->b.info.uses_ray_traversal;
         fast->writes_external_memory = s->info.writes_external_memory;

         /* Precompute workgroup coalescing parameters for grid-varying fast
          * dispatches. */
         fast->wg_coalesce_eligible =
            !s->b.info.launch_size[0] &&
            hk_chip_coalesces_workgroups(dev->dev.chip) &&
            (s->info.agx3_root_reads & HK_ROOT_PROVEN_WG_COALESCE_SAFE) != 0 &&
            !s->b.info.local_size && !s->b.info.scratch_size &&
            !s->b.info.agx3_spectpr_scratch_size && !s->b.info.uses_matrix16;
         if (fast->wg_coalesce_eligible) {
            const uint32_t eff_gprs = MAX2((uint32_t)s->b.info.nr_gprs,
                                           (uint32_t)s->b.info.nr_preamble_gprs);
            uint32_t max_wg =
               dev->vk.physical->properties.maxComputeWorkGroupInvocations;
            if (s->b.info.stats.threads)
               max_wg = MIN2(max_wg, s->b.info.stats.threads);
            if (eff_gprs > 256u)
               max_wg = 0;
            else if (eff_gprs)
               max_wg = MIN2(
                  max_wg, agx_occupancy_for_register_count(eff_gprs).max_threads);
            fast->wg_max_threads = max_wg;
            fast->wg_target_threads =
               (!s->b.info.has_loops && s->b.info.stats.instrs <= 64u &&
                eff_gprs <= 24u)
                  ? 512u
                  : 256u;
            fast->num_cores = agx_get_num_cores(&dev->dev);
            fast->wg_min_wgs = MAX2(256ull, 4ull * fast->num_cores);
            fast->wg_render_dependent =
               fast->api_local[1] > 1 && cs->sync.dep[HK_SYNC_VDM].cut != 0;
            memcpy(fast->max_wg_size,
                   dev->vk.physical->properties.maxComputeWorkGroupSize,
                   sizeof(fast->max_wg_size));
         }

         /* Prepare slice bypass (push constants and/or descriptor sets without
          * full root upload) when neither main nor preamble reads the root
          * pointer uniform directly; otherwise prepare inline root + set
          * repatching for push-constant and descriptor rebinds. */
         fast->push_bypass_ready = false;
         fast->sets_slice_bypass = false;
         fast->desc_rebind_ready = false;
         fast->root_patch_ready = false;
         fast->root_inline_ioto = false;
         fast->ioto_reloc_count = 0;
         fast->root0_reloc_count = 0;
         fast->set_reloc_count = 0;
         fast->push_min_B = 0;
         fast->push_size_B = 0;
         fast->sets_slice_size_B = 0;
         fast->ioto_length = 0;
         fast->last_push_va = 0;

         const bool non_push_desc_safe =
            !cache->has_non_fast_dma &&
            cache->buffer_range_mask == 0 &&
            !s->info.agx3_combined_sampler_valid &&
            !s->info.agx3_txf_texture_valid &&
            !s->info.agx3_storage_image_valid &&
            !s->info.agx3_sampled_storage_valid &&
            !s->info.agx3_indexed_storage_valid;
         const uint32_t set_mask =
            non_push_desc_safe ? cache->set_range_mask : 0;
         const uint32_t push_mask = cache->push_range_mask;
         const bool uses_root_uniform =
            !s->b.info.agx3_root_uniform_usage_valid ||
            s->b.info.agx3_main_uses_root_uniform ||
            (s->b.info.has_preamble &&
             s->b.info.agx3_preamble_uses_root_uniform);
         bool non_push_overlaps_push = false;
         const uint64_t push_lo_va =
            cache->root_ptr + hk_root_descriptor_offset(push);
         const uint64_t push_hi_va = push_lo_va + HK_MAX_PUSH_SIZE;
         const uint32_t other_root_mask =
            cache->root_range_mask & ~push_mask & ~BITFIELD_BIT(0);
         for (unsigned i = 0; other_root_mask && i < cache->range_count; ++i) {
            if (!(other_root_mask & BITFIELD_BIT(i)))
               continue;
            const uint64_t r_lo = cache->ranges[i].address;
            const uint64_t r_hi = r_lo + 2u * (uint64_t)cache->ranges[i].size_halfs;
            if (r_lo < push_hi_va && r_hi > push_lo_va) {
               non_push_overlaps_push = true;
               break;
            }
         }

         const bool root_ptr_unused =
            !uses_root_uniform &&
            !(s->info.agx3_root_reads & HK_ROOT_READS_ADDRESS);
         const bool want_push =
            root_ptr_unused && push_mask != 0 && !non_push_overlaps_push;
         const bool want_sets_slice =
            !late_lazy && root_ptr_unused && other_root_mask == 0 &&
            non_push_desc_safe &&
            (cache->root_range_mask & BITFIELD_BIT(0)) != 0 &&
            s->info.set_count > 0 && cache->ranges[0].address == cache->root_ptr;
         const uint32_t root_non_push_mask =
            non_push_desc_safe ? (cache->root_range_mask & ~push_mask) : 0;
         const bool want_root_non_push =
            want_push && non_push_desc_safe && !want_sets_slice &&
            root_non_push_mask != 0;
         const bool want_set_dma =
            !late_lazy && non_push_desc_safe && set_mask != 0;

         if (cache->range_count == 0 && non_push_desc_safe) {
            fast->desc_rebind_ready = true;
         } else if (root_ptr_unused && other_root_mask == 0 && !want_push &&
                    !want_sets_slice && !want_set_dma &&
                    (!late_lazy || set_mask == 0)) {
            fast->desc_rebind_ready = non_push_desc_safe;
         } else if (want_push || want_sets_slice ||
                    (root_ptr_unused && other_root_mask == 0 && want_set_dma)) {
            const uint32_t root_group_mask =
               want_sets_slice    ? BITFIELD_BIT(0)
               : want_root_non_push ? root_non_push_mask
                                    : 0;
            const struct hk_g17p_loader *pl = hk_g17p_cs_loader_for_fast(
               dev, s, linked, cache, l, want_push ? push_mask : 0,
               root_group_mask, want_set_dma ? set_mask : 0);
            if (pl) {
               uint32_t min_B = HK_MAX_PUSH_SIZE;
               uint32_t max_B = 0;
               bool push_ok = !want_push;
               uint8_t push_rel_count = 0;
               if (want_push) {
                  const uint64_t push_base =
                     cache->root_ptr + hk_root_descriptor_offset(push);
                  push_ok = true;
                  for (unsigned i = 0; i < cache->range_count; ++i) {
                     if (!(push_mask & BITFIELD_BIT(i)))
                        continue;
                     const uint64_t addr = cache->ranges[i].address;
                     const uint32_t len_B = 2u * cache->ranges[i].size_halfs;
                     if (addr < push_base ||
                         addr - push_base > HK_MAX_PUSH_SIZE ||
                         len_B >
                            HK_MAX_PUSH_SIZE - (uint32_t)(addr - push_base)) {
                        push_ok = false;
                        break;
                     }
                     const uint32_t rel_B = (uint32_t)(addr - push_base);
                     min_B = MIN2(min_B, rel_B);
                     max_B = MAX2(max_B, rel_B + len_B);
                  }
                  if (push_ok && max_B > min_B) {
                     for (unsigned r = 0; r < pl->plan.reloc_count; ++r) {
                        const struct hk_g17p_patch_reloc *rel =
                           &pl->plan.relocs[r];
                        if (!(push_mask & BITFIELD_BIT(rel->range)))
                           continue;
                        const uint32_t rel_B =
                           (uint32_t)(cache->ranges[rel->range].address -
                                      push_base);
                        fast->ioto_relocs[push_rel_count++] =
                           (struct hk_agx3_push_ioto_reloc){
                              .dest = {rel->dest[0], rel->dest[1]},
                              .delta = (rel_B - min_B) + rel->delta,
                              .offset = rel->offset,
                              .short_mask = rel->short_mask,
                           };
                     }
                  }
                  push_ok = push_ok && max_B > min_B && push_rel_count > 0;
               }

               uint8_t root0_rel_count = 0;
               bool root0_ok = root_group_mask == 0;
               if (root_group_mask != 0) {
                  root0_ok = true;
                  for (unsigned r = 0; r < pl->plan.reloc_count; ++r) {
                     const struct hk_g17p_patch_reloc *rel =
                        &pl->plan.relocs[r];
                     if (!(root_group_mask & BITFIELD_BIT(rel->range)))
                        continue;
                     const uint64_t addr = cache->ranges[rel->range].address;
                     if (root0_rel_count >= ARRAY_SIZE(fast->root0_relocs) ||
                         addr < cache->root_ptr ||
                         addr - cache->root_ptr >
                            sizeof(struct hk_root_descriptor_table)) {
                        root0_ok = false;
                        break;
                     }
                     const uint32_t rel_B = (uint32_t)(addr - cache->root_ptr);
                     fast->root0_relocs[root0_rel_count++] =
                        (struct hk_agx3_push_ioto_reloc){
                           .dest = {rel->dest[0], rel->dest[1]},
                           .delta = rel_B + rel->delta,
                           .offset = rel->offset,
                           .short_mask = rel->short_mask,
                        };
                  }
                  root0_ok = root0_ok && root0_rel_count > 0;
               }

               uint8_t set_rel_count = 0;
               const bool set_ok =
                  !want_set_dma ||
                  hk_g17p_cs_collect_set_relocs(pl, cache, set_mask,
                                                fast->set_relocs,
                                                &set_rel_count);

               if (push_ok && (want_push || (root0_ok && set_ok))) {
                  memcpy(fast->ioto_bytes, pl->bytes, pl->length);
                  hk_g17p_patch_plan_apply(&pl->plan, cache->ranges,
                                           fast->ioto_bytes);
                  fast->ioto_length = pl->length;
                  if (want_push) {
                     fast->push_min_B = (uint16_t)min_B;
                     fast->push_size_B = (uint16_t)(max_B - min_B);
                     fast->ioto_reloc_count = push_rel_count;
                     fast->last_push_va =
                        cache->root_ptr + hk_root_descriptor_offset(push) +
                        min_B;
                     fast->push_bypass_ready = true;
                  }
                  if (non_push_desc_safe && root0_ok && set_ok) {
                     if (root_group_mask != 0) {
                        fast->root0_reloc_count = root0_rel_count;
                        if (want_sets_slice) {
                           fast->sets_slice_size_B =
                              (uint16_t)(8u * (1u + s->info.set_count));
                           fast->sets_slice_bypass = true;
                        }
                     }
                     if (!late_lazy || set_mask == 0) {
                        fast->set_reloc_count = set_rel_count;
                        fast->desc_rebind_ready = true;
                     }
                  }
               }
            }
         }
         fast->root_patch_ready = !fast->push_bypass_ready &&
                                  !fast->sets_slice_bypass &&
                                  !fast->desc_rebind_ready &&
                                  cache->root_range_mask != 0;
         if (!fast->push_bypass_ready && !fast->sets_slice_bypass &&
             !fast->desc_rebind_ready &&
             (fast->root_patch_ready || set_mask != 0) && l->length &&
             l->length <= sizeof(fast->ioto_bytes)) {
            const uint32_t root_mask = cache->root_range_mask;
            const struct hk_g17p_loader *rl = hk_g17p_cs_loader_for_fast(
               dev, s, linked, cache, l, root_mask, 0, set_mask);
            if (rl) {
               uint8_t rel_count = 0;
               bool rels_ok = true;
               for (unsigned r = 0; r < rl->plan.reloc_count; ++r) {
                  const struct hk_g17p_patch_reloc *rel = &rl->plan.relocs[r];
                  if (!(root_mask & BITFIELD_BIT(rel->range)))
                     continue;
                  const uint64_t addr = cache->ranges[rel->range].address;
                  if (addr < cache->root_ptr ||
                      addr - cache->root_ptr >
                         sizeof(struct hk_root_descriptor_table)) {
                     rels_ok = false;
                     break;
                  }
                  const uint32_t rel_B = (uint32_t)(addr - cache->root_ptr);
                  fast->ioto_relocs[rel_count++] =
                     (struct hk_agx3_push_ioto_reloc){
                        .dest = {rel->dest[0], rel->dest[1]},
                        .delta = rel_B + rel->delta,
                        .offset = rel->offset,
                        .short_mask = rel->short_mask,
                     };
               }
               uint8_t set_rel_count = 0;
               const bool sets_ok =
                  !set_mask ||
                  hk_g17p_cs_collect_set_relocs(rl, cache, set_mask,
                                                fast->set_relocs,
                                                &set_rel_count);
               if (rels_ok && (!root_mask || rel_count > 0) && sets_ok) {
                  memcpy(fast->ioto_bytes, rl->bytes, rl->length);
                  hk_g17p_patch_plan_apply(&rl->plan, cache->ranges,
                                           fast->ioto_bytes);
                  fast->ioto_length = rl->length;
                  fast->ioto_reloc_count = rel_count;
                  fast->set_reloc_count = set_rel_count;
                  fast->root_inline_ioto = true;
                  fast->desc_rebind_ready = non_push_desc_safe;
               }
            }
         }
         fast->valid = true;
         cmd->g17p_cs_cache_used = true;
      }
   }
}

static void
dispatch_grid(struct hk_cmd_buffer *cmd, struct agx_grid grid, bool in_threads)
{
   hk_cmd_resolve_compute_border(cmd);
   struct hk_shader *s = hk_only_variant(cmd->state.cs.shader);
   dispatch_grid_shader(cmd, s, grid, in_threads);
}

static void
dispatch(struct hk_cmd_buffer *cmd, struct agx_grid grid)
{
   dispatch_grid(cmd, grid, false);
}

/*
 * Launch an exact number of invocations, allowing a partial trailing
 * workgroup.  The common acceleration-structure build shaders have no bounds
 * guard of their own and rely on this; the AGX command stream takes a thread
 * count natively, so "unaligned" costs nothing here beyond skipping the
 * workgroup-to-thread multiply that the API entry points do.
 *
 * The group_count the root still advertises is rounded up, because that is
 * what gl_NumWorkGroups and the compute-invocation statistic mean.
 */
void
hk_cmd_dispatch_unaligned(VkCommandBuffer commandBuffer, uint32_t invocations_x,
                          uint32_t invocations_y, uint32_t invocations_z)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;

   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   hk_cmd_resolve_compute_border(cmd);
   struct hk_shader *s = hk_only_variant(cmd->state.cs.shader);
   if (!s || agx_is_shader_empty(&s->b))
      return;

   desc->root.cs.base_group[0] = 0;
   desc->root.cs.base_group[1] = 0;
   desc->root.cs.base_group[2] = 0;

   VkDispatchIndirectCommand group_count = {
      .x = DIV_ROUND_UP(invocations_x, s->b.info.workgroup_size[0]),
      .y = DIV_ROUND_UP(invocations_y, s->b.info.workgroup_size[1]),
      .z = DIV_ROUND_UP(invocations_z, s->b.info.workgroup_size[2]),
   };
   desc->root.cs.group_count_addr = hk_cmd_upload_group_count(cmd, group_count);
   desc->root.cs.grid_helper_sparse_map_addr = 0;

   dispatch_grid(cmd, agx_3d(invocations_x, invocations_y, invocations_z),
                 true);
}

static inline bool
hk_agx3_check_push_relocs(const struct hk_agx3_push_ioto_reloc *rels,
                          uint8_t count, uint64_t base_va)
{
   for (unsigned r = 0; r < count; ++r) {
      const struct hk_agx3_push_ioto_reloc *rel = &rels[r];
      if (unlikely(rel->short_mask)) {
         const uint64_t base = base_va + rel->delta;
         if (((rel->short_mask & 1) && (uint32_t)base >= 128) ||
             ((rel->short_mask & 2) && (base >> 32) >= 128))
            return false;
      }
   }
   return true;
}

static inline bool
hk_agx3_push_relocs_have_short(const struct hk_agx3_push_ioto_reloc *rels,
                               uint8_t count)
{
   for (unsigned r = 0; r < count; ++r) {
      if (unlikely(rels[r].short_mask))
         return true;
   }
   return false;
}

/* Predict the GPU VA that hk_cmd_buffer_upload_compute_root() will allocate
 * when the current uploader BO has space, so short-LDIMM relocation checks
 * can reject before advancing uploader state. Returns false on BO rollover or
 * same-generation reuse, where callers must conservatively reject short relocs. */
static inline bool
hk_agx3_predict_compute_root_va(struct hk_cmd_buffer *cmd,
                                const struct hk_shader *s,
                                uint64_t *cand_va_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   const size_t root_size = hk_shader_root_size(s);
   if (desc->uploaded_root_cpu_cached && desc->uploaded_root.gpu &&
       desc->uploaded_root_size >= root_size &&
       desc->generation == desc->uploaded_root_generation &&
       desc->dynamic_buffer_end == desc->uploaded_dynamic_buffer_end)
      return false;

   const struct hk_uploader *up =
      agx_chip_agx3_path(dev->dev.chip)
         ? &cmd->uploader.root
         : &cmd->uploader.main;
   const uint32_t off = align(up->offset, 8u);
   if (up->map != NULL && off <= up->capacity &&
       root_size <= up->capacity - off) {
      *cand_va_out = up->base + off;
      return true;
   }
   return false;
}

static inline void
hk_agx3_apply_push_relocs(uint8_t *ioto_cpu,
                          const struct hk_agx3_push_ioto_reloc *rels,
                          uint8_t count, uint64_t base_va)
{
   for (unsigned r = 0; r < count; ++r) {
      const struct hk_agx3_push_ioto_reloc *rel = &rels[r];
      const uint64_t base = base_va + rel->delta;
      uint8_t *patch_out = ioto_cpu + rel->offset;
      const bool low_short = (rel->short_mask & 1) != 0;
      hk_g17p_patch_ldimm(patch_out, low_short, rel->dest[0], (uint32_t)base);
      hk_g17p_patch_ldimm(patch_out + (low_short ? 2 : 8),
                          (rel->short_mask & 2) != 0, rel->dest[1],
                          (uint32_t)(base >> 32));
   }
}

static inline bool
hk_agx3_check_set_relocs(const struct hk_agx3_set_ioto_reloc *rels,
                         uint8_t count, const struct hk_descriptor_state *desc)
{
   for (unsigned r = 0; r < count; ++r) {
      const struct hk_agx3_set_ioto_reloc *rel = &rels[r];
      const uint64_t set_base = desc->root.sets[rel->set];
      if (unlikely(set_base > UINT64_MAX - rel->span_offset_B))
         return false;
      const uint64_t range_addr =
         set_base ? set_base + rel->span_offset_B : AGX_ZERO_PAGE_ADDRESS;
      if (unlikely((range_addr & 3) != 0))
         return false;
      if (unlikely(rel->short_mask)) {
         const uint64_t base = range_addr + rel->delta;
         if (((rel->short_mask & 1) && (uint32_t)base >= 128) ||
             ((rel->short_mask & 2) && (base >> 32) >= 128))
            return false;
      }
   }
   return true;
}

static inline void
hk_agx3_apply_set_relocs(uint8_t *ioto_cpu,
                         const struct hk_agx3_set_ioto_reloc *rels,
                         uint8_t count, const struct hk_descriptor_state *desc)
{
   for (unsigned r = 0; r < count; ++r) {
      const struct hk_agx3_set_ioto_reloc *rel = &rels[r];
      const uint64_t set_base = desc->root.sets[rel->set];
      const uint64_t range_addr =
         set_base ? set_base + rel->span_offset_B : AGX_ZERO_PAGE_ADDRESS;
      const uint64_t base = range_addr + rel->delta;
      uint8_t *patch_out = ioto_cpu + rel->offset;
      const bool low_short = (rel->short_mask & 1) != 0;
      hk_g17p_patch_ldimm(patch_out, low_short, rel->dest[0], (uint32_t)base);
      hk_g17p_patch_ldimm(patch_out + (low_short ? 2 : 8),
                          (rel->short_mask & 2) != 0, rel->dest[1],
                          (uint32_t)(base >> 32));
   }
}

static ATTRIBUTE_NOINLINE bool
hk_agx3_fast_direct_dispatch_repatch_root(
   struct hk_cmd_buffer *cmd, struct hk_agx3_direct_dispatch_fast *fast,
   struct hk_descriptor_state *desc, bool non_push_changed)
{
   if (fast->root_inline_ioto) {
      struct hk_ioto_arena *arena = &cmd->ioto;
      const uint32_t ioto_len = fast->ioto_length;
      const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1;
      if (unlikely(!ioto_len || !arena->map || arena->cursor > arena->capacity ||
                   arena->cursor > UINT32_MAX - mask))
         return false;
      const uint32_t ioto_off = (arena->cursor + mask) & ~mask;
      if (unlikely(ioto_off > arena->capacity ||
                   ioto_len > arena->capacity - ioto_off))
         return false;
      const bool need_set_dma = non_push_changed && fast->set_reloc_count > 0;
      if (unlikely(need_set_dma &&
                   !hk_agx3_check_set_relocs(fast->set_relocs,
                                             fast->set_reloc_count, desc)))
         return false;
      /* Validate root short relocations against the predicted upload VA before
       * uploading a new compute root so a decline never advances the root
       * uploader or uploaded_root_generation state. */
      uint64_t cand_root_va = 0;
      if (hk_agx3_predict_compute_root_va(cmd, fast->s, &cand_root_va)) {
         if (unlikely(!hk_agx3_check_push_relocs(fast->ioto_relocs,
                                                 fast->ioto_reloc_count,
                                                 cand_root_va)))
            return false;
      } else if (unlikely(hk_agx3_push_relocs_have_short(
                             fast->ioto_relocs, fast->ioto_reloc_count))) {
         return false;
      }

      const uint64_t root_ptr =
         hk_cmd_buffer_upload_compute_root(cmd, fast->s);
      if (unlikely(!root_ptr))
         return false;
      const bool root_moved = root_ptr != fast->last_root_ptr;
      if (root_moved || need_set_dma) {
         if (unlikely(root_moved &&
                      !hk_agx3_check_push_relocs(fast->ioto_relocs,
                                                 fast->ioto_reloc_count,
                                                 root_ptr)))
            return false;
         uint8_t *ioto_cpu = arena->map + ioto_off;
         const uint64_t ioto_va = arena->base + ioto_off;
         arena->cursor = ioto_off + ioto_len;
         arena->programs++;
         arena->program_bytes += ioto_len;
         if (unlikely(!fast->cached_cmd_mem))
            agx_bo_assert_range(arena->bo, ioto_off, ioto_len);

         memcpy(ioto_cpu, fast->ioto_bytes, ioto_len);
         hk_agx3_apply_push_relocs(ioto_cpu, fast->ioto_relocs,
                                   fast->ioto_reloc_count, root_ptr);
         fast->last_root_ptr = root_ptr;
         fast->last_root_cpu = desc->uploaded_root.cpu;
         fast->last_root_size = desc->uploaded_root_size;
         fast->last_push_cpu = NULL;
         if (need_set_dma) {
            hk_agx3_apply_set_relocs(ioto_cpu, fast->set_relocs,
                                     fast->set_reloc_count, desc);
            hk_agx3_apply_set_relocs(fast->ioto_bytes, fast->set_relocs,
                                     fast->set_reloc_count, desc);
         }
         fast->program_va = ioto_va;
         cmd->g17p_cs_cache.valid = false;
      }
      fast->root_generation = desc->generation;
      fast->non_push_generation = desc->non_push_generation;
      return true;
   }

   if (fast->desc_rebind_ready && !fast->root_patch_ready &&
       fast->ioto_reloc_count == 0 && fast->root0_reloc_count == 0 &&
       fast->set_reloc_count == 0) {
      fast->root_generation = desc->generation;
      fast->non_push_generation = desc->non_push_generation;
      return true;
   }

   if (fast->root_patch_ready && cmd->g17p_cs_cache.valid &&
       cmd->g17p_cs_cache.s == fast->s &&
       cmd->g17p_cs_cache.linked == fast->linked &&
       (!non_push_changed || (!cmd->g17p_cs_cache.has_non_fast_dma &&
                              cmd->g17p_cs_cache.buffer_range_mask == 0))) {
      struct hk_g17p_compute_launch_cache *cache = &cmd->g17p_cs_cache;
      const struct hk_g17p_loader *l =
         (const struct hk_g17p_loader *)cache->loader;
      /* Validate set ranges, shared-leader independence, short relocations, and
       * Ioto space before uploading a new compute root so a decline cannot
       * leave committed root uploads behind. */
      struct hk_ioto_arena *arena = &cmd->ioto;
      const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1;
      if (unlikely(!l || !l->length || !arena->map ||
                   arena->cursor > arena->capacity ||
                   arena->cursor > UINT32_MAX - mask))
         return false;
      const uint32_t ioto_off = (arena->cursor + mask) & ~mask;
      if (unlikely(ioto_off > arena->capacity ||
                   l->length > arena->capacity - ioto_off))
         return false;

      struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
      for (unsigned i = 0; i < cache->range_count; ++i) {
         ranges[i] = cache->ranges[i];
         if (non_push_changed && (cache->set_range_mask & BITFIELD_BIT(i))) {
            const uint64_t set_base = desc->root.sets[cache->set_ids[i]];
            const uint32_t off_B = cache->set_offsets[i];
            if (unlikely(set_base > UINT64_MAX - off_B))
               return false;
            const uint64_t addr =
               set_base ? set_base + off_B : AGX_ZERO_PAGE_ADDRESS;
            if (unlikely(addr & 3))
               return false;
            ranges[i].address = addr;
         }
      }
      if (unlikely(hk_g17p_cs_loader_has_patch_conflict(
                      l, cache->root_range_mask, 0,
                      non_push_changed ? cache->set_range_mask : 0)))
         return false;
      uint64_t cand_root_va = 0;
      const bool have_cand_root =
         hk_agx3_predict_compute_root_va(cmd, fast->s, &cand_root_va);
      const uint64_t cand_delta =
         have_cand_root ? cand_root_va - cache->root_ptr : 0;
      for (unsigned k = 0; k < l->plan.short_count; ++k) {
         const struct hk_g17p_patch_reloc *rel =
            &l->plan.relocs[l->plan.short_relocs[k]];
         uint64_t addr = ranges[rel->range].address;
         if (cache->root_range_mask & BITFIELD_BIT(rel->range)) {
            if (!have_cand_root)
               return false;
            addr += cand_delta;
         }
         const uint64_t base = addr + rel->delta;
         if (((rel->short_mask & 1) && (uint32_t)base >= 128) ||
             ((rel->short_mask & 2) && (base >> 32) >= 128))
            return false;
      }

      const uint64_t root_ptr =
         hk_cmd_buffer_upload_compute_root(cmd, fast->s);
      if (unlikely(!root_ptr))
         return false;
      if (root_ptr != cache->root_ptr ||
          (non_push_changed && cache->set_range_mask != 0)) {
         const uint64_t delta = root_ptr - cache->root_ptr;
         for (unsigned i = 0; i < cache->range_count; ++i) {
            if (cache->root_range_mask & BITFIELD_BIT(i))
               ranges[i].address += delta;
         }
         if (unlikely(!hk_g17p_patch_plan_fits(&l->plan, ranges)))
            return false;
         uint64_t prog_va = 0;
         struct hk_g17p_compute_program_ref ref;
         if (unlikely(!hk_g17p_loader_emit(cmd, l, ranges, &prog_va, &ref)))
            return false;
         cache->root_ptr = root_ptr;
         cache->non_push_generation = desc->non_push_generation;
         cache->program_bytes = ref.bytes;
         cache->program_length = ref.length;
         cache->launch = ref.launch;
         memcpy(cache->ranges, ranges, cache->range_count * sizeof(ranges[0]));
         fast->last_root_ptr = root_ptr;
         fast->last_root_cpu = desc->uploaded_root.cpu;
         fast->last_root_size = desc->uploaded_root_size;
         fast->last_push_cpu = NULL;
         fast->program_va = prog_va;
      }
      fast->root_generation = desc->generation;
      fast->non_push_generation = desc->non_push_generation;
      return true;
   }

   return false;
}

static ATTRIBUTE_NOINLINE __attribute__((hot)) bool
hk_agx3_fast_direct_dispatch_repatch(struct hk_cmd_buffer *cmd,
                                     struct hk_agx3_direct_dispatch_fast *fast,
                                     struct hk_descriptor_state *desc)
{
   const bool non_push_changed =
      desc->non_push_generation != fast->non_push_generation;
   if (unlikely(non_push_changed && !fast->desc_rebind_ready))
      return false;
   const bool push_changed =
      (desc->generation - desc->non_push_generation) !=
      (fast->root_generation - fast->non_push_generation);

   if (likely(fast->push_bypass_ready || fast->sets_slice_bypass ||
              (!fast->root_inline_ioto && fast->set_reloc_count > 0))) {
      const bool need_sets_slice = non_push_changed && fast->sets_slice_bypass;
      const bool need_full_root =
         non_push_changed && !fast->sets_slice_bypass &&
         fast->root0_reloc_count > 0;
      const bool need_root_patch = need_sets_slice || need_full_root;
      const bool need_push = push_changed && fast->push_bypass_ready;
      const bool need_set_dma = non_push_changed && fast->set_reloc_count > 0;
      if (!need_root_patch && !need_push && !need_set_dma) {
         fast->root_generation = desc->generation;
         fast->non_push_generation = desc->non_push_generation;
         return true;
      }

      struct hk_ioto_arena *arena = &cmd->ioto;
      const uint32_t ioto_len = fast->ioto_length;
      const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1;
      if (unlikely(!ioto_len || !arena->map || arena->cursor > arena->capacity ||
                   arena->cursor > UINT32_MAX - mask))
         return false;
      const uint32_t ioto_off = (arena->cursor + mask) & ~mask;
      if (unlikely(ioto_off > arena->capacity ||
                   ioto_len > arena->capacity - ioto_off))
         return false;
      if (unlikely(fast->push_bypass_ready && !need_push && !fast->last_push_va))
         return false;
      if (unlikely(need_set_dma &&
                   !hk_agx3_check_set_relocs(fast->set_relocs,
                                             fast->set_reloc_count, desc)))
         return false;

      const bool push_from_full_root =
         need_full_root && need_push &&
         hk_shader_root_size(fast->s) >=
            hk_root_descriptor_offset(push) + fast->push_min_B +
               fast->push_size_B;
      const uint32_t sets_bytes = need_sets_slice ? fast->sets_slice_size_B : 0;
      const uint32_t push_bytes =
         (need_push && !push_from_full_root) ? fast->push_size_B : 0;
      const uint32_t total_bytes = sets_bytes + push_bytes;
      struct hk_uploader *up = &cmd->uploader.main;
      const uint32_t upload_align = need_sets_slice ? 8u : 4u;
      const uint32_t up_off = total_bytes > 0 ? align(up->offset, upload_align) : 0;
      const bool up_fast =
         total_bytes > 0 && up->map != NULL && up_off <= up->capacity &&
         total_bytes <= up->capacity - up_off;

      /* Validate all relocation constraints BEFORE committing any root or pool
       * upload so a decline leaves uploader state completely untouched. */
      if (need_full_root) {
         uint64_t cand_root_va = 0;
         if (hk_agx3_predict_compute_root_va(cmd, fast->s, &cand_root_va)) {
            if (unlikely(!hk_agx3_check_push_relocs(fast->root0_relocs,
                                                    fast->root0_reloc_count,
                                                    cand_root_va)))
               return false;
            if (unlikely(push_from_full_root &&
                         !hk_agx3_check_push_relocs(
                            fast->ioto_relocs, fast->ioto_reloc_count,
                            cand_root_va + hk_root_descriptor_offset(push) +
                               fast->push_min_B)))
               return false;
         } else if (unlikely(hk_agx3_push_relocs_have_short(
                                fast->root0_relocs, fast->root0_reloc_count) ||
                             (push_from_full_root &&
                              hk_agx3_push_relocs_have_short(
                                 fast->ioto_relocs, fast->ioto_reloc_count)))) {
            return false;
         }
      }
      if (total_bytes > 0) {
         if (likely(up_fast)) {
            const uint64_t cand_va = up->base + up_off;
            if (unlikely(need_sets_slice &&
                         !hk_agx3_check_push_relocs(fast->root0_relocs,
                                                    fast->root0_reloc_count,
                                                    cand_va)))
               return false;
            if (unlikely(push_bytes > 0 &&
                         !hk_agx3_check_push_relocs(fast->ioto_relocs,
                                                    fast->ioto_reloc_count,
                                                    cand_va + sets_bytes)))
               return false;
         } else {
            if (unlikely((need_sets_slice &&
                          hk_agx3_push_relocs_have_short(
                             fast->root0_relocs, fast->root0_reloc_count)) ||
                         (push_bytes > 0 &&
                          hk_agx3_push_relocs_have_short(
                             fast->ioto_relocs, fast->ioto_reloc_count))))
               return false;
         }
      }

      uint64_t full_root_va = 0;
      if (need_full_root) {
         full_root_va = hk_cmd_buffer_upload_compute_root(cmd, fast->s);
         if (unlikely(!full_root_va))
            return false;
      }

      uint8_t *upload_cpu = NULL;
      uint64_t upload_va = 0;
      if (total_bytes > 0) {
         if (likely(up_fast)) {
            upload_cpu = up->map + up_off;
            upload_va = up->base + up_off;
         } else {
            struct agx_ptr p = hk_pool_alloc(cmd, total_bytes, upload_align);
            if (unlikely(!p.cpu || !p.gpu))
               return false;
            upload_cpu = p.cpu;
            upload_va = p.gpu;
         }
      }

      const uint64_t root_va = need_full_root  ? full_root_va
                             : need_sets_slice ? upload_va
                                               : fast->last_root_ptr;
      const uint64_t push_va =
         push_from_full_root
            ? (full_root_va + hk_root_descriptor_offset(push) + fast->push_min_B)
         : need_push ? (upload_va + sets_bytes)
                     : fast->last_push_va;

      /* All fallible checks passed: commit uploads and copy the template
       * before patching ioto_cpu to avoid store-to-load forwarding stalls. */
      if (total_bytes > 0 && likely(up_fast))
         up->offset = up_off + total_bytes;
      if (need_sets_slice) {
         static_assert(
            offsetof(struct hk_root_descriptor_table, root_desc_addr) == 0 &&
               offsetof(struct hk_root_descriptor_table, sets) == 8,
            "sets slice layout matches hk_root_descriptor_table head");
         memcpy(upload_cpu, &root_va, sizeof(root_va));
         if (sets_bytes > 8) {
            const uint32_t sets_copy =
               MIN2(sets_bytes - 8u, (uint32_t)sizeof(desc->root.sets));
            memcpy(upload_cpu + 8, desc->root.sets, sets_copy);
         }
      }
      if (push_bytes > 0) {
         uint8_t *push_cpu = upload_cpu + sets_bytes;
         const uint8_t *push_src = desc->root.push + fast->push_min_B;
         if (push_bytes == 16) {
            uint64_t p0, p1;
            memcpy(&p0, push_src, 8);
            memcpy(&p1, push_src + 8, 8);
            memcpy(push_cpu, &p0, 8);
            memcpy(push_cpu + 8, &p1, 8);
         } else {
            memcpy(push_cpu, push_src, push_bytes);
         }
      }

      uint8_t *ioto_cpu = arena->map + ioto_off;
      const uint64_t ioto_va = arena->base + ioto_off;
      arena->cursor = ioto_off + ioto_len;
      arena->programs++;
      arena->program_bytes += ioto_len;
      if (unlikely(!fast->cached_cmd_mem))
         agx_bo_assert_range(arena->bo, ioto_off, ioto_len);

      memcpy(ioto_cpu, fast->ioto_bytes, ioto_len);
      if (need_root_patch) {
         hk_agx3_apply_push_relocs(ioto_cpu, fast->root0_relocs,
                                   fast->root0_reloc_count, root_va);
         hk_agx3_apply_push_relocs(fast->ioto_bytes, fast->root0_relocs,
                                   fast->root0_reloc_count, root_va);
         fast->last_root_ptr = root_va;
         if (need_full_root) {
            fast->last_root_cpu = desc->uploaded_root.cpu;
            fast->last_root_size = desc->uploaded_root_size;
         }
      }
      if (fast->push_bypass_ready) {
         hk_agx3_apply_push_relocs(ioto_cpu, fast->ioto_relocs,
                                   fast->ioto_reloc_count, push_va);
         fast->last_push_va = push_va;
         if (push_from_full_root)
            fast->last_push_cpu = NULL;
         else if (push_bytes > 0)
            fast->last_push_cpu = upload_cpu + sets_bytes;
      }
      if (need_set_dma) {
         hk_agx3_apply_set_relocs(ioto_cpu, fast->set_relocs,
                                  fast->set_reloc_count, desc);
         hk_agx3_apply_set_relocs(fast->ioto_bytes, fast->set_relocs,
                                  fast->set_reloc_count, desc);
      }

      fast->program_va = ioto_va;
      fast->root_generation = desc->generation;
      fast->non_push_generation = desc->non_push_generation;
      cmd->g17p_cs_cache.valid = false;
      return true;
   }

   return hk_agx3_fast_direct_dispatch_repatch_root(cmd, fast, desc,
                                                    non_push_changed);
}

static inline __attribute__((hot)) bool
hk_agx3_try_fast_direct_dispatch_inline(struct hk_cmd_buffer *cmd,
                                        uint32_t baseGroupX,
                                        uint32_t baseGroupY,
                                        uint32_t baseGroupZ,
                                        uint32_t groupCountX,
                                        uint32_t groupCountY,
                                        uint32_t groupCountZ)
{
   struct hk_agx3_direct_dispatch_fast *fast = &cmd->g17p_cs_fast;
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_cs *cs = cmd->current_cs.cs;

   if (unlikely(!fast->valid || (baseGroupX | baseGroupY | baseGroupZ) != 0 ||
                cmd->in_meta || cmd->copy_pending.batch.count ||
                (fast->uses_storage_images &&
                 (cmd->g17p_storage.dirty.size != 0 ||
                  cmd->g17p_storage.dormant_untracked ||
                  (cmd->g17p_storage.dormant_dirty.size != 0 &&
                   __atomic_load_n(&hk_cmd_buffer_device(cmd)
                                       ->g17p_storage_decomp.storage_view_gen,
                                   __ATOMIC_ACQUIRE) !=
                      cmd->g17p_storage.checked_view_gen))) ||
                cmd->tiled_upload_pending.count ||
                cmd->state.conditional.active ||
                cmd->state.deferred_clear_count != 0 ||
                cmd->state.pending_z_store.cs != NULL ||
                cmd->state.pending_msaa_resolve.cs != NULL ||
                cmd->state.oq_pending_render != NULL ||
                cmd->sync.cs_check_pending != 0 ||
                cmd->sync.kind_override != 0 ||
                cmd->state.cs.cdm_barrier_pending ||
                cmd->state.cs.shader != fast->api_shader ||
                cs != fast->cs || cs->chunk.gpu != fast->cs_chunk_gpu ||
                cs->current != fast->expected_cs_current ||
                cs->app_dispatch_end != cs->current ||
                cs->weak_barrier_end != cs->current ||
                cs->g18_dispatch_sealed || cs->pending_xfer_visibility_flush ||
                cs->imm_writes.size != 0 ||
                cs->pending_indirect.size != 0 ||
                hk_cs_has_query_access(cs) ||
                cs->timestamp.end.handle != 0 ||
                cmd->sync.epoch != fast->sync_epoch ||
                ((desc->push_dirty != 0 ||
                  desc->non_push_generation != fast->non_push_generation) &&
                 !fast->desc_rebind_ready) ||
                (cmd->state.gfx.descriptors.root.draw.pipeline_stats_flags &
                 VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT) !=
                   0 ||
                vk_command_buffer_has_error(&cmd->vk)))
      return false;

   if (unlikely(fast->has_twin_sources)) {
      struct hk_physical_device *pdev =
         hk_device_physical(hk_cmd_buffer_device(cmd));
      const struct hk_api_shader *api = fast->api_shader;
      if ((api->sparse_bda_source &&
           p_atomic_read_relaxed(&pdev->sparse_bda_residency)) ||
          (api->lod_bias_source &&
           hk_api_shader_needs_lod_bias_twin_relaxed(pdev, api)) ||
          (api->long_texel_source &&
           p_atomic_read_relaxed(&pdev->long_texel_buffer)) ||
          hk_api_shader_needs_min_lod_twin_relaxed(pdev, api) ||
          hk_cs_needs_minmax_twin_relaxed(pdev, &cmd->state.cs, api) ||
          (api->border_source &&
           p_atomic_read_relaxed(&pdev->border_emulation)))
         return false;
   }

   if (unlikely(groupCountX == 0 || groupCountY == 0 || groupCountZ == 0))
      return true;

   if (unlikely((uint8_t *)cs->end - (uint8_t *)cs->current < 0x2000))
      return false;

   const bool grid_changed =
      groupCountX != fast->last_groups[0] ||
      groupCountY != fast->last_groups[1] ||
      groupCountZ != fast->last_groups[2];
   if (unlikely(grid_changed && !fast->no_group_count))
      return false;

   uint32_t global_size[3];
   uint16_t local_size[3];
   if (likely(!grid_changed)) {
      global_size[0] = fast->last_global[0];
      global_size[1] = fast->last_global[1];
      global_size[2] = fast->last_global[2];
      local_size[0] = fast->last_local[0];
      local_size[1] = fast->last_local[1];
      local_size[2] = fast->last_local[2];
   } else {
      const uint64_t gx = (uint64_t)groupCountX * fast->api_local[0];
      const uint64_t gy = (uint64_t)groupCountY * fast->api_local[1];
      const uint64_t gz = (uint64_t)groupCountZ * fast->api_local[2];
      if (unlikely(gx > UINT32_MAX || gy > UINT32_MAX || gz > UINT32_MAX))
         return false;
      global_size[0] = (uint32_t)gx;
      global_size[1] = (uint32_t)gy;
      global_size[2] = (uint32_t)gz;
      local_size[0] = fast->launch_local[0];
      local_size[1] = fast->launch_local[1];
      local_size[2] = fast->launch_local[2];
      if (fast->wg_coalesce_eligible) {
         uint16_t reshaped[3];
         if ((!fast->wg_render_dependent &&
              hk_coalesce_workgroup_size_ex(
                 fast->api_local, global_size, fast->max_wg_size,
                 fast->wg_max_threads, fast->wg_target_threads,
                 fast->wg_min_wgs, reshaped)) ||
             hk_split_workgroup_size_ex(fast->api_local, global_size,
                                        2ull * fast->num_cores, reshaped)) {
            local_size[0] = reshaped[0];
            local_size[1] = reshaped[1];
            local_size[2] = reshaped[2];
         }
      }
   }

   if (unlikely(desc->push_dirty != 0)) {
      if (!hk_agx3_push_dirty_flushable(desc))
         return false;
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      if (unlikely(vk_command_buffer_has_error(&cmd->vk)))
         return false;
   }

   if (unlikely(desc->generation != fast->root_generation ||
                desc->non_push_generation != fast->non_push_generation)) {
      if (likely(desc->non_push_generation == fast->non_push_generation &&
                 fast->push_bypass_ready)) {
         struct hk_uploader *up = &cmd->uploader.main;
         struct hk_ioto_arena *arena = &cmd->ioto;
         const uint32_t push_size = fast->push_size_B;
         const uint32_t ioto_len = fast->ioto_length;
         const uint32_t mask = HK_IOTO_PROGRAM_ALIGNMENT - 1;
         if (unlikely(!ioto_len || !arena->map || arena->cursor > arena->capacity ||
                      arena->cursor > UINT32_MAX - mask))
            return false;
         const uint32_t ioto_off = (arena->cursor + mask) & ~mask;
         if (unlikely(ioto_off > arena->capacity ||
                      ioto_len > arena->capacity - ioto_off))
            return false;

         const uint32_t up_off = align(up->offset, 4);
         const bool up_fast =
            up->map != NULL && up_off <= up->capacity &&
            push_size <= up->capacity - up_off;
         uint8_t *push_cpu;
         uint64_t push_va;
         if (likely(up_fast)) {
            push_cpu = up->map + up_off;
            push_va = up->base + up_off;
            if (unlikely(!hk_agx3_check_push_relocs(fast->ioto_relocs,
                                                    fast->ioto_reloc_count,
                                                    push_va)))
               return false;
         } else {
            if (unlikely(hk_agx3_push_relocs_have_short(
                            fast->ioto_relocs, fast->ioto_reloc_count)))
               return false;
            struct agx_ptr p = hk_pool_alloc(cmd, push_size, 4);
            if (unlikely(!p.cpu || !p.gpu))
               return false;
            push_cpu = p.cpu;
            push_va = p.gpu;
         }

         if (likely(up_fast))
            up->offset = up_off + push_size;
         const uint8_t *push_src = desc->root.push + fast->push_min_B;
         if (push_size == 16) {
            uint64_t p0, p1;
            memcpy(&p0, push_src, 8);
            memcpy(&p1, push_src + 8, 8);
            memcpy(push_cpu, &p0, 8);
            memcpy(push_cpu + 8, &p1, 8);
         } else {
            memcpy(push_cpu, push_src, push_size);
         }

         uint8_t *ioto_cpu = arena->map + ioto_off;
         const uint64_t ioto_va = arena->base + ioto_off;
         arena->cursor = ioto_off + ioto_len;
         arena->programs++;
         arena->program_bytes += ioto_len;
         if (unlikely(!fast->cached_cmd_mem))
            agx_bo_assert_range(arena->bo, ioto_off, ioto_len);

         memcpy(ioto_cpu, fast->ioto_bytes, ioto_len);
         hk_agx3_apply_push_relocs(ioto_cpu, fast->ioto_relocs,
                                   fast->ioto_reloc_count, push_va);

         fast->last_push_va = push_va;
         fast->last_push_cpu = push_cpu;
         fast->program_va = ioto_va;
         fast->root_generation = desc->generation;
         cmd->g17p_cs_cache.valid = false;
      } else if (unlikely(!hk_agx3_fast_direct_dispatch_repatch(cmd, fast,
                                                                desc))) {
         return false;
      }
   }

   static_assert(AGX3_CDM_DIRECT_LAUNCH_SIZE == 40 &&
                    AGX3_CDM_BARRIER_SIZE == 4 &&
                    AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE == 44,
                 "HAL200 direct compute launch + barrier layout");
   uint32_t word0 = fast->word0_base;
   if (global_size[1] < 2 && global_size[2] < 2)
      word0 &= UINT32_C(0xfff1ffff);
   const uint64_t pva = fast->program_va;
   uint32_t rec[11] = {
      util_cpu_to_le32(word0),
      util_cpu_to_le32(
         (uint32_t)(((pva >> 38) & 0x3ffu) << 22) | fast->word1_base),
      util_cpu_to_le32((uint32_t)(pva >> 6)),
      util_cpu_to_le32(
         UINT32_C(0x40000000) | (uint32_t)((pva >> 40) & 0xffu)),
      util_cpu_to_le32(global_size[0]),
      util_cpu_to_le32(global_size[1]),
      util_cpu_to_le32(global_size[2]),
      util_cpu_to_le32(local_size[0]),
      util_cpu_to_le32(local_size[1]),
      util_cpu_to_le32(local_size[2]),
      fast->weak_barrier_word,
   };

   uint8_t *out = (uint8_t *)cs->current - AGX3_CDM_BARRIER_SIZE;
   memcpy(out, rec, sizeof(rec));
   if (unlikely(fast->api_shader->late_desc_lazy_twin &&
                (fast->api_shader->border_source ||
                 fast->api_shader->minmax_source ||
                 fast->api_shader->min_lod_source ||
                 fast->api_shader->lod_bias_source ||
                 fast->api_shader->long_texel_source))) {
      const struct hk_api_shader *api = fast->api_shader;
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      struct hk_lazy_twin_site site = {
         .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT,
         .ref = api->lazy_twin_ref,
         .cs = cs,
         .record = out,
         .needs_border = api->border_source != NULL,
         .needs_minmax = api->minmax_source != NULL,
         .lod_bias_trigger_mask = api->lod_bias_source ? api->lod_bias_trigger_mask : 0,
         .needs_long_texel = api->long_texel_source != NULL,
         .min_lod_unemulated_mask =
            api->min_lod_source ? (api->min_lod_candidate_mask & ~api->min_lod_emulated_mask) : 0,
         .root_gpu = fast->last_root_ptr,
         .root_cpu = fast->last_root_cpu,
         .root_size = fast->last_root_size,
         .comp = {
            .texture_pointers = fast->s->info.agx3_indexed_sampler_valid
                                   ? dev->rodata.indexed_heap_pointers
                                   : 0,
            .global_size = {global_size[0], global_size[1], global_size[2]},
            .local_size = {fast->api_local[0], fast->api_local[1],
                           fast->api_local[2]},
            .push_cpu = fast->last_push_cpu,
            .push_min_B = fast->last_push_cpu ? fast->push_min_B : 0,
            .push_size_B = fast->last_push_cpu ? fast->push_size_B : 0,
            .coalesced_local = local_size[0] != fast->launch_local[0] ||
                               local_size[1] != fast->launch_local[1] ||
                               local_size[2] != fast->launch_local[2],
            .split_local = fast->s->b.info.launch_size[0] != 0,
            .in_threads = false,
            .g15_hal200_launch = true,
         },
      };
      hk_cmd_lazy_twin_site_init_minmax(cmd, &site, &cmd->state.cs.descriptors,
                                        api->minmax_set_mask);
      hk_cmd_buffer_note_lazy_twin_site(cmd, &site);
   }
   cs->current = (uint32_t *)(out + sizeof(rec));
   cs->weak_barrier_end = cs->current;
   cs->app_dispatch_end = cs->current;
   cs->overlap_precomp_end = NULL;
   fast->expected_cs_current = cs->current;

   if (unlikely(grid_changed)) {
      fast->last_groups[0] = groupCountX;
      fast->last_groups[1] = groupCountY;
      fast->last_groups[2] = groupCountZ;
      fast->last_global[0] = global_size[0];
      fast->last_global[1] = global_size[1];
      fast->last_global[2] = global_size[2];
      fast->last_local[0] = local_size[0];
      fast->last_local[1] = local_size[1];
      fast->last_local[2] = local_size[2];
   }

   const uint64_t threads =
      (uint64_t)global_size[0] * global_size[1] * global_size[2];
   if (hk_cmd_buffer_device(cmd)->g17p_storage_decomp.enabled) {
      if (unlikely(fast->uses_storage_images))
         cmd->g17p_storage.uses_storage_shader = true;
      if (unlikely(fast->writes_external_memory))
         cmd->g17p_storage.writes_buffer_mem = true;
   }
   cs->uses_global_atomics |= fast->uses_global_atomics;
   if (hk_cmd_buffer_device(cmd)->dev.compute_placement) {
      const struct agx_shader_info *info = &fast->s->b.info;
      cs->placement_ops = hk_placement_ops(
         info->stats.instrs, info->device_loads, info->stats.texture_operations,
         info->has_loops, fast->s->info.sibling_loop_ops);
   }
   cs->sib_threads = threads > UINT64_MAX - cs->sib_threads
                        ? UINT64_MAX : cs->sib_threads + threads;
   uint64_t work = 0;
   cs->pack_loops |= hk_pack_account_dispatch_work_eff_limit(
      threads, fast->instrs, fast->has_loops, 0, fast->max_static_work, &work);
   cs->pack_threads = threads > UINT64_MAX - cs->pack_threads
                         ? UINT64_MAX : cs->pack_threads + threads;
   cs->pack_static_work = work > UINT64_MAX - cs->pack_static_work
                             ? UINT64_MAX : cs->pack_static_work + work;
   cs->pack_dispatches++;
   cs->stats.cmds++;
   cs->stats.calls++;
   return true;
}

bool
hk_agx3_try_fast_direct_dispatch(struct hk_cmd_buffer *cmd,
                                 uint32_t baseGroupX, uint32_t baseGroupY,
                                 uint32_t baseGroupZ, uint32_t groupCountX,
                                 uint32_t groupCountY, uint32_t groupCountZ)
{
   return hk_agx3_try_fast_direct_dispatch_inline(
      cmd, baseGroupX, baseGroupY, baseGroupZ, groupCountX, groupCountY,
      groupCountZ);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseGroupX,
                   uint32_t baseGroupY, uint32_t baseGroupZ,
                   uint32_t groupCountX, uint32_t groupCountY,
                   uint32_t groupCountZ)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (likely(hk_agx3_try_fast_direct_dispatch_inline(
          cmd, baseGroupX, baseGroupY, baseGroupZ, groupCountX, groupCountY,
          groupCountZ))) {
      if (!cmd->in_meta && !cmd->sync.xfer_depth)
         hk_zclear_write_shader(cmd);
      return;
   }

   hk_copy_pending_drain(cmd);
   hk_cmd_split_query_access_cs(cmd);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   /* Tiled variants are built with all sparse-buffer guards and twins have
    * no tiled variants, so the tiled path keeps the bound shader; dispatch()
    * switches to a twin on the ordinary path. */
   if (!cmd->in_meta && cmd->state.cs.shader &&
       !(cmd->state.cs.shader->late_desc_lazy_twin &&
         (cmd->state.cs.shader->border_source ||
          (cmd->state.cs.shader->minmax_source &&
           hk_descriptor_state_may_need_late_minmax(
              desc, cmd->state.cs.shader->minmax_set_mask)) ||
          cmd->state.cs.shader->min_lod_source ||
          cmd->state.cs.shader->lod_bias_source ||
          cmd->state.cs.shader->long_texel_source)) &&
       (cmd->state.cs.shader->byte_stencil ||
        cmd->state.cs.shader->stencil_2d ||
        cmd->state.cs.shader->compute_opt) &&
       !hk_conditional_render_is_active(&cmd->state.conditional, cmd->in_meta,
                                        cmd->conditional_meta) &&
       !hk_stat_enabled(hk_pipeline_stat_addr(
          cmd, VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT))) {
      const struct hk_device *dev = hk_cmd_buffer_device(cmd);
      struct hk_shader *tiled_shader = NULL;
      uint32_t tile_gx = 0, tile_gy = 0;
      if (cmd->state.cs.shader->byte_stencil &&
          hk_byte_stencil_validate_dispatch(
             dev, desc, &cmd->state.cs.shader->byte_stencil->plan, baseGroupX,
             baseGroupY, baseGroupZ, groupCountX, groupCountY, groupCountZ,
             &tile_gx, &tile_gy)) {
         tiled_shader = &cmd->state.cs.shader->byte_stencil->shader;
      } else if (cmd->state.cs.shader->stencil_2d &&
                 hk_2d_stencil_validate_dispatch(
                    dev, desc, &cmd->state.cs.shader->stencil_2d->plan,
                    baseGroupX, baseGroupY, baseGroupZ, groupCountX,
                    groupCountY, groupCountZ, &tile_gx, &tile_gy)) {
         tiled_shader = &cmd->state.cs.shader->stencil_2d->shader;
      } else if (cmd->state.cs.shader->compute_opt &&
                 hk_compute_opt_validate_dispatch(
                    dev, desc, &cmd->state.cs.shader->compute_opt->plan,
                    baseGroupX, baseGroupY, baseGroupZ, groupCountX,
                    groupCountY, groupCountZ, &tile_gx, &tile_gy)) {
         tiled_shader = &cmd->state.cs.shader->compute_opt->shader;
      }
      if (tiled_shader) {
         desc->root.cs.base_group[0] = 0;
         desc->root.cs.base_group[1] = 0;
         desc->root.cs.base_group[2] = 0;

         VkDispatchIndirectCommand tile_gc = {
            .x = tile_gx,
            .y = tile_gy,
            .z = 1,
         };
         desc->root.cs.group_count_addr =
            hk_cmd_upload_group_count(cmd, tile_gc);
         desc->root.cs.grid_helper_sparse_map_addr = 0;

         dispatch_grid_shader(cmd, tiled_shader, agx_3d(tile_gx, tile_gy, 1),
                              false);
         return;
      }
   }

   desc->root.cs.base_group[0] = baseGroupX;
   desc->root.cs.base_group[1] = baseGroupY;
   desc->root.cs.base_group[2] = baseGroupZ;

   /* Skip uploading group_count_addr when a zero-base ordinary direct dispatch
    * proves it never reads cs.group_count_addr, so varying grids across
    * barriers do not invalidate the uploaded compute root. */
   /* Resolve any needed emulation/guard twin before checking skip_group_count
    * so a compute shader whose minLod candidate classes do not match the
    * active mask (or whose resolved twin already covers it) keeps the
    * group_count_addr skip optimization. */
   hk_cmd_resolve_compute_border(cmd);
   struct hk_physical_device *pdev =
      hk_device_physical(hk_cmd_buffer_device(cmd));
   struct hk_api_shader *api = cmd->state.cs.shader;
   const struct hk_shader *s = hk_only_variant(api);
   const bool skip_group_count =
      (baseGroupX | baseGroupY | baseGroupZ) == 0 && s != NULL &&
      (s->info.agx3_root_reads & HK_ROOT_PROVEN_CS_NO_GROUP_COUNT) != 0 &&
      !api->sparse_bda_source && !api->lod_bias_source &&
      !api->long_texel_source &&
      !hk_api_shader_needs_min_lod_twin(pdev, api) &&
      !api->border_source &&
      !api->minmax_source &&
      !api->compute_pair && !api->identity_copy4 && !api->tensor_op_primary &&
      !api->depthwise_vec4 && !api->gemm_cmat16 && !api->gemm_cmat32 &&
      !api->gemm_cmat64 && !api->byte_stencil && !api->stencil_2d &&
      !api->compute_opt &&
      !hk_conditional_render_is_active(&cmd->state.conditional, cmd->in_meta,
                                       cmd->conditional_meta) &&
      (cmd->in_meta ||
       !hk_stat_enabled(hk_pipeline_stat_addr(
          cmd, VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT)));
   if (!skip_group_count) {
      /* We don't want to key the shader to whether we're indirectly
       * dispatching, so treat everything as indirect. */
      VkDispatchIndirectCommand group_count = {
         .x = groupCountX,
         .y = groupCountY,
         .z = groupCountZ,
      };
      desc->root.cs.group_count_addr =
         hk_cmd_upload_group_count(cmd, group_count);
   }
   desc->root.cs.grid_helper_sparse_map_addr = 0;

   dispatch(cmd, agx_3d(groupCountX, groupCountY, groupCountZ));
}

/*
 * Dispatch a ray-tracing megakernel.
 *
 * VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR has its own descriptor state, but the
 * megakernel executes on the ordinary compute path, so the ray-tracing state is
 * installed into the compute slots for the duration of one dispatch and put
 * back afterwards.  Anything the dispatch lazily allocates inside the
 * descriptor state (a pushed descriptor snapshot, the constant-data address)
 * is carried back rather than dropped, or it would leak.
 */
void
hk_cmd_dispatch_rays(struct hk_cmd_buffer *cmd, struct hk_api_shader *shader,
                     uint64_t record_addr, uint64_t rt_stack_addr,
                     uint64_t group_count_addr, struct agx_grid grid)
{
   struct hk_descriptor_state *rt = &cmd->rt.descriptors;

   if (rt->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, rt);

   const struct hk_compute_state saved = cmd->state.cs;

   cmd->used_cs = true;
   cmd->state.cs.shader = shader;
   cmd->state.cs.descriptors = *rt;

   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   desc->root.cs.base_group[0] = 0;
   desc->root.cs.base_group[1] = 0;
   desc->root.cs.base_group[2] = 0;
   desc->root.cs.group_count_addr = group_count_addr;
   desc->root.cs.grid_helper_sparse_map_addr = 0;
   desc->root.cs.trace_rays_addr = record_addr;
   desc->root.cs.rt_stack_addr = rt_stack_addr;
   hk_root_mark_dirty(desc);

   /* Conditional rendering predicates draws, dispatches and attachment
    * clears only; vkCmdTraceRays* must execute regardless of it. */
   const bool conditional_active = cmd->state.conditional.active;
   cmd->state.conditional.active = false;

   cmd->state.cs.cdm_barrier_full_needed = true;
   cmd->state.cs.cdm_barrier_war_only = false;
   cmd->state.cs.cdm_stream_has_images = true;
   dispatch(cmd, grid);

   cmd->state.conditional.active = conditional_active;

   /* Carry the state back before restoring, so a pushed descriptor set the
    * flush above allocated stays owned by the ray-tracing state. */
   *rt = cmd->state.cs.descriptors;
   rt->root.cs.trace_rays_addr = 0;
   rt->root.cs.rt_stack_addr = 0;

   const bool cdm_barrier_pending = cmd->state.cs.cdm_barrier_pending;
   const bool cdm_barrier_full_needed = cmd->state.cs.cdm_barrier_full_needed;
   const bool cdm_barrier_war_only = cmd->state.cs.cdm_barrier_war_only;
   const bool cdm_stream_has_images = cmd->state.cs.cdm_stream_has_images;
   const bool cdm_stream_has_as_build = cmd->state.cs.cdm_stream_has_as_build;
   cmd->state.cs = saved;
   cmd->state.cs.cdm_barrier_pending = cdm_barrier_pending;
   cmd->state.cs.cdm_barrier_full_needed = cdm_barrier_full_needed;
   cmd->state.cs.cdm_barrier_war_only = cdm_barrier_war_only;
   cmd->state.cs.cdm_stream_has_images = cdm_stream_has_images;
   cmd->state.cs.cdm_stream_has_as_build = cdm_stream_has_as_build;
   cmd->g17p_cs_fast.valid = false;
   hk_root_mark_dirty(&cmd->state.cs.descriptors);
}

void
hk_cmd_dispatch_indirect_addr(VkCommandBuffer command_buffer,
                             VkDeviceAddress address)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, command_buffer);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   assert(address && !(address & 3));
   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
   desc->root.cs.base_group[0] = 0;
   desc->root.cs.base_group[1] = 0;
   desc->root.cs.base_group[2] = 0;
   desc->root.cs.group_count_addr = address;
   desc->root.cs.grid_helper_sparse_map_addr = 0;
   dispatch(cmd, agx_grid_indirect(address));
}

static void
hk_dispatch_indirect(struct hk_cmd_buffer *cmd, uint64_t dispatch_addr,
                     uint64_t sparse_map_addr)
{
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (desc->push_dirty)
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);

   desc->root.cs.base_group[0] = 0;
   desc->root.cs.base_group[1] = 0;
   desc->root.cs.base_group[2] = 0;

   assert(dispatch_addr != 0);
   desc->root.cs.group_count_addr = dispatch_addr;
   desc->root.cs.grid_helper_sparse_map_addr = sparse_map_addr;
   dispatch(cmd, agx_grid_indirect(dispatch_addr));
}

/* The indirect dispatch arguments of buffer at offset: their address and the
 * residency map the grid helper must consult, 0 for none. */
static uint64_t
hk_dispatch_indirect_buffer_addr(struct hk_device *dev,
                                 const struct hk_buffer *buffer,
                                 VkDeviceSize offset, uint64_t *sparse_map_addr)
{
   /* Arguments are normally read through the sparse read-only shadow, so that
    * a sparse resident buffer honours sparseResidencyNonResidentStrict: an
    * unbound page reads as zero there, and a zero grid launches nothing.
    *
    * On G17P that shadow cannot be read here.  A read through the shadow does
    * not reliably return data written through the primary mapping in the same
    * submission.  Measured by forcing hk_g17p_sparse_buffer_copy() to read
    * resident pages through the shadow as well, over five runs of
    * dEQP-VK.sparse_resources.buffer.ssbo.sparse_residency: buffer_size_2_10
    * and _2_16 failed 5/5, and _2_20 failed 1/5.  The same build passes 3/3
    * unforced, and an added strong CDM cache-flush record does not cure it.
    * The mechanism is not established; what is established is that the value
    * read back is not dependable.
    *
    * Indirect dispatch is where this was measured, not the only place it can
    * bite.  The storage-buffer lowering and the sparse buffer copy both read
    * resident pages through the primary mapping and consult the residency
    * bitmap, so neither is exposed.  hk_CmdDrawIndirect(),
    * hk_CmdDrawIndexedIndirect(), hk_CmdDrawIndirectCount() and conditional
    * rendering do still hand the shadow address to the hardware, which reads
    * the record from it, so the same unreliable read is latent on those paths.
    * They have not been probed: a draw whose indirect arguments come from an
    * unbound page is the same unbounded-work hazard this change exists to
    * remove, and is not something to demonstrate on a shared machine.
    *
    * So do what they do: name the primary mapping and hand the grid helper the
    * bitmap, which substitutes a zero grid for a non-resident page and keeps
    * the strictness promise.  A sparse buffer without residency has no bitmap;
    * every page an application may legally read from it is bound.
    */
   /* A residency bitmap is only useful with the helper that reads it. That
    * helper is built, on chips with native indirect compute, for devices that
    * enabled sparseResidencyBuffer, which is the only way to create a buffer
    * carrying a bitmap. Other chips have no helper: keep reading the
    * arguments through the shadow there. */
   const bool have_sparse_helper = dev->g17p_grid_helper_sparse != NULL;
   const bool use_primary =
      agx_chip_native_agx3(dev->dev.chip) && buffer->va &&
      (!buffer->sparse_map || have_sparse_helper);

   *sparse_map_addr = (use_primary && buffer->sparse_map)
                         ? hk_buffer_sparse_map_addr(buffer)
                         : 0;
   return hk_buffer_address(buffer, offset, !use_primary);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                       VkDeviceSize offset)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   hk_cmd_split_query_access_cs(cmd);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);
   hk_cmd_note_alias_fd_buffer(cmd, buffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   uint64_t sparse_map_addr;
   const uint64_t addr =
      hk_dispatch_indirect_buffer_addr(dev, buffer, offset, &sparse_map_addr);
   hk_dispatch_indirect(cmd, addr, sparse_map_addr);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdDispatchIndirect2KHR(VkCommandBuffer commandBuffer,
                           const VkDispatchIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   hk_cmd_split_query_access_cs(cmd);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Arguments in a sparse buffer are read as its buffer command reads them;
    * any other address is bound memory, read directly. */
   uint64_t offset = 0, sparse_map_addr = 0;
   const struct hk_buffer *buffer = hk_address_command_buffer(
      dev, pInfo->addressRange.address, pInfo->addressFlags, &offset);
   const uint64_t addr = buffer ? hk_dispatch_indirect_buffer_addr(
                                     dev, buffer, offset, &sparse_map_addr)
                                : pInfo->addressRange.address;
   hk_dispatch_indirect(cmd, addr, sparse_map_addr);
}

static inline void
hk_lazy_twin_compute_local_size(const struct hk_lazy_twin_site *site,
                                const struct hk_shader *s, bool indirect,
                                uint32_t out[3])
{
   if (!indirect && !site->comp.in_threads && s->b.info.launch_size[0]) {
      out[0] = s->b.info.launch_size[0];
      out[1] = s->b.info.launch_size[1];
      out[2] = s->b.info.launch_size[2];
   } else if (!indirect &&
              (site->comp.coalesced_local || site->comp.split_local) &&
              s->b.info.workgroup_size[0]) {
      out[0] = s->b.info.workgroup_size[0];
      out[1] = s->b.info.workgroup_size[1];
      out[2] = s->b.info.workgroup_size[2];
   } else {
      out[0] = site->comp.local_size[0];
      out[1] = site->comp.local_size[1];
      out[2] = site->comp.local_size[2];
   }
}

static bool
hk_patch_agx3_cdm_shader_lazy_twin_site(
   struct hk_device *dev, struct hk_lazy_twin_patch_alloc *alloc,
   const struct hk_lazy_twin_site *site, struct hk_shader *s,
   uint64_t root_ptr, const struct hk_root_descriptor_table *root_cpu,
   uint64_t texture_pointers_in, const uint32_t global_size[3],
   const uint32_t local_size[3], bool indirect, bool g15_hal200_launch,
   struct hk_lazy_twin_staged_patch *out)
{
   struct hk_linked_shader *linked = s ? s->only_linked : NULL;
   if (!s || !linked || !linked->b.bo || !linked->b.bo->va)
      return false;

   /* Native AGX3 (G15/G16/G17P), M5 (G17G/S/C/D), or G18G direct/indirect CDM. */
   const bool m5 = agx_chip_g17_m5(dev->dev.chip);
   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);
   const uint64_t texture_pointers =
      texture_pointers_in
         ? texture_pointers_in
         : (s->info.agx3_indexed_sampler_valid
               ? dev->rodata.indexed_heap_pointers
               : 0);
   if (s->info.agx3_indexed_sampler_valid && !texture_pointers)
      return false;

   struct agx3_ioto_uniform_range ranges[HK_G17P_COMPUTE_MAX_RANGES];
   size_t count = 0;
   const unsigned root_uniform =
      s->info.agx3_root_uniform
         ? s->info.agx3_root_uniform
         : !m5 ? 0
               : (s->info.agx3_storage_image_valid ||
                  s->info.agx3_sampled_storage_valid ||
                  s->info.agx3_indexed_storage_valid)
                    ? AGX_G17P_STORAGE_ROOT_HALFS
                    : texture_pointers ? AGX_G17P_TXF_ROOT_HALFS : 0;
   const struct agx_rodata *rodata = &s->b.info.rodata;
   const unsigned dma_count =
      (m5 || agx_chip_direct_compute_uniform_dma(dev->dev.chip))
         ? s->b.info.agx3_uniform_dma_count
         : 0;
   if (texture_pointers || s->info.agx3_uses_root || s->info.set_count != 0 ||
       rodata->size_16 != 0 || dma_count != 0) {
      if (!hk_agx3_g17p_root_range(root_uniform, s->info.set_count, root_ptr,
                                   hk_shader_root_size(s), &ranges[0]))
         return false;
      count = 1;
      if (texture_pointers) {
         const unsigned texture_uniform =
            m5 && (root_uniform == 48 || root_uniform == 164 ||
                   root_uniform == 176)
               ? root_uniform - 8
               : root_uniform >= 168 ? 168 : 0;
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = texture_uniform,
            .size_halfs = root_uniform - texture_uniform,
            .address = texture_pointers,
         };
      }
      if (rodata->size_16 != 0) {
         if (!s->bo || !s->bo->va ||
             !hk_agx3_g17p_rodata_range(
                rodata->base_uniform, rodata->size_16, hk_shader_code_va(s),
                rodata->offset, s->b.info.binary_size, &ranges[count]))
            return false;
         count++;
      }
      if (dma_count &&
          !hk_lazy_twin_dma_ranges(root_cpu, s, root_ptr, ranges,
                                   HK_G17P_COMPUTE_MAX_RANGES, &count))
         return false;
   }

   struct agx3_compute_program launch;
   if (m5) {
      if (s->b.info.uses_ray_traversal && dev->m5_rt.enabled) {
         if (!dev->m5_rt.as_table_uniform || count >= ARRAY_SIZE(ranges))
            return false;
         ranges[count++] = (struct agx3_ioto_uniform_range){
            .start_halfs = HK_M5_RT_UNIFORM_BASE,
            .size_halfs = HK_M5_RT_UNIFORM_HALFS,
            .address = dev->m5_rt.as_table_uniform->va->addr,
         };
         hk_lazy_twin_patch_retain_bo(alloc, dev->m5_rt.as_table_uniform);
      }

      const uint64_t shader_va = linked->b.bo->va->addr + linked->b.entry_offset;
      struct agx3_g17p_graphics_program_desc desc = {
         .program_va = dev->dev.shader_base + 0x10000,
         .shader_va = shader_va,
         .uniform_ranges = ranges,
         .uniform_range_count = count,
         .shader_binary_size = linked->b.size,
         .nr_gprs = MAX2(linked->b.nr_gprs, s->b.info.nr_preamble_gprs),
         .scratch_size = MAX3(s->b.info.scratch_size, linked->b.scratch_size,
                              linked->b.agx3_spectpr_scratch_size),
         .compiler_d_valid = s->b.info.agx3_staging_known,
         .compiler_d = MAX2((uint32_t)s->b.info.agx3_staging_halfs * 2,
                            (uint32_t)s->b.info.agx3_preamble_staging_halfs * 2),
         .threadgroup_memory_size_B = hk_shared_bytes(s),
      };
      if (s->b.info.has_preamble) {
         if (!s->bo || !s->bo->va ||
             !hk_agx3_g17p_constant_program_from_binary(
                s->code_ptr, s->code_size, s->b.info.preamble_offset,
                s->b.info.preamble_size, hk_shader_code_va(s),
                s->b.info.binary_size, &desc.constant_program))
            return false;
         desc.constant_program.force_external = true;
         desc.constant_program.absolute_branch = true;
         desc.constant_program.request_prelude =
            s->b.info.agx3_preamble_uniform_inputs;
         if (s->b.info.agx3_preamble_tps_inputs)
            desc.cprog_inputs = &s->b.info.agx3_preamble_inputs;
      }
      struct agx3_g17p_graphics_program program;
      if (!hk_m5_compute_program_generate(dev, &desc, &program))
         return false;

      struct agx_ptr ioto = hk_lazy_twin_patch_alloc_bytes(
         alloc, program.length, AGX_IOTO_PROGRAM_ALIGNMENT);
      if (!ioto.cpu)
         return false;
      memcpy(ioto.cpu, program.bytes, program.length);

      struct agx3_g17p_native_compute_program_desc launch_desc = {
         .program_va = ioto.gpu,
         .shader_va = shader_va,
      };
      if (!agx3_cdm_direct_template_sources_compute(
             s->b.info.uses_resource_info_query, s->b.info.uses_ray_traversal,
             s->b.info.ray_traversal_depth_nonzero, &launch_desc.launch_sources))
         return false;
      if (s->b.info.has_preamble) {
         const unsigned cprog_frame = ALIGN_POT(
            MAX2((unsigned)s->b.info.agx3_preamble_inputs.storage_bytes,
                 s->b.info.preamble_scratch_size),
            16);
         launch_desc.launch_sources.ti_spill_bytes =
            MAX2(launch_desc.launch_sources.ti_spill_bytes, cprog_frame);
      }
      if (!hk_m5_compute_launch_bind(dev, &launch_desc, &launch))
         return false;

      out->has_m5_compute_res = true;
      out->m5_scratch_B = desc.scratch_size;
      out->m5_shared_B = desc.threadgroup_memory_size_B;
      out->m5_threads = local_size[0] * local_size[1] * local_size[2];
   } else if (g18) {
      const uint32_t main_scratch =
         MAX2(s->b.info.scratch_size, linked->b.scratch_size);
      const uint32_t spectpr_scratch =
         MAX2(s->b.info.agx3_spectpr_scratch_size,
              linked->b.agx3_spectpr_scratch_size);
      const uint32_t scratch_bytes = MAX2(main_scratch, spectpr_scratch);
      if (s->b.info.nr_preamble_gprs ||
          (scratch_bytes && !agx_g18_compute_resources(&dev->dev)) ||
          scratch_bytes > (1u << 16) || s->b.info.local_size > 32768u ||
          s->info.g18_unlowered_image)
         return false;

      const uint64_t shader_va = linked->b.bo->va->addr + linked->b.entry_offset;
      if (!agx_va_in_usc_window(&dev->dev, shader_va) ||
          linked->b.size >
             AGX_USC_WINDOW_SIZE - (shader_va - dev->dev.shader_base))
         return false;

      const uint32_t threadgroup_bytes =
         s->b.info.local_size
            ? MAX2(256u, ALIGN_POT(s->b.info.local_size, 64u))
            : 0;
      struct agx3_g17p_graphics_program_desc desc = {
         .program_va = dev->dev.shader_base + 0x10000,
         .shader_va = shader_va,
         .uniform_ranges = ranges,
         .uniform_range_count = count,
         .shader_binary_size = linked->b.size,
         .scratch_size = scratch_bytes,
         .nr_gprs = linked->b.nr_gprs,
         .compiler_d_valid = s->b.info.agx3_staging_known,
         .compiler_d = (uint32_t)s->b.info.agx3_staging_halfs * 2u,
         .threadgroup_memory_size_B = threadgroup_bytes,
      };
      hk_m5_compute_program_desc_set_device(dev, &desc);

      struct agx3_g17p_graphics_program program;
      if (!agx3_g18g_compute_program_generate(&desc, &program))
         return false;

      struct util_dynarray code;
      util_dynarray_init(&code, NULL);
      memcpy(util_dynarray_grow_bytes(&code, 1, program.length), program.bytes,
             program.length);
      const struct agx3_transcode_ioto ioto_cfg = {
         .api_program = true,
         .shader_gprs = linked->b.nr_gprs,
      };
      const char *why = NULL;
      unsigned at = 0;
      if (!agx3_transcode_agx3d_ioto(&code, 0, &ioto_cfg, &why, &at) ||
          code.size == 0 || code.size > sizeof(program.bytes)) {
         util_dynarray_fini(&code);
         return false;
      }

      struct agx_ptr ioto = hk_lazy_twin_patch_alloc_bytes(
         alloc, code.size, AGX_IOTO_PROGRAM_ALIGNMENT);
      if (!ioto.cpu || !agx_va_in_usc_window(&dev->dev, ioto.gpu)) {
         util_dynarray_fini(&code);
         return false;
      }
      memcpy(ioto.cpu, code.data, code.size);
      util_dynarray_fini(&code);

      struct agx3_g17p_native_compute_program_desc launch_desc = {
         .chip = AGX_CHIP_G17G,
         .program_va = ioto.gpu,
         .shader_va = shader_va,
      };
      if (!agx3_cdm_direct_template_sources_compute(
             s->b.info.uses_resource_info_query, false, false,
             &launch_desc.launch_sources) ||
          !agx3_g17g_native_compute_program_bind(&launch_desc, &launch))
         return false;

      const bool ind_local =
         indirect && site->comp.cdm_mode == AGX_CDM_MODE_INDIRECT_LOCAL;
      out->has_g18_compute_res = true;
      out->g18_compute_res = (struct drm_asahi_g18_compute_resources){
         .version = 2,
         .flags = ind_local ? ((1u << 0) | (1u << 3)) : 1u,
         .registers_16 = linked->b.nr_gprs,
         .scratch_bytes = main_scratch,
         .spectpr_scratch_bytes = spectpr_scratch,
         .staging_16 = s->b.info.agx3_staging_halfs,
         .local_bytes = s->b.info.local_size,
         .imageblock_stride = s->b.info.imageblock_stride,
         .local_size = {
            ind_local ? 0u : local_size[0],
            ind_local ? 0u : local_size[1],
            ind_local ? 0u : local_size[2],
         },
      };
   } else {
      struct agx3_g17p_compute_program_desc desc;
      if (!hk_g17p_linked_program_desc(
             dev, s, linked,
             indirect ? AGX3_G17P_INDIRECT_MAIN_LDSHDR_F1
                      : AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
             ranges, count, &desc))
         return false;
      desc.program_va = dev->dev.shader_base + 0x10000;

      bool heap_fallback = false;
      union hk_dispatch_composer_scratch *scratch =
         hk_dispatch_composer_scratch_get(&heap_fallback);
      if (!scratch)
         return false;
      struct agx3_g17p_compute_program *program = &scratch->g17p_program;
      const bool gen_ok =
         agx3_g17p_compute_program_generate(dev->dev.chip, &desc, program);
      if (!gen_ok) {
         if (unlikely(heap_fallback))
            free(scratch);
         return false;
      }
      struct agx_ptr ioto = hk_lazy_twin_patch_alloc_bytes(
         alloc, program->length, AGX_IOTO_PROGRAM_ALIGNMENT);
      if (!ioto.cpu) {
         if (unlikely(heap_fallback))
            free(scratch);
         return false;
      }
      memcpy(ioto.cpu, program->bytes, program->length);
      if (unlikely(heap_fallback))
         free(scratch);

      const struct agx3_g17p_native_compute_program_desc bind_desc = {
         .chip = dev->dev.chip,
         .program_va = ioto.gpu,
         .shader_va = desc.shader_va,
         .launch_sources = desc.launch_sources,
      };
      if (!agx3_g17p_native_compute_program_bind(&bind_desc, &launch))
         return false;

      if (dev->gen1_native_rq && hk_gen1_rq_resources(&dev->dev)) {
         out->has_m5_compute_res = true;
         out->m5_scratch_B = hk_linked_spill_bytes(linked);
         out->m5_shared_B = hk_shared_bytes(s);
         out->m5_threads = local_size[0] * local_size[1] * local_size[2];
      }
   }

   hk_lazy_twin_patch_retain_bo(alloc, linked->b.bo);
   if (s->b.info.rodata.size_16 || s->b.info.has_preamble)
      hk_lazy_twin_patch_retain_bo(alloc, s->bo);

   if (!indirect) {
      const struct agx3_compute_direct_grid direct = {
         .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
         .size = {global_size[0], global_size[1], global_size[2]},
         .local_size = {local_size[0], local_size[1], local_size[2]},
         .dimensions =
            global_size[2] != 1 || local_size[2] != 1 ? 3
            : global_size[1] != 1 || local_size[1] != 1 ? 2
                                                        : 1,
      };
      if (g18) {
         if (direct.size[1] < 2 && direct.size[2] < 2)
            launch.launch_template.word0 &= UINT32_C(0xfff1ffff);
         if (s->b.info.local_size)
            launch.launch_template.word0 |= UINT32_C(1) << 23;
      }
      uint8_t staged[AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE];
      struct agx3_compute_dispatch_sink sink = {
         .data = staged,
         .capacity = sizeof(staged),
      };
      const bool packed =
         m5    ? agx3_m5_native_compute_dispatch_append(&launch, &direct, 0, &sink)
         : g18 ? agx3_g17g_native_compute_dispatch_append_ex(&launch, &direct, 5,
                                                             false, &sink)
               : hk_agx3_g17p_native_compute_dispatch_append_with_barrier(
                    &launch, &direct, 0, g15_hal200_launch, &sink);
      if (!packed || sink.length < AGX3_CDM_DIRECT_LAUNCH_SIZE)
         return false;
      memcpy(out->bytes, staged, AGX3_CDM_DIRECT_LAUNCH_SIZE);
      out->size = AGX3_CDM_DIRECT_LAUNCH_SIZE;
   } else {
      if (g18 && s->b.info.local_size)
         launch.launch_template.word0 |= UINT32_C(1) << 23;
      uint32_t old_w0;
      memcpy(&old_w0, site->record, sizeof(old_w0));
      old_w0 = util_le32_to_cpu(old_w0);
      const uint64_t pva = launch.program_va;
      uint32_t words[4] = {
         util_cpu_to_le32(launch.launch_template.word0 |
                          (old_w0 & ~UINT32_C(0x07ffffff))),
         util_cpu_to_le32((uint32_t)(((pva >> 38) & 0x3ffu) << 22) |
                          launch.launch_template.word1),
         util_cpu_to_le32((uint32_t)(pva >> 6)),
         util_cpu_to_le32(UINT32_C(0x40000000) |
                          (uint32_t)((pva >> 40) & 0xffu)),
      };
      memcpy(out->bytes, words, sizeof(words));
      out->size = sizeof(words);
   }

   return true;
}

bool
hk_patch_compute_lazy_twin_site(struct hk_device *dev,
                                struct hk_lazy_twin_patch_alloc *alloc,
                                const struct hk_lazy_twin_site *site,
                                struct hk_api_shader *twin,
                                struct hk_lazy_twin_staged_patch *out)
{
   struct hk_shader *s = hk_only_variant(twin);
   struct hk_linked_shader *linked = s ? s->only_linked : NULL;
   if (!s || !linked || !linked->b.bo || !linked->b.bo->va)
      return false;

   const struct hk_root_descriptor_table *root_cpu = NULL;
   const uint64_t root_ptr = hk_lazy_twin_patch_build_root(
      alloc, site, s, MESA_SHADER_COMPUTE, &root_cpu);
   if (!root_ptr)
      return false;

   out->dst = site->record;
   out->cs = site->cs;
   out->offset = 0;
   out->extra_size = 0;
   out->hw_stage = MESA_SHADER_COMPUTE;

   if (site->kind == HK_LAZY_TWIN_SITE_AGX2_CDM) {
      size_t usc_size = hk_agx2_vs_usc_max_size(s);
      struct agx_ptr t = hk_lazy_twin_patch_alloc_bytes(alloc, usc_size, 64);
      if (!t.cpu)
         return false;

      struct agx_usc_builder b = agx_usc_builder(t.cpu, usc_size);
      agx_usc_uniform(&b, 0, 4 * (1 + s->info.set_count), root_ptr);
      agx_usc_push_blob(&b, linked->usc.data, linked->usc.size);
      const uint32_t usc = agx_usc_addr(&dev->dev, t.gpu);
      hk_lazy_twin_patch_retain_bo(alloc, linked->b.bo);

      struct agx_cdm_launch_word_0_packed launch;
      agx_pack(&launch, CDM_LAUNCH_WORD_0, cfg) {
         cfg.texture_state_register_count = s->b.info.texture_state_count;
         cfg.sampler_state_register_count = agx_translate_sampler_state_count(
            s->b.info.sampler_state_count, false);
         cfg.uniform_register_count = s->b.info.push_count;
         cfg.preshader_register_count = s->b.info.nr_preamble_gprs;
      }

      if (site->comp.cdm_mode == AGX_CDM_MODE_DIRECT) {
         struct agx_grid grid = {
            .mode = AGX_CDM_MODE_DIRECT,
            .count = {site->comp.global_size[0], site->comp.global_size[1],
                      site->comp.global_size[2]},
         };
         uint32_t local_size[3];
         hk_lazy_twin_compute_local_size(site, s, false, local_size);
         struct agx_workgroup wg =
            agx_workgroup(local_size[0], local_size[1], local_size[2]);
         uint32_t words[10] = {0};
         uint32_t *end =
            agx_cdm_launch(words, dev->dev.chip, grid, wg, launch, usc);
         const size_t nbytes = (size_t)((uint8_t *)end - (uint8_t *)words);
         assert(nbytes <= sizeof(out->bytes));
         memcpy(out->bytes, words, nbytes);
         out->size = (uint8_t)nbytes;
      } else {
         struct agx_cdm_launch_word_0_packed mode;
         agx_pack(&mode, CDM_LAUNCH_WORD_0, cfg) {
            cfg.mode = (enum agx_cdm_mode)site->comp.cdm_mode;
         }
         agx_merge(launch, mode, CDM_LAUNCH_WORD_0);
         uint32_t words[2];
         uint32_t *p = words;
         agx_push_packed(p, launch, CDM_LAUNCH_WORD_0);
         agx_push(p, CDM_LAUNCH_WORD_1, cfg) {
            cfg.pipeline = usc;
         }
         memcpy(out->bytes, words, sizeof(words));
         out->size = sizeof(words);
      }

      out->uses_sampler_heap = s->b.info.uses_sampler_heap;
      out->has_scratch =
         s->b.info.scratch_size > 0 || linked->b.scratch_size > 0;
      out->has_preamble_scratch = s->b.info.preamble_scratch_size > 0;
      out->max_scratch_size = MAX3(s->b.info.scratch_size, linked->b.scratch_size,
                                   s->b.info.preamble_scratch_size);
      return true;
   }

   const bool indirect = site->kind == HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT;
   uint32_t local_size[3];
   hk_lazy_twin_compute_local_size(site, s, indirect, local_size);
   return hk_patch_agx3_cdm_shader_lazy_twin_site(
      dev, alloc, site, s, root_ptr, root_cpu, site->comp.texture_pointers,
      site->comp.global_size, local_size, indirect,
      site->comp.g15_hal200_launch, out);
}

bool
hk_patch_fs2cs_lazy_twin_site(struct hk_device *dev,
                              struct hk_lazy_twin_patch_alloc *alloc,
                              const struct hk_lazy_twin_site *site,
                              struct hk_api_shader *vs_twin,
                              struct hk_api_shader *fs_twin,
                              struct hk_lazy_twin_staged_patch *out)
{
   struct hk_shader *vs_s =
      vs_twin ? &vs_twin->variants[HK_VS_VARIANT_HW] : NULL;
   struct hk_shader *fs_s = fs_twin ? hk_fs_variant(fs_twin, 1) : NULL;
   if (!vs_s || !fs_s || !vs_s->fs2cs_nir || !fs_s->fs2cs_nir)
      return false;

   struct hk_fs2cs_key twin_key = site->fs2cs.key;
   twin_key.vs_id = vs_s->fs2cs_id;
   twin_key.fs_id = fs_s->fs2cs_id;
   struct hk_shader *s =
      hk_fs2cs_get_or_compile(dev, vs_s, fs_s, &twin_key, NULL);
   struct hk_linked_shader *linked = s ? s->only_linked : NULL;
   if (!s || !linked || !linked->b.bo || !linked->b.bo->va ||
       (twin_key.needs_dst_read && !s->info.agx3_indexed_sampler_valid))
      return false;

   const uint32_t max_spill_B = agx_chip_native_agx3(dev->dev.chip)
                                   ? AGX3_G17P_MAX_COMPUTE_SPILL_B
                                   : (1u << 16);
   if (!hk_g17p_compute_shader_supported(&dev->dev, s, linked, max_spill_B) ||
       ((s->b.info.scratch_size || linked->b.scratch_size) &&
        !hk_compute_launch_takes_scratch(&dev->dev)))
      return false;

   const struct hk_root_descriptor_table *root_cpu =
      (const struct hk_root_descriptor_table *)site->root_cpu;
   uint64_t root_ptr = site->root_gpu;
   const bool need_root_copy =
      vs_s->data_size != 0 || fs_s->data_size != 0 ||
      (uint32_t)hk_shader_root_size(s) > site->root_size;
   if (need_root_copy) {
      if (!site->root_cpu || !site->root_size)
         return false;
      struct hk_root_descriptor_table copy;
      memset(&copy, 0, sizeof(copy));
      const uint32_t copy_size = MIN2(site->root_size, (uint32_t)sizeof(copy));
      memcpy(&copy, site->root_cpu, copy_size);
      if (vs_s->data_size) {
         struct agx_ptr c = hk_lazy_twin_patch_alloc_bytes(
            alloc, vs_s->data_size, HK_MIN_UBO_ALIGNMENT);
         if (!c.cpu)
            return false;
         memcpy(c.cpu, vs_s->data_ptr, vs_s->data_size);
         copy.draw.vs_constant_data_addr = c.gpu;
      }
      if (fs_s->data_size) {
         struct agx_ptr c = hk_lazy_twin_patch_alloc_bytes(
            alloc, fs_s->data_size, HK_MIN_UBO_ALIGNMENT);
         if (!c.cpu)
            return false;
         memcpy(c.cpu, fs_s->data_ptr, fs_s->data_size);
         copy.draw.fs_constant_data_addr = c.gpu;
      }
      const uint32_t upload_size =
         MAX2(copy_size, (uint32_t)hk_shader_root_size(s));
      const uint32_t clamped_size = MIN2(upload_size, (uint32_t)sizeof(copy));
      struct agx_ptr dst = hk_lazy_twin_patch_alloc_bytes(alloc, clamped_size, 64);
      if (!dst.cpu)
         return false;
      copy.root_desc_addr = dst.gpu;
      memcpy(dst.cpu, &copy, clamped_size);
      root_ptr = dst.gpu;
      root_cpu = (const struct hk_root_descriptor_table *)dst.cpu;
   }
   if (!root_ptr)
      return false;

   out->dst = site->record;
   out->cs = site->cs;
   out->offset = 0;
   out->extra_size = 0;
   out->hw_stage = MESA_SHADER_COMPUTE;

   const uint32_t local_size[3] = {
      site->fs2cs.local_size[0],
      site->fs2cs.local_size[1],
      site->fs2cs.local_size[2],
   };
   return hk_patch_agx3_cdm_shader_lazy_twin_site(
      dev, alloc, site, s, root_ptr, root_cpu, 0, site->fs2cs.global_size,
      local_size, false, agx_dev_g15_spill_launch(&dev->dev), out);
}
