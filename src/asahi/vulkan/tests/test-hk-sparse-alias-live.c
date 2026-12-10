/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for exact sparse-buffer and disjoint fd-import VA-alias tracking
 * (hk_sparse_alias.{h,c}) and single-VA binding-only sparse address routing.
 */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_sparse_alias.h"
#include "../hk_queue.c"

static bool g_fail_next_bind;
static unsigned g_bind_calls;

static int
stub_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
             unsigned count)
{
   (void)dev;
   (void)ops;
   (void)count;
   g_bind_calls++;
   if (g_fail_next_bind) {
      g_fail_next_bind = false;
      errno = ENOMEM;
      return -1;
   }
   return 0;
}

__typeof__(__vk_errorf) __wrap___vk_errorf;
VkResult
__wrap___vk_errorf(const void *object, VkResult result, const char *file,
                   int line, const char *format, ...)
{
   (void)object;
   (void)file;
   (void)line;
   (void)format;
   return result;
}

static struct hk_device *
make_test_device(struct agx_bo *fill, struct agx_bo *zero)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(dev != NULL);
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->dev.chip = AGX_CHIP_G17P;
   dev->dev.params.features = DRM_ASAHI_FEATURE_SOFT_FAULTS;
   dev->dev.sparse_ro_offset = UINT64_C(1) << 39;
   dev->sparse_fill = fill;
   dev->dev.zero_bo = zero;
   dev->dev.ops.bo_bind = stub_bo_bind;
   dev->host_alias.dynamic = true;
   dev->host_alias.flush_word = 0x6000157cu;
   simple_mtx_init(&dev->host_alias.lock, mtx_plain);
   simple_mtx_init(&dev->host_alias.cmd_lock, mtx_plain);
   list_inithead(&dev->host_alias.cmd_buffers);
   u_rwlock_init(&dev->host_alias.patch_lock);
   hk_sparse_alias_init(&dev->sparse_alias);
   return dev;
}

static void
destroy_test_device(struct hk_device *dev)
{
   hk_sparse_alias_fini(&dev->sparse_alias);
   u_rwlock_destroy(&dev->host_alias.patch_lock);
   simple_mtx_destroy(&dev->host_alias.cmd_lock);
   simple_mtx_destroy(&dev->host_alias.lock);
   free(dev);
}

static void
register_patch_cmd(struct hk_device *dev, struct hk_cmd_buffer *cmd,
                   uint32_t *barrier_word)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.device = &dev->vk;
   cmd->alias_sites = UTIL_DYNARRAY_INIT;
   *barrier_word = 0x60000160u;
   struct hk_alias_site site = {
      .word = barrier_word,
      .value = dev->host_alias.flush_word,
   };
   util_dynarray_append(&cmd->alias_sites, site);
   simple_mtx_lock(&dev->host_alias.cmd_lock);
   list_addtail(&cmd->alias_link, &dev->host_alias.cmd_buffers);
   cmd->alias_registered = 1;
   simple_mtx_unlock(&dev->host_alias.cmd_lock);
}

static void
cleanup_patch_cmd(struct hk_device *dev, struct hk_cmd_buffer *cmd)
{
   simple_mtx_lock(&dev->host_alias.cmd_lock);
   if (cmd->alias_registered) {
      list_del(&cmd->alias_link);
      cmd->alias_registered = 0;
   }
   simple_mtx_unlock(&dev->host_alias.cmd_lock);
   util_dynarray_fini(&cmd->alias_sites);
}

static void
test_single_va_routing_and_canonical_sparse(void)
{
   struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
   struct hk_device *dev = make_test_device(&fill, &zero);

   struct agx_va va0 = {.addr = UINT64_C(0x4000000000), .size_B = 16 * AIL_PAGESIZE};
   struct hk_buffer buf = {0};
   buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf.vk.base.device = &dev->vk;
   buf.vk.size = va0.size_B;
   buf.vk.device_address = va0.addr;
   buf.vk.create_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
   buf.va = &va0;
   buf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   /* 1. Single-VA binding-only buffer routes RO reads to primary VA (no +sparse_ro_offset). */
   assert(hk_buffer_single_va_sparse(dev, &buf));
   assert(hk_buffer_address_ro(&buf, 4096) == va0.addr + 4096);
   assert(hk_buffer_address_rw(&buf, 4096) == va0.addr + 4096);

   /* Residency buffer still routes RO reads to +sparse_ro_offset. */
   struct hk_buffer res_buf = buf;
   res_buf.vk.create_flags |= VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
   assert(!hk_buffer_single_va_sparse(dev, &res_buf));
   assert(hk_buffer_address_ro(&res_buf, 0) ==
          va0.addr + dev->dev.sparse_ro_offset);

   /* 2. Canonical 1:1 binds across two BOs keep alias_live == 0. */
   struct agx_bo bo0 = {.handle = 10, .uapi_handle = 10, .size = 8 * AIL_PAGESIZE};
   struct agx_bo bo1 = {.handle = 11, .uapi_handle = 11, .size = 8 * AIL_PAGESIZE};
   struct hk_device_memory mem0 = {.bo = &bo0};
   struct hk_device_memory mem1 = {.bo = &bo1};
   mem0.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem1.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   VkSparseMemoryBind binds[2] = {
      {.resourceOffset = 0,
       .size = 4 * AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&mem0),
       .memoryOffset = 0},
      {.resourceOffset = 4 * AIL_PAGESIZE,
       .size = 4 * AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&mem1),
       .memoryOffset = 0},
   };
   VkSparseBufferMemoryBindInfo info = {
      .buffer = hk_buffer_to_handle(&buf),
      .bindCount = 2,
      .pBinds = binds,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);
   assert(!hk_cdm_alias_scope(dev));

   /* 3. Double-mapping page 2 of bo0 at a second VA escalates 0 -> 1 and patches
    *    live executable command buffers in place! */
   struct hk_cmd_buffer cmd;
   uint32_t barrier_word = 0;
   register_patch_cmd(dev, &cmd, &barrier_word);

   VkSparseMemoryBind alias_bind = {
      .resourceOffset = 8 * AIL_PAGESIZE,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem0),
      .memoryOffset = 2 * AIL_PAGESIZE,
   };
   info.bindCount = 1;
   info.pBinds = &alias_bind;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(p_atomic_read(&dev->va_alias_resources) == 1);
   assert(hk_cdm_alias_scope(dev));
   assert(barrier_word == dev->host_alias.flush_word);
   cleanup_patch_cmd(dev, &cmd);

   /* 4. Unbinding the duplicate VA drops alias_live cleanly back to 0. */
   alias_bind.memory = VK_NULL_HANDLE;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);
   assert(!hk_cdm_alias_scope(dev));

   /* 4b. Remapping the sole bound page of a BO to a different page of the SAME
    *     BO must preserve its entry cleanly without freeing/corrupting it. */
   struct agx_bo bo_solo = {.handle = 12, .uapi_handle = 12, .size = 4 * AIL_PAGESIZE};
   struct hk_device_memory mem_solo = {.bo = &bo_solo};
   mem_solo.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   VkSparseMemoryBind solo_bind = {
      .resourceOffset = 12 * AIL_PAGESIZE,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem_solo),
      .memoryOffset = 0,
   };
   info.bindCount = 1;
   info.pBinds = &solo_bind;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   solo_bind.memoryOffset = AIL_PAGESIZE;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   solo_bind.memory = VK_NULL_HANDLE;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);
   info.pBinds = &alias_bind;

   /* 5. Rebinding VA 8 to bo0 page 2, then destroying buffer drops alias_live to 0. */
   alias_bind.memory = hk_device_memory_to_handle(&mem0);
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 1);
   hk_sparse_va_table_fini(dev, &buf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);

   destroy_test_device(dev);
}

static void
test_sparse_direct_mix_and_fd_disjoint_escalation(void)
{
   struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
   struct hk_device *dev = make_test_device(&fill, &zero);

   struct agx_va va0 = {.addr = UINT64_C(0x4100000000), .size_B = 8 * AIL_PAGESIZE};
   struct hk_buffer buf = {0};
   buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf.vk.base.device = &dev->vk;
   buf.vk.size = va0.size_B;
   buf.vk.device_address = va0.addr;
   buf.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
   buf.va = &va0;
   buf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   /* Distinct single-imported dma-buf BOs stay at alias_live == 0. */
   struct agx_bo bo_a = {.handle = 20, .uapi_handle = 20, .size = 4 * AIL_PAGESIZE};
   struct agx_bo bo_b = {.handle = 21, .uapi_handle = 21, .size = 4 * AIL_PAGESIZE};
   struct hk_device_memory mem_a = {.bo = &bo_a, .fd_alias_tracked = true, .is_fd_import = true};
   struct hk_device_memory mem_b = {.bo = &bo_b, .fd_alias_tracked = true, .is_fd_import = true};
   mem_a.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem_b.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   hk_sparse_alias_fd_import_add(dev, &mem_a);
   hk_sparse_alias_fd_import_add(dev, &mem_b);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* Canonical sparse bind of mem_a stays at alias_live == 0. */
   VkSparseMemoryBind bind_a = {
      .resourceOffset = 0,
      .size = 4 * AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem_a),
      .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo info = {
      .buffer = hk_buffer_to_handle(&buf),
      .bindCount = 1,
      .pBinds = &bind_a,
   };
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* Mixing a direct (non-sparse) bind on mem_a escalates 0 -> 1 immediately. */
   hk_sparse_alias_note_direct_bind(dev, &mem_a);
   assert(p_atomic_read(&dev->alias_live) == 1);

   /* Unbinding the sparse tiles resolves the sparse+direct mix back to 0. */
   bind_a.memory = VK_NULL_HANDLE;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_SUCCESS);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* Duplicate GEM handle import (same bo_key = 20) escalates HK_ALIAS_CAUSE_FD. */
   struct hk_device_memory mem_a_dup = {
      .bo = &bo_a, .fd_alias_tracked = true, .is_fd_import = true};
   hk_sparse_alias_fd_import_add(dev, &mem_a_dup);
   assert(p_atomic_read(&dev->alias_live) == 1);
   hk_sparse_alias_fd_import_remove(dev, &mem_a_dup);
   assert(p_atomic_read(&dev->alias_live) == 0);

   /* Active host-pointer import coexisting with fd imports escalates HK_ALIAS_CAUSE_FD. */
   bool fd_first = hk_sparse_alias_set_host_imports_active(dev, true);
   assert(fd_first);
   assert(p_atomic_read(&dev->alias_live) == 1);
   (void)hk_sparse_alias_set_host_imports_active(dev, false);
   assert(p_atomic_read(&dev->alias_live) == 0);

   hk_sparse_va_table_fini(dev, &buf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   hk_sparse_alias_fd_import_remove(dev, &mem_b);
   hk_sparse_alias_fd_import_remove(dev, &mem_a);
   assert(p_atomic_read(&dev->alias_live) == 0);
   assert(p_atomic_read(&dev->va_alias_resources) == 0);

   destroy_test_device(dev);
}

static void
test_failed_vm_bind_fails_safe(void)
{
   struct agx_bo fill = {.uapi_handle = 2}, zero = {.uapi_handle = 3};
   struct hk_device *dev = make_test_device(&fill, &zero);

   struct agx_va va0 = {.addr = UINT64_C(0x4200000000), .size_B = 4 * AIL_PAGESIZE};
   struct hk_buffer buf = {0};
   buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf.vk.base.device = &dev->vk;
   buf.vk.size = va0.size_B;
   buf.vk.device_address = va0.addr;
   buf.vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
   buf.va = &va0;
   buf.sparse_alias_tracked = true;
   p_atomic_inc(&dev->sparse_alias.active_objects);

   struct agx_bo bo0 = {.handle = 30, .uapi_handle = 30, .size = 4 * AIL_PAGESIZE};
   struct hk_device_memory mem0 = {.bo = &bo0};
   mem0.vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;

   VkSparseMemoryBind bind0 = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem0),
      .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo info = {
      .buffer = hk_buffer_to_handle(&buf),
      .bindCount = 1,
      .pBinds = &bind0,
   };
   g_fail_next_bind = true;
   assert(hk_sparse_buffer_bind_memory(dev, &info) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(p_atomic_read(&dev->alias_live) == 1);
   assert(hk_cdm_alias_scope(dev));

   hk_sparse_va_table_fini(dev, &buf.sparse_va_table);
   p_atomic_dec(&dev->sparse_alias.active_objects);
   destroy_test_device(dev);
}

int
main(void)
{
   test_single_va_routing_and_canonical_sparse();
   test_sparse_direct_mix_and_fd_disjoint_escalation();
   test_failed_vm_bind_fails_safe();
   puts("PASS: hk_sparse_alias_live exact sparse & disjoint fd-import alias tracking");
   return 0;
}
