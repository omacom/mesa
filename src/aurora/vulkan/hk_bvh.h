/*
 * Copyright © 2021 Google
 * Copyright © 2023 Valve Corporation
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Borealis software-traversal BVH node format.
 *
 * The current builder produces this software format for shader ALU traversal.
 * It cannot be passed to M5's native intersect_ray/continue_ray path. Native
 * M5 uses the Gen1 node layout for BVH version 3 and an SCS query protocol;
 * the complete acceleration-structure envelope still needs integrating.
 * The byte encoders and their regression fixtures live in agx_rt_bvh.h and
 * tests/test-rt-bvh.c. Hardware traversal must use that native format.
 *
 * This software layout is byte-identical to
 * lavapipe's (src/gallium/frontends/lavapipe/lvp_acceleration_structure.h),
 * because the NIR traversal in hk_nir_ray_tracing.c is a port of lavapipe's
 * and keeping the layouts identical keeps that port auditable field by field.
 *
 * A node reference is `byte_offset_from_bvh_base | type` with the type in the
 * low 2 bits, so every node must be at least 4-byte aligned.
 */

#ifndef HK_BVH_H
#define HK_BVH_H

#ifdef VULKAN
/* vk_bvh_helpers.h has already pulled in vk_bvh_defines.h and the GLSL scalar
 * typedefs this header depends on. */
#else
#include "bvh/vk_bvh_defines.h"
#endif

/* Geometry flags, packed into the high bits of geometry_id_and_flags. */
#define HK_GEOMETRY_OPAQUE (1u << 31)

/* Instance flags, packed into the high bits of sbt_offset_and_flags.  The
 * top two are adjacent on purpose: an unsigned compare against
 * HK_INSTANCE_NO_FORCE_NOT_OPAQUE decides opacity in one instruction. */
#define HK_INSTANCE_FORCE_OPAQUE                 (1u << 31)
#define HK_INSTANCE_NO_FORCE_NOT_OPAQUE          (1u << 30)
#define HK_INSTANCE_TRIANGLE_FACING_CULL_DISABLE (1u << 29)
#define HK_INSTANCE_TRIANGLE_FLIP_FACING         (1u << 28)

#define hk_bvh_node_triangle 0
#define hk_bvh_node_internal 1
#define hk_bvh_node_instance 2
#define hk_bvh_node_aabb     3

/* 48 bytes */
struct hk_bvh_triangle_node {
   float coords[3][3];

   uint32_t padding;

   uint32_t primitive_id;
   /* flags in the upper 4 bits */
   uint32_t geometry_id_and_flags;
};

/* 32 bytes */
struct hk_bvh_aabb_node {
   vk_aabb bounds;

   uint32_t primitive_id;
   /* flags in the upper 4 bits */
   uint32_t geometry_id_and_flags;
};

/* 120 bytes */
struct hk_bvh_instance_node {
   uint64_t bvh_ptr;

   /* lower 24 bits are the custom instance index, upper 8 the visibility mask */
   uint32_t custom_instance_and_mask;
   /* lower 24 bits are the sbt offset, upper 8 VkGeometryInstanceFlagsKHR */
   uint32_t sbt_offset_and_flags;

   mat3x4 wto_matrix;
   uint32_t padding;

   uint32_t instance_id;

   /* Object-to-world matrix, transposed from the initial transform. */
   mat3x4 otw_matrix;
};

/* 64 bytes (one cache line; keeps every internal node 64-byte aligned). */
struct hk_bvh_box_node {
   vk_aabb bounds[2];
   uint32_t children[2];
   uint32_t padding[2];
};

/*
 * Every node type is padded/sized to fit cleanly within a 64-byte cache line
 * (aside from 120-byte instance nodes) and allocations align to this granule.
 */
#define HK_BVH_NODE_PREFETCH_SIZE 64

/* 64 bytes so HK_BVH_ROOT_NODE_OFFSET and all following box nodes are 64-byte
 * aligned relative to the 256-byte-aligned AS buffer base. */
struct hk_bvh_header {
   vk_aabb bounds;

   uint32_t compacted_size;
   uint32_t serialization_size;
   uint32_t instance_count;
   uint32_t leaf_nodes_offset;
   /* Byte offset of the bottom-up refit parent table inside the AS, or 0 when
    * built without ALLOW_UPDATE_BIT_KHR. */
   uint32_t parent_table_offset;
   uint32_t internal_node_count;
   uint32_t padding[4];
};

/* The root node is the first node after the header. */
#define HK_BVH_ROOT_NODE_OFFSET (sizeof(struct hk_bvh_header))
#define HK_BVH_ROOT_NODE        (HK_BVH_ROOT_NODE_OFFSET | hk_bvh_node_internal)
#define HK_BVH_INVALID_NODE     0xFFFFFFFF

/*
 * Traversal stack depth.  At 72 entries (288 bytes > AGX_SCRATCH_ARRAY_THRESHOLD_B),
 * nir_lower_vars_to_scratch() places the stack in L1-cached per-thread scratch
 * memory (one indexed load/store per push or pop) rather than keeping 53 live
 * GPRs behind 53-way binary select trees in the traversal loop.  This matches
 * the native AGX3C software-fallback traversal stack sizing and also deepens
 * the stack for unbalanced PLOC/H-PLOC trees.
 */
#define HK_MAX_TLAS_DEPTH 24
#define HK_MAX_BLAS_DEPTH 48

/*
 * TODO: PLOC builds can exceed HK_MAX_TLAS_DEPTH + HK_MAX_BLAS_DEPTH because
 * the GPU encoder does not yet flatten over-deep subtrees (hk_build_push_stack()
 * drops deferred subtrees instead of overflowing). Output indices are already
 * in topological parent-before-child order, so a linear depth pass plus
 * subtree rebalancing in the encoder would close this.
 */

#endif /* HK_BVH_H */
