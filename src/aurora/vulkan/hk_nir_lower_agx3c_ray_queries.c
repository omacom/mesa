/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * VK_KHR_ray_query on the native M5 acceleration-structure format, traversed
 * in software: every rq_* intrinsic lowers to ALU and read-only global loads
 * of the image the M5 builder writes (bvh/agx3_m5_legacy_*.comp). It needs no
 * ray-tracing unit, uniform, command field or scratch memory of its own, so
 * it works in every shader stage.
 *
 * Image layout read here (offsets relative to the 1 KiB-aligned image start,
 * which is the acceleration structure's device address rounded up to 1 KiB):
 *
 *  - slot 0 (bytes 0..63): the root node; slots 1 and 2: the header, with
 *    the readiness word at 0xa0 (zero for an empty structure).
 *  - Every node is eight 64-bit words. The low 16 bits of the words hold the
 *    node header: word 0 bits 0..7 the node kind (bits 1..3 the quantized-
 *    triangle block capacity of a triangle leaf), bits 8..15 the X exponent;
 *    words 1..3 the upper 16 bits of the binary32 base point; word 4 the Y
 *    and Z exponents; words 5 and 6 the first child slot; word 7 the child
 *    count. Word t also holds child t's box, 7 bits per bound, which
 *    dequantizes to base + q * 2^(exponent - 127) and contains the child.
 *  - An inner node's children are nodes in consecutive slots. A triangle
 *    leaf's children are its quantized blocks, then one 64-byte record per
 *    triangle pair; a bounding-box leaf's are 48-byte records packed from the
 *    first child slot; an instance leaf's are 128-byte instance records.
 *
 * Traversal keeps, per query, a stack of (first child slot, mask of children
 * still to visit) per node level, with a flag for instance records, plus the
 * records of one leaf still to test. Both make rayQueryProceedEXT resumable
 * at any candidate. Child boxes are tested conservatively, triangles with the
 * watertight test of hk_nir_ray_tracing.c (shared edges and vertices are hit
 * once).
 */

#include "hk_nir_ray_tracing.h"

#include <float.h>
#include <math.h>

#include "aurora/compiler/agx_nir.h"
#include "hk_agx3c_rt.h"
#include "hk_nir_agx3c_rt_packet.h"
#include "compiler/spirv/spirv.h"
#include "nir_builder.h"
#include "nir_control_flow.h"
#include "util/bitset.h"
#include "util/format/u_formats.h"
#include "util/hash_table.h"

/* Image header (bvh/agx3_m5_legacy_envelope.comp). */
#define M5_AS_BOUNDS_B 0x50u
#define M5_AS_READY_B  0xa0u
#define M5_AS_ID_B     0xb0u
#define M5_ROOT_SLOT  0u
#define M5_SLOT_B     64u

/* Node kinds, word 0 bits 0..7 (bvh/agx3_m5_legacy_leaf.comp). A triangle
 * leaf is the inner code with its block capacity in bits 1..3. */
#define M5_NODE_INNER     0xa0u
#define M5_NODE_INSTANCES 0xe1u
#define M5_NODE_AABBS     0x81u
#define M5_NODE_CAPACITY_SHIFT 1u
#define M5_NODE_CAPACITY_MASK  0x7u

/* Child box quantization: lower X, Y, Z then upper X, Y, Z. */
static const unsigned m5_box_shift[6] = {57, 50, 43, 36, 29, 22};

/* Triangle pair record, 64 bytes: marker (opacity type), X, Y and Z of four
 * vertices, geometry index, primitive words of triangles A = (v0, v1, v2)
 * and B = (v2, v1, v3). A record that holds one triangle repeats word A. */
#define M5_TRI_MARKER_OPAQUE 0x8u
#define M5_TRI_GEOMETRY_MASK 0xffffffu
#define M5_PRIM_INDEX_MASK   0x3fffffffu
#define M5_PRIM_ROTATION_SHIFT 30u

/* Bounding-box record, 48 bytes: marker, min at +4, max at +16, geometry
 * index with the opaque flag in bit 31 at +28, primitive index at +32. */
#define M5_AABB_RECORD_B      48u
#define M5_AABB_GEOMETRY_MASK 0x3fffffffu
#define M5_AABB_OPAQUE        (1u << 31)

/* Instance record, 128 bytes (two slots). */
#define M5_INST_RECORD_SLOTS 2u
#define M5_INST_FLAGS_B      8u   /* VkGeometryInstanceFlagsKHR */
#define M5_INST_MASK_B       12u
#define M5_INST_WTO_B        16u  /* 4 columns of 3 binary32 */
#define M5_INST_BLAS_B       88u
#define M5_INST_CUSTOM_B     96u
#define M5_INST_INDEX_B      100u
#define M5_INST_TRANSFORM_B  104u /* signed offset to the transform entry */
/* Transform entry: object-to-world (4 columns of 3), then the SBT record
 * offset and flags word. */
#define M5_XFORM_SBT_B 48u

#define M5_INST_FACING_CULL_DISABLE (1u << 0)
#define M5_INST_FLIP_FACING         (1u << 1)
#define M5_INST_FORCE_OPAQUE        (1u << 2)
#define M5_INST_FORCE_NO_OPAQUE     (1u << 3)

/* Traversal stack: one entry per node level of a TLAS and its BLAS. The M5
 * planner collapses three binary levels into one node, so 48 levels cover a
 * binary tree depth of over 130. Each entry is the first child slot (low 32
 * bits) and the children left to visit (bits 32..39), with bit 40 set for
 * instance records. At 384 bytes the array lives in scratch memory
 * (AGX_SCRATCH_ARRAY_THRESHOLD_B), one access per push or pop, rather than
 * in registers behind select trees. */
#define M5_STACK_ENTRIES 48u
#define M5_SHORT_STACK_ENTRIES 8u
#define M5_ENTRY_INSTANCES (1u << 8)
#define M5_NONE            0xffffffffu

/* Relative widening of a box's ray interval, covering the rounding of the
 * slab computation. */
#define M5_BOX_EPSILON (1.0f / (1 << 20))

enum m5_hit_kind {
   M5_HIT_NONE,
   M5_HIT_TRIANGLE,
   M5_HIT_AABB,
};

enum m5_hw_state {
   M5_HW_LAUNCH = 0,
   M5_HW_DRAIN = 1,
   M5_HW_SW = 2,
};

#define M5_HW_META_IDX_MASK  0xffu
#define M5_HW_META_CNT_SHIFT 8u
#define M5_HW_META_SUSPENDED (1u << 16)
#define M5_HW_META_DIR_SUB   (1u << 17)
#define M5_HW_META_DIR_ZERO  (1u << 18)

typedef struct {
   nir_variable *variable;
   unsigned array_length;
} rq_variable;

static rq_variable *
rq_variable_create(void *ctx, nir_shader *shader, unsigned array_length,
                   const struct glsl_type *type, const char *base,
                   const char *name)
{
   rq_variable *result = ralloc(ctx, rq_variable);
   result->array_length = array_length;

   const struct glsl_type *variable_type = type;
   if (array_length != 1)
      variable_type = glsl_array_type(type, array_length, 0);

   result->variable = nir_variable_create(shader, nir_var_shader_temp,
                                          variable_type,
                                          ralloc_asprintf(ctx, "%s%s", base, name));
   return result;
}

static nir_deref_instr *
rq_deref(nir_builder *b, nir_def *index, rq_variable *var)
{
   nir_deref_instr *deref = nir_build_deref_var(b, var->variable);
   if (var->array_length != 1)
      deref = nir_build_deref_array(b, deref, index);
   return deref;
}

static nir_def *
rq_load(nir_builder *b, nir_def *index, rq_variable *var)
{
   return nir_load_deref(b, rq_deref(b, index, var));
}

static void
rq_store(nir_builder *b, nir_def *index, rq_variable *var, nir_def *value)
{
   nir_store_deref(b, rq_deref(b, index, var), value,
                   nir_component_mask(value->num_components));
}

struct m5_hit_vars {
   rq_variable *kind;
   rq_variable *t;
   rq_variable *primitive;
   rq_variable *geometry;
   rq_variable *barycentrics;
   rq_variable *frontface;
   rq_variable *opaque;
   rq_variable *instance;
   rq_variable *leaf_tag;
};

struct m5_rq_site {
   bool needs_candidates;
   bool needs_aabb;
   bool committed_c0_full;
   bool committed_c0_t;
   bool committed_c1;
   bool flags_analyzed;
   struct hk_m5_rt_flag_bits flag_bits;
   bool no_nonopaque_triangles;
   bool visibility_only;
};

struct m5_rq_vars {
   rq_variable *root;
   rq_variable *flags;
   rq_variable *cull_mask;
   rq_variable *origin;
   rq_variable *tmin;
   rq_variable *direction;
   rq_variable *active;

   struct m5_hit_vars closest;
   struct m5_hit_vars candidate;

   /* Traversal position. */
   rq_variable *base;
   rq_variable *trav_origin;
   rq_variable *trav_direction;
   rq_variable *instance;
   rq_variable *instance_flags;
   rq_variable *pending;
   rq_variable *sp;
   rq_variable *blas_sp;
   rq_variable *leaf_mask;
   rq_variable *leaf_records;
   rq_variable *leaf_aabbs;
   rq_variable *stack;
   rq_variable *sw_started;

   /* Circular register short-stack + 3-bit/level restart trail (48 levels)
    * used on G18G graphics stages so ray queries require zero TPS scratch. */
   bool short_stack;
   rq_variable *stack_lo;
   rq_variable *trail_lo;
   rq_variable *trail_mid;
   rq_variable *trail_hi;

   /* Static per-query usage flags derived before lowering. */
   struct m5_rq_site site;
   bool needs_sw;
   bool eager_launch;
   bool cand_in_scs;

   /* Hardware intersector state (non-NULL only when hw != NULL).
    * hw_meta packs: [7:0] cand_idx, [15:8] cand_count, [16] suspended,
    * [17] dir_sub, [18] dir_zero. */
   unsigned qid;
   nir_variable *hw_owner;
   rq_variable *hw_state;
   rq_variable *hw_meta;
};

static void
init_hit_vars(void *ctx, nir_shader *shader, unsigned n, const char *base,
              struct m5_hit_vars *hit)
{
   hit->kind = rq_variable_create(ctx, shader, n, glsl_uint_type(), base, "_kind");
   hit->t = rq_variable_create(ctx, shader, n, glsl_float_type(), base, "_t");
   hit->primitive =
      rq_variable_create(ctx, shader, n, glsl_uint_type(), base, "_primitive");
   hit->geometry =
      rq_variable_create(ctx, shader, n, glsl_uint_type(), base, "_geometry");
   hit->barycentrics = rq_variable_create(
      ctx, shader, n, glsl_vector_type(GLSL_TYPE_FLOAT, 2), base, "_barycentrics");
   hit->frontface =
      rq_variable_create(ctx, shader, n, glsl_bool_type(), base, "_frontface");
   hit->opaque = rq_variable_create(ctx, shader, n, glsl_bool_type(), base, "_opaque");
   hit->instance =
      rq_variable_create(ctx, shader, n, glsl_uint64_t_type(), base, "_instance");
   hit->leaf_tag =
      rq_variable_create(ctx, shader, n, glsl_uint64_t_type(), base, "_leaf_tag");
}

static struct m5_rq_vars *
create_rq_vars(void *ctx, nir_shader *shader, nir_variable *query, bool use_hw,
               const struct m5_rq_site *site, bool needs_sw, bool eager_launch,
               bool cand_in_scs, bool shared_sw, bool short_stack)
{
   struct m5_rq_vars *vars = rzalloc(ctx, struct m5_rq_vars);
   unsigned n = glsl_type_is_array(query->type) ? glsl_get_length(query->type) : 1;
   unsigned sw_n = shared_sw ? 1u : n;
   const char *name = query->name ? query->name : "rq";
   const struct glsl_type *vec3 = glsl_vector_type(GLSL_TYPE_FLOAT, 3);
   const struct glsl_type *u32 = glsl_uint_type();
   const struct glsl_type *u64 = glsl_uint64_t_type();

   vars->site = *site;
   vars->needs_sw = needs_sw;
   vars->eager_launch = eager_launch;
   vars->cand_in_scs = cand_in_scs;
   bool needs_candidates = site->needs_candidates && !cand_in_scs;

   vars->root = rq_variable_create(ctx, shader, n, u64, name, "_root");
   vars->flags = rq_variable_create(ctx, shader, n, u32, name, "_flags");
   vars->cull_mask = rq_variable_create(ctx, shader, n, u32, name, "_cull_mask");
   vars->origin = rq_variable_create(ctx, shader, n, vec3, name, "_origin");
   vars->tmin = rq_variable_create(ctx, shader, n, glsl_float_type(), name, "_tmin");
   vars->direction = rq_variable_create(ctx, shader, n, vec3, name, "_direction");
   vars->active = rq_variable_create(ctx, shader, n, glsl_bool_type(), name, "_active");

   init_hit_vars(ctx, shader, n, ralloc_asprintf(ctx, "%s_closest", name),
                 &vars->closest);
   if (needs_candidates || needs_sw) {
      init_hit_vars(ctx, shader, sw_n, ralloc_asprintf(ctx, "%s_candidate", name),
                    &vars->candidate);
   }

   if (needs_sw) {
      if (shared_sw) {
         vars->sw_started =
            rq_variable_create(ctx, shader, n, glsl_bool_type(), name, "_sw_started");
      }
      vars->base = rq_variable_create(ctx, shader, sw_n, u64, name, "_base");
      vars->trav_origin = rq_variable_create(ctx, shader, sw_n, vec3, name, "_trav_origin");
      vars->trav_direction =
         rq_variable_create(ctx, shader, sw_n, vec3, name, "_trav_direction");
      vars->instance = rq_variable_create(ctx, shader, sw_n, u64, name, "_instance");
      vars->instance_flags =
         rq_variable_create(ctx, shader, sw_n, u32, name, "_instance_flags");
      vars->pending = rq_variable_create(ctx, shader, sw_n, u32, name, "_pending");
      vars->sp = rq_variable_create(ctx, shader, sw_n, u32, name, "_sp");
      vars->blas_sp = rq_variable_create(ctx, shader, sw_n, u32, name, "_blas_sp");
      vars->leaf_mask = rq_variable_create(ctx, shader, sw_n, u32, name, "_leaf_mask");
      vars->leaf_records = rq_variable_create(ctx, shader, sw_n, u64, name, "_leaf_records");
      vars->leaf_aabbs =
         rq_variable_create(ctx, shader, sw_n, glsl_bool_type(), name, "_leaf_aabbs");
      vars->short_stack = short_stack;
      vars->stack = rq_variable_create(
         ctx, shader, sw_n,
         glsl_array_type(u64,
                         short_stack ? M5_SHORT_STACK_ENTRIES : M5_STACK_ENTRIES,
                         0),
         name, "_stack");
      if (short_stack) {
         vars->stack_lo = rq_variable_create(ctx, shader, sw_n, u32, name, "_stack_lo");
         vars->trail_lo = rq_variable_create(ctx, shader, sw_n, u64, name, "_trail_lo");
         vars->trail_mid = rq_variable_create(ctx, shader, sw_n, u64, name, "_trail_mid");
         vars->trail_hi = rq_variable_create(ctx, shader, sw_n, u32, name, "_trail_hi");
      }
   }
   if (use_hw) {
      if (!eager_launch)
         vars->hw_state = rq_variable_create(ctx, shader, n, u32, name, "_hw_state");
      vars->hw_meta = rq_variable_create(ctx, shader, n, u32, name, "_hw_meta");
   }
   return vars;
}

/* Acceleration-structure memory does not change while a shader runs. */
static nir_def *
m5_load(nir_builder *b, nir_def *addr, unsigned offset, unsigned components,
        unsigned align)
{
   return nir_load_global(b, components, 32, nir_iadd_imm(b, addr, offset),
                          .align_mul = align,
                          .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
}

/* A load from an instance record, or zero when there is none (a committed
 * intersection of kind none has no instance; reading it must not fault). */
static nir_def *
m5_load_instance(nir_builder *b, nir_def *instance, unsigned offset,
                 unsigned components)
{
   nir_def *zero = nir_imm_zero(b, components, 32);
   nir_def *value;
   nir_push_if(b, nir_ine_imm(b, instance, 0));
   {
      value = m5_load(b, instance, offset, components, 4);
   }
   nir_pop_if(b, NULL);
   return nir_if_phi(b, value, zero);
}

/* Load from the instance's 64-byte transform entry (relative signed byte offset
 * stored at M5_INST_TRANSFORM_B), returning zero when instance == 0. */
static nir_def *
m5_load_transform_entry(nir_builder *b, nir_def *instance, unsigned offset,
                        unsigned components, unsigned align)
{
   nir_def *zero = nir_imm_zero(b, components, 32);
   nir_def *value;
   nir_push_if(b, nir_ine_imm(b, instance, 0));
   {
      nir_def *rel = m5_load(b, instance, M5_INST_TRANSFORM_B, 2, 8);
      nir_def *entry = nir_iadd(b, instance, nir_pack_64_2x32(b, rel));
      value = m5_load(b, entry, offset, components, align);
   }
   nir_pop_if(b, NULL);
   return nir_if_phi(b, value, zero);
}

/* Column c of the instance's world-to-object matrix. */
static nir_def *
m5_wto_column(nir_builder *b, nir_def *instance, unsigned c)
{
   return m5_load_instance(b, instance, M5_INST_WTO_B + 12 * c, 3);
}

static nir_def *
m5_transform(nir_builder *b, nir_def *cols[4], nir_def *v, bool translate)
{
   nir_def *r = translate ? cols[3] : nir_imm_vec3(b, 0, 0, 0);
   for (unsigned c = 0; c < 3; ++c)
      r = nir_fadd(b, r, nir_fmul(b, cols[c], nir_channel(b, v, c)));
   return r;
}

/* Transform v by the instance's world-to-object 4x3 matrix (16-byte aligned at
 * M5_INST_WTO_B), using a single null-instance guard and 16-byte vector loads
 * (omitting column 3 when translate is false). */
static nir_def *
m5_transform_by_wto(nir_builder *b, nir_def *instance, nir_def *v, bool translate)
{
   nir_def *zero = nir_imm_zero(b, 3, 32);
   nir_def *res;
   nir_push_if(b, nir_ine_imm(b, instance, 0));
   {
      nir_def *w0 = m5_load(b, instance, M5_INST_WTO_B + 0, 4, 16);
      nir_def *w1 = m5_load(b, instance, M5_INST_WTO_B + 16, 4, 16);
      nir_def *cols[4];
      cols[0] = nir_vec3(b, nir_channel(b, w0, 0), nir_channel(b, w0, 1),
                         nir_channel(b, w0, 2));
      cols[1] = nir_vec3(b, nir_channel(b, w0, 3), nir_channel(b, w1, 0),
                         nir_channel(b, w1, 1));
      if (translate) {
         nir_def *w2 = m5_load(b, instance, M5_INST_WTO_B + 32, 4, 16);
         cols[2] = nir_vec3(b, nir_channel(b, w1, 2), nir_channel(b, w1, 3),
                            nir_channel(b, w2, 0));
         cols[3] = nir_vec3(b, nir_channel(b, w2, 1), nir_channel(b, w2, 2),
                            nir_channel(b, w2, 3));
      } else {
         nir_def *w8 = m5_load(b, instance, M5_INST_WTO_B + 32, 1, 16);
         cols[2] = nir_vec3(b, nir_channel(b, w1, 2), nir_channel(b, w1, 3), w8);
         cols[3] = NULL;
      }
      res = m5_transform(b, cols, v, translate);
   }
   nir_pop_if(b, NULL);
   return nir_if_phi(b, res, zero);
}

/* 1/d per component, with zero components mapped to a finite value of the
 * same sign so a slab test never multiplies zero by infinity. The infinite
 * reciprocal is found by its exponent bits: float comparisons with infinity
 * do not survive optimization that assumes finite values. */
static nir_def *
m5_inv_dir(nir_builder *b, nir_def *dir)
{
   nir_def *inv = nir_frcp(b, dir);
   nir_def *big = nir_ior_imm(b, nir_iand_imm(b, dir, 0x80000000u), 0x7f7fffffu);
   nir_def *inf = nir_ieq_imm(b, nir_iand_imm(b, inv, 0x7f800000u), 0x7f800000u);
   return nir_bcsel(b, inf, big, inv);
}

struct m5_ray_flags {
   nir_def *force_opaque;
   nir_def *force_no_opaque;
   nir_def *terminate_on_first_hit;
   nir_def *cull_back;
   nir_def *cull_front;
   nir_def *cull_opaque;
   nir_def *cull_no_opaque;
   nir_def *skip_triangles;
   nir_def *skip_aabbs;
};

static struct m5_ray_flags
m5_ray_flags(nir_builder *b, nir_def *flags)
{
   return (struct m5_ray_flags){
      .force_opaque = nir_test_mask(b, flags, SpvRayFlagsOpaqueKHRMask),
      .force_no_opaque = nir_test_mask(b, flags, SpvRayFlagsNoOpaqueKHRMask),
      .terminate_on_first_hit =
         nir_test_mask(b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask),
      .cull_back = nir_test_mask(b, flags, SpvRayFlagsCullBackFacingTrianglesKHRMask),
      .cull_front =
         nir_test_mask(b, flags, SpvRayFlagsCullFrontFacingTrianglesKHRMask),
      .cull_opaque = nir_test_mask(b, flags, SpvRayFlagsCullOpaqueKHRMask),
      .cull_no_opaque = nir_test_mask(b, flags, SpvRayFlagsCullNoOpaqueKHRMask),
      .skip_triangles = nir_test_mask(b, flags, SpvRayFlagsSkipTrianglesKHRMask),
      .skip_aabbs = nir_test_mask(b, flags, SpvRayFlagsSkipAABBsKHRMask),
   };
}

/* Effective opacity: ray flags, then instance flags, then the geometry. */
static nir_def *
m5_effective_opaque(nir_builder *b, const struct m5_ray_flags *rf,
                    nir_def *instance_flags, nir_def *geometry_opaque)
{
   nir_def *opaque = geometry_opaque;
   opaque = nir_bcsel(b, nir_test_mask(b, instance_flags, M5_INST_FORCE_NO_OPAQUE),
                      nir_imm_false(b), opaque);
   opaque = nir_bcsel(b, nir_test_mask(b, instance_flags, M5_INST_FORCE_OPAQUE),
                      nir_imm_true(b), opaque);
   opaque = nir_bcsel(b, rf->force_no_opaque, nir_imm_false(b), opaque);
   opaque = nir_bcsel(b, rf->force_opaque, nir_imm_true(b), opaque);
   return opaque;
}

/* Whether the ray interval [tmin, tmax] meets the box, inclusively and
 * widened by M5_BOX_EPSILON. */
static nir_def *
m5_box_hit(nir_builder *b, nir_def *lo, nir_def *hi, nir_def *origin,
           nir_def *inv_dir, nir_def *tmin, nir_def *tmax)
{
   nir_def *t0 = nir_fmul(b, nir_fsub(b, lo, origin), inv_dir);
   nir_def *t1 = nir_fmul(b, nir_fsub(b, hi, origin), inv_dir);
   nir_def *tn3 = nir_fmin(b, t0, t1);
   nir_def *tf3 = nir_fmax(b, t0, t1);
   /* An axis the ray does not move along (m5_inv_dir() gave it +-FLT_MAX)
    * admits every t when the origin is in the closed slab and none
    * otherwise. The products above would give t = 0 for an origin on a
    * face and lose a ray that runs along it. */
   nir_def *still = nir_ieq_imm(b, nir_iand_imm(b, inv_dir, 0x7fffffffu), 0x7f7fffffu);
   nir_def *in_slab = nir_iand(b, nir_fge(b, origin, lo), nir_fge(b, hi, origin));
   nir_def *big = nir_imm_vec3(b, FLT_MAX, FLT_MAX, FLT_MAX);
   nir_def *nbig = nir_fneg(b, big);
   tn3 = nir_bcsel(b, still, nir_bcsel(b, in_slab, nbig, big), tn3);
   tf3 = nir_bcsel(b, still, nir_bcsel(b, in_slab, big, nbig), tf3);
   nir_def *tn = nir_fmax(b, nir_fmax(b, nir_channel(b, tn3, 0), nir_channel(b, tn3, 1)),
                          nir_channel(b, tn3, 2));
   nir_def *tf = nir_fmin(b, nir_fmin(b, nir_channel(b, tf3, 0), nir_channel(b, tf3, 1)),
                          nir_channel(b, tf3, 2));
   tn = nir_fsub(b, tn, nir_fmul_imm(b, nir_fabs(b, tn), M5_BOX_EPSILON));
   tf = nir_fadd(b, tf, nir_fmul_imm(b, nir_fabs(b, tf), M5_BOX_EPSILON));
   return nir_iand(b, nir_fge(b, tf, tn),
                   nir_iand(b, nir_fge(b, tf, tmin), nir_fge(b, tmax, tn)));
}

static nir_def *
m5_intersect_edge(nir_builder *b, nir_def *v0_x, nir_def *v0_y, nir_def *v1_x,
                  nir_def *v1_y)
{
   /* Shared edges are antiparallel in the two triangles that share them:
    * the one whose edge points along +x (or +y when vertical) owns it. */
   nir_def *x = nir_fsub(b, v1_x, v0_x);
   nir_def *y = nir_fsub(b, v1_y, v0_y);
   return nir_ior(b, nir_flt_imm(b, x, 0.0f),
                  nir_iand(b, nir_feq_imm(b, x, 0.0f), nir_flt_imm(b, y, 0.0f)));
}

static nir_def *
m5_intersect_vertex(nir_builder *b, nir_def *v0_x, nir_def *v1_x, nir_def *v2_x)
{
   /* Of a closed fan around a shared vertex, the one triangle whose other
    * two vertices lie on both sides of the plane x = v0_x owns it. */
   nir_def *e0 = nir_fsub(b, v1_x, v0_x);
   nir_def *e1 = nir_fsub(b, v2_x, v0_x);
   return nir_iand(b, nir_fle_imm(b, e0, 0.0), nir_fgt_imm(b, e1, 0.0));
}

/* Watertight ray/triangle test (Woop, Benthin and Wald 2013, with the tie
 * rule of hk_nir_ray_tracing.c). Returns (t, det, b1, b2), where b1 and b2
 * are the barycentrics of v1 and v2; hit is set when the ray's line meets
 * the triangle with a nonzero determinant. */
static nir_def *
m5_intersect_triangle(nir_builder *b, nir_def *v[3], nir_def *origin,
                      nir_def *dir, nir_def **hit)
{
   /* No contraction: the two triangles sharing an edge must compute
    * exactly negated edge functions for the tie rule to hold. */
   uint32_t fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |= nir_fp_exact;
   nir_def *abs_dir = nir_fabs(b, dir);
   nir_def *ax_ = nir_channel(b, abs_dir, 0), *ay_ = nir_channel(b, abs_dir, 1),
           *az_ = nir_channel(b, abs_dir, 2);
   nir_def *kz = nir_bcsel(
      b, nir_fge(b, ax_, ay_),
      nir_bcsel(b, nir_fge(b, ax_, az_), nir_imm_int(b, 0), nir_imm_int(b, 2)),
      nir_bcsel(b, nir_fge(b, ay_, az_), nir_imm_int(b, 1), nir_imm_int(b, 2)));
   nir_def *kx = nir_imod_imm(b, nir_iadd_imm(b, kz, 1), 3);
   nir_def *ky = nir_imod_imm(b, nir_iadd_imm(b, kx, 1), 3);
   /* Swap kx and ky to preserve the winding when the major axis is negative. */
   nir_def *neg = nir_flt_imm(b, nir_vector_extract(b, dir, kz), 0.0f);
   nir_def *kx2 = nir_bcsel(b, neg, ky, kx);
   nir_def *ky2 = nir_bcsel(b, neg, kx, ky);
   kx = kx2;
   ky = ky2;

   nir_def *sz = nir_frcp(b, nir_vector_extract(b, dir, kz));
   nir_def *sx = nir_fmul(b, nir_vector_extract(b, dir, kx), sz);
   nir_def *sy = nir_fmul(b, nir_vector_extract(b, dir, ky), sz);

   nir_def *va = nir_fsub(b, v[0], origin);
   nir_def *vb = nir_fsub(b, v[1], origin);
   nir_def *vc = nir_fsub(b, v[2], origin);

#define SHEAR(p, k, s) \
   nir_fsub(b, nir_vector_extract(b, p, k), nir_fmul(b, s, nir_vector_extract(b, p, kz)))
   nir_def *ax = SHEAR(va, kx, sx), *ay = SHEAR(va, ky, sy);
   nir_def *bx = SHEAR(vb, kx, sx), *by = SHEAR(vb, ky, sy);
   nir_def *cx = SHEAR(vc, kx, sx), *cy = SHEAR(vc, ky, sy);
#undef SHEAR

   nir_def *u = nir_fsub(b, nir_fmul(b, cx, by), nir_fmul(b, cy, bx));
   nir_def *vv = nir_fsub(b, nir_fmul(b, ax, cy), nir_fmul(b, ay, cx));
   nir_def *w = nir_fsub(b, nir_fmul(b, bx, ay), nir_fmul(b, by, ax));

   nir_def *any_neg = nir_ior(b, nir_ior(b, nir_flt_imm(b, u, 0.0f), nir_flt_imm(b, vv, 0.0f)),
                              nir_flt_imm(b, w, 0.0f));
   nir_def *any_pos = nir_ior(b, nir_ior(b, nir_fgt_imm(b, u, 0.0f), nir_fgt_imm(b, vv, 0.0f)),
                              nir_fgt_imm(b, w, 0.0f));
   nir_def *inside = nir_inot(b, nir_iand(b, any_neg, any_pos));

   /* A ray through an edge or vertex: report it for one triangle only. */
   nir_def *edge_a = nir_feq_imm(b, u, 0.0f);
   nir_def *edge_b = nir_feq_imm(b, vv, 0.0f);
   nir_def *edge_c = nir_feq_imm(b, w, 0.0f);
   nir_def *tie = inside;
   nir_push_if(b, nir_ior(b, edge_a, nir_ior(b, edge_b, edge_c)));
   {
      nir_def *own_edge =
         nir_ior(b, nir_ior(b, nir_iand(b, edge_a, m5_intersect_edge(b, bx, by, cx, cy)),
                            nir_iand(b, edge_b, m5_intersect_edge(b, cx, cy, ax, ay))),
                 nir_iand(b, edge_c, m5_intersect_edge(b, ax, ay, bx, by)));
      nir_def *vert_a = nir_iand(b, edge_b, edge_c);
      nir_def *vert_b = nir_iand(b, edge_a, edge_c);
      nir_def *vert_c = nir_iand(b, edge_a, edge_b);
      nir_def *own_vertex =
         nir_ior(b, nir_ior(b, nir_iand(b, vert_a, m5_intersect_vertex(b, ax, bx, cx)),
                            nir_iand(b, vert_b, m5_intersect_vertex(b, bx, cx, ax))),
                 nir_iand(b, vert_c, m5_intersect_vertex(b, cx, ax, bx)));
      nir_def *is_vertex = nir_ior(b, nir_ior(b, vert_a, vert_b), vert_c);
      tie = nir_iand(b, inside,
                     nir_iand(b, own_edge, nir_ior(b, nir_inot(b, is_vertex), own_vertex)));
   }
   nir_pop_if(b, NULL);
   inside = nir_if_phi(b, tie, inside);

   nir_def *det = nir_fadd(b, u, nir_fadd(b, vv, w));
   nir_def *az = nir_fmul(b, sz, nir_vector_extract(b, va, kz));
   nir_def *bz = nir_fmul(b, sz, nir_vector_extract(b, vb, kz));
   nir_def *cz = nir_fmul(b, sz, nir_vector_extract(b, vc, kz));
   nir_def *t = nir_fadd(b, nir_fadd(b, nir_fmul(b, u, az), nir_fmul(b, vv, bz)),
                         nir_fmul(b, w, cz));
   nir_def *inv_det = nir_frcp(b, det);

   *hit = nir_iand(b, inside, nir_fneu_imm(b, det, 0.0f));
   nir_def *res = nir_vec4(b, nir_fmul(b, t, inv_det), det, nir_fmul(b, vv, inv_det),
                           nir_fmul(b, w, inv_det));
   b->fp_math_ctrl = fp_math_ctrl;
   return res;
}

static void
copy_hit(nir_builder *b, nir_def *index, struct m5_hit_vars *dst,
         struct m5_hit_vars *src)
{
   rq_store(b, index, dst->kind, rq_load(b, index, src->kind));
   rq_store(b, index, dst->t, rq_load(b, index, src->t));
   rq_store(b, index, dst->primitive, rq_load(b, index, src->primitive));
   rq_store(b, index, dst->geometry, rq_load(b, index, src->geometry));
   rq_store(b, index, dst->barycentrics, rq_load(b, index, src->barycentrics));
   rq_store(b, index, dst->frontface, rq_load(b, index, src->frontface));
   rq_store(b, index, dst->opaque, rq_load(b, index, src->opaque));
   rq_store(b, index, dst->instance, rq_load(b, index, src->instance));
   rq_store(b, index, dst->leaf_tag, rq_load(b, index, src->leaf_tag));
}

static nir_def *
m5_hw_qid(nir_builder *b, nir_def *index, const struct m5_rq_vars *vars)
{
   if (!index)
      return nir_imm_int(b, vars->qid);
   return nir_ior_imm(b, nir_ishl_imm(b, index, 16), vars->qid);
}

static void
m5_hw_release_owner(nir_builder *b, nir_def *index,
                    const struct m5_rq_vars *vars)
{
   if (!vars->hw_owner)
      return;
   nir_def *cur = nir_load_var(b, vars->hw_owner);
   nir_def *mine = m5_hw_qid(b, index, vars);
   nir_store_var(b, vars->hw_owner,
                 nir_bcsel(b, nir_ieq(b, cur, mine), nir_imm_int(b, 0), cur),
                 0x1);
}

static inline unsigned
m5_hw_s10_stride_shift(const struct hk_m5_rt_hw_config *hw)
{
   if (hw && hw->driver_B == 512u)
      return 9u;
   if (hw && hw->driver_B == 256u)
      return 8u;
   return HK_M5_RT_S10_STRIDE_SHIFT;
}

static nir_def *m5_scs_load(nir_builder *b, unsigned n, nir_def *addr);

static void
terminate_on_first_hit(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                       const struct m5_rq_site *site,
                       const struct hk_m5_rt_hw_config *hw)
{
   if (site && site->flags_analyzed) {
      if (site->flag_bits.zeros & SpvRayFlagsTerminateOnFirstHitKHRMask)
         return;
      if (site->flag_bits.ones & SpvRayFlagsTerminateOnFirstHitKHRMask) {
         rq_store(b, index, vars->active, nir_imm_false(b));
         m5_hw_release_owner(b, index, vars);
         return;
      }
   }
   nir_def *flags;
   if (hw && !vars->needs_sw) {
      nir_def *lane = nir_u2u32(b, nir_load_scs_thread_index_agx(b));
      nir_def *s10_warp = nir_iadd_imm(
         b, nir_ishl_imm(b, nir_iand_imm(b, lane, ~31u),
                         m5_hw_s10_stride_shift(hw)),
         hw->stacks_end);
      nir_def *s10_lane = nir_iand_imm(b, lane, 31u);
      nir_def *s10_hdr = nir_iadd(b, s10_warp, nir_ishl_imm(b, s10_lane, 4));
      flags = m5_scs_load(b, 1, nir_iadd_imm(b, s10_hdr, HK_M5_RT_S10_FLAGS_B));
   } else {
      flags = rq_load(b, index, vars->flags);
   }
   nir_push_if(b, nir_test_mask(b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask));
   {
      rq_store(b, index, vars->active, nir_imm_false(b));
      m5_hw_release_owner(b, index, vars);
   }
   nir_pop_if(b, NULL);
}

struct m5_proceed {
   nir_def *index;
   struct m5_rq_vars *vars;
   struct m5_ray_flags rf;
   nir_variable *result;
   nir_variable *stop;
   nir_variable *inv_dir;
};

/* Leave the traversal loop at the end of this iteration. The loop body is
 * an if/else chain with no other jumps, and its one exit is the break at the
 * top: loop-carried and exit values then each have a single path. */
static void
m5_leave(nir_builder *b, struct m5_proceed *p)
{
   nir_store_var(b, p->stop, nir_imm_true(b), 0x1);
}

/* Return a candidate to the application: proceed returns true. */
static void
m5_yield(nir_builder *b, struct m5_proceed *p)
{
   nir_store_var(b, p->result, nir_imm_true(b), 0x1);
   m5_leave(b, p);
}

static nir_def *
m5_interval_upper(nir_builder *b, struct m5_proceed *p, nir_def *t)
{
   /* The initial maximum is inclusive; a tie with a committed hit keeps it. */
   nir_def *none = nir_ieq_imm(b, rq_load(b, p->index, p->vars->closest.kind),
                               M5_HIT_NONE);
   nir_def *tmax = rq_load(b, p->index, p->vars->closest.t);
   return nir_bcsel(b, none, nir_fge(b, tmax, t), nir_flt(b, t, tmax));
}

static void
m5_store_traversal_ray(nir_builder *b, struct m5_proceed *p, nir_def *origin,
                       nir_def *dir)
{
   rq_store(b, p->index, p->vars->trav_origin, origin);
   rq_store(b, p->index, p->vars->trav_direction, dir);
   nir_store_var(b, p->inv_dir, m5_inv_dir(b, dir), 0x7);
}

static void
m5_reset_short_stack(nir_builder *b, nir_def *index, struct m5_rq_vars *vars)
{
   if (!vars->short_stack)
      return;
   rq_store(b, index, vars->stack_lo, nir_imm_int(b, 0));
   rq_store(b, index, vars->trail_lo, nir_imm_int64(b, 0));
   rq_store(b, index, vars->trail_mid, nir_imm_int64(b, 0));
   rq_store(b, index, vars->trail_hi, nir_imm_int(b, 0));
}

static nir_def *
m5_trail_get(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
             nir_def *level)
{
   nir_def *in_lo = nir_ult_imm(b, level, 21);
   nir_def *in_mid = nir_ult_imm(b, level, 42);
   nir_def *sh_lo = nir_imul_imm(b, level, 3);
   nir_def *sh_mid = nir_imul_imm(b, nir_iadd_imm(b, level, -21), 3);
   nir_def *sh_hi = nir_imul_imm(b, nir_iadd_imm(b, level, -42), 3);
   nir_def *v_lo = nir_u2u32(b, nir_ushr(b, rq_load(b, index, vars->trail_lo), sh_lo));
   nir_def *v_mid = nir_u2u32(b, nir_ushr(b, rq_load(b, index, vars->trail_mid), sh_mid));
   nir_def *v_hi = nir_ushr(b, rq_load(b, index, vars->trail_hi), sh_hi);
   return nir_iand_imm(b, nir_bcsel(b, in_lo, v_lo, nir_bcsel(b, in_mid, v_mid, v_hi)), 7u);
}

static void
m5_trail_set(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
             nir_def *level, nir_def *child)
{
   nir_def *c32 = nir_iand_imm(b, child, 7u);
   nir_def *c64 = nir_u2u64(b, c32);
   nir_push_if(b, nir_ult_imm(b, level, 21));
   {
      nir_def *sh = nir_imul_imm(b, level, 3);
      nir_def *old = rq_load(b, index, vars->trail_lo);
      nir_def *cleared = nir_iand(b, old, nir_inot(b, nir_ishl(b, nir_imm_int64(b, 7u), sh)));
      rq_store(b, index, vars->trail_lo, nir_ior(b, cleared, nir_ishl(b, c64, sh)));
   }
   nir_push_else(b, NULL);
   nir_push_if(b, nir_ult_imm(b, level, 42));
   {
      nir_def *sh = nir_imul_imm(b, nir_iadd_imm(b, level, -21), 3);
      nir_def *old = rq_load(b, index, vars->trail_mid);
      nir_def *cleared = nir_iand(b, old, nir_inot(b, nir_ishl(b, nir_imm_int64(b, 7u), sh)));
      rq_store(b, index, vars->trail_mid, nir_ior(b, cleared, nir_ishl(b, c64, sh)));
   }
   nir_push_else(b, NULL);
   {
      nir_def *sh = nir_imul_imm(b, nir_iadd_imm(b, level, -42), 3);
      nir_def *old = rq_load(b, index, vars->trail_hi);
      nir_def *cleared = nir_iand(b, old, nir_inot(b, nir_ishl(b, nir_imm_int(b, 7u), sh)));
      rq_store(b, index, vars->trail_hi, nir_ior(b, cleared, nir_ishl(b, c32, sh)));
   }
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
}

static void
m5_push(nir_builder *b, struct m5_proceed *p, nir_def *first, nir_def *hi)
{
   nir_def *sp = rq_load(b, p->index, p->vars->sp);
   /* A level past the stack loses its subtree but never reads or writes
    * outside the array. */
   nir_push_if(b, nir_ult_imm(b, sp, M5_STACK_ENTRIES));
   {
      nir_def *slot = p->vars->short_stack
                         ? nir_iand_imm(b, sp, M5_SHORT_STACK_ENTRIES - 1)
                         : sp;
      nir_store_deref(b, nir_build_deref_array(b, rq_deref(b, p->index, p->vars->stack), slot),
                      nir_pack_64_2x32_split(b, first, hi), 0x1);
      nir_def *next_sp = nir_iadd_imm(b, sp, 1);
      rq_store(b, p->index, p->vars->sp, next_sp);
      if (p->vars->short_stack) {
         nir_def *lo = rq_load(b, p->index, p->vars->stack_lo);
         nir_def *min_lo =
            nir_usub_sat(b, next_sp, nir_imm_int(b, M5_SHORT_STACK_ENTRIES));
         rq_store(b, p->index, p->vars->stack_lo, nir_umax(b, lo, min_lo));
      }
   }
   nir_pop_if(b, NULL);
}

struct m5_node_eval {
   nir_def *first;
   nir_def *kind;
   nir_def *count;
   nir_def *mask;
   nir_def *inner;
   nir_def *instances;
   nir_def *triangles;
   nir_def *aabbs;
};

static struct m5_node_eval
m5_eval_node(nir_builder *b, struct m5_proceed *p, nir_def *slot)
{
   struct m5_rq_vars *vars = p->vars;
   nir_def *base = rq_load(b, p->index, vars->base);
   nir_def *node = nir_iadd(b, base, nir_imul_imm(b, nir_u2u64(b, slot), M5_SLOT_B));

   nir_def *d[16];
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *v = m5_load(b, node, 16 * i, 4, 16);
      for (unsigned c = 0; c < 4; ++c)
         d[4 * i + c] = nir_channel(b, v, c);
   }

   nir_def *kind = nir_iand_imm(b, d[0], 0xff);
   nir_def *exponent[3] = {
      nir_ubitfield_extract_imm(b, d[0], 8, 8),
      nir_ubitfield_extract_imm(b, d[8], 8, 8),
      nir_iand_imm(b, d[8], 0xff),
   };
   nir_def *origin_q[3];
   nir_def *step[3];
   for (unsigned a = 0; a < 3; ++a) {
      origin_q[a] = nir_ishl_imm(b, d[2 + 2 * a], 16);
      step[a] = nir_ishl_imm(b, exponent[a], 23);
   }
   nir_def *qbase = nir_vec(b, origin_q, 3);
   nir_def *qstep = nir_vec(b, step, 3);
   nir_def *first = nir_ior(b, nir_ishl_imm(b, d[10], 16), nir_iand_imm(b, d[12], 0xffff));
   nir_def *w7 = d[14];

   nir_def *inner = nir_ieq_imm(b, kind, M5_NODE_INNER);
   nir_def *inner_count = nir_iand_imm(b, w7, 0x7);
   inner_count = nir_bcsel(b, nir_ieq_imm(b, inner_count, 0), nir_imm_int(b, 8), inner_count);
   nir_def *leaf_count = nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, w7, 0x3f), 0x3f),
                                   nir_imm_int(b, 8), nir_ubitfield_extract_imm(b, w7, 3, 3));
   nir_def *count = nir_bcsel(b, inner, inner_count, leaf_count);

   nir_def *origin = rq_load(b, p->index, vars->trav_origin);
   nir_def *inv_dir = nir_load_var(b, p->inv_dir);
   nir_def *tmin = rq_load(b, p->index, vars->tmin);
   nir_def *tmax = rq_load(b, p->index, vars->closest.t);

   nir_def *mask = nir_imm_int(b, 0);
   for (unsigned t = 0; t < 8; ++t) {
      nir_def *word = nir_pack_64_2x32_split(b, d[2 * t], d[2 * t + 1]);
      nir_def *q[6];
      for (unsigned i = 0; i < 6; ++i)
         q[i] = nir_u2f32(b, nir_iand_imm(b, nir_u2u32(b, nir_ushr_imm(b, word, m5_box_shift[i])),
                                         0x7f));
      nir_def *lo = nir_fadd(b, qbase, nir_fmul(b, nir_vec3(b, q[0], q[1], q[2]), qstep));
      nir_def *hi = nir_fadd(b, qbase, nir_fmul(b, nir_vec3(b, q[3], q[4], q[5]), qstep));
      nir_def *hit = nir_iand(b, nir_ult(b, nir_imm_int(b, t), count),
                     m5_box_hit(b, lo, hi, origin, inv_dir, tmin, tmax));
      mask = nir_ior(b, mask, nir_ishl_imm(b, nir_b2i32(b, hit), t));
   }

   nir_def *triangles = nir_iand(b, nir_ieq_imm(b, nir_iand_imm(b, kind, 0xf1), M5_NODE_INNER),
                                 nir_inot(b, inner));
   nir_def *aabbs = nir_ieq_imm(b, kind, M5_NODE_AABBS);
   nir_def *instances = nir_ieq_imm(b, kind, M5_NODE_INSTANCES);
   mask = nir_bcsel(b, nir_iand(b, triangles, p->rf.skip_triangles), nir_imm_int(b, 0), mask);
   mask = nir_bcsel(b, nir_iand(b, aabbs, p->rf.skip_aabbs), nir_imm_int(b, 0), mask);

   return (struct m5_node_eval){
      .first = first,
      .kind = kind,
      .count = count,
      .mask = mask,
      .inner = inner,
      .instances = instances,
      .triangles = triangles,
      .aabbs = aabbs,
   };
}

/* Reconstruct an overwritten short-stack entry at level `top` by walking from
 * the current image's root along the 3-bit/level trail and masking out
 * children already explored. */
static void
m5_short_stack_refill(nir_builder *b, struct m5_proceed *p, nir_def *top)
{
   struct m5_rq_vars *vars = p->vars;
   nir_def *base = rq_load(b, p->index, vars->base);
   nir_def *blas_sp = rq_load(b, p->index, vars->blas_sp);
   nir_def *level_base =
      nir_bcsel(b, nir_ieq_imm(b, blas_sp, M5_NONE), nir_imm_int(b, 0), blas_sp);

   nir_variable *cur_d =
      nir_local_variable_create(b->impl, glsl_uint_type(), "m5_refill_d");
   nir_variable *cur_slot =
      nir_local_variable_create(b->impl, glsl_uint_type(), "m5_refill_slot");
   nir_store_var(b, cur_d, level_base, 0x1);
   nir_store_var(b, cur_slot, nir_imm_int(b, M5_ROOT_SLOT), 0x1);

   nir_push_loop(b);
   {
      nir_def *d = nir_load_var(b, cur_d);
      nir_break_if(b, nir_uge(b, d, top));
      nir_def *slot = nir_load_var(b, cur_slot);
      nir_def *node = nir_iadd(b, base, nir_imul_imm(b, nir_u2u64(b, slot), M5_SLOT_B));
      nir_def *w56 = m5_load(b, node, 40, 3, 8);
      nir_def *first = nir_ior(b, nir_ishl_imm(b, nir_channel(b, w56, 0), 16),
                               nir_iand_imm(b, nir_channel(b, w56, 2), 0xffff));
      nir_def *child = m5_trail_get(b, p->index, vars, d);
      nir_store_var(b, cur_slot, nir_iadd(b, first, child), 0x1);
      nir_store_var(b, cur_d, nir_iadd_imm(b, d, 1), 0x1);
   }
   nir_pop_loop(b, NULL);

   struct m5_node_eval ev = m5_eval_node(b, p, nir_load_var(b, cur_slot));
   nir_def *done_child = m5_trail_get(b, p->index, vars, top);
   nir_def *rem_filter =
      nir_inot(b, nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 2), done_child), -1));
   nir_def *rem_mask = nir_iand(b, ev.mask, rem_filter);
   nir_def *hi =
      nir_bcsel(b, ev.instances, nir_ior_imm(b, rem_mask, M5_ENTRY_INSTANCES), rem_mask);
   nir_def *idx = nir_iand_imm(b, top, M5_SHORT_STACK_ENTRIES - 1);
   nir_store_deref(b, nir_build_deref_array(b, rq_deref(b, p->index, vars->stack), idx),
                   nir_pack_64_2x32_split(b, ev.first, hi), 0x1);
   rq_store(b, p->index, vars->stack_lo, top);
}

/* Visit the node at a slot of the current image: test its child boxes and
 * queue the children it hits. */
static void
m5_visit_node(nir_builder *b, struct m5_proceed *p, nir_def *slot)
{
   struct m5_rq_vars *vars = p->vars;
   nir_def *base = rq_load(b, p->index, vars->base);
   struct m5_node_eval ev = m5_eval_node(b, p, slot);
   nir_def *first = ev.first;
   nir_def *kind = ev.kind;
   nir_def *count = ev.count;
   nir_def *mask = ev.mask;
   nir_def *inner = ev.inner;
   nir_def *instances = ev.instances;
   nir_def *triangles = ev.triangles;
   nir_def *aabbs = ev.aabbs;

   /* The kinds are exclusive: one independent branch each. */
   nir_def *any = nir_ine_imm(b, mask, 0);
   nir_push_if(b, nir_iand(b, any, nir_ior(b, inner, instances)));
   {
      m5_push(b, p, first, nir_bcsel(b, instances, nir_ior_imm(b, mask, M5_ENTRY_INSTANCES), mask));
   }
   nir_pop_if(b, NULL);
   nir_push_if(b, nir_iand(b, any, triangles));
   {
      /* Records follow ceil(count / capacity) quantized blocks. Each record
       * may hold a pair: bit t + 8 is triangle B. */
      nir_def *capacity = nir_ubitfield_extract_imm(b, kind, M5_NODE_CAPACITY_SHIFT, 3);
      nir_def *blocks = nir_udiv(b, nir_iadd(b, count, nir_iadd_imm(b, capacity, -1)), capacity);
      rq_store(b, p->index, vars->leaf_records,
               nir_iadd(b, base, nir_imul_imm(b, nir_u2u64(b, nir_iadd(b, first, blocks)),
                                              M5_SLOT_B)));
      rq_store(b, p->index, vars->leaf_aabbs, nir_imm_false(b));
      rq_store(b, p->index, vars->leaf_mask, nir_ior(b, mask, nir_ishl_imm(b, mask, 8)));
   }
   nir_pop_if(b, NULL);
   nir_push_if(b, nir_iand(b, any, aabbs));
   {
      rq_store(b, p->index, vars->leaf_records,
               nir_iadd(b, base, nir_imul_imm(b, nir_u2u64(b, first), M5_SLOT_B)));
      rq_store(b, p->index, vars->leaf_aabbs, nir_imm_true(b));
      rq_store(b, p->index, vars->leaf_mask, mask);
   }
   nir_pop_if(b, NULL);
}

/* Apply a record's rotation to barycentrics computed in stored vertex order,
 * giving them in the application's order. */
static nir_def *
m5_rotate_barycentrics(nir_builder *b, nir_def *rotation, nir_def *b1, nir_def *b2)
{
   nir_def *b0 = nir_fsub(b, nir_fsub_imm(b, 1.0f, b1), b2);
   nir_def *rot1 = nir_ieq_imm(b, rotation, 1);
   nir_def *rot2 = nir_ieq_imm(b, rotation, 2);
   nir_def *u = nir_bcsel(b, rot2, b2, nir_bcsel(b, rot1, b0, b1));
   nir_def *v = nir_bcsel(b, rot2, b0, nir_bcsel(b, rot1, b1, b2));
   return nir_vec2(b, u, v);
}

static void
m5_test_triangle(nir_builder *b, struct m5_proceed *p, nir_def *bit)
{
   struct m5_rq_vars *vars = p->vars;
   nir_def *second = nir_uge_imm(b, bit, 8);
   nir_def *record = nir_iadd(b, rq_load(b, p->index, vars->leaf_records),
                              nir_u2u64(b, nir_imul_imm(b, nir_iand_imm(b, bit, 7), M5_SLOT_B)));
   nir_def *d[16];
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *v = m5_load(b, record, 16 * i, 4, 16);
      for (unsigned c = 0; c < 4; ++c)
         d[4 * i + c] = nir_channel(b, v, c);
   }
   nir_def *word_a = d[14], *word_b = d[15];

   /* A record with one triangle repeats word A: it has no triangle B. */
   nir_push_if(b, nir_inot(b, nir_iand(b, second, nir_ieq(b, word_a, word_b))));
   {
      nir_def *vtx[4];
      for (unsigned i = 0; i < 4; ++i)
         vtx[i] = nir_vec3(b, d[1 + i], d[5 + i], d[9 + i]);
      nir_def *tri[3] = {
         nir_bcsel(b, second, vtx[2], vtx[0]),
         vtx[1],
         nir_bcsel(b, second, vtx[3], vtx[2]),
      };
      nir_def *word = nir_bcsel(b, second, word_b, word_a);

      nir_def *hit;
      nir_def *res = m5_intersect_triangle(b, tri, rq_load(b, p->index, vars->trav_origin),
                                           rq_load(b, p->index, vars->trav_direction), &hit);
      nir_def *t = nir_channel(b, res, 0);
      nir_def *iflags = rq_load(b, p->index, vars->instance_flags);

      nir_def *frontface = nir_fgt_imm(b, nir_channel(b, res, 1), 0.0f);
      frontface = nir_ixor(b, frontface, nir_test_mask(b, iflags, M5_INST_FLIP_FACING));
      nir_def *facing_cull = nir_bcsel(b, frontface, p->rf.cull_front, p->rf.cull_back);
      facing_cull = nir_iand(b, facing_cull,
                             nir_inot(b, nir_test_mask(b, iflags, M5_INST_FACING_CULL_DISABLE)));

      nir_def *opaque = m5_effective_opaque(b, &p->rf, iflags,
                                            nir_test_mask(b, d[0], M5_TRI_MARKER_OPAQUE));
      nir_def *opacity_cull = nir_bcsel(b, opaque, p->rf.cull_opaque, p->rf.cull_no_opaque);

      nir_def *in_interval = nir_iand(b, nir_fge(b, t, rq_load(b, p->index, vars->tmin)),
                                      m5_interval_upper(b, p, t));
      nir_def *accept = nir_iand(b, nir_iand(b, hit, in_interval),
                                 nir_inot(b, nir_ior(b, facing_cull, opacity_cull)));

      nir_push_if(b, accept);
      {
         struct m5_hit_vars *c = &vars->candidate;
         rq_store(b, p->index, c->kind, nir_imm_int(b, M5_HIT_TRIANGLE));
         rq_store(b, p->index, c->t, t);
         rq_store(b, p->index, c->primitive, nir_iand_imm(b, word, M5_PRIM_INDEX_MASK));
         rq_store(b, p->index, c->geometry, nir_iand_imm(b, d[13], M5_TRI_GEOMETRY_MASK));
         rq_store(b, p->index, c->barycentrics,
                  m5_rotate_barycentrics(b, nir_ushr_imm(b, word, M5_PRIM_ROTATION_SHIFT),
                                         nir_channel(b, res, 2), nir_channel(b, res, 3)));
         rq_store(b, p->index, c->frontface, frontface);
         rq_store(b, p->index, c->opaque, opaque);
         rq_store(b, p->index, c->instance, rq_load(b, p->index, vars->instance));
         rq_store(b, p->index, c->leaf_tag,
                  nir_bcsel(b, second,
                            nir_ior_imm(b, record, HK_M5_RT_S10_LEAF_TRI_B),
                            record));

         nir_push_if(b, opaque);
         {
            /* Opaque triangles commit without the application. */
            copy_hit(b, p->index, &vars->closest, c);
            nir_push_if(b, p->rf.terminate_on_first_hit);
            {
               rq_store(b, p->index, vars->active, nir_imm_false(b));
               m5_leave(b, p);
            }
            nir_pop_if(b, NULL);
         }
         nir_push_else(b, NULL);
         {
            m5_yield(b, p);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
}

static void
m5_test_aabb(nir_builder *b, struct m5_proceed *p, nir_def *bit)
{
   struct m5_rq_vars *vars = p->vars;
   nir_def *record = nir_iadd(b, rq_load(b, p->index, vars->leaf_records),
                              nir_u2u64(b, nir_imul_imm(b, bit, M5_AABB_RECORD_B)));
   nir_def *d[12];
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *v = m5_load(b, record, 16 * i, 4, 16);
      for (unsigned c = 0; c < 4; ++c)
         d[4 * i + c] = nir_channel(b, v, c);
   }
   nir_def *lo = nir_vec3(b, d[1], d[2], d[3]);
   nir_def *hi = nir_vec3(b, d[4], d[5], d[6]);
   nir_def *geometry = d[7];

   nir_def *iflags = rq_load(b, p->index, vars->instance_flags);
   nir_def *opaque = m5_effective_opaque(b, &p->rf, iflags,
                                         nir_test_mask(b, geometry, M5_AABB_OPAQUE));
   nir_def *opacity_cull = nir_bcsel(b, opaque, p->rf.cull_opaque, p->rf.cull_no_opaque);
   nir_def *hit = m5_box_hit(b, lo, hi, rq_load(b, p->index, vars->trav_origin),
                             nir_load_var(b, p->inv_dir), rq_load(b, p->index, vars->tmin),
                             rq_load(b, p->index, vars->closest.t));

   nir_push_if(b, nir_iand(b, hit, nir_inot(b, opacity_cull)));
   {
      struct m5_hit_vars *c = &vars->candidate;
      rq_store(b, p->index, c->kind, nir_imm_int(b, M5_HIT_AABB));
      rq_store(b, p->index, c->primitive, nir_iand_imm(b, d[8], M5_PRIM_INDEX_MASK));
      rq_store(b, p->index, c->geometry, nir_iand_imm(b, geometry, M5_AABB_GEOMETRY_MASK));
      rq_store(b, p->index, c->opaque, opaque);
      rq_store(b, p->index, c->frontface, nir_imm_false(b));
      rq_store(b, p->index, c->instance, rq_load(b, p->index, vars->instance));
      rq_store(b, p->index, c->leaf_tag, nir_imm_int64(b, 0));
      m5_yield(b, p);
   }
   nir_pop_if(b, NULL);
}

/* Enter the BLAS of the instance record at a slot of the TLAS. */
static void
m5_enter_instance(nir_builder *b, struct m5_proceed *p, nir_def *slot)
{
   struct m5_rq_vars *vars = p->vars;
   nir_def *record = nir_iadd(b, rq_load(b, p->index, vars->base),
                              nir_imul_imm(b, nir_u2u64(b, slot), M5_SLOT_B));
   nir_def *head = m5_load(b, record, 0, 4, 16);
   nir_def *iflags = nir_channel(b, head, M5_INST_FLAGS_B / 4);
   nir_def *imask = nir_channel(b, head, M5_INST_MASK_B / 4);

   nir_push_if(b, nir_ine_imm(b, nir_iand(b, imask, rq_load(b, p->index, vars->cull_mask)), 0));
   {
      nir_def *blas = nir_pack_64_2x32(b, m5_load(b, record, M5_INST_BLAS_B, 2, 8));
      nir_def *not_ready = nir_imm_int(b, 0);
      nir_def *ready;
      nir_push_if(b, nir_ine_imm(b, blas, 0));
      {
         ready = m5_load(b, blas, M5_AS_READY_B, 1, 4);
      }
      nir_pop_if(b, NULL);
      ready = nir_if_phi(b, ready, not_ready);

      nir_push_if(b, nir_ine_imm(b, ready, 0));
      {
         nir_def *cols[4];
         for (unsigned c = 0; c < 4; ++c)
            cols[c] = m5_load(b, record, M5_INST_WTO_B + 12 * c, 3, 4);
         rq_store(b, p->index, vars->instance, record);
         rq_store(b, p->index, vars->instance_flags, iflags);
         rq_store(b, p->index, vars->blas_sp, rq_load(b, p->index, vars->sp));
         rq_store(b, p->index, vars->base, blas);
         m5_store_traversal_ray(b, p,
                                m5_transform(b, cols, rq_load(b, p->index, vars->origin), true),
                                m5_transform(b, cols, rq_load(b, p->index, vars->direction), false));
         rq_store(b, p->index, vars->pending, nir_imm_int(b, M5_ROOT_SLOT));
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
m5_scs_load(nir_builder *b, unsigned n, nir_def *addr)
{
   return nir_load_scs_indexed_agx(b, n, 32, addr, nir_imm_int(b, 0),
                                   .base = 0, .component = 4);
}

static void
m5_scs_store(nir_builder *b, nir_def *val, nir_def *addr)
{
   nir_store_scs_indexed_agx(b, val, addr, nir_imm_int(b, 0),
                             .base = 0, .component = 4);
}

static void
m5_hw_emit_prologue(nir_builder *b, const struct hk_m5_rt_hw_config *hw)
{
   nir_enter_query_agx(b, .base = 4);
   nir_def *lane = nir_u2u32(b, nir_load_scs_thread_index_agx(b));
   nir_def *lid = nir_load_local_invocation_index(b);

   /* Read per-device GPU addresses from fixed reserved uniform slots u24..u35
    * so compiled compute shaders bake no device-specific addresses and remain
    * safe across disk-cache hits and multiple devices. */
   nir_def *zero_va =
      nir_load_preamble(b, 1, 64, .base = HK_M5_RT_UNIFORM_ZERO_VA);
   nir_def *z_lo = nir_unpack_64_2x32_split_x(b, zero_va);
   nir_def *z_hi = nir_unpack_64_2x32_split_y(b, zero_va);
   nir_def *z0 = nir_imm_int(b, 0);

   /* Unconditionally initialize the 128-byte per-USC traversal context at
    * s2 +0x00..+0x7f. The kernel reuses compute pool pages across dispatches
    * without re-zeroing them, so never test SCS memory to skip setup. Every
    * value written here is the device's (hk_m5_rt): consecutive ray-query
    * dispatches run side by side (hk_dispatch_m5_native()), and a workgroup
    * of one rewrites this context while the other's rays are in flight. A
    * per-shader layout would need their barrier back. */
   nir_push_if(b, nir_ieq_imm(b, lid, 0));
   {
      nir_def *rec_end =
         nir_load_preamble(b, 1, 64, .base = HK_M5_RT_UNIFORM_RECORD_END);
      nir_def *as_tbl =
         nir_load_preamble(b, 1, 64, .base = HK_M5_RT_UNIFORM_AS_TABLE);
      nir_def *re_lo = nir_unpack_64_2x32_split_x(b, rec_end);
      nir_def *re_hi = nir_unpack_64_2x32_split_y(b, rec_end);
      nir_def *as_lo = nir_unpack_64_2x32_split_x(b, as_tbl);
      nir_def *as_hi = nir_unpack_64_2x32_split_y(b, as_tbl);

      m5_scs_store(b,
                   nir_imm_ivec4(b, 0, 0, (uint32_t)hw->scs_layout,
                                 (uint32_t)(hw->scs_layout >> 32)),
                   nir_imm_int(b, 0x6000u));
      m5_scs_store(b, nir_vec4(b, z_lo, z_hi, z_lo, z_hi),
                   nir_imm_int(b, 0x6010u));
      m5_scs_store(b, nir_vec4(b, z_lo, z_hi, z_lo, z_hi),
                   nir_imm_int(b, 0x6020u));
      m5_scs_store(b, nir_vec4(b, as_lo, as_hi, z_lo, z_hi),
                   nir_imm_int(b, 0x6030u));
      m5_scs_store(b, nir_imm_ivec4(b, 0, 0, 0, 0),
                   nir_imm_int(b, 0x6040u));
      m5_scs_store(b,
                   nir_imm_ivec4(b, hw->stacks_end, 0,
                                 hw->driver_end - hw->stacks_end,
                                 (hw->levels + (hw->levels > 1)) * 8),
                   nir_imm_int(b, 0x6050u));
      m5_scs_store(b,
                   nir_vec4(b, nir_imm_int(b, hw->user_start), z0, re_lo, re_hi),
                   nir_imm_int(b, 0x6060u));
      m5_scs_store(b, nir_vec4(b, z0, z0, z_lo, z_hi),
                   nir_imm_int(b, 0x6070u));
   }
   nir_pop_if(b, NULL);

   /* Unconditionally initialize this clique's 48-byte query descriptor at
    * s2 +0x100. */
   nir_push_if(b, nir_elect(b, 1));
   {
      nir_def *desc_at =
         nir_iadd_imm(b, nir_imul_imm(b, nir_ushr_imm(b, lane, 5), 48), 0x6100u);
      m5_scs_store(b, nir_imm_ivec4(b, 0, 0, 0, 0),
                   nir_iadd_imm(b, desc_at, 16));
      m5_scs_store(b, nir_vec4(b, z_lo, z_hi, z0, z0),
                   nir_iadd_imm(b, desc_at, 32));
      m5_scs_store(b, nir_imm_ivec4(b, 0, 1, (uint32_t)hw->scs_layout, 0),
                   desc_at);
   }
   nir_pop_if(b, NULL);

   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP);
}

/* Exact power-of-two rescaling for all-subnormal finite ray directions:
 * an IEEE-754 subnormal has biased exponent 0 and exact value (-1)^s * m * 2^-149
 * where m is its 23-bit mantissa. Converting m via u2f32 (exact, never flushed
 * to zero by FP32 FTZ) and multiplying by 2^-85 produces dir * 2^64 in normal
 * FP32 [2^-85, 2^-62) without rounding; scaling t by 2^-64 keeps origin + t * dir
 * exact so the hardware intersector never divides by a subnormal. */
#define M5_SUBNORMAL_DIR_SCALE 0x1p+64f /* 2^64 */
#define M5_SUBNORMAL_T_SCALE   0x1p-64f /* 2^-64 */
#define M5_SUBNORMAL_MANT_SCALE 0x1p-85f /* 2^-149 * 2^64 */

static nir_def *
m5_unpack_s10_inst(nir_builder *b, nir_def *c1)
{
   return nir_pack_64_2x32_split(
      b, nir_channel(b, c1, 2),
      nir_iand_imm(b, nir_channel(b, c1, 3), HK_M5_RT_S10_INST_HI_MASK));
}

static nir_def *
m5_unpack_s10_leaf_tag(nir_builder *b, nir_def *c1)
{
   return nir_pack_64_2x32_split(
      b, nir_iand_imm(b, nir_channel(b, c1, 1), HK_M5_RT_S10_LEAF_TAG_MASK),
      nir_ushr_imm(b, nir_channel(b, c1, 3), HK_M5_RT_S10_LEAF_HI_SHIFT));
}

static nir_def *
m5_load_tri_vertex(nir_builder *b, nir_def *leaf_tag, unsigned column)
{
   nir_def *leaf_va = nir_iand_imm(b, leaf_tag, ~UINT64_C(0x3f));
   nir_def *is_b = nir_ine_imm(
      b, nir_iand_imm(b, nir_u2u32(b, leaf_tag), HK_M5_RT_S10_LEAF_TRI_B), 0);
   nir_def *zero = nir_imm_zero(b, 3, 32);
   nir_def *res;
   nir_push_if(b, nir_ine_imm(b, leaf_va, 0));
   {
      nir_def *word_off =
         nir_bcsel(b, is_b, nir_imm_int64(b, 60), nir_imm_int64(b, 56));
      nir_def *word = m5_load(b, nir_iadd(b, leaf_va, word_off), 0, 1, 4);
      nir_def *rot = nir_ushr_imm(b, word, M5_PRIM_ROTATION_SHIFT);
      /* Invert m5_rotate_barycentrics: original vertex `column` lives at
       * slot = (column + 3 - rot) % 3 within (sa, sb, sc). */
      static const uint8_t slot_lut[3][3] = {
         {0, 2, 1},
         {1, 0, 2},
         {2, 1, 0},
      };
      nir_def *rot1 = nir_ieq_imm(b, rot, 1);
      nir_def *rot2 = nir_ieq_imm(b, rot, 2);
      nir_def *slot = nir_bcsel(
         b, rot2, nir_imm_int(b, slot_lut[column][2]),
         nir_bcsel(b, rot1, nir_imm_int(b, slot_lut[column][1]),
                   nir_imm_int(b, slot_lut[column][0])));
      /* Triangle A = (v0, v1, v2); Triangle B = (v2, v1, v3). */
      nir_def *vidx_b = nir_bcsel(
         b, nir_ieq_imm(b, slot, 0), nir_imm_int(b, 2),
         nir_bcsel(b, nir_ieq_imm(b, slot, 1), nir_imm_int(b, 1),
                   nir_imm_int(b, 3)));
      nir_def *vidx = nir_bcsel(b, is_b, vidx_b, slot);
      nir_def *base = nir_iadd(b, leaf_va, nir_u2u64(b, nir_ishl_imm(b, vidx, 2)));
      nir_def *x = m5_load(b, base, 4, 1, 4);
      nir_def *y = m5_load(b, base, 20, 1, 4);
      nir_def *z = m5_load(b, base, 36, 1, 4);
      res = nir_vec3(b, x, y, z);
   }
   nir_pop_if(b, NULL);
   return nir_if_phi(b, res, zero);
}

static void
m5_hw_launch(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
             const struct m5_rq_site *site,
             const struct hk_m5_rt_hw_config *hw)
{

   nir_def *as = rq_load(b, index, vars->root);
   nir_def *origin = rq_load(b, index, vars->origin);
   nir_def *dir = rq_load(b, index, vars->direction);
   nir_def *tmin = rq_load(b, index, vars->tmin);
   nir_def *tmax = rq_load(b, index, vars->closest.t);
   nir_def *flags = rq_load(b, index, vars->flags);
   nir_def *cull_mask = rq_load(b, index, vars->cull_mask);

   nir_def *as_id = m5_load(b, as, M5_AS_ID_B, 1, 4);
   nir_def *dx_a = nir_iand_imm(b, nir_channel(b, dir, 0), 0x7fffffff);
   nir_def *dy_a = nir_iand_imm(b, nir_channel(b, dir, 1), 0x7fffffff);
   nir_def *dz_a = nir_iand_imm(b, nir_channel(b, dir, 2), 0x7fffffff);
   nir_def *ox_a = nir_iand_imm(b, nir_channel(b, origin, 0), 0x7fffffff);
   nir_def *oy_a = nir_iand_imm(b, nir_channel(b, origin, 1), 0x7fffffff);
   nir_def *oz_a = nir_iand_imm(b, nir_channel(b, origin, 2), 0x7fffffff);
   nir_def *dir_max_a = nir_umax(b, dx_a, nir_umax(b, dy_a, dz_a));
   nir_def *org_max_a = nir_umax(b, ox_a, nir_umax(b, oy_a, oz_a));
   nir_def *tmin_a = nir_iand_imm(b, tmin, 0x7fffffff);
   nir_def *tmax_a = nir_iand_imm(b, tmax, 0x7fffffff);
   /* Rescale all-subnormal finite directions by 2^64 (and t by 2^-64) so the
    * hardware shear-axis setup always sees a normal direction component and
    * every valid finite ray stays on hardware. */
   nir_def *dir_zero =
      site->needs_aabb ? nir_ieq_imm(b, dir_max_a, 0) : nir_imm_false(b);
   nir_def *dir_sub = nir_iand(b, nir_ine_imm(b, dir_max_a, 0),
                               nir_ult_imm(b, dir_max_a, 0x00800000u));
   nir_def *dir_ok =
      site->needs_aabb
         ? nir_ult_imm(b, dir_max_a, 0x7f800000u)
         : nir_iand(b, nir_ine_imm(b, dir_max_a, 0),
                    nir_ult_imm(b, dir_max_a, 0x7f800000u));
   nir_def *org_ok = nir_ult_imm(b, org_max_a, 0x7f800000);
   nir_def *t_ok = nir_iand(
      b, nir_iand(b, nir_ult_imm(b, tmin_a, 0x7f800000),
                  nir_uge(b, nir_imm_int(b, 0x7f800000), tmax_a)),
      nir_iand(b, nir_fge(b, tmax, tmin), nir_fge_imm(b, tmax, 0.0f)));
   nir_def *hw_ok = nir_iand(
      b, nir_iand(b, nir_ine_imm(b, as_id, 0), t_ok),
      nir_iand(b, dir_ok, org_ok));
   if (vars->hw_owner) {
      hw_ok = nir_iand(b, hw_ok,
                       nir_ieq_imm(b, nir_load_var(b, vars->hw_owner), 0));
   }

   nir_push_if(b, hw_ok);
   {
      nir_def *dir_hw = dir;
      nir_def *tmin_hw = tmin;
      nir_def *tmax_hw = tmax;
      nir_def *d_s, *t0_s, *t1_s;
      nir_if *sub_if = nir_push_if(b, dir_sub);
      sub_if->control = nir_selection_control_dont_flatten;
      {
         nir_def *d_sign = nir_iand_imm(b, dir, 0x80000000u);
         nir_def *d_mant = nir_u2f32(b, nir_iand_imm(b, dir, 0x7fffffffu));
         d_s = nir_ior(b, nir_fmul_imm(b, d_mant, M5_SUBNORMAL_MANT_SCALE), d_sign);
         t0_s = nir_fmul_imm(b, tmin, M5_SUBNORMAL_T_SCALE);
         t1_s = nir_fmul_imm(b, tmax, M5_SUBNORMAL_T_SCALE);
      }
      nir_pop_if(b, NULL);
      dir_hw = nir_if_phi(b, d_s, dir);
      tmin_hw = nir_if_phi(b, t0_s, tmin);
      tmax_hw = nir_if_phi(b, t1_s, tmax);
      uint32_t extra_flags = 0;
      if (!site->needs_candidates)
         extra_flags |= SpvRayFlagsCullNoOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask;
      else if (!site->needs_aabb)
         extra_flags |= SpvRayFlagsSkipAABBsKHRMask;
      nir_def *s10_flags = extra_flags ? nir_ior_imm(b, flags, extra_flags) : flags;
      if (site->needs_aabb) {
         /* Zero-length directions cannot hit triangles, but still hit AABBs
          * containing the origin; trace (1, 0, 0) on t = [0, 0] with triangles
          * skipped so compute matches the software path. */
         dir_hw = nir_bcsel(b, dir_zero, nir_imm_vec3(b, 1.0f, 0.0f, 0.0f), dir_hw);
         tmin_hw = nir_bcsel(b, dir_zero, nir_imm_float(b, 0.0f), tmin_hw);
         tmax_hw = nir_bcsel(b, dir_zero, nir_imm_float(b, 0.0f), tmax_hw);
         s10_flags = nir_bcsel(
            b, dir_zero, nir_ior_imm(b, s10_flags, SpvRayFlagsSkipTrianglesKHRMask),
            s10_flags);
      }

      nir_def *lane = nir_u2u32(b, nir_load_scs_thread_index_agx(b));
      nir_def *s3_base = nir_iadd_imm(b, nir_ishl_imm(b, lane, 6), 0x8000u);
      nir_def *s6_base = nir_iadd_imm(b, nir_ishl_imm(b, lane, 3), hw->driver_end);
      nir_def *s10_warp = nir_iadd_imm(
         b, nir_ishl_imm(b, nir_iand_imm(b, lane, ~31u),
                         m5_hw_s10_stride_shift(hw)),
         hw->stacks_end);
      nir_def *s10_lane = nir_iand_imm(b, lane, 31u);
      nir_def *s10_hdr = nir_iadd(b, s10_warp, nir_ishl_imm(b, s10_lane, 4));

      /* Clear s6 and initialize the warp-contiguous s10 header (16 bytes):
       * {committed_t, status (0 or VISIBILITY_ONLY, keeping reserved byte +0x07
       * zero), ray_flags, tmin}. */
      const uint32_t init_status =
         site->visibility_only ? HK_M5_RT_S10_VISIBILITY_ONLY : 0u;
      m5_scs_store(b, nir_imm_ivec2(b, 0, 0), s6_base);
      m5_scs_store(b, nir_vec4(b, tmax_hw, nir_imm_int(b, init_status),
                               s10_flags, tmin_hw),
                   s10_hdr);

      /* Fold extra_flags into statically known flag bits (matching s10_flags).
       * When site->needs_aabb is true, dir_zero may dynamically OR SkipTriangles
       * into s10_flags, so SkipTriangles is no longer guaranteed clear. */
      struct hk_m5_rt_flag_bits eff_bits = site->flag_bits;
      if (extra_flags) {
         eff_bits.ones |= extra_flags;
         eff_bits.zeros &= ~extra_flags;
      }
      if (site->needs_aabb)
         eff_bits.zeros &= ~SpvRayFlagsSkipTrianglesKHRMask;

      nir_def *kz = NULL;
      nir_def *ctrl = hk_m5_rt_control_with_kz(
         b, s10_flags, cull_mask, dir_hw,
         site->flags_analyzed ? &eff_bits : NULL, false, true, &kz);

      /* Write s3 q0, q1, q3 before loading root bounds for q2 so bounds and
       * setup temporaries do not overlap with s10 init or packet packing. */
      m5_scs_store(b, nir_vec4(b, nir_channel(b, origin, 0), nir_channel(b, dir_hw, 0),
                               nir_channel(b, origin, 1), nir_channel(b, dir_hw, 1)),
                   s3_base);
      m5_scs_store(b, nir_vec4(b, nir_channel(b, origin, 2), nir_channel(b, dir_hw, 2),
                               hk_m5_rt_admit_tmax(b, tmax_hw), ctrl),
                   nir_iadd_imm(b, s3_base, 16));
      m5_scs_store(b, nir_imm_ivec4(b, 0, 0, 0, 0), nir_iadd_imm(b, s3_base, 48));

      nir_def *b0 = m5_load(b, as, M5_AS_BOUNDS_B, 4, 16);
      nir_def *b1 = m5_load(b, as, M5_AS_BOUNDS_B + 16, 2, 8);
      struct hk_m5_rt_ray ray = {
         .origin = origin,
         .direction = dir_hw,
         .tmin = tmin_hw,
         .tmax = tmax_hw,
         .flags = s10_flags,
         .cull_mask = cull_mask,
         .root_min = nir_vec3(b, nir_channel(b, b0, 0), nir_channel(b, b0, 1),
                              nir_channel(b, b0, 2)),
         .root_max = nir_vec3(b, nir_channel(b, b0, 3), nir_channel(b, b1, 0),
                              nir_channel(b, b1, 1)),
      };
      m5_scs_store(b, nir_vec4(b, hk_m5_rt_setup_with_kz(b, &ray, kz),
                               nir_imm_int(b, 0), tmin_hw, nir_imm_int(b, 0)),
                   nir_iadd_imm(b, s3_base, 32));

      /* Launch M5 hardware traversal and wait for completion/suspension. */
      nir_intersect_ray_agx(b, nir_imm_int64(b, 0), nir_u2u64(b, as_id),
                            nir_imm_int(b, HK_M5_RT_INTERSECT_CONFIG),
                            nir_imm_int(b, 0), lane);
      nir_def *wait_b = nir_load_scs_base_agx(
         b, 1, 16, nir_iadd_imm(b, s10_hdr, HK_M5_RT_S10_WAIT_B),
         .base = 0, .format = PIPE_FORMAT_R8_UINT,
         .component = 4, .flags = 13);
      nir_def *s10_warp_done = nir_bcsel(b, nir_ieq_imm(b, nir_u2u32(b, wait_b), 0xdead),
                                         nir_imm_int(b, 0), s10_warp);
      nir_def *s10_hdr_done = nir_iadd(b, s10_warp_done, nir_ishl_imm(b, s10_lane, 4));

      const bool no_hw_cands =
         !site->needs_candidates ||
         (site->no_nonopaque_triangles && !site->needs_aabb);
      nir_def *status =
         m5_scs_load(b, 1, nir_iadd_imm(b, s10_hdr_done, HK_M5_RT_S10_STATUS_B));
      nir_def *cand_cnt = no_hw_cands
                             ? nir_imm_int(b, 0)
                             : nir_iand_imm(b, status, HK_M5_RT_S10_CAND_MASK);
      nir_def *suspended = nir_test_mask(b, status, HK_M5_RT_S10_SUSPENDED);
      nir_def *new_committed = nir_test_mask(b, status, HK_M5_RT_S10_NEW_COMMITTED);
      nir_def *term_first =
         nir_test_mask(b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
      nir_def *term_opaque = nir_iand(b, new_committed, term_first);

      if (vars->needs_sw) {
         nir_def *overflow =
            no_hw_cands ? nir_imm_false(b)
                        : nir_test_mask(b, status, HK_M5_RT_S10_OVERFLOW);
         nir_def *need_sw = nir_iand(b, overflow, nir_inot(b, term_opaque));
         nir_push_if(b, need_sw);
         rq_store(b, index, vars->hw_state, nir_imm_int(b, M5_HW_SW));
         nir_push_else(b, NULL);
      }
      {
         nir_push_if(b, new_committed);
         {
            struct m5_hit_vars *cl = &vars->closest;
            rq_store(b, index, cl->kind, nir_imm_int(b, M5_HIT_TRIANGLE));
            rq_store(b, index, cl->opaque, nir_imm_true(b));
            nir_def *s10_comm_done = NULL;
            if (site->committed_c0_full || site->committed_c0_t || site->committed_c1) {
               s10_comm_done = nir_iadd_imm(
                  b, nir_iadd(b, s10_warp_done, nir_ishl_imm(b, s10_lane, 5)),
                  HK_M5_RT_S10_COMMITTED_B);
            }
            if (site->committed_c0_full || site->committed_c0_t) {
               nir_def *c0 = m5_scs_load(
                  b, site->committed_c0_full ? 4 : 1, s10_comm_done);
               nir_def *hit_t = site->committed_c0_full ? nir_channel(b, c0, 0) : c0;
               nir_def *hit_t_s;
               nir_push_if(b, dir_sub);
               {
                  hit_t_s = nir_fmul_imm(b, hit_t, M5_SUBNORMAL_DIR_SCALE);
               }
               nir_pop_if(b, NULL);
               rq_store(b, index, cl->t, nir_if_phi(b, hit_t_s, hit_t));
               if (site->committed_c0_full) {
                  rq_store(b, index, cl->barycentrics,
                           nir_vec2(b, nir_channel(b, c0, 1), nir_channel(b, c0, 2)));
                  rq_store(b, index, cl->primitive, nir_channel(b, c0, 3));
               }
            }
            if (site->committed_c1) {
               nir_def *c1 = m5_scs_load(
                  b, 4, nir_iadd_imm(b, s10_comm_done, 16));
               rq_store(b, index, cl->geometry, nir_channel(b, c1, 0));
               rq_store(b, index, cl->frontface,
                        nir_test_mask(b, nir_channel(b, c1, 1),
                                      HK_M5_RT_CAND_FRONTFACE));
               rq_store(b, index, cl->instance, m5_unpack_s10_inst(b, c1));
               rq_store(b, index, cl->leaf_tag, m5_unpack_s10_leaf_tag(b, c1));
            }
         }
         nir_pop_if(b, NULL);

         nir_def *no_cands =
            no_hw_cands ? nir_imm_true(b) : nir_ieq_imm(b, cand_cnt, 0);
         nir_def *done = nir_ior(
            b, nir_iand(b, no_cands, nir_inot(b, suspended)), term_opaque);
         nir_push_if(b, done);
         {
            rq_store(b, index, vars->active, nir_imm_false(b));
         }
         nir_push_else(b, NULL);
         {
            nir_def *meta;
            if (no_hw_cands) {
               meta = nir_bcsel(b, dir_sub,
                                nir_imm_int(b, M5_HW_META_DIR_SUB),
                                nir_imm_int(b, 0));
            } else {
               meta = nir_ishl_imm(b, cand_cnt, M5_HW_META_CNT_SHIFT);
               meta = nir_bcsel(b, suspended,
                                nir_ior_imm(b, meta, M5_HW_META_SUSPENDED), meta);
               meta = nir_bcsel(b, dir_sub,
                                nir_ior_imm(b, meta, M5_HW_META_DIR_SUB), meta);
               if (site->needs_aabb) {
                  meta = nir_bcsel(b, dir_zero,
                                   nir_ior_imm(b, meta, M5_HW_META_DIR_ZERO), meta);
               }
            }
            rq_store(b, index, vars->hw_meta, meta);
            if (vars->hw_state)
               rq_store(b, index, vars->hw_state, nir_imm_int(b, M5_HW_DRAIN));
            if (vars->hw_owner)
               nir_store_var(b, vars->hw_owner, m5_hw_qid(b, index, vars), 0x1);
         }
         nir_pop_if(b, NULL);
      }
      if (vars->needs_sw)
         nir_pop_if(b, NULL);
   }
   nir_push_else(b, NULL);
   {
      if (vars->needs_sw) {
         rq_store(b, index, vars->hw_state, nir_imm_int(b, M5_HW_SW));
      } else {
         rq_store(b, index, vars->active, nir_imm_false(b));
      }
   }
   nir_pop_if(b, NULL);
}

static nir_def *
m5_scale_t_from_hw(nir_builder *b, nir_def *t, nir_def *meta)
{
   nir_def *dir_sub = nir_test_mask(b, meta, M5_HW_META_DIR_SUB);
   return nir_bcsel(b, dir_sub, nir_fmul_imm(b, t, M5_SUBNORMAL_DIR_SCALE), t);
}

static void
m5_hw_drain(nir_builder *b, struct m5_proceed *p,
            const struct m5_rq_site *site,
            const struct hk_m5_rt_hw_config *hw)
{
   struct m5_rq_vars *vars = p->vars;
   nir_def *index = p->index;
   nir_def *lane = nir_u2u32(b, nir_load_scs_thread_index_agx(b));
   nir_def *s10_warp = nir_iadd_imm(
      b, nir_ishl_imm(b, nir_iand_imm(b, lane, ~31u),
                      m5_hw_s10_stride_shift(hw)),
      hw->stacks_end);
   nir_def *s10_lane = nir_iand_imm(b, lane, 31u);
   nir_def *s10_hdr = nir_iadd(b, s10_warp, nir_ishl_imm(b, s10_lane, 4));
   nir_def *tmin = rq_load(b, index, vars->tmin);

   const bool no_hw_cands =
      !site->needs_candidates ||
      (site->no_nonopaque_triangles && !site->needs_aabb);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *meta = rq_load(b, index, vars->hw_meta);
      nir_def *idx = NULL;
      if (!no_hw_cands) {
         idx = nir_iand_imm(b, meta, M5_HW_META_IDX_MASK);
         nir_def *cnt = nir_ubitfield_extract_imm(b, meta, M5_HW_META_CNT_SHIFT, 8);
         nir_push_if(b, nir_uge(b, idx, cnt));
      }
      {
         if (!no_hw_cands)
            nir_push_if(b, nir_test_mask(b, meta, M5_HW_META_SUSPENDED));
         {
            /* Resume suspended M5 hardware traversal: push updated tmax and
             * reset per-batch candidate/status bits without touching s3[7],
             * s5, or s6. */
            nir_def *dir_sub = nir_test_mask(b, meta, M5_HW_META_DIR_SUB);
            nir_def *cl_t = rq_load(b, index, vars->closest.t);
            nir_def *cur_t_hw =
               nir_bcsel(b, dir_sub, nir_fmul_imm(b, cl_t, M5_SUBNORMAL_T_SCALE), cl_t);
            if (site->needs_aabb) {
               cur_t_hw = nir_bcsel(b, nir_test_mask(b, meta, M5_HW_META_DIR_ZERO),
                                    nir_imm_float(b, 0.0f), cur_t_hw);
            }
            nir_def *has_cl =
               nir_ine_imm(b, rq_load(b, index, vars->closest.kind), M5_HIT_NONE);
            const uint32_t base_st =
               site->visibility_only ? HK_M5_RT_S10_VISIBILITY_ONLY : 0u;
            nir_def *init_st =
               nir_bcsel(b, has_cl,
                         nir_imm_int(b, base_st | HK_M5_RT_S10_COMMITTED),
                         nir_imm_int(b, base_st));
            nir_def *s3_base = nir_iadd_imm(b, nir_ishl_imm(b, lane, 6), 0x8000u);
            m5_scs_store(b, hk_m5_rt_admit_tmax(b, cur_t_hw),
                         nir_iadd_imm(b, s3_base, 0x18));
            m5_scs_store(b, nir_vec2(b, cur_t_hw, init_st), s10_hdr);
            nir_continue_ray_agx(b, lane);
            nir_def *wait_b =
               nir_load_scs_base_agx(
                  b, 1, 16, nir_iadd_imm(b, s10_hdr, HK_M5_RT_S10_WAIT_B),
                  .base = 0, .format = PIPE_FORMAT_R8_UINT,
                  .component = 4, .flags = 13);
            nir_def *s10_warp_done =
               nir_bcsel(b, nir_ieq_imm(b, nir_u2u32(b, wait_b), 0xdead),
                         nir_imm_int(b, 0), s10_warp);
            nir_def *s10_hdr_done =
               nir_iadd(b, s10_warp_done, nir_ishl_imm(b, s10_lane, 4));

            nir_def *status =
               m5_scs_load(b, 1, nir_iadd_imm(b, s10_hdr_done, HK_M5_RT_S10_STATUS_B));
            nir_def *new_cnt = no_hw_cands
                                  ? nir_imm_int(b, 0)
                                  : nir_iand_imm(b, status, HK_M5_RT_S10_CAND_MASK);
            nir_def *new_susp = nir_test_mask(b, status, HK_M5_RT_S10_SUSPENDED);
            nir_def *new_committed =
               nir_test_mask(b, status, HK_M5_RT_S10_NEW_COMMITTED);

            nir_push_if(b, new_committed);
            {
               struct m5_hit_vars *cl = &vars->closest;
               rq_store(b, index, cl->kind, nir_imm_int(b, M5_HIT_TRIANGLE));
               rq_store(b, index, cl->opaque, nir_imm_true(b));
               nir_def *s10_comm_done = NULL;
               if (site->committed_c0_full || site->committed_c0_t || site->committed_c1) {
                  s10_comm_done = nir_iadd_imm(
                     b, nir_iadd(b, s10_warp_done, nir_ishl_imm(b, s10_lane, 5)),
                     HK_M5_RT_S10_COMMITTED_B);
               }
               if (site->committed_c0_full || site->committed_c0_t) {
                  nir_def *c0 = m5_scs_load(
                     b, site->committed_c0_full ? 4 : 1, s10_comm_done);
                  nir_def *raw_t = site->committed_c0_full ? nir_channel(b, c0, 0) : c0;
                  rq_store(b, index, cl->t, m5_scale_t_from_hw(b, raw_t, meta));
                  if (site->committed_c0_full) {
                     rq_store(b, index, cl->barycentrics,
                              nir_vec2(b, nir_channel(b, c0, 1), nir_channel(b, c0, 2)));
                     rq_store(b, index, cl->primitive, nir_channel(b, c0, 3));
                  }
               }
               if (site->committed_c1) {
                  nir_def *c1 = m5_scs_load(
                     b, 4, nir_iadd_imm(b, s10_comm_done, 16));
                  rq_store(b, index, cl->geometry, nir_channel(b, c1, 0));
                  rq_store(b, index, cl->frontface,
                           nir_test_mask(b, nir_channel(b, c1, 1),
                                         HK_M5_RT_CAND_FRONTFACE));
                  rq_store(b, index, cl->instance, m5_unpack_s10_inst(b, c1));
                  rq_store(b, index, cl->leaf_tag, m5_unpack_s10_leaf_tag(b, c1));
               }
               if (!(site->flags_analyzed &&
                     (site->flag_bits.zeros & SpvRayFlagsTerminateOnFirstHitKHRMask))) {
                  if (site->flags_analyzed &&
                      (site->flag_bits.ones & SpvRayFlagsTerminateOnFirstHitKHRMask)) {
                     rq_store(b, index, vars->active, nir_imm_false(b));
                     m5_hw_release_owner(b, index, vars);
                     nir_jump(b, nir_jump_break);
                  } else {
                     nir_def *s10_flags =
                        vars->needs_sw
                           ? rq_load(b, index, vars->flags)
                           : m5_scs_load(b, 1,
                                         nir_iadd_imm(b, s10_hdr_done,
                                                      HK_M5_RT_S10_FLAGS_B));
                     nir_push_if(b, nir_test_mask(b, s10_flags,
                                                  SpvRayFlagsTerminateOnFirstHitKHRMask));
                     {
                        rq_store(b, index, vars->active, nir_imm_false(b));
                        m5_hw_release_owner(b, index, vars);
                        nir_jump(b, nir_jump_break);
                     }
                     nir_pop_if(b, NULL);
                  }
               }
            }
            nir_pop_if(b, NULL);

            if (vars->needs_sw) {
               nir_def *new_ovf =
                  no_hw_cands ? nir_imm_false(b)
                              : nir_test_mask(b, status, HK_M5_RT_S10_OVERFLOW);
               nir_push_if(b, new_ovf);
               {
                  m5_hw_release_owner(b, index, vars);
                  rq_store(b, index, vars->pending, nir_imm_int(b, M5_ROOT_SLOT));
                  rq_store(b, index, vars->sp, nir_imm_int(b, 0));
                  rq_store(b, index, vars->blas_sp, nir_imm_int(b, M5_NONE));
                  rq_store(b, index, vars->leaf_mask, nir_imm_int(b, 0));
                  rq_store(b, index, vars->hw_state, nir_imm_int(b, M5_HW_SW));
                  nir_jump(b, nir_jump_break);
               }
               nir_pop_if(b, NULL);
            }

            if (no_hw_cands) {
               nir_push_if(b, nir_inot(b, new_susp));
               {
                  rq_store(b, index, vars->active, nir_imm_false(b));
                  m5_hw_release_owner(b, index, vars);
                  nir_jump(b, nir_jump_break);
               }
               nir_pop_if(b, NULL);
            } else {
               nir_def *next_meta = nir_iand_imm(
                  b, meta, M5_HW_META_DIR_SUB | M5_HW_META_DIR_ZERO);
               next_meta = nir_ior(b, next_meta,
                                   nir_ishl_imm(b, new_cnt, M5_HW_META_CNT_SHIFT));
               next_meta = nir_bcsel(b, new_susp,
                                     nir_ior_imm(b, next_meta, M5_HW_META_SUSPENDED),
                                     next_meta);
               rq_store(b, index, vars->hw_meta, next_meta);
            }
         }
         if (!no_hw_cands) {
            nir_push_else(b, NULL);
            {
               rq_store(b, index, vars->active, nir_imm_false(b));
               m5_hw_release_owner(b, index, vars);
               nir_jump(b, nir_jump_break);
            }
            nir_pop_if(b, NULL);
         }
      }
      if (!no_hw_cands) {
         nir_push_else(b, NULL);
         {
            rq_store(b, index, vars->hw_meta, nir_iadd_imm(b, meta, 1));
            nir_def *c_off =
               nir_iadd(b, nir_ishl_imm(b, idx, 10), nir_ishl_imm(b, s10_lane, 5));
            nir_def *c_at = nir_iadd_imm(
               b, nir_iadd(b, s10_warp, c_off), HK_M5_RT_S10_CANDS_B);
            if (site->needs_aabb) {
               nir_def *c0 = m5_scs_load(b, 4, c_at);
               nir_def *c1 = m5_scs_load(b, 4, nir_iadd_imm(b, c_at, 16));
               nir_def *cflags = nir_channel(b, c1, 1);
               nir_def *inst = m5_unpack_s10_inst(b, c1);
               if (site->no_nonopaque_triangles) {
                  /* Non-opaque triangles are statically excluded, so any
                   * surviving hardware candidate is an AABB. */
                  nir_def *tn = m5_scale_t_from_hw(b, nir_channel(b, c0, 0), meta);
                  nir_def *aabb_ok = nir_ior(
                     b, nir_test_mask(b, meta, M5_HW_META_DIR_ZERO),
                     nir_fge(b, rq_load(b, index, vars->closest.t), tn));
                  nir_push_if(b, aabb_ok);
                  {
                     struct m5_hit_vars *c = &vars->candidate;
                     rq_store(b, index, c->kind, nir_imm_int(b, M5_HIT_AABB));
                     rq_store(b, index, c->primitive, nir_channel(b, c0, 3));
                     rq_store(b, index, c->geometry, nir_channel(b, c1, 0));
                     rq_store(b, index, c->opaque,
                              nir_test_mask(b, cflags, HK_M5_RT_CAND_OPAQUE));
                     rq_store(b, index, c->frontface, nir_imm_false(b));
                     rq_store(b, index, c->instance, inst);
                     rq_store(b, index, c->leaf_tag, nir_imm_int64(b, 0));
                     nir_store_var(b, p->result, nir_imm_true(b), 0x1);
                     nir_jump(b, nir_jump_break);
                  }
                  nir_pop_if(b, NULL);
               } else {
                  nir_push_if(b, nir_test_mask(b, cflags, HK_M5_RT_CAND_IS_AABB));
                  {
                     nir_def *tn = m5_scale_t_from_hw(b, nir_channel(b, c0, 0), meta);
                     nir_def *aabb_ok = nir_ior(
                        b, nir_test_mask(b, meta, M5_HW_META_DIR_ZERO),
                        nir_fge(b, rq_load(b, index, vars->closest.t), tn));
                     nir_push_if(b, aabb_ok);
                     {
                        struct m5_hit_vars *c = &vars->candidate;
                        rq_store(b, index, c->kind, nir_imm_int(b, M5_HIT_AABB));
                        rq_store(b, index, c->primitive, nir_channel(b, c0, 3));
                        rq_store(b, index, c->geometry, nir_channel(b, c1, 0));
                        rq_store(b, index, c->opaque,
                                 nir_test_mask(b, cflags, HK_M5_RT_CAND_OPAQUE));
                        rq_store(b, index, c->frontface, nir_imm_false(b));
                        rq_store(b, index, c->instance, inst);
                        rq_store(b, index, c->leaf_tag, nir_imm_int64(b, 0));
                        nir_store_var(b, p->result, nir_imm_true(b), 0x1);
                        nir_jump(b, nir_jump_break);
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_push_else(b, NULL);
                  {
                     nir_def *t = m5_scale_t_from_hw(b, nir_channel(b, c0, 0), meta);
                     nir_def *in_iv =
                        nir_iand(b, nir_fge(b, t, tmin), m5_interval_upper(b, p, t));
                     nir_push_if(b, in_iv);
                     {
                        struct m5_hit_vars *c = &vars->candidate;
                        rq_store(b, index, c->kind, nir_imm_int(b, M5_HIT_TRIANGLE));
                        rq_store(b, index, c->t, t);
                        rq_store(b, index, c->barycentrics,
                                 nir_vec2(b, nir_channel(b, c0, 1), nir_channel(b, c0, 2)));
                        rq_store(b, index, c->primitive, nir_channel(b, c0, 3));
                        rq_store(b, index, c->geometry, nir_channel(b, c1, 0));
                        rq_store(b, index, c->frontface,
                                 nir_test_mask(b, cflags, HK_M5_RT_CAND_FRONTFACE));
                        rq_store(b, index, c->opaque, nir_imm_false(b));
                        rq_store(b, index, c->instance, inst);
                        rq_store(b, index, c->leaf_tag, m5_unpack_s10_leaf_tag(b, c1));
                        nir_store_var(b, p->result, nir_imm_true(b), 0x1);
                        nir_jump(b, nir_jump_break);
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_pop_if(b, NULL);
               }
            } else if (vars->cand_in_scs) {
               nir_def *t_raw = m5_scs_load(b, 1, c_at);
               nir_def *t = m5_scale_t_from_hw(b, t_raw, meta);
               nir_def *in_iv =
                  nir_iand(b, nir_fge(b, t, tmin), m5_interval_upper(b, p, t));
               nir_push_if(b, in_iv);
               {
                  nir_store_var(b, p->result, nir_imm_true(b), 0x1);
                  nir_jump(b, nir_jump_break);
               }
               nir_pop_if(b, NULL);
            } else {
               nir_def *c0 = m5_scs_load(b, 4, c_at);
               nir_def *t = m5_scale_t_from_hw(b, nir_channel(b, c0, 0), meta);
               nir_def *in_iv =
                  nir_iand(b, nir_fge(b, t, tmin), m5_interval_upper(b, p, t));
               nir_push_if(b, in_iv);
               {
                  nir_def *c1 = m5_scs_load(b, 4, nir_iadd_imm(b, c_at, 16));
                  nir_def *cflags = nir_channel(b, c1, 1);
                  nir_def *inst = m5_unpack_s10_inst(b, c1);
                  struct m5_hit_vars *c = &vars->candidate;
                  rq_store(b, index, c->kind, nir_imm_int(b, M5_HIT_TRIANGLE));
                  rq_store(b, index, c->t, t);
                  rq_store(b, index, c->barycentrics,
                           nir_vec2(b, nir_channel(b, c0, 1), nir_channel(b, c0, 2)));
                  rq_store(b, index, c->primitive, nir_channel(b, c0, 3));
                  rq_store(b, index, c->geometry, nir_channel(b, c1, 0));
                  rq_store(b, index, c->frontface,
                           nir_test_mask(b, cflags, HK_M5_RT_CAND_FRONTFACE));
                  rq_store(b, index, c->opaque, nir_imm_false(b));
                  rq_store(b, index, c->instance, inst);
                  rq_store(b, index, c->leaf_tag, m5_unpack_s10_leaf_tag(b, c1));
                  nir_store_var(b, p->result, nir_imm_true(b), 0x1);
                  nir_jump(b, nir_jump_break);
               }
               nir_pop_if(b, NULL);
            }
         }
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_loop(b, loop);
}

static void
m5_sw_proceed(nir_builder *b, struct m5_proceed *p)
{
   nir_def *index = p->index;
   struct m5_rq_vars *vars = p->vars;
      p->rf = m5_ray_flags(b, rq_load(b, index, vars->flags));
      nir_store_var(b, p->inv_dir, m5_inv_dir(b, rq_load(b, index, vars->trav_direction)), 0x7);

      nir_loop *loop = nir_push_loop(b);
      {
         nir_break_if(b, nir_load_var(b, p->stop));

         /* One step per iteration, as an if/else chain: the records of the
          * current leaf, else a node to visit (a root), else the stack. */
         nir_def *leaf_mask = rq_load(b, index, vars->leaf_mask);
         nir_def *pending = rq_load(b, index, vars->pending);
         nir_push_if(b, nir_ine_imm(b, leaf_mask, 0));
         {
            nir_def *bit = nir_find_lsb(b, leaf_mask);
            rq_store(b, index, vars->leaf_mask,
                     nir_iand(b, leaf_mask, nir_iadd_imm(b, leaf_mask, -1)));
            nir_push_if(b, rq_load(b, index, vars->leaf_aabbs));
            {
               m5_test_aabb(b, p, bit);
            }
            nir_push_else(b, NULL);
            {
               m5_test_triangle(b, p, bit);
            }
            nir_pop_if(b, NULL);
         }
         nir_push_else(b, NULL);
         nir_push_if(b, nir_ine_imm(b, pending, M5_NONE));
         {
            rq_store(b, index, vars->pending, nir_imm_int(b, M5_NONE));
            m5_visit_node(b, p, pending);
         }
         nir_push_else(b, NULL);
         {
            /* Back in the TLAS once its BLAS levels are done. */
            nir_def *sp = rq_load(b, index, vars->sp);
            nir_push_if(b, nir_ieq(b, sp, rq_load(b, index, vars->blas_sp)));
            {
               rq_store(b, index, vars->blas_sp, nir_imm_int(b, M5_NONE));
               rq_store(b, index, vars->base, rq_load(b, index, vars->root));
               rq_store(b, index, vars->instance, nir_imm_int64(b, 0));
               rq_store(b, index, vars->instance_flags, nir_imm_int(b, 0));
               m5_store_traversal_ray(b, p, rq_load(b, index, vars->origin),
                                      rq_load(b, index, vars->direction));
            }
            nir_pop_if(b, NULL);

            nir_push_if(b, nir_ieq_imm(b, sp, 0));
            {
               rq_store(b, index, vars->active, nir_imm_false(b));
               m5_leave(b, p);
            }
            nir_push_else(b, NULL);
            {
               nir_def *top = nir_iadd_imm(b, sp, -1);
               if (vars->short_stack) {
                  nir_push_if(b, nir_ult(b, top, rq_load(b, index, vars->stack_lo)));
                  {
                     m5_short_stack_refill(b, p, top);
                  }
                  nir_pop_if(b, NULL);

                  nir_def *slot = nir_iand_imm(b, top, M5_SHORT_STACK_ENTRIES - 1);
                  nir_def *entry = nir_load_deref(
                     b, nir_build_deref_array(b, rq_deref(b, index, vars->stack), slot));
                  nir_def *first = nir_unpack_64_2x32_split_x(b, entry);
                  nir_def *hi = nir_unpack_64_2x32_split_y(b, entry);
                  nir_def *mask = nir_iand_imm(b, hi, 0xff);
                  nir_push_if(b, nir_ieq_imm(b, mask, 0));
                  {
                     rq_store(b, index, vars->sp, top);
                  }
                  nir_push_else(b, NULL);
                  {
                     nir_def *bit = nir_find_lsb(b, mask);
                     nir_def *rest = nir_iand(b, mask, nir_iadd_imm(b, mask, -1));
                     m5_trail_set(b, index, vars, top, bit);
                     nir_store_deref(
                        b, nir_build_deref_array(b, rq_deref(b, index, vars->stack), slot),
                        nir_pack_64_2x32_split(b, first,
                                               nir_ior(b, nir_iand_imm(b, hi, ~0xffu), rest)),
                        0x1);

                     nir_push_if(b, nir_test_mask(b, hi, M5_ENTRY_INSTANCES));
                     {
                        m5_enter_instance(
                           b, p, nir_iadd(b, first, nir_imul_imm(b, bit, M5_INST_RECORD_SLOTS)));
                     }
                     nir_push_else(b, NULL);
                     {
                        rq_store(b, index, vars->pending, nir_iadd(b, first, bit));
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_pop_if(b, NULL);
               } else {
                  nir_def *entry = nir_load_deref(
                     b, nir_build_deref_array(b, rq_deref(b, index, vars->stack), top));
                  nir_def *first = nir_unpack_64_2x32_split_x(b, entry);
                  nir_def *hi = nir_unpack_64_2x32_split_y(b, entry);
                  nir_def *mask = nir_iand_imm(b, hi, 0xff);
                  nir_def *bit = nir_find_lsb(b, mask);
                  nir_def *rest = nir_iand(b, mask, nir_iadd_imm(b, mask, -1));
                  nir_push_if(b, nir_ieq_imm(b, rest, 0));
                  {
                     rq_store(b, index, vars->sp, top);
                  }
                  nir_push_else(b, NULL);
                  {
                     nir_store_deref(
                        b, nir_build_deref_array(b, rq_deref(b, index, vars->stack), top),
                        nir_pack_64_2x32_split(b, first,
                                               nir_ior(b, nir_iand_imm(b, hi, ~0xffu), rest)),
                        0x1);
                  }
                  nir_pop_if(b, NULL);

                  nir_push_if(b, nir_test_mask(b, hi, M5_ENTRY_INSTANCES));
                  {
                     m5_enter_instance(
                        b, p, nir_iadd(b, first, nir_imul_imm(b, bit, M5_INST_RECORD_SLOTS)));
                  }
                  nir_push_else(b, NULL);
                  {
                     rq_store(b, index, vars->pending, nir_iadd(b, first, bit));
                  }
                  nir_pop_if(b, NULL);
               }
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, loop);
}

static void
undef_hit_payload(nir_builder *b, nir_def *index, struct m5_hit_vars *hit,
                  bool include_t)
{
   if (include_t)
      rq_store(b, index, hit->t, nir_undef(b, 1, 32));
   rq_store(b, index, hit->primitive, nir_undef(b, 1, 32));
   rq_store(b, index, hit->geometry, nir_undef(b, 1, 32));
   rq_store(b, index, hit->barycentrics, nir_undef(b, 2, 32));
   rq_store(b, index, hit->frontface, nir_undef(b, 1, 1));
   rq_store(b, index, hit->opaque, nir_undef(b, 1, 1));
   rq_store(b, index, hit->leaf_tag, nir_undef(b, 1, 64));
}

static nir_def *
lower_rq_proceed(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                 const struct m5_rq_site *site,
                 const struct hk_m5_rt_hw_config *hw)
{
   struct m5_proceed p = {
      .index = index,
      .vars = vars,
      .result = nir_local_variable_create(b->impl, glsl_bool_type(), "rq_proceed"),
      .stop = nir_local_variable_create(b->impl, glsl_bool_type(), "rq_stop"),
      .inv_dir = nir_local_variable_create(b->impl, glsl_vector_type(GLSL_TYPE_FLOAT, 3),
                                           "rq_inv_dir"),
   };
   nir_store_var(b, p.result, nir_imm_false(b), 0x1);
   nir_store_var(b, p.stop, nir_imm_false(b), 0x1);

   /* A candidate intersection is only valid while proceed() returns true, so
    * clear and undefine it unconditionally on entry to proceed(). Doing this
    * outside the active branch prevents candidate fields from becoming
    * loop-carried across while (rayQueryProceedEXT(...)) loops. */
   if (vars->candidate.kind) {
      rq_store(b, index, vars->candidate.kind, nir_imm_int(b, M5_HIT_NONE));
      rq_store(b, index, vars->candidate.instance, nir_imm_int64(b, 0));
      undef_hit_payload(b, index, &vars->candidate, true);
   }

   nir_push_if(b, rq_load(b, index, vars->active));
   {
      if (hw) {
         if (vars->eager_launch) {
            m5_hw_drain(b, &p, site, hw);
         } else {
            nir_push_if(b, nir_ieq_imm(b, rq_load(b, index, vars->hw_state),
                                       M5_HW_LAUNCH));
            {
               m5_hw_launch(b, index, vars, site, hw);
            }
            nir_pop_if(b, NULL);

            nir_push_if(b, nir_iand(b, rq_load(b, index, vars->active),
                                    nir_ieq_imm(b, rq_load(b, index, vars->hw_state),
                                                M5_HW_DRAIN)));
            {
               m5_hw_drain(b, &p, site, hw);
            }
            nir_pop_if(b, NULL);

            if (vars->needs_sw) {
               nir_push_if(b, nir_iand(b, rq_load(b, index, vars->active),
                                       nir_ieq_imm(b, rq_load(b, index, vars->hw_state),
                                                   M5_HW_SW)));
               {
                  m5_sw_proceed(b, &p);
               }
               nir_pop_if(b, NULL);
            }
         }
      } else {
         if (vars->sw_started) {
            nir_push_if(b, nir_inot(b, rq_load(b, index, vars->sw_started)));
            {
               rq_store(b, index, vars->sw_started, nir_imm_true(b));
               rq_store(b, index, vars->base, rq_load(b, index, vars->root));
               rq_store(b, index, vars->trav_origin,
                        rq_load(b, index, vars->origin));
               rq_store(b, index, vars->trav_direction,
                        rq_load(b, index, vars->direction));
               rq_store(b, index, vars->instance, nir_imm_int64(b, 0));
               rq_store(b, index, vars->instance_flags, nir_imm_int(b, 0));
               rq_store(b, index, vars->pending, nir_imm_int(b, M5_ROOT_SLOT));
               rq_store(b, index, vars->sp, nir_imm_int(b, 0));
               m5_reset_short_stack(b, index, vars);
               rq_store(b, index, vars->blas_sp, nir_imm_int(b, M5_NONE));
               rq_store(b, index, vars->leaf_mask, nir_imm_int(b, 0));
            }
            nir_pop_if(b, NULL);
         }
         m5_sw_proceed(b, &p);
      }
   }
   nir_pop_if(b, NULL);

   return nir_load_var(b, p.result);
}

static void
lower_rq_initialize(nir_builder *b, nir_def *index, nir_intrinsic_instr *instr,
                    struct m5_rq_vars *vars, const struct m5_rq_site *site,
                    const struct hk_m5_rt_hw_config *hw)
{
   /* A descriptor holds the image address already; an address converted
    * from an integer is the structure's device address. */
   nir_def *as = nir_iand_imm(b, nir_iadd_imm(b, instr->src[1].ssa, 1023), ~UINT64_C(1023));
   rq_store(b, index, vars->root, as);
   rq_store(b, index, vars->flags, instr->src[2].ssa);
   rq_store(b, index, vars->cull_mask, nir_iand_imm(b, instr->src[3].ssa, 0xff));
   rq_store(b, index, vars->origin, instr->src[4].ssa);
   rq_store(b, index, vars->tmin, instr->src[5].ssa);
   rq_store(b, index, vars->direction, instr->src[6].ssa);

   rq_store(b, index, vars->closest.kind, nir_imm_int(b, M5_HIT_NONE));
   rq_store(b, index, vars->closest.t, instr->src[7].ssa);
   rq_store(b, index, vars->closest.instance, nir_imm_int64(b, 0));
   undef_hit_payload(b, index, &vars->closest, false);
   if (vars->candidate.kind && !vars->sw_started) {
      rq_store(b, index, vars->candidate.kind, nir_imm_int(b, M5_HIT_NONE));
      rq_store(b, index, vars->candidate.instance, nir_imm_int64(b, 0));
      undef_hit_payload(b, index, &vars->candidate, true);
   }

   if (vars->needs_sw) {
      if (vars->sw_started) {
         rq_store(b, index, vars->sw_started, nir_imm_false(b));
      } else {
         rq_store(b, index, vars->base, as);
         rq_store(b, index, vars->trav_origin, instr->src[4].ssa);
         rq_store(b, index, vars->trav_direction, instr->src[6].ssa);
         rq_store(b, index, vars->instance, nir_imm_int64(b, 0));
         rq_store(b, index, vars->instance_flags, nir_imm_int(b, 0));
         rq_store(b, index, vars->pending, nir_imm_int(b, M5_ROOT_SLOT));
         rq_store(b, index, vars->sp, nir_imm_int(b, 0));
         m5_reset_short_stack(b, index, vars);
         rq_store(b, index, vars->blas_sp, nir_imm_int(b, M5_NONE));
         rq_store(b, index, vars->leaf_mask, nir_imm_int(b, 0));
      }
   }

   /* An empty structure has a zero readiness word: it reports no hit. */
   nir_def *not_ready = nir_imm_int(b, 0);
   nir_def *ready;
   nir_push_if(b, nir_ine_imm(b, as, 0));
   {
      ready = m5_load(b, as, M5_AS_READY_B, 1, 4);
   }
   nir_pop_if(b, NULL);
   ready = nir_if_phi(b, ready, not_ready);
   nir_def *active = nir_ine_imm(b, ready, 0);
   rq_store(b, index, vars->active, active);
   if (hw) {
      m5_hw_release_owner(b, index, vars);
      if (vars->hw_state)
         rq_store(b, index, vars->hw_state, nir_imm_int(b, M5_HW_LAUNCH));
      rq_store(b, index, vars->hw_meta, nir_imm_int(b, 0));
      if (vars->eager_launch) {
         nir_push_if(b, active);
         {
            m5_hw_launch(b, index, vars, site, hw);
         }
         nir_pop_if(b, NULL);
      }
   }
}

static nir_def *
m5_hw_cand_addr(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                const struct hk_m5_rt_hw_config *hw, nir_def **out_meta)
{
   nir_def *lane = nir_u2u32(b, nir_load_scs_thread_index_agx(b));
   nir_def *s10_warp = nir_iadd_imm(
      b, nir_ishl_imm(b, nir_iand_imm(b, lane, ~31u),
                      m5_hw_s10_stride_shift(hw)),
      hw->stacks_end);
   nir_def *s10_lane = nir_iand_imm(b, lane, 31u);
   nir_def *meta = rq_load(b, index, vars->hw_meta);
   if (out_meta)
      *out_meta = meta;
   nir_def *slot = nir_iadd_imm(b, nir_iand_imm(b, meta, M5_HW_META_IDX_MASK), -1);
   nir_def *c_off = nir_iadd(b, nir_ishl_imm(b, slot, 10), nir_ishl_imm(b, s10_lane, 5));
   return nir_iadd_imm(b, nir_iadd(b, s10_warp, c_off), HK_M5_RT_S10_CANDS_B);
}

enum m5_cand_field_bit {
   M5_CAND_F_T        = 1u << 0,
   M5_CAND_F_BARY     = 1u << 1,
   M5_CAND_F_PRIM     = 1u << 2,
   M5_CAND_F_GEOM     = 1u << 3,
   M5_CAND_F_FF       = 1u << 4,
   M5_CAND_F_INST     = 1u << 5,
   M5_CAND_F_LEAF_TAG = 1u << 6,
};

#define M5_CAND_C0_FIELDS (M5_CAND_F_T | M5_CAND_F_BARY | M5_CAND_F_PRIM)
#define M5_CAND_C1_FIELDS (M5_CAND_F_GEOM | M5_CAND_F_FF | M5_CAND_F_INST | M5_CAND_F_LEAF_TAG)

/* Per-original-block cache for on-demand SCS candidate reads (`cand_in_scs`).
 * All candidate loads in a contiguous original-block segment without an
 * intervening rq_initialize/rq_proceed/rq_terminate read the exact same
 * immutable 32-byte s10 candidate record; coalescing >=2 fields into a single
 * 16-byte load_scs_indexed_agx and caching single-field loads avoids duplicate
 * SCS loads (which nir_opt_cse cannot CSE) and redundant address math. */
struct m5_scs_cand_cache {
   struct m5_rq_vars *vars;
   uint32_t seg_fields;
   nir_def *c_at;
   nir_def *meta;
   nir_def *c0;
   nir_def *c1;
   nir_def *t_raw;
   nir_def *bary;
   nir_def *prim;
   nir_def *geom;
   nir_def *ff_word;
   nir_def *inst_w;
};

static uint32_t
m5_scs_cand_fields_for_load(nir_ray_query_value val)
{
   switch (val) {
   case nir_ray_query_value_intersection_t:
      return M5_CAND_F_T;
   case nir_ray_query_value_intersection_barycentrics:
      return M5_CAND_F_BARY;
   case nir_ray_query_value_intersection_primitive_index:
      return M5_CAND_F_PRIM;
   case nir_ray_query_value_intersection_geometry_index:
      return M5_CAND_F_GEOM;
   case nir_ray_query_value_intersection_front_face:
      return M5_CAND_F_FF;
   case nir_ray_query_value_intersection_instance_address:
   case nir_ray_query_value_intersection_instance_custom_index:
   case nir_ray_query_value_intersection_instance_id:
   case nir_ray_query_value_intersection_instance_sbt_index:
   case nir_ray_query_value_intersection_object_ray_origin:
   case nir_ray_query_value_intersection_object_ray_direction:
   case nir_ray_query_value_intersection_world_to_object:
   case nir_ray_query_value_intersection_object_to_world:
      return M5_CAND_F_INST;
   case nir_ray_query_value_intersection_triangle_vertex_positions:
      return M5_CAND_F_LEAF_TAG;
   default:
      return 0;
   }
}

static void
m5_scs_cand_ensure_addr(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                        const struct hk_m5_rt_hw_config *hw,
                        struct m5_scs_cand_cache *cache)
{
   if (cache->c_at)
      return;
   cache->c_at = m5_hw_cand_addr(b, index, vars, hw, &cache->meta);
}

static nir_def *
m5_scs_cand_load_c0_vec4(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                         const struct hk_m5_rt_hw_config *hw,
                         struct m5_scs_cand_cache *cache)
{
   if (!cache->c0) {
      m5_scs_cand_ensure_addr(b, index, vars, hw, cache);
      cache->c0 = m5_scs_load(b, 4, cache->c_at);
   }
   return cache->c0;
}

static nir_def *
m5_scs_cand_load_c1_vec4(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                         const struct hk_m5_rt_hw_config *hw,
                         struct m5_scs_cand_cache *cache)
{
   if (!cache->c1) {
      m5_scs_cand_ensure_addr(b, index, vars, hw, cache);
      cache->c1 = m5_scs_load(b, 4, nir_iadd_imm(b, cache->c_at, 16));
   }
   return cache->c1;
}

static nir_def *
m5_scs_cand_load_t_raw(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                       const struct hk_m5_rt_hw_config *hw,
                       struct m5_scs_cand_cache *cache)
{
   if (cache->c0 || util_bitcount(cache->seg_fields & M5_CAND_C0_FIELDS) >= 2)
      return nir_channel(b, m5_scs_cand_load_c0_vec4(b, index, vars, hw, cache), 0);
   if (!cache->t_raw) {
      m5_scs_cand_ensure_addr(b, index, vars, hw, cache);
      cache->t_raw = m5_scs_load(b, 1, cache->c_at);
   }
   return cache->t_raw;
}

static nir_def *
m5_scs_cand_load_bary(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                      const struct hk_m5_rt_hw_config *hw,
                      struct m5_scs_cand_cache *cache)
{
   if (cache->c0 || util_bitcount(cache->seg_fields & M5_CAND_C0_FIELDS) >= 2) {
      nir_def *c0 = m5_scs_cand_load_c0_vec4(b, index, vars, hw, cache);
      return nir_vec2(b, nir_channel(b, c0, 1), nir_channel(b, c0, 2));
   }
   if (!cache->bary) {
      m5_scs_cand_ensure_addr(b, index, vars, hw, cache);
      cache->bary = m5_scs_load(b, 2, nir_iadd_imm(b, cache->c_at, 4));
   }
   return cache->bary;
}

static nir_def *
m5_scs_cand_load_prim(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                      const struct hk_m5_rt_hw_config *hw,
                      struct m5_scs_cand_cache *cache)
{
   if (cache->c0 || util_bitcount(cache->seg_fields & M5_CAND_C0_FIELDS) >= 2)
      return nir_channel(b, m5_scs_cand_load_c0_vec4(b, index, vars, hw, cache), 3);
   if (!cache->prim) {
      m5_scs_cand_ensure_addr(b, index, vars, hw, cache);
      cache->prim = m5_scs_load(b, 1, nir_iadd_imm(b, cache->c_at, 12));
   }
   return cache->prim;
}

static nir_def *
m5_scs_cand_load_geom(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                      const struct hk_m5_rt_hw_config *hw,
                      struct m5_scs_cand_cache *cache)
{
   if (cache->c1 || util_bitcount(cache->seg_fields & M5_CAND_C1_FIELDS) >= 2 ||
       (cache->seg_fields & M5_CAND_F_LEAF_TAG))
      return nir_channel(b, m5_scs_cand_load_c1_vec4(b, index, vars, hw, cache), 0);
   if (!cache->geom) {
      m5_scs_cand_ensure_addr(b, index, vars, hw, cache);
      cache->geom = m5_scs_load(b, 1, nir_iadd_imm(b, cache->c_at, 16));
   }
   return cache->geom;
}

static nir_def *
m5_scs_cand_load_ff_word(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                         const struct hk_m5_rt_hw_config *hw,
                         struct m5_scs_cand_cache *cache)
{
   if (cache->c1 || util_bitcount(cache->seg_fields & M5_CAND_C1_FIELDS) >= 2 ||
       (cache->seg_fields & M5_CAND_F_LEAF_TAG))
      return nir_channel(b, m5_scs_cand_load_c1_vec4(b, index, vars, hw, cache), 1);
   if (!cache->ff_word) {
      m5_scs_cand_ensure_addr(b, index, vars, hw, cache);
      cache->ff_word = m5_scs_load(b, 1, nir_iadd_imm(b, cache->c_at, 20));
   }
   return cache->ff_word;
}

static nir_def *
m5_scs_cand_load_inst(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                      const struct hk_m5_rt_hw_config *hw,
                      struct m5_scs_cand_cache *cache)
{
   if (cache->c1 || util_bitcount(cache->seg_fields & M5_CAND_C1_FIELDS) >= 2 ||
       (cache->seg_fields & M5_CAND_F_LEAF_TAG))
      return m5_unpack_s10_inst(b, m5_scs_cand_load_c1_vec4(b, index, vars, hw, cache));
   if (!cache->inst_w) {
      m5_scs_cand_ensure_addr(b, index, vars, hw, cache);
      cache->inst_w = m5_scs_load(b, 2, nir_iadd_imm(b, cache->c_at, 24));
   }
   return nir_pack_64_2x32_split(
      b, nir_channel(b, cache->inst_w, 0),
      nir_iand_imm(b, nir_channel(b, cache->inst_w, 1), HK_M5_RT_S10_INST_HI_MASK));
}

static void
lower_rq_confirm_intersection(nir_builder *b, nir_def *index,
                              struct m5_rq_vars *vars,
                              const struct m5_rq_site *site,
                              const struct hk_m5_rt_hw_config *hw,
                              struct m5_scs_cand_cache *cache)
{
   if (vars->cand_in_scs) {
      struct m5_hit_vars *cl = &vars->closest;
      rq_store(b, index, cl->kind, nir_imm_int(b, M5_HIT_TRIANGLE));
      rq_store(b, index, cl->opaque, nir_imm_false(b));
      if (site->committed_c0_full || site->committed_c0_t) {
         nir_def *raw_t;
         if (site->committed_c0_full) {
            nir_def *c0 = m5_scs_cand_load_c0_vec4(b, index, vars, hw, cache);
            raw_t = nir_channel(b, c0, 0);
            rq_store(b, index, cl->barycentrics,
                     nir_vec2(b, nir_channel(b, c0, 1), nir_channel(b, c0, 2)));
            rq_store(b, index, cl->primitive, nir_channel(b, c0, 3));
         } else {
            raw_t = m5_scs_cand_load_t_raw(b, index, vars, hw, cache);
         }
         rq_store(b, index, cl->t, m5_scale_t_from_hw(b, raw_t, cache->meta));
      }
      if (site->committed_c1) {
         nir_def *c1 = m5_scs_cand_load_c1_vec4(b, index, vars, hw, cache);
         rq_store(b, index, cl->geometry, nir_channel(b, c1, 0));
         rq_store(b, index, cl->frontface,
                  nir_test_mask(b, nir_channel(b, c1, 1),
                                HK_M5_RT_CAND_FRONTFACE));
         rq_store(b, index, cl->instance, m5_unpack_s10_inst(b, c1));
         rq_store(b, index, cl->leaf_tag, m5_unpack_s10_leaf_tag(b, c1));
      }
   } else {
      copy_hit(b, index, &vars->closest, &vars->candidate);
   }
   terminate_on_first_hit(b, index, vars, site, hw);
}

static void
lower_rq_generate_intersection(nir_builder *b, nir_def *index,
                               nir_intrinsic_instr *instr,
                               struct m5_rq_vars *vars,
                               const struct m5_rq_site *site,
                               const struct hk_m5_rt_hw_config *hw)
{
   nir_def *t = instr->src[1].ssa;
   nir_push_if(b, nir_iand(b, nir_fge(b, t, rq_load(b, index, vars->tmin)),
                           nir_fge(b, rq_load(b, index, vars->closest.t), t)));
   {
      copy_hit(b, index, &vars->closest, &vars->candidate);
      rq_store(b, index, vars->closest.t, t);
      terminate_on_first_hit(b, index, vars, site, hw);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
m5_load_hit_instance(nir_builder *b, nir_def *index, struct m5_rq_vars *vars,
                     bool committed, const struct hk_m5_rt_hw_config *hw,
                     struct m5_scs_cand_cache *cache)
{
   if (!committed && vars->cand_in_scs)
      return m5_scs_cand_load_inst(b, index, vars, hw, cache);
   struct m5_hit_vars *hit = committed ? &vars->closest : &vars->candidate;
   return rq_load(b, index, hit->instance);
}

static nir_def *
lower_rq_load(nir_builder *b, nir_def *index, nir_intrinsic_instr *instr,
              struct m5_rq_vars *vars, const struct hk_m5_rt_hw_config *hw,
              struct m5_scs_cand_cache *cache)
{
   bool committed = nir_intrinsic_committed(instr);
   bool scs_cand = !committed && vars->cand_in_scs;
   struct m5_hit_vars *hit = committed ? &vars->closest : &vars->candidate;
   unsigned column = nir_intrinsic_column(instr);

   switch (nir_intrinsic_ray_query_value(instr)) {
   case nir_ray_query_value_flags:
      return rq_load(b, index, vars->flags);
   case nir_ray_query_value_tmin:
      return rq_load(b, index, vars->tmin);
   case nir_ray_query_value_world_ray_origin:
      return rq_load(b, index, vars->origin);
   case nir_ray_query_value_world_ray_direction:
      return rq_load(b, index, vars->direction);
   case nir_ray_query_value_intersection_type: {
      if (scs_cand)
         return nir_imm_int(b, 0); /* triangle candidate */
      nir_def *kind = rq_load(b, index, hit->kind);
      /* Candidates are triangle (0) or AABB (1); committed hits none (0),
       * triangle (1) or generated (2). */
      return committed ? kind : nir_iadd_imm(b, kind, -1);
   }
   case nir_ray_query_value_intersection_t:
      if (scs_cand) {
         nir_def *t_raw = m5_scs_cand_load_t_raw(b, index, vars, hw, cache);
         return m5_scale_t_from_hw(b, t_raw, cache->meta);
      }
      return rq_load(b, index, hit->t);
   case nir_ray_query_value_intersection_primitive_index:
      if (scs_cand)
         return m5_scs_cand_load_prim(b, index, vars, hw, cache);
      return rq_load(b, index, hit->primitive);
   case nir_ray_query_value_intersection_geometry_index:
      if (scs_cand)
         return m5_scs_cand_load_geom(b, index, vars, hw, cache);
      return rq_load(b, index, hit->geometry);
   case nir_ray_query_value_intersection_barycentrics:
      if (scs_cand)
         return m5_scs_cand_load_bary(b, index, vars, hw, cache);
      return rq_load(b, index, hit->barycentrics);
   case nir_ray_query_value_intersection_front_face:
      if (scs_cand) {
         return nir_test_mask(b, m5_scs_cand_load_ff_word(b, index, vars, hw, cache),
                              HK_M5_RT_CAND_FRONTFACE);
      }
      return rq_load(b, index, hit->frontface);
   case nir_ray_query_value_intersection_candidate_aabb_opaque:
      if (vars->cand_in_scs)
         return nir_imm_false(b);
      return nir_iand(b, rq_load(b, index, vars->candidate.opaque),
                      nir_ieq_imm(b, rq_load(b, index, vars->candidate.kind), M5_HIT_AABB));
   case nir_ray_query_value_intersection_instance_address:
      return m5_load_hit_instance(b, index, vars, committed, hw, cache);
   case nir_ray_query_value_intersection_instance_custom_index:
      return nir_iand_imm(b, m5_load_instance(b, m5_load_hit_instance(b, index, vars, committed, hw, cache),
                                              M5_INST_CUSTOM_B, 1),
                          0xffffff);
   case nir_ray_query_value_intersection_instance_id:
      return m5_load_instance(b, m5_load_hit_instance(b, index, vars, committed, hw, cache),
                              M5_INST_INDEX_B, 1);
   case nir_ray_query_value_intersection_instance_sbt_index: {
      nir_def *instance = m5_load_hit_instance(b, index, vars, committed, hw, cache);
      return nir_iand_imm(b, m5_load_transform_entry(b, instance, M5_XFORM_SBT_B, 1, 16),
                          0xffffff);
   }
   case nir_ray_query_value_intersection_object_ray_origin: {
      nir_def *instance = m5_load_hit_instance(b, index, vars, committed, hw, cache);
      return m5_transform_by_wto(b, instance, rq_load(b, index, vars->origin), true);
   }
   case nir_ray_query_value_intersection_object_ray_direction: {
      nir_def *instance = m5_load_hit_instance(b, index, vars, committed, hw, cache);
      return m5_transform_by_wto(b, instance, rq_load(b, index, vars->direction), false);
   }
   case nir_ray_query_value_intersection_world_to_object:
      return m5_wto_column(b, m5_load_hit_instance(b, index, vars, committed, hw, cache), column);
   case nir_ray_query_value_intersection_object_to_world: {
      nir_def *instance = m5_load_hit_instance(b, index, vars, committed, hw, cache);
      return m5_load_transform_entry(b, instance, 12 * column, 3, 4);
   }
   case nir_ray_query_value_intersection_triangle_vertex_positions: {
      nir_def *leaf_tag;
      if (scs_cand) {
         nir_def *c1 = m5_scs_cand_load_c1_vec4(b, index, vars, hw, cache);
         leaf_tag = m5_unpack_s10_leaf_tag(b, c1);
      } else {
         leaf_tag = rq_load(b, index, hit->leaf_tag);
      }
      return m5_load_tri_vertex(b, leaf_tag, column);
   }
   default:
      UNREACHABLE("Invalid nir_ray_query_value");
   }
}

struct m5_rq_usage {
   bool uses_confirm;
   bool uses_generate;
   bool uses_cand_load;
   bool uses_cand_aabb_opaque;
   bool uses_comm_c0_full;
   bool uses_comm_c0_t;
   bool uses_comm_c1;
   bool proceed_observable;
   bool all_proceeds_ignore_aabb;
   bool all_inits_eager;
   bool all_inits_skip_aabbs;
   bool all_inits_no_nonopaque;
   bool flags_analyzed;
   struct hk_m5_rt_flag_bits flag_bits;
   unsigned num_inits;
};

static bool
m5_flags_guarantee_skip_aabbs(nir_scalar s, unsigned depth)
{
   if (depth > 8 || !s.def || s.def->bit_size != 32 ||
       s.comp >= s.def->num_components)
      return false;
   s = nir_scalar_chase_movs(s);
   if (!s.def || s.def->bit_size != 32 || s.comp >= s.def->num_components)
      return false;
   if (nir_scalar_is_const(s))
      return (nir_scalar_as_uint(s) & SpvRayFlagsSkipAABBsKHRMask) != 0;
   if (!nir_scalar_is_alu(s))
      return false;
   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_ior) {
      return m5_flags_guarantee_skip_aabbs(nir_scalar_chase_alu_src(s, 0),
                                           depth + 1) ||
             m5_flags_guarantee_skip_aabbs(nir_scalar_chase_alu_src(s, 1),
                                           depth + 1);
   }
   if (op == nir_op_bcsel) {
      return m5_flags_guarantee_skip_aabbs(nir_scalar_chase_alu_src(s, 1),
                                           depth + 1) &&
             m5_flags_guarantee_skip_aabbs(nir_scalar_chase_alu_src(s, 2),
                                           depth + 1);
   }
   return false;
}

static struct m5_rq_usage
m5_rq_usage_init(void)
{
   return (struct m5_rq_usage){
      .all_proceeds_ignore_aabb = true,
      .all_inits_eager = true,
      .all_inits_skip_aabbs = true,
      .all_inits_no_nonopaque = true,
   };
}

static void
analyze_all_query_usages(nir_shader *shader, struct hash_table *usage_ht);

static struct m5_rq_site
m5_site_from_usage(const struct m5_rq_usage *u)
{
   struct m5_rq_site s = {0};
   s.needs_candidates =
      u->uses_confirm || u->uses_generate || u->uses_cand_load || u->proceed_observable;
   const bool skip_aabbs = u->num_inits > 0 && u->all_inits_skip_aabbs;
   s.needs_aabb = s.needs_candidates &&
      (u->uses_generate || u->uses_cand_aabb_opaque ||
       (!u->all_proceeds_ignore_aabb && !skip_aabbs));
   s.committed_c0_full = u->uses_comm_c0_full;
   /* Stage-B may suspend a ray with no candidate at all, and the resume writes
    * closest.t back as the ray maximum: without the committed t it would admit
    * a farther triangle over the committed one. */
   s.committed_c0_t = u->uses_comm_c0_t || u->uses_comm_c1 || s.needs_candidates;
   s.committed_c1 = u->uses_comm_c1;
   s.flags_analyzed = u->flags_analyzed;
   s.flag_bits = u->flag_bits;
   bool no_no_opaque =
      (u->num_inits > 0 && u->all_inits_no_nonopaque) ||
      (u->flags_analyzed &&
       (u->flag_bits.zeros & SpvRayFlagsNoOpaqueKHRMask) != 0 &&
       (u->flag_bits.ones & (SpvRayFlagsOpaqueKHRMask |
                             SpvRayFlagsCullNoOpaqueKHRMask |
                             SpvRayFlagsSkipTrianglesKHRMask)) != 0);
   s.no_nonopaque_triangles = !s.needs_candidates || no_no_opaque;
   s.visibility_only =
      !s.needs_candidates &&
      !u->uses_comm_c0_full && !u->uses_comm_c0_t && !u->uses_comm_c1 &&
      s.flags_analyzed &&
      (s.flag_bits.ones & SpvRayFlagsTerminateOnFirstHitKHRMask) != 0 &&
      s.no_nonopaque_triangles;
   return s;
}

static bool
bitset_words_equal(const BITSET_WORD *a, const BITSET_WORD *b, unsigned words)
{
   for (unsigned w = 0; w < words; ++w) {
      if (a[w] != b[w])
         return false;
   }
   return true;
}

static bool
bitset_words_intersect(const BITSET_WORD *a, const BITSET_WORD *b, unsigned words)
{
   for (unsigned w = 0; w < words; ++w) {
      if (a[w] & b[w])
         return true;
   }
   return false;
}

static bool
bitset_words_any(const BITSET_WORD *a, unsigned words)
{
   for (unsigned w = 0; w < words; ++w) {
      if (a[w])
         return true;
   }
   return false;
}

/* Split a single scalar ray-query variable that has multiple rq_initialize
 * sites into one variable per initialization whenever forward reaching
 * definitions prove every non-init rq_* use is reached by a unique
 * rq_initialize (and never from function entry). m5_coalesce_disjoint_ray_queries()
 * immediately records each split variable's narrow usage facts in site_ht and
 * coalesces the disjoint ranges back onto a single variable. */
static void
m5_split_disjoint_ray_query_inits(nir_shader *shader)
{
   if (exec_list_length(&shader->functions) != 1)
      return;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return;

   void *mem_ctx = ralloc_context(NULL);
   unsigned nq = 0;
   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query && !glsl_type_is_array(var->type))
         nq++;
   }
   nir_foreach_variable_in_list(var, &impl->locals) {
      if (var->data.ray_query && !glsl_type_is_array(var->type))
         nq++;
   }
   if (nq == 0) {
      ralloc_free(mem_ctx);
      return;
   }

   nir_variable **qvars = ralloc_array(mem_ctx, nir_variable *, nq);
   bool *eligible = ralloc_array(mem_ctx, bool, nq);
   unsigned *init_counts = rzalloc_array(mem_ctx, unsigned, nq);
   struct hash_table *var_idx_ht = _mesa_pointer_hash_table_create(mem_ctx);
   unsigned idx = 0;
   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query && !glsl_type_is_array(var->type)) {
         qvars[idx] = var;
         eligible[idx] = true;
         _mesa_hash_table_insert(var_idx_ht, var, (void *)(uintptr_t)(idx + 1));
         idx++;
      }
   }
   nir_foreach_variable_in_list(var, &impl->locals) {
      if (var->data.ray_query && !glsl_type_is_array(var->type)) {
         qvars[idx] = var;
         eligible[idx] = true;
         _mesa_hash_table_insert(var_idx_ht, var, (void *)(uintptr_t)(idx + 1));
         idx++;
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type != nir_deref_type_var)
               continue;
            struct hash_entry *e = _mesa_hash_table_search(var_idx_ht, d->var);
            if (!e)
               continue;
            unsigned q = (unsigned)(uintptr_t)e->data - 1u;
            nir_foreach_use(src, &d->def) {
               nir_instr *u = nir_src_use_instr(src);
               if (u->type != nir_instr_type_intrinsic ||
                   !nir_intrinsic_is_ray_query(nir_instr_as_intrinsic(u)->intrinsic) ||
                   src != &nir_instr_as_intrinsic(u)->src[0]) {
                  eligible[q] = false;
                  break;
               }
            }
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_rq_initialize)
               continue;
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (!d || d->deref_type != nir_deref_type_var)
               continue;
            struct hash_entry *e = _mesa_hash_table_search(var_idx_ht, d->var);
            if (e)
               init_counts[(unsigned)(uintptr_t)e->data - 1u]++;
         }
      }
   }

   nir_index_blocks(impl);
   unsigned nb = impl->num_blocks;
   unsigned entry_idx = nir_start_block(impl)->index;
   bool any_split = false;

   for (unsigned q = 0; q < nq; ++q) {
      if (!eligible[q] || init_counts[q] < 2)
         continue;
      nir_variable *var = qvars[q];
      unsigned k_inits = init_counts[q];
      unsigned words = BITSET_WORDS(k_inits + 1);
      void *vctx = ralloc_context(mem_ctx);

      struct hash_table *init_ht = _mesa_pointer_hash_table_create(vctx);
      unsigned next_init = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_rq_initialize)
               continue;
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (d && d->deref_type == nir_deref_type_var && d->var == var) {
               _mesa_hash_table_insert(init_ht, intr,
                                       (void *)(uintptr_t)(++next_init));
            }
         }
      }
      assert(next_init == k_inits);

      BITSET_WORD *reach_in = rzalloc_array(vctx, BITSET_WORD, nb * words);
      BITSET_WORD *reach_out = rzalloc_array(vctx, BITSET_WORD, nb * words);
      BITSET_WORD *cur = rzalloc_array(vctx, BITSET_WORD, words);
      BITSET_SET(reach_in + entry_idx * words, 0);

      bool changed;
      do {
         changed = false;
         nir_foreach_block(block, impl) {
            BITSET_WORD *in = reach_in + block->index * words;
            if (!bitset_words_any(in, words))
               continue;
            __bitset_copy(cur, in, words);
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_rq_initialize)
                  continue;
               struct hash_entry *ie = _mesa_hash_table_search(init_ht, intr);
               if (ie) {
                  __bitset_zero(cur, words);
                  BITSET_SET(cur, (unsigned)(uintptr_t)ie->data);
               }
            }
            BITSET_WORD *out = reach_out + block->index * words;
            if (!bitset_words_equal(out, cur, words)) {
               __bitset_copy(out, cur, words);
               for (unsigned s = 0; s < 2; ++s) {
                  nir_block *succ = block->successors[s];
                  if (!succ || succ == impl->end_block)
                     continue;
                  BITSET_WORD *sin = reach_in + succ->index * words;
                  for (unsigned w = 0; w < words; ++w) {
                     BITSET_WORD nw = sin[w] | out[w];
                     if (nw != sin[w]) {
                        sin[w] = nw;
                        changed = true;
                     }
                  }
               }
            }
         }
      } while (changed);

      struct hash_table *owner_ht = _mesa_pointer_hash_table_create(vctx);
      bool can_split = true;
      nir_foreach_block(block, impl) {
         if (!can_split)
            break;
         __bitset_copy(cur, reach_in + block->index * words, words);
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_is_ray_query(intr->intrinsic))
               continue;
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (!d || d->deref_type != nir_deref_type_var || d->var != var)
               continue;
            if (intr->intrinsic == nir_intrinsic_rq_initialize) {
               struct hash_entry *ie = _mesa_hash_table_search(init_ht, intr);
               assert(ie);
               __bitset_zero(cur, words);
               BITSET_SET(cur, (unsigned)(uintptr_t)ie->data);
               _mesa_hash_table_insert(owner_ht, intr, ie->data);
            } else {
               if (BITSET_TEST(cur, 0)) {
                  can_split = false;
                  break;
               }
               unsigned found = 0;
               unsigned cnt = 0;
               for (unsigned w = 0; w < words; ++w) {
                  BITSET_WORD mask = cur[w];
                  while (mask) {
                     unsigned bit = ffs(mask) - 1;
                     found = w * BITSET_WORDBITS + bit;
                     cnt++;
                     mask &= mask - 1;
                  }
               }
               if (cnt != 1) {
                  can_split = false;
                  break;
               }
               _mesa_hash_table_insert(owner_ht, intr, (void *)(uintptr_t)found);
            }
         }
      }

      if (can_split) {
         nir_variable **split_vars = ralloc_array(vctx, nir_variable *, k_inits);
         for (unsigned k = 0; k < k_inits; ++k) {
            split_vars[k] = nir_local_variable_create(
               impl, glsl_uint64_t_type(), "rt.query.split");
            split_vars[k]->data.ray_query = true;
         }
         nir_builder b = nir_builder_create(impl);
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               struct hash_entry *oe = _mesa_hash_table_search(owner_ht, intr);
               if (!oe)
                  continue;
               unsigned owner = (unsigned)(uintptr_t)oe->data - 1u;
               b.cursor = nir_before_instr(instr);
               nir_deref_instr *nd = nir_build_deref_var(&b, split_vars[owner]);
               nir_src_rewrite(&intr->src[0], &nd->def);
            }
         }
         any_split = true;
      }

      ralloc_free(vctx);
   }

   if (any_split) {
      nir_remove_dead_derefs(shader);
      nir_remove_dead_variables(shader,
                                nir_var_shader_temp | nir_var_function_temp,
                                NULL);
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   ralloc_free(mem_ctx);
}

/* Coalesce scalar ray-query variables whose live ranges do not interfere via
 * exact backward CFG dataflow liveness (including inside loops). */
static void
m5_coalesce_disjoint_ray_queries(nir_shader *shader, struct hash_table *site_ht)
{
   if (exec_list_length(&shader->functions) != 1)
      return;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return;

   void *mem_ctx = ralloc_context(NULL);
   unsigned n = 0;
   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query && !glsl_type_is_array(var->type))
         n++;
   }
   nir_foreach_variable_in_list(var, &impl->locals) {
      if (var->data.ray_query && !glsl_type_is_array(var->type))
         n++;
   }
   if (n < 2) {
      ralloc_free(mem_ctx);
      return;
   }

   nir_variable **qvars = ralloc_array(mem_ctx, nir_variable *, n);
   struct hash_table *var_idx_ht = _mesa_pointer_hash_table_create(mem_ctx);
   unsigned words = BITSET_WORDS(n);
   BITSET_WORD *eligible = rzalloc_array(mem_ctx, BITSET_WORD, words);
   unsigned vi = 0;
   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query && !glsl_type_is_array(var->type)) {
         qvars[vi] = var;
         BITSET_SET(eligible, vi);
         _mesa_hash_table_insert(var_idx_ht, var, (void *)(uintptr_t)(vi + 1));
         vi++;
      }
   }
   nir_foreach_variable_in_list(var, &impl->locals) {
      if (var->data.ray_query && !glsl_type_is_array(var->type)) {
         qvars[vi] = var;
         BITSET_SET(eligible, vi);
         _mesa_hash_table_insert(var_idx_ht, var, (void *)(uintptr_t)(vi + 1));
         vi++;
      }
   }

   /* Only coalesce variables whose derefs are exclusively direct rq_* ops. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *d = nir_instr_as_deref(instr);
         if (d->deref_type != nir_deref_type_var)
            continue;
         struct hash_entry *e = _mesa_hash_table_search(var_idx_ht, d->var);
         if (!e)
            continue;
         unsigned q = (unsigned)(uintptr_t)e->data - 1u;
         nir_foreach_use(src, &d->def) {
            nir_instr *u = nir_src_use_instr(src);
            if (u->type != nir_instr_type_intrinsic ||
                !nir_intrinsic_is_ray_query(nir_instr_as_intrinsic(u)->intrinsic) ||
                src != &nir_instr_as_intrinsic(u)->src[0]) {
               BITSET_CLEAR(eligible, q);
               break;
            }
         }
      }
   }

   nir_index_blocks(impl);
   unsigned nb = impl->num_blocks;
   BITSET_WORD *live_in = rzalloc_array(mem_ctx, BITSET_WORD, nb * words);
   BITSET_WORD *live_out = rzalloc_array(mem_ctx, BITSET_WORD, nb * words);
   BITSET_WORD *live = rzalloc_array(mem_ctx, BITSET_WORD, words);

   bool changed;
   do {
      changed = false;
      nir_foreach_block_reverse(block, impl) {
         __bitset_zero(live, words);
         for (unsigned s = 0; s < 2; ++s) {
            if (block->successors[s] && block->successors[s] != impl->end_block)
               __bitset_or(live, live, live_in + block->successors[s]->index * words, words);
         }
         __bitset_copy(live_out + block->index * words, live, words);
         nir_foreach_instr_reverse(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_is_ray_query(intr->intrinsic))
               continue;
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (!d || d->deref_type != nir_deref_type_var)
               continue;
            struct hash_entry *e = _mesa_hash_table_search(var_idx_ht, d->var);
            if (!e)
               continue;
            unsigned q = (unsigned)(uintptr_t)e->data - 1u;
            if (!BITSET_TEST(eligible, q))
               continue;
            if (intr->intrinsic == nir_intrinsic_rq_initialize)
               BITSET_CLEAR(live, q);
            else
               BITSET_SET(live, q);
         }
         BITSET_WORD *lin = live_in + block->index * words;
         if (!bitset_words_equal(live, lin, words)) {
            __bitset_copy(lin, live, words);
            changed = true;
         }
      }
   } while (changed);

   BITSET_WORD *interfere = rzalloc_array(mem_ctx, BITSET_WORD, n * words);
   nir_foreach_block_reverse(block, impl) {
      __bitset_copy(live, live_out + block->index * words, words);
      nir_foreach_instr_reverse(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!nir_intrinsic_is_ray_query(intr->intrinsic))
            continue;
         nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
         if (!d || d->deref_type != nir_deref_type_var)
            continue;
         struct hash_entry *e = _mesa_hash_table_search(var_idx_ht, d->var);
         if (!e)
            continue;
         unsigned q = (unsigned)(uintptr_t)e->data - 1u;
         if (!BITSET_TEST(eligible, q))
            continue;
         if (intr->intrinsic == nir_intrinsic_rq_initialize)
            BITSET_CLEAR(live, q);
         else
            BITSET_SET(live, q);
         BITSET_WORD *iq = interfere + q * words;
         for (unsigned w = 0; w < words; ++w) {
            BITSET_WORD others = live[w];
            if (w == BITSET_BITWORD(q))
               others &= ~BITSET_BIT(q);
            iq[w] |= others;
            while (others) {
               unsigned bit = ffs(others) - 1;
               unsigned r = w * BITSET_WORDBITS + bit;
               BITSET_SET(interfere + r * words, q);
               others &= others - 1;
            }
         }
      }
   }
   /* Queries live at entry also mutually interfere. */
   BITSET_WORD *entry_live = live_in + nir_start_block(impl)->index * words;
   for (unsigned i = 0; i < n; ++i) {
      if (!BITSET_TEST(entry_live, i))
         continue;
      BITSET_WORD *ii = interfere + i * words;
      for (unsigned w = 0; w < words; ++w) {
         BITSET_WORD others = entry_live[w];
         if (w == BITSET_BITWORD(i))
            others &= ~BITSET_BIT(i);
         ii[w] |= others;
      }
   }

   nir_variable **rep = ralloc_array(mem_ctx, nir_variable *, n);
   unsigned *group_leader = ralloc_array(mem_ctx, unsigned, n);
   BITSET_WORD *group_mask = rzalloc_array(mem_ctx, BITSET_WORD, n * words);
   unsigned ngroups = 0;
   bool merged = false;
   for (unsigned i = 0; i < n; ++i) {
      if (!BITSET_TEST(eligible, i)) {
         rep[i] = qvars[i];
         continue;
      }
      unsigned g = 0;
      for (; g < ngroups; ++g) {
         if (!bitset_words_intersect(group_mask + g * words,
                                     interfere + i * words, words))
            break;
      }
      if (g == ngroups) {
         rep[i] = qvars[i];
         group_leader[ngroups] = i;
         BITSET_SET(group_mask + ngroups * words, i);
         ngroups++;
      } else {
         rep[i] = qvars[group_leader[g]];
         BITSET_SET(group_mask + g * words, i);
         merged = true;
      }
   }

   if (!merged) {
      ralloc_free(mem_ctx);
      return;
   }

   /* Record each original query variable's narrower usage flags on its
    * rq_initialize / rq_proceed sites before coalescing derefs, so an opaque
    * or shadow query coalesced with a full hit query does not inherit unused
    * committed-hit SCS loads or candidate handling. */
   struct m5_rq_site **var_sites = rzalloc_array(mem_ctx, struct m5_rq_site *, n);
   struct m5_rq_usage *var_usages = ralloc_array(mem_ctx, struct m5_rq_usage, n);
   struct hash_table *usage_ht = _mesa_pointer_hash_table_create(mem_ctx);
   for (unsigned i = 0; i < n; ++i) {
      if (!BITSET_TEST(eligible, i))
         continue;
      var_usages[i] = m5_rq_usage_init();
      _mesa_hash_table_insert(usage_ht, qvars[i], &var_usages[i]);
   }
   analyze_all_query_usages(shader, usage_ht);
   for (unsigned i = 0; i < n; ++i) {
      if (!BITSET_TEST(eligible, i))
         continue;
      struct m5_rq_site *s = ralloc(site_ht, struct m5_rq_site);
      *s = m5_site_from_usage(&var_usages[i]);
      var_sites[i] = s;
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_rq_initialize &&
             intr->intrinsic != nir_intrinsic_rq_proceed &&
             intr->intrinsic != nir_intrinsic_rq_confirm_intersection &&
             intr->intrinsic != nir_intrinsic_rq_generate_intersection)
            continue;
         nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
         if (!d || d->deref_type != nir_deref_type_var)
            continue;
         struct hash_entry *e = _mesa_hash_table_search(var_idx_ht, d->var);
         if (!e)
            continue;
         unsigned i = (unsigned)(uintptr_t)e->data - 1u;
         if (var_sites[i])
            _mesa_hash_table_insert(site_ht, intr, var_sites[i]);
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *d = nir_instr_as_deref(instr);
         if (d->deref_type != nir_deref_type_var)
            continue;
         struct hash_entry *e = _mesa_hash_table_search(var_idx_ht, d->var);
         if (!e)
            continue;
         unsigned i = (unsigned)(uintptr_t)e->data - 1u;
         if (rep[i] != d->var)
            d->var = rep[i];
      }
   }
   nir_remove_dead_variables(shader, nir_var_shader_temp | nir_var_function_temp,
                             NULL);
   ralloc_free(mem_ctx);
}

static bool
m5_rq_intr_uses_hw(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_rq_proceed:
   case nir_intrinsic_rq_terminate:
   case nir_intrinsic_rq_confirm_intersection:
   case nir_intrinsic_rq_generate_intersection:
      return true;
   case nir_intrinsic_rq_load:
      return !nir_intrinsic_committed(intr);
   default:
      return false;
   }
}

/* Return true if any two ray queries may have overlapping active hardware
 * traversal intervals (or cannot be statically proven disjoint, such as array
 * ray queries or indirect derefs). Post-traversal rq_load(committed == true)
 * reads per-query NIR variables (vars->closest.*) and does not occupy the
 * M5 hardware intersector (s3/s10). */
static bool
m5_ray_queries_may_overlap_hw(nir_shader *shader)
{
   if (exec_list_length(&shader->functions) != 1)
      return true;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return true;

   unsigned n = 0;
   nir_foreach_variable_in_list(var, &shader->variables) {
      if (!var->data.ray_query)
         continue;
      if (glsl_type_is_array(var->type))
         return true;
      n++;
   }
   nir_foreach_variable_in_list(var, &impl->locals) {
      if (!var->data.ray_query)
         continue;
      if (glsl_type_is_array(var->type))
         return true;
      n++;
   }
   if (n < 2)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   struct hash_table *var_idx_ht = _mesa_pointer_hash_table_create(mem_ctx);
   unsigned vi = 0;
   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query)
         _mesa_hash_table_insert(var_idx_ht, var, (void *)(uintptr_t)(++vi));
   }
   nir_foreach_variable_in_list(var, &impl->locals) {
      if (var->data.ray_query)
         _mesa_hash_table_insert(var_idx_ht, var, (void *)(uintptr_t)(++vi));
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *d = nir_instr_as_deref(instr);
         if (d->deref_type != nir_deref_type_var || !d->var->data.ray_query)
            continue;
         nir_foreach_use(src, &d->def) {
            nir_instr *u = nir_src_use_instr(src);
            if (u->type != nir_instr_type_intrinsic ||
                !nir_intrinsic_is_ray_query(nir_instr_as_intrinsic(u)->intrinsic) ||
                src != &nir_instr_as_intrinsic(u)->src[0]) {
               ralloc_free(mem_ctx);
               return true;
            }
         }
      }
   }

   nir_index_blocks(impl);
   unsigned nb = impl->num_blocks;
   unsigned words = BITSET_WORDS(n);
   BITSET_WORD *live_in = rzalloc_array(mem_ctx, BITSET_WORD, nb * words);
   BITSET_WORD *live_out = rzalloc_array(mem_ctx, BITSET_WORD, nb * words);
   BITSET_WORD *live = rzalloc_array(mem_ctx, BITSET_WORD, words);

   bool changed;
   do {
      changed = false;
      nir_foreach_block_reverse(block, impl) {
         __bitset_zero(live, words);
         for (unsigned si = 0; si < 2; ++si) {
            if (block->successors[si] && block->successors[si] != impl->end_block)
               __bitset_or(live, live, live_in + block->successors[si]->index * words, words);
         }
         __bitset_copy(live_out + block->index * words, live, words);
         nir_foreach_instr_reverse(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_rq_initialize &&
                !m5_rq_intr_uses_hw(intr))
               continue;
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (!d || d->deref_type != nir_deref_type_var) {
               ralloc_free(mem_ctx);
               return true;
            }
            struct hash_entry *e = _mesa_hash_table_search(var_idx_ht, d->var);
            if (!e)
               continue;
            unsigned q = (unsigned)(uintptr_t)e->data - 1u;
            if (intr->intrinsic == nir_intrinsic_rq_initialize)
               BITSET_CLEAR(live, q);
            else
               BITSET_SET(live, q);
         }
         BITSET_WORD *lin = live_in + block->index * words;
         if (!bitset_words_equal(live, lin, words)) {
            __bitset_copy(lin, live, words);
            changed = true;
         }
      }
   } while (changed);

   unsigned entry_bits = 0;
   BITSET_WORD *entry_live = live_in + nir_start_block(impl)->index * words;
   for (unsigned w = 0; w < words; ++w)
      entry_bits += util_bitcount(entry_live[w]);
   bool overlap = entry_bits > 1;

   nir_foreach_block_reverse(block, impl) {
      if (overlap)
         break;
      __bitset_copy(live, live_out + block->index * words, words);
      nir_foreach_instr_reverse(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_rq_initialize &&
             !m5_rq_intr_uses_hw(intr))
            continue;
         nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
         if (!d || d->deref_type != nir_deref_type_var) {
            overlap = true;
            break;
         }
         struct hash_entry *e = _mesa_hash_table_search(var_idx_ht, d->var);
         if (!e)
            continue;
         unsigned q = (unsigned)(uintptr_t)e->data - 1u;
         if (intr->intrinsic == nir_intrinsic_rq_initialize)
            BITSET_CLEAR(live, q);
         else
            BITSET_SET(live, q);
         for (unsigned w = 0; w < words; ++w) {
            BITSET_WORD others = live[w];
            if (w == BITSET_BITWORD(q))
               others &= ~BITSET_BIT(q);
            if (others) {
               overlap = true;
               break;
            }
         }
         if (overlap)
            break;
      }
   }

   ralloc_free(mem_ctx);
   return overlap;
}

static bool
instr_is_pure_between_init_and_proceed(nir_instr *instr, nir_variable *var)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (nir_intrinsic_is_ray_query(intr->intrinsic)) {
         nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
         if (d && nir_deref_instr_get_variable(d) == var)
            return false;
      }
      unsigned flags = nir_intrinsic_infos[intr->intrinsic].flags;
      return (flags & NIR_INTRINSIC_CAN_ELIMINATE) &&
             (flags & NIR_INTRINSIC_CAN_REORDER);
   }
   default:
      return false;
   }
}

/* Return true if rq_initialize(var) is unconditionally and immediately
 * followed by rq_proceed(var) (either in the same block or as the first
 * side-effecting op in the header of the immediately following loop). */
static bool
init_immediately_followed_by_proceed(nir_intrinsic_instr *init, nir_variable *var)
{
   nir_block *b = init->instr.block;
   for (nir_instr *i = nir_instr_next(&init->instr); i; i = nir_instr_next(i)) {
      if (i->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(i);
         if (intr->intrinsic == nir_intrinsic_rq_proceed) {
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (d && nir_deref_instr_get_variable(d) == var)
               return true;
         }
      }
      if (!instr_is_pure_between_init_and_proceed(i, var))
         return false;
   }
   nir_cf_node *next = nir_cf_node_next(&b->cf_node);
   if (!next || next->type != nir_cf_node_loop)
      return false;
   nir_loop *loop = nir_cf_node_as_loop(next);
   nir_block *hdr = nir_loop_first_block(loop);
   nir_foreach_instr(i, hdr) {
      if (i->type == nir_instr_type_phi)
         continue;
      if (i->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(i);
         if (intr->intrinsic == nir_intrinsic_rq_proceed) {
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (d && nir_deref_instr_get_variable(d) == var)
               return true;
         }
      }
      if (!instr_is_pure_between_init_and_proceed(i, var))
         return false;
   }
   return false;
}

static bool
cf_list_is_empty_blocks(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, n, node, list) {
      if (n->type != nir_cf_node_block)
         return false;
      if (!exec_list_is_empty(&nir_cf_node_as_block(n)->instr_list))
         return false;
   }
   return true;
}

static bool
m5_instr_is_pure_non_rq(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
      return true;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (nir_intrinsic_is_ray_query(intr->intrinsic))
         return false;
      unsigned flags = nir_intrinsic_infos[intr->intrinsic].flags;
      return (flags & NIR_INTRINSIC_CAN_ELIMINATE) &&
             (flags & NIR_INTRINSIC_CAN_REORDER);
   }
   default:
      return false;
   }
}

static bool
m5_block_is_pure_non_rq(nir_block *blk)
{
   nir_foreach_instr(instr, blk) {
      if (!m5_instr_is_pure_non_rq(instr))
         return false;
   }
   return true;
}

static bool
m5_block_only_proceed(nir_block *blk, nir_intrinsic_instr *proceed,
                      nir_alu_instr *not_alu)
{
   nir_foreach_instr(instr, blk) {
      if (instr == &proceed->instr)
         continue;
      if (not_alu && instr == &not_alu->instr)
         continue;
      if (m5_instr_is_pure_non_rq(instr))
         continue;
      return false;
   }
   return true;
}

/* Match `%p = rq_proceed(var)` (optionally negated by `inot`) at the end of
 * @blk feeding @cond_def as its sole use. Only pure non-RQ instructions may
 * follow the matched proceed/inot in @blk. */
static bool
m5_match_tail_proceed(nir_block *blk, nir_def *cond_def,
                      nir_intrinsic_instr **proceed_out,
                      nir_alu_instr **not_out, nir_variable **var_out)
{
   if (!cond_def || !list_is_singular(&cond_def->uses))
      return false;

   nir_alu_instr *not_alu = NULL;
   nir_def *p_def = cond_def;
   if (nir_def_instr(cond_def)->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(cond_def));
      if (alu->op != nir_op_inot || alu->instr.block != blk)
         return false;
      not_alu = alu;
      p_def = alu->src[0].src.ssa;
      if (!list_is_singular(&p_def->uses))
         return false;
   }

   if (nir_def_instr(p_def)->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(p_def));
   if (intr->intrinsic != nir_intrinsic_rq_proceed || intr->instr.block != blk)
      return false;

   nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
   if (!d || d->deref_type != nir_deref_type_var || !d->var->data.ray_query ||
       glsl_type_is_array(d->var->type))
      return false;

   for (nir_instr *i = nir_instr_next(&intr->instr); i; i = nir_instr_next(i)) {
      if (not_alu && i == &not_alu->instr)
         continue;
      if (m5_instr_is_pure_non_rq(i))
         continue;
      return false;
   }

   *proceed_out = intr;
   *not_out = not_alu;
   *var_out = d->var;
   return true;
}

/* Match `if (cond) {} else { break }` or `if (!cond) { break } else {}`. */
static bool
m5_if_is_break_on_false(nir_if *nif, bool *break_on_true_out)
{
   for (unsigned side = 0; side < 2; ++side) {
      struct exec_list *empty = side ? &nif->else_list : &nif->then_list;
      struct exec_list *brk = side ? &nif->then_list : &nif->else_list;
      if (!cf_list_is_empty_blocks(empty) || exec_list_length(brk) != 1)
         continue;
      nir_cf_node *bn = exec_node_data(nir_cf_node, exec_list_get_head(brk), node);
      if (bn->type != nir_cf_node_block)
         continue;
      nir_block *bb = nir_cf_node_as_block(bn);
      if (exec_list_length(&bb->instr_list) != 1)
         continue;
      nir_instr *j = nir_block_first_instr(bb);
      if (j->type == nir_instr_type_jump &&
          nir_instr_as_jump(j)->type == nir_jump_break) {
         *break_on_true_out = side != 0;
         return true;
      }
   }
   return false;
}

/* Match a rotated `do-while` ray-query proceed loop (as emitted by dxil-spirv
 * for D3D12 DXR 1.1):
 *
 *   p0 = rq_proceed(q);
 *   if (p0) {
 *      loop {
 *         BODY
 *         p1 = rq_proceed(q);
 *         if (!p1) break;
 *      }
 *   }
 *
 * Succeeds whether @proceed is the pre-loop `p0` or the latch `p1`, without
 * altering the rotated fast path (which keeps opaque hits out of the loop). */
static bool
m5_match_rotated_outer_if(nir_intrinsic_instr *proceed,
                          nir_if *outer_if, nir_block *pre,
                          nir_loop **loop_out,
                          nir_block **tail_blk_out,
                          nir_intrinsic_instr **p1_out,
                          nir_alu_instr **not1_out)
{
   nir_intrinsic_instr *p0 = NULL;
   nir_alu_instr *not0 = NULL;
   nir_variable *qvar0 = NULL;
   if (!m5_match_tail_proceed(pre, outer_if->condition.ssa, &p0, &not0, &qvar0))
      return false;

   /* Even empty arms can export whether proceed entered the loop. Culling
    * a candidate can change the selected edge of a live merge phi.
    */
   nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(&outer_if->cf_node));
   nir_foreach_phi(phi, merge) {
      if (!nir_def_is_unused(&phi->def))
         return false;
   }

   bool invert0 = not0 != NULL;
   struct exec_list *loop_branch = invert0 ? &outer_if->else_list : &outer_if->then_list;
   struct exec_list *empty_branch = invert0 ? &outer_if->then_list : &outer_if->else_list;
   if (!cf_list_is_empty_blocks(empty_branch) || exec_list_length(loop_branch) != 3)
      return false;

   nir_cf_node *n0 = exec_node_data(nir_cf_node, exec_list_get_head(loop_branch), node);
   nir_cf_node *n1 = nir_cf_node_next(n0);
   nir_cf_node *n2 = nir_cf_node_next(n1);
   if (n0->type != nir_cf_node_block ||
       n1->type != nir_cf_node_loop ||
       n2->type != nir_cf_node_block)
      return false;
   /* Pure loop-invariant pre-header / post-loop ALU in n0/n2 has no observable
    * effect when outer_if has no live merge phis and an empty opposite arm. */
   if (!m5_block_is_pure_non_rq(nir_cf_node_as_block(n0)) ||
       !m5_block_is_pure_non_rq(nir_cf_node_as_block(n2)))
      return false;

   nir_loop *loop = nir_cf_node_as_loop(n1);
   if (nir_loop_has_continue_construct(loop) || exec_list_length(&loop->body) < 3)
      return false;

   nir_cf_node *tail_latch = exec_node_data(nir_cf_node, exec_list_get_tail(&loop->body), node);
   nir_cf_node *tail_if_n = nir_cf_node_prev(tail_latch);
   nir_cf_node *tail_blk_n = tail_if_n ? nir_cf_node_prev(tail_if_n) : NULL;
   if (!tail_blk_n || tail_latch->type != nir_cf_node_block ||
       tail_if_n->type != nir_cf_node_if ||
       tail_blk_n->type != nir_cf_node_block)
      return false;
   if (!exec_list_is_empty(&nir_cf_node_as_block(tail_latch)->instr_list))
      return false;

   nir_if *tail_if = nir_cf_node_as_if(tail_if_n);
   bool break_on_true = false;
   if (!m5_if_is_break_on_false(tail_if, &break_on_true))
      return false;

   nir_block *tail_blk = nir_cf_node_as_block(tail_blk_n);
   nir_intrinsic_instr *p1 = NULL;
   nir_alu_instr *not1 = NULL;
   nir_variable *qvar1 = NULL;
   if (!m5_match_tail_proceed(tail_blk, tail_if->condition.ssa, &p1, &not1, &qvar1))
      return false;
   if (qvar1 != qvar0 || (not1 != NULL) != break_on_true)
      return false;
   if (proceed != p0 && proceed != p1)
      return false;

   *loop_out = loop;
   *tail_blk_out = tail_blk;
   *p1_out = p1;
   *not1_out = not1;
   return true;
}

static bool
m5_match_rotated_proceed_loop(nir_intrinsic_instr *proceed,
                              nir_loop **loop_out,
                              nir_block **tail_blk_out,
                              nir_intrinsic_instr **p1_out,
                              nir_alu_instr **not1_out)
{
   nir_block *blk = proceed->instr.block;
   if (!blk)
      return false;

   /* Case 1: @proceed is `p0` at the end of the block preceding `if (p0)`. */
   nir_cf_node *next_n = nir_cf_node_next(&blk->cf_node);
   if (next_n && next_n->type == nir_cf_node_if &&
       m5_match_rotated_outer_if(proceed, nir_cf_node_as_if(next_n), blk,
                                 loop_out, tail_blk_out, p1_out, not1_out))
      return true;

   /* Case 2: @proceed is `p1` at the tail of `loop->body` inside `if (p0)`. */
   if (blk->cf_node.parent->type == nir_cf_node_loop) {
      nir_loop *loop = nir_cf_node_as_loop(blk->cf_node.parent);
      if (loop->cf_node.parent->type == nir_cf_node_if) {
         nir_if *outer_if = nir_cf_node_as_if(loop->cf_node.parent);
         nir_cf_node *prev_n = nir_cf_node_prev(&outer_if->cf_node);
         if (prev_n && prev_n->type == nir_cf_node_block &&
             m5_match_rotated_outer_if(proceed, outer_if, nir_cf_node_as_block(prev_n),
                                       loop_out, tail_blk_out, p1_out, not1_out))
            return true;
      }
   }

   return false;
}

static bool
cf_list_is_single_continue(struct exec_list *list, nir_variable *var,
                           nir_block **blk_out)
{
   if (exec_list_length(list) != 1)
      return false;
   nir_cf_node *n = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   if (n->type != nir_cf_node_block)
      return false;
   nir_block *b = nir_cf_node_as_block(n);
   nir_instr *last = nir_block_last_instr(b);
   if (!last || last->type != nir_instr_type_jump ||
       nir_instr_as_jump(last)->type != nir_jump_continue)
      return false;
   nir_foreach_instr(instr, b) {
      if (instr == last)
         continue;
      if (!instr_is_pure_between_init_and_proceed(instr, var))
         return false;
   }
   if (blk_out)
      *blk_out = b;
   return true;
}

static bool
phi_src_for_pred(nir_phi_instr *phi, nir_block *pred, nir_def **def_out)
{
   nir_foreach_phi_src(src, phi) {
      if (src->pred == pred) {
         *def_out = src->src.ssa;
         return true;
      }
   }
   return false;
}

/* Verify that every loop-header phi receives its own value back across an AABB
 * candidate iteration (either directly from an early-continue block or through
 * the merge block immediately after the triangle guard if). */
static nir_def *
chase_scalar_movs(nir_def *def)
{
   while (def && nir_def_instr(def)->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(def));
      if (alu->op != nir_op_mov || alu->def.num_components != 1 ||
          alu->src[0].src.ssa->num_components != 1)
         break;
      def = alu->src[0].src.ssa;
   }
   return def;
}

static bool
m5_header_phis_preserved_for_aabb(nir_block *hdr, nir_block *aabb_blk,
                                  nir_block *merge_blk, nir_block *latch_blk)
{
   nir_foreach_phi(phi, hdr) {
      nir_def *val = NULL;
      if (!phi_src_for_pred(phi, latch_blk, &val))
         return false;
      val = chase_scalar_movs(val);
      nir_instr *val_instr = nir_def_instr(val);
      if (merge_blk && val_instr->type == nir_instr_type_phi &&
          val_instr->block == merge_blk) {
         if (!phi_src_for_pred(nir_instr_as_phi(val_instr), aabb_blk, &val))
            return false;
         val = chase_scalar_movs(val);
      }
      if (val != &phi->def)
         return false;
   }
   return true;
}

static bool
m5_match_triangle_guard_if(nir_block *body_first, nir_if *tri_if,
                           nir_variable *var, struct exec_list **aabb_list_out)
{
   nir_def *type_def = NULL;
   nir_def *cmp_def = NULL;
   bool cmp_is_tri = false;
   nir_foreach_instr(instr, body_first) {
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_rq_load &&
             !nir_intrinsic_committed(intr) &&
             nir_intrinsic_ray_query_value(intr) == nir_ray_query_value_intersection_type) {
            nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
            if (d && nir_deref_instr_get_variable(d) == var) {
               type_def = &intr->def;
               continue;
            }
         }
      }
      if (instr->type == nir_instr_type_alu && type_def) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_ieq || alu->op == nir_op_ine) {
            int imm_idx = -1;
            if (alu->src[0].src.ssa == type_def && nir_src_is_const(alu->src[1].src))
               imm_idx = 1;
            else if (alu->src[1].src.ssa == type_def && nir_src_is_const(alu->src[0].src))
               imm_idx = 0;
            if (imm_idx >= 0) {
               uint64_t c = nir_src_as_uint(alu->src[imm_idx].src);
               if (c == 0 || c == 1) {
                  cmp_def = &alu->def;
                  cmp_is_tri = (alu->op == nir_op_ieq) == (c == 0);
                  continue;
               }
            }
         }
      }
      if (!instr_is_pure_between_init_and_proceed(instr, var))
         return false;
   }
   if (!cmp_def || tri_if->condition.ssa != cmp_def)
      return false;
   *aabb_list_out = cmp_is_tri ? &tri_if->else_list : &tri_if->then_list;
   return true;
}

static bool
m5_body_is_triangle_only(nir_block *body_first, nir_if *tri_if, nir_variable *var)
{
   struct exec_list *aabb_list = NULL;
   if (!m5_match_triangle_guard_if(body_first, tri_if, var, &aabb_list))
      return false;
   return cf_list_is_empty_blocks(aabb_list);
}

/* Return true if a rq_proceed intrinsic sits in an empty `while (proceed) {}`
 * (or rotated `if (p0) { do {} while (p1); }`) loop whose return value cannot
 * affect any side effect or state. */
static bool
is_empty_proceed_loop(nir_intrinsic_instr *proceed)
{
   nir_loop *rot_loop = NULL;
   nir_block *rot_tail = NULL;
   nir_intrinsic_instr *rot_p1 = NULL;
   nir_alu_instr *rot_not1 = NULL;
   if (m5_match_rotated_proceed_loop(proceed, &rot_loop, &rot_tail, &rot_p1, &rot_not1)) {
      if (exec_list_length(&rot_loop->body) == 3 &&
          m5_block_only_proceed(rot_tail, rot_p1, rot_not1))
         return true;
   }

   nir_block *blk = proceed->instr.block;
   if (!blk || blk->cf_node.parent->type != nir_cf_node_loop)
      return false;
   nir_loop *loop = nir_cf_node_as_loop(blk->cf_node.parent);
   if (nir_loop_has_continue_construct(loop))
      return false;
   if (nir_loop_first_block(loop) != blk)
      return false;
   nir_cf_node *first = &blk->cf_node;
   nir_cf_node *next = nir_cf_node_next(first);
   if (!next || next->type != nir_cf_node_if)
      return false;
   nir_cf_node *after_if = nir_cf_node_next(next);
   if (after_if) {
      if (after_if->type != nir_cf_node_block || nir_cf_node_next(after_if) != NULL)
         return false;
      if (!exec_list_is_empty(&nir_cf_node_as_block(after_if)->instr_list))
         return false;
   }

   nir_def *cond_def = &proceed->def;
   bool invert = false;
   nir_foreach_instr(instr, blk) {
      if (instr == &proceed->instr)
         continue;
      if (instr->type == nir_instr_type_deref)
         continue;
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_inot && alu->src[0].src.ssa == &proceed->def &&
             cond_def == &proceed->def) {
            cond_def = &alu->def;
            invert = true;
            continue;
         }
      }
      return false;
   }

   nir_if *nif = nir_cf_node_as_if(next);
   if (nif->condition.ssa != cond_def)
      return false;

   if (cond_def == &proceed->def) {
      if (!list_is_singular(&proceed->def.uses))
         return false;
   } else {
      if (!list_is_singular(&proceed->def.uses) || !list_is_singular(&cond_def->uses))
         return false;
   }

   struct exec_list *cont_list = invert ? &nif->else_list : &nif->then_list;
   struct exec_list *exit_list = invert ? &nif->then_list : &nif->else_list;
   if (exec_list_length(cont_list) != 1 || exec_list_length(exit_list) != 1)
      return false;
   nir_cf_node *cont_n = exec_node_data(nir_cf_node, exec_list_get_head(cont_list), node);
   nir_cf_node *exit_n = exec_node_data(nir_cf_node, exec_list_get_head(exit_list), node);
   if (cont_n->type != nir_cf_node_block || exit_n->type != nir_cf_node_block)
      return false;
   if (!exec_list_is_empty(&nir_cf_node_as_block(cont_n)->instr_list))
      return false;
   nir_block *exit_b = nir_cf_node_as_block(exit_n);
   if (exec_list_length(&exit_b->instr_list) != 1)
      return false;
   nir_instr *j = nir_block_first_instr(exit_b);
   return j->type == nir_instr_type_jump &&
          nir_instr_as_jump(j)->type == nir_jump_break;
}

/* Return true if a rq_proceed loop body has zero observable effect when
 * rq_load(var, candidate, intersection_type) != 0 (i.e. AABB candidate):
 * matches `while (proceed) { if (cand_type == TRIANGLE) { ... } }`,
 * early-continue `while (proceed) { if (cand_type != TRIANGLE) continue; ... }`,
 * and rotated `if (p0) { do { if (cand_type == TRIANGLE) { ... } } while (p1); }`. */
static bool
is_triangle_only_proceed_loop(nir_intrinsic_instr *proceed, nir_variable *var)
{
   nir_loop *rot_loop = NULL;
   nir_block *rot_tail = NULL;
   nir_intrinsic_instr *rot_p1 = NULL;
   nir_alu_instr *rot_not1 = NULL;
   if (m5_match_rotated_proceed_loop(proceed, &rot_loop, &rot_tail, &rot_p1, &rot_not1)) {
      if (exec_list_length(&rot_loop->body) == 5 &&
          m5_block_only_proceed(rot_tail, rot_p1, rot_not1)) {
         nir_cf_node *b0 = exec_node_data(nir_cf_node, exec_list_get_head(&rot_loop->body), node);
         nir_cf_node *g0 = nir_cf_node_next(b0);
         if (b0->type == nir_cf_node_block && g0 && g0->type == nir_cf_node_if &&
             nir_cf_node_next(g0) == &rot_tail->cf_node &&
             m5_body_is_triangle_only(nir_cf_node_as_block(b0), nir_cf_node_as_if(g0), var))
            return true;
      }
   }

   nir_block *blk = proceed->instr.block;
   if (!blk || blk->cf_node.parent->type != nir_cf_node_loop)
      return false;
   nir_loop *loop = nir_cf_node_as_loop(blk->cf_node.parent);
   if (nir_loop_has_continue_construct(loop) || nir_loop_first_block(loop) != blk)
      return false;

   nir_cf_node *next = nir_cf_node_next(&blk->cf_node);
   if (!next || next->type != nir_cf_node_if)
      return false;

   nir_def *cond_def = &proceed->def;
   bool invert = false;
   nir_foreach_instr(instr, blk) {
      if (instr == &proceed->instr || instr->type == nir_instr_type_deref ||
          instr->type == nir_instr_type_phi)
         continue;
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_inot && alu->src[0].src.ssa == &proceed->def &&
             cond_def == &proceed->def) {
            cond_def = &alu->def;
            invert = true;
            continue;
         }
      }
      if (!instr_is_pure_between_init_and_proceed(instr, var))
         return false;
   }

   nir_if *nif = nir_cf_node_as_if(next);
   if (nif->condition.ssa != cond_def)
      return false;

   struct exec_list *cont_list = invert ? &nif->else_list : &nif->then_list;
   struct exec_list *exit_list = invert ? &nif->then_list : &nif->else_list;
   if (exec_list_length(exit_list) != 1)
      return false;
   nir_cf_node *exit_n = exec_node_data(nir_cf_node, exec_list_get_head(exit_list), node);
   if (exit_n->type != nir_cf_node_block)
      return false;
   nir_block *exit_b = nir_cf_node_as_block(exit_n);
   nir_instr *j = nir_block_last_instr(exit_b);
   if (!j || j->type != nir_instr_type_jump ||
       nir_instr_as_jump(j)->type != nir_jump_break)
      return false;
   nir_foreach_instr(instr, exit_b) {
      if (instr == j)
         continue;
      if (!instr_is_pure_between_init_and_proceed(instr, var))
         return false;
   }

   /* Body sits either after `if (!proceed) break;` or inside `cont_list`. */
   nir_cf_node *body_first = NULL;
   if (cf_list_is_empty_blocks(cont_list)) {
      body_first = nir_cf_node_next(next);
   } else {
      for (nir_cf_node *after = nir_cf_node_next(next); after; after = nir_cf_node_next(after)) {
         if (after->type != nir_cf_node_block ||
             !exec_list_is_empty(&nir_cf_node_as_block(after)->instr_list))
            return false;
      }
      body_first = exec_node_data(nir_cf_node, exec_list_get_head(cont_list), node);
   }
   if (!body_first || body_first->type != nir_cf_node_block)
      return false;
   nir_cf_node *guard_n = nir_cf_node_next(body_first);
   if (!guard_n || guard_n->type != nir_cf_node_if)
      return false;

   struct exec_list *aabb_list = NULL;
   if (!m5_match_triangle_guard_if(nir_cf_node_as_block(body_first),
                                   nir_cf_node_as_if(guard_n), var, &aabb_list))
      return false;

   /* Early-continue form: `if (cand_type != TRIANGLE) continue; <rest>`.
    * Since !nir_loop_has_continue_construct(loop), continue jumps directly to
    * the loop header `blk`; verify every header phi stays unchanged on that
    * edge. Any CF nodes after `guard_n` execute only for triangle candidates. */
   nir_block *cont_blk = NULL;
   if (cf_list_is_single_continue(aabb_list, var, &cont_blk))
      return m5_header_phis_preserved_for_aabb(blk, cont_blk, NULL, cont_blk);

   if (!cf_list_is_empty_blocks(aabb_list))
      return false;

   /* Empty-else form: `if (cand_type == TRIANGLE) { ... }`. The merge block
    * immediately after `guard_n` may hold phis selecting between the triangle
    * and empty AABB arms; any further trailing blocks must be empty, and every
    * header phi must receive its own value back along the AABB arm. */
   nir_cf_node *after_guard = nir_cf_node_next(guard_n);
   if (!after_guard || after_guard->type != nir_cf_node_block)
      return false;
   nir_block *merge_blk = nir_cf_node_as_block(after_guard);
   nir_foreach_instr(instr, merge_blk) {
      if (instr->type != nir_instr_type_phi)
         return false;
   }
   for (nir_cf_node *after = nir_cf_node_next(after_guard); after; after = nir_cf_node_next(after)) {
      if (after->type != nir_cf_node_block ||
          !exec_list_is_empty(&nir_cf_node_as_block(after)->instr_list))
         return false;
   }

   nir_block *aabb_blk = nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_tail(aabb_list), node));
   nir_block *latch_blk = nir_loop_last_block(loop);
   return m5_header_phis_preserved_for_aabb(blk, aabb_blk, merge_blk, latch_blk);
}

static void
analyze_all_query_usages(nir_shader *shader, struct hash_table *usage_ht)
{
   if (usage_ht->entries == 0)
      return;

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_is_ray_query(intr->intrinsic))
               continue;
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            nir_variable *var = nir_deref_instr_get_variable(deref);
            if (!var)
               continue;
            struct hash_entry *e = _mesa_hash_table_search(usage_ht, var);
            if (!e)
               continue;
            struct m5_rq_usage *u = e->data;
            switch (intr->intrinsic) {
            case nir_intrinsic_rq_initialize: {
               u->num_inits++;
               if (!init_immediately_followed_by_proceed(intr, var))
                  u->all_inits_eager = false;
               nir_scalar flag_s = nir_get_scalar(intr->src[2].ssa, 0);
               if (deref->deref_type != nir_deref_type_var ||
                   !m5_flags_guarantee_skip_aabbs(flag_s, 0))
                  u->all_inits_skip_aabbs = false;
               if (!hk_m5_rt_no_nonopaque_triangles(flag_s))
                  u->all_inits_no_nonopaque = false;
               struct hk_m5_rt_flag_bits fb = hk_m5_rt_analyze_flags(flag_s);
               if (!u->flags_analyzed) {
                  u->flag_bits = fb;
                  u->flags_analyzed = true;
               } else {
                  u->flag_bits.ones &= fb.ones;
                  u->flag_bits.zeros &= fb.zeros;
               }
               break;
            }
            case nir_intrinsic_rq_confirm_intersection:
               u->uses_confirm = true;
               break;
            case nir_intrinsic_rq_generate_intersection:
               u->uses_generate = true;
               break;
            case nir_intrinsic_rq_proceed:
               if (!nir_def_is_unused(&intr->def) && !is_empty_proceed_loop(intr)) {
                  u->proceed_observable = true;
                  if (!is_triangle_only_proceed_loop(intr, var))
                     u->all_proceeds_ignore_aabb = false;
               }
               break;
            case nir_intrinsic_rq_load:
               if (!nir_intrinsic_committed(intr)) {
                  u->uses_cand_load = true;
                  if (nir_intrinsic_ray_query_value(intr) ==
                      nir_ray_query_value_intersection_candidate_aabb_opaque)
                     u->uses_cand_aabb_opaque = true;
               } else {
                  switch (nir_intrinsic_ray_query_value(intr)) {
                  case nir_ray_query_value_flags:
                  case nir_ray_query_value_tmin:
                  case nir_ray_query_value_world_ray_origin:
                  case nir_ray_query_value_world_ray_direction:
                  case nir_ray_query_value_intersection_type:
                     break;
                  case nir_ray_query_value_intersection_t:
                     u->uses_comm_c0_t = true;
                     break;
                  case nir_ray_query_value_intersection_barycentrics:
                  case nir_ray_query_value_intersection_primitive_index:
                     u->uses_comm_c0_full = true;
                     break;
                  default:
                     u->uses_comm_c1 = true;
                     break;
                  }
               }
               break;
            default:
               break;
            }
         }
      }
   }
}

static struct m5_rq_site
m5_rq_site_for_instr(struct hash_table *site_ht, nir_intrinsic_instr *intr,
                     const struct m5_rq_vars *vars)
{
   struct hash_entry *e = _mesa_hash_table_search(site_ht, intr);
   struct m5_rq_site s = e ? *(const struct m5_rq_site *)e->data : vars->site;
   if (vars->needs_sw) {
      s.committed_c0_t = true;
      s.visibility_only = false;
   }
   return s;
}

static bool
m5_block_inside_cf_node(const nir_block *block, const nir_cf_node *node)
{
   for (const nir_cf_node *p = &block->cf_node; p; p = p->parent) {
      if (p == node)
         return true;
   }
   return false;
}

static bool
m5_single_proceed_index(nir_shader *shader, nir_variable *var)
{
   nir_intrinsic_instr *proceed = NULL;
   nir_def *proceed_index = NULL;
   unsigned func_count = 0;

   nir_foreach_function_impl(impl, shader) {
      if (++func_count > 1)
         return false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_rq_proceed)
               continue;
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (nir_deref_instr_get_variable(deref) != var)
               continue;
            if (proceed || deref->deref_type != nir_deref_type_array ||
                nir_deref_instr_parent(deref)->deref_type != nir_deref_type_var)
               return false;
            proceed = intr;
            proceed_index = deref->arr.index.ssa;
         }
      }
   }
   if (!proceed)
      return true;

   const nir_block *idx_block = nir_def_instr(proceed_index)->block;
   for (const nir_cf_node *p = proceed->instr.block->cf_node.parent; p;
        p = p->parent) {
      if (p->type == nir_cf_node_loop &&
          m5_block_inside_cf_node(idx_block, p))
         return false;
   }

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_rq_confirm_intersection &&
                intr->intrinsic != nir_intrinsic_rq_generate_intersection &&
                !(intr->intrinsic == nir_intrinsic_rq_load &&
                  !nir_intrinsic_committed(intr)))
               continue;
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (nir_deref_instr_get_variable(deref) != var)
               continue;
            if (deref->deref_type != nir_deref_type_array ||
                nir_deref_instr_parent(deref)->deref_type != nir_deref_type_var ||
                deref->arr.index.ssa != proceed_index)
               return false;
         }
      }
   }
   return true;
}

static void
add_query(nir_shader *shader, nir_variable *var, struct hash_table *ht,
          const struct m5_rq_usage *usage, const struct hk_m5_rt_hw_config *hw,
          bool hw_overlap, bool short_stack, unsigned *next_qid)
{
   const bool use_hw = hw != NULL;
   const struct m5_rq_usage u = *usage;
   struct m5_rq_site site = m5_site_from_usage(&u);
   /* Hardware queries with no overlapping active traversal intervals have no
    * hw_owner contention, handle subnormal and zero-length directions on
    * hardware, and cannot overflow the 2-slot s10 candidate ring (Stage-B
    * suspends at >0 with at most 2 tri / 1 AABB hits per wave, 0 + 2 <= 2),
    * so the SW traversal fallback is only needed without HW or when multiple
    * ray queries overlap on the hardware intersector. */
   bool needs_sw = !use_hw || hw_overlap;
   bool eager_launch =
      use_hw && !needs_sw && u.num_inits > 0 && u.all_inits_eager;
   bool cand_in_scs =
      use_hw && !needs_sw &&
      site.needs_candidates && !site.needs_aabb &&
      !glsl_type_is_array(var->type);
   const unsigned n =
      glsl_type_is_array(var->type) ? glsl_get_length(var->type) : 1;
   const bool shared_sw =
      needs_sw && !use_hw && n > 1 && m5_single_proceed_index(shader, var);
   if (needs_sw) {
      site.committed_c0_t = true;
      site.visibility_only = false;
   }
   struct m5_rq_vars *vars =
      create_rq_vars(ht, shader, var, use_hw, &site, needs_sw, eager_launch,
                     cand_in_scs, shared_sw, short_stack && needs_sw && !use_hw);
   vars->qid = ++(*next_qid);
   _mesa_hash_table_insert(ht, var, vars);
}

/* The M5 hardware intersector requires each compute workgroup's resident
 * clique count (ceil(wg_threads / 32)) to fit inside the declared SCS clique
 * budget (hk_m5_rt_hw_config::cliques). Workgroups that exceed cliques * 32
 * threads or whose size is not statically known (variable workgroup size or
 * zero dimensions) fall back to software traversal instead of faulting on
 * launch. */
static bool
m5_hw_workgroup_fits_cliques(const nir_shader *shader,
                             const struct hk_m5_rt_hw_config *hw)
{
   if (!hw || hw->cliques == 0 || shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.workgroup_size_variable)
      return false;

   const uint64_t wg_threads = (uint64_t)shader->info.workgroup_size[0] *
                               (uint64_t)shader->info.workgroup_size[1] *
                               (uint64_t)shader->info.workgroup_size[2];
   if (wg_threads == 0)
      return false;

   return wg_threads <= (uint64_t)hw->cliques * 32u;
}

static void
m5_hw_emit_sweep(nir_builder *b, const struct hk_m5_rt_hw_config *hw)
{
   nir_def *id = nir_u2u32(b, nir_load_scs_thread_index_agx(b));
   nir_def *first = nir_iand_imm(b, id, ~31u);
   nir_def *lane = nir_iand_imm(b, id, 31u);

   /* Discard dirty warp-contiguous SCS cache lines for section 3 (32 x 64 B =
    * 2048 B -> 4 rows) and the hot section-10 header + committed-hit slots
    * (512 B + 1024 B -> 3 rows) before kernel exit so dead per-clique scratch
    * is not written back to DRAM on SLC eviction. */
   nir_def *s3 = nir_iadd_imm(b, nir_ishl_imm(b, first, 6), 0x8000u);
   nir_def *s10_warp =
      nir_iadd_imm(b, nir_ishl_imm(b, first, m5_hw_s10_stride_shift(hw)),
                   hw->stacks_end);

   const struct {
      nir_def *base;
      unsigned offset;
   } touch[7] = {
      {s3, 0x0000u},
      {s3, 0x0200u},
      {s3, 0x0400u},
      {s3, 0x0600u},
      {s10_warp, 0x0000u},
      {s10_warp, 0x0200u},
      {s10_warp, 0x0400u},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(touch); ++i) {
      const unsigned flags = AGX_NIR_SCS_TOUCH |
         (i == 0 ? AGX_NIR_SCS_TOUCH_FENCE_BEFORE : 0) |
         (i + 1 == ARRAY_SIZE(touch) ? AGX_NIR_SCS_TOUCH_FENCE_AFTER : 0);
      nir_load_scs_indexed_agx(b, 4, 32, touch[i].base, lane,
                               .base = touch[i].offset,
                               .component = 4,
                               .flags = flags);
   }
}

bool
hk_nir_lower_m5_ray_queries_ex(nir_shader *shader,
                               const struct hk_m5_rt_hw_config *hw,
                               bool short_stack)
{
   struct hash_table *site_ht = _mesa_pointer_hash_table_create(NULL);
   m5_split_disjoint_ray_query_inits(shader);
   m5_coalesce_disjoint_ray_queries(shader, site_ht);

   const struct hk_m5_rt_hw_config *eligible_hw =
      m5_hw_workgroup_fits_cliques(shader, hw) ? hw : NULL;

   bool progress = false;
   bool has_proceed = false;
   if (eligible_hw) {
      nir_foreach_function_impl(impl, shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_rq_proceed) {
                  has_proceed = true;
                  break;
               }
            }
            if (has_proceed)
               break;
         }
         if (has_proceed)
            break;
      }
   }
   const struct hk_m5_rt_hw_config *active_hw = has_proceed ? eligible_hw : NULL;
   const bool use_hw = active_hw != NULL;
   unsigned total_queries = 0;
   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query)
         total_queries += glsl_type_is_array(var->type) ? glsl_get_length(var->type) : 1;
   }
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_variable_in_list(var, &impl->locals) {
         if (var->data.ray_query)
            total_queries += glsl_type_is_array(var->type) ? glsl_get_length(var->type) : 1;
      }
   }
   const bool hw_overlap =
      use_hw && total_queries > 1 && m5_ray_queries_may_overlap_hw(shader);

   unsigned next_qid = 0;
   struct hash_table *ht = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *usage_ht = _mesa_pointer_hash_table_create(ht);

   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query) {
         struct m5_rq_usage *u = ralloc(usage_ht, struct m5_rq_usage);
         *u = m5_rq_usage_init();
         _mesa_hash_table_insert(usage_ht, var, u);
      }
   }
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_variable_in_list(var, &impl->locals) {
         if (var->data.ray_query) {
            struct m5_rq_usage *u = ralloc(usage_ht, struct m5_rq_usage);
            *u = m5_rq_usage_init();
            _mesa_hash_table_insert(usage_ht, var, u);
         }
      }
   }
   analyze_all_query_usages(shader, usage_ht);

   nir_foreach_variable_in_list(var, &shader->variables) {
      if (var->data.ray_query) {
         struct hash_entry *e = _mesa_hash_table_search(usage_ht, var);
         add_query(shader, var, ht, e->data, active_hw, hw_overlap,
                   short_stack, &next_qid);
         progress = true;
      }
   }

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_variable_in_list(var, &impl->locals) {
         if (var->data.ray_query) {
            struct hash_entry *e = _mesa_hash_table_search(usage_ht, var);
            add_query(shader, var, ht, e->data, active_hw, hw_overlap,
                      short_stack, &next_qid);
            progress = true;
         }
      }
   }

   if (hw_overlap) {
      nir_variable *hw_owner = nir_variable_create(
         shader, nir_var_shader_temp, glsl_uint_type(), "m5_hw_owner");
      hash_table_foreach(ht, entry) {
         struct m5_rq_vars *v = entry->data;
         v->hw_owner = hw_owner;
      }
      nir_function_impl *entry_impl = nir_shader_get_entrypoint(shader);
      nir_builder eb = nir_builder_at(nir_before_impl(entry_impl));
      nir_store_var(&eb, hw_owner, nir_imm_int(&eb, 0), 0x1);
   }

   nir_foreach_function_impl(impl, shader) {
      nir_builder b = nir_builder_create(impl);

      /* Collect ray-query intrinsics with their original basic blocks before
       * lowering so block splits inside m5_load_instance() do not break
       * same-block dominance for cand_in_scs load coalescing. */
      struct rq_work_item {
         nir_intrinsic_instr *intr;
         nir_block *orig_blk;
         struct m5_rq_vars *vars;
      };
      unsigned nr_rq = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_intrinsic_is_ray_query(nir_instr_as_intrinsic(instr)->intrinsic))
               nr_rq++;
         }
      }
      struct rq_work_item *items =
         nr_rq ? ralloc_array(ht, struct rq_work_item, nr_rq) : NULL;
      unsigned wi = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_is_ray_query(intr->intrinsic))
               continue;
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (deref->deref_type == nir_deref_type_array)
               deref = nir_deref_instr_parent(deref);
            assert(deref->deref_type == nir_deref_type_var);
            struct hash_entry *entry = _mesa_hash_table_search(ht, deref->var);
            assert(entry);
            items[wi++] = (struct rq_work_item){
               .intr = intr,
               .orig_blk = block,
               .vars = entry->data,
            };
         }
      }
      assert(wi == nr_rq);

      struct m5_scs_cand_cache cand_cache = {0};
      nir_block *cache_blk = NULL;
      for (unsigned i = 0; i < nr_rq; ++i) {
         nir_intrinsic_instr *intr = items[i].intr;
         struct m5_rq_vars *vars = items[i].vars;
         if (items[i].orig_blk != cache_blk ||
             intr->intrinsic == nir_intrinsic_rq_initialize ||
             intr->intrinsic == nir_intrinsic_rq_proceed ||
             intr->intrinsic == nir_intrinsic_rq_terminate) {
            memset(&cand_cache, 0, sizeof(cand_cache));
            cache_blk = items[i].orig_blk;
         }
         const bool uses_scs_cand =
            vars->cand_in_scs &&
            (intr->intrinsic == nir_intrinsic_rq_confirm_intersection ||
             (intr->intrinsic == nir_intrinsic_rq_load &&
              !nir_intrinsic_committed(intr)));
         if (uses_scs_cand && cand_cache.vars != vars) {
            memset(&cand_cache, 0, sizeof(cand_cache));
            cand_cache.vars = vars;
            uint32_t mask = 0;
            for (unsigned j = i; j < nr_rq && items[j].orig_blk == cache_blk; ++j) {
               nir_intrinsic_instr *jintr = items[j].intr;
               if (jintr->intrinsic == nir_intrinsic_rq_initialize ||
                   jintr->intrinsic == nir_intrinsic_rq_proceed ||
                   jintr->intrinsic == nir_intrinsic_rq_terminate)
                  break;
               if (items[j].vars != vars)
                  continue;
               if (jintr->intrinsic == nir_intrinsic_rq_load &&
                   !nir_intrinsic_committed(jintr)) {
                  mask |= m5_scs_cand_fields_for_load(
                     nir_intrinsic_ray_query_value(jintr));
               } else if (jintr->intrinsic == nir_intrinsic_rq_confirm_intersection) {
                  struct m5_rq_site jsite = m5_rq_site_for_instr(site_ht, jintr, vars);
                  if (jsite.committed_c0_full)
                     mask |= M5_CAND_C0_FIELDS;
                  else if (jsite.committed_c0_t)
                     mask |= M5_CAND_F_T;
                  if (jsite.committed_c1)
                     mask |= M5_CAND_C1_FIELDS;
               }
            }
            cand_cache.seg_fields = mask;
         }

         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         nir_def *index = NULL;
         if (deref->deref_type == nir_deref_type_array)
            index = deref->arr.index.ssa;

         b.cursor = nir_before_instr(&intr->instr);
         nir_def *def = NULL;
         switch (intr->intrinsic) {
         case nir_intrinsic_rq_initialize: {
            struct m5_rq_site site = m5_rq_site_for_instr(site_ht, intr, vars);
            lower_rq_initialize(&b, index, intr, vars, &site, active_hw);
            break;
         }
         case nir_intrinsic_rq_proceed: {
            struct m5_rq_site site = m5_rq_site_for_instr(site_ht, intr, vars);
            def = lower_rq_proceed(&b, index, vars, &site, active_hw);
            break;
         }
         case nir_intrinsic_rq_terminate:
            rq_store(&b, index, vars->active, nir_imm_false(&b));
            m5_hw_release_owner(&b, index, vars);
            break;
         case nir_intrinsic_rq_confirm_intersection: {
            struct m5_rq_site site = m5_rq_site_for_instr(site_ht, intr, vars);
            lower_rq_confirm_intersection(&b, index, vars, &site, active_hw,
                                          &cand_cache);
            break;
         }
         case nir_intrinsic_rq_generate_intersection: {
            struct m5_rq_site site = m5_rq_site_for_instr(site_ht, intr, vars);
            lower_rq_generate_intersection(&b, index, intr, vars, &site, active_hw);
            break;
         }
         case nir_intrinsic_rq_load:
            def = lower_rq_load(&b, index, intr, vars, active_hw, &cand_cache);
            break;
         default:
            UNREACHABLE("Unsupported ray query intrinsic");
         }

         if (def)
            nir_def_rewrite_uses(&intr->def, def);
         nir_instr_remove(&intr->instr);
         progress = true;
      }

      if (use_hw && impl->function->is_entrypoint) {
         b.cursor = nir_before_impl(impl);
         m5_hw_emit_prologue(&b, active_hw);
         b.cursor = nir_after_impl(impl);
         m5_hw_emit_sweep(&b, active_hw);
      }
      nir_progress(true, impl, nir_metadata_none);
   }

   ralloc_free(ht);
   ralloc_free(site_ht);

   if (progress) {
      NIR_PASS(_, shader, nir_lower_global_vars_to_local);
      NIR_PASS(_, shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, shader, nir_opt_constant_folding);
      NIR_PASS(_, shader, nir_opt_cse);
      NIR_PASS(_, shader, nir_opt_dce);
      /* The query variables themselves are now unused. */
      NIR_PASS(_, shader, nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp, NULL);
   }

   return progress;
}

bool
hk_nir_lower_m5_ray_queries(nir_shader *shader,
                            const struct hk_m5_rt_hw_config *hw)
{
   return hk_nir_lower_m5_ray_queries_ex(shader, hw, false);
}
