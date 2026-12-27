/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "nir.h"
#include "nir_builder.h"
#include "util/u_dynarray.h"

/*
 * Reassociate chains of uniform-weighted 32-bit float affine transforms
 * (such as chained 4x4 uniform matrix-vector multiplies M4 * M3 * M2 * M1 * v
 * in vertex shaders) into a single uniform-coefficient affine transform over
 * the underlying divergent basis vector (<= 4 scalars).
 *
 * The combined matrix coefficients are 100% preamble-movable uniform
 * expressions, so agx_nir_opt_preamble() immediately hoists the matrix
 * composition into the constant program (executed once per draw) while
 * collapsing e.g. 63 per-vertex FMA/FMUL ops down to 12.
 *
 * Only transforms ops with alu->fp_math_ctrl == nir_fp_fast_math, preserving
 * exact/invariant/precise and NaN/Inf/signed-zero-preserving arithmetic.
 */

#define MAX_BASIS       8
#define MAX_UEXPR       8192
#define UMM_STACK_UEXPR 256
#define UMM_STACK_SSA   2048
#define UMM_STACK_NODES 256

enum uexpr_kind {
   UEXPR_ZERO = 0,
   UEXPR_ONE = 1,
   UEXPR_NEG_ONE = 2,
   UEXPR_DEF,
   UEXPR_NEG,
   UEXPR_ADD,
   UEXPR_MUL,
   UEXPR_FMA,
};

struct uexpr {
   enum uexpr_kind kind;
   uint16_t cost;
   int32_t a, b, c;
   nir_scalar def;
   nir_def *emitted;
};

struct aff_entry {
   uint8_t nbasis;
   nir_scalar basis[MAX_BASIS];
   int32_t coeff[MAX_BASIS];
   int32_t bias;
};

struct umm_scratch {
   bool inited;
   bool seen_inited;

   struct uexpr stack_pool[UMM_STACK_UEXPR];
   struct uexpr *pool;
   uint32_t pool_cap;

   int32_t stack_node_id[UMM_STACK_SSA];
   int32_t *node_id;
   uint32_t node_id_cap;

   /* 0 = unknown, 1 = false (also cycle-breaking pre-mark), 2 = true */
   uint8_t stack_pm[UMM_STACK_SSA];
   uint8_t *pm_state;
   uint32_t pm_cap;

   uint32_t stack_seen_gen[UMM_STACK_UEXPR];
   uint32_t *seen_gen;
   uint32_t stack_seen_out_gen[UMM_STACK_UEXPR];
   uint32_t *seen_out_gen;
   uint32_t seen_cap;
   uint32_t gen;

   struct util_dynarray nodes;
   struct util_dynarray entries;
};

struct umm_ctx {
   struct umm_scratch *s;
   uint32_t nr_uexpr;
   bool overflow;
};

static bool
umm_scratch_init(struct umm_scratch *s, uint32_t ssa_alloc)
{
   s->pool = s->stack_pool;
   s->pool_cap = UMM_STACK_UEXPR;
   s->pool[UEXPR_ZERO] = (struct uexpr){.kind = UEXPR_ZERO};
   s->pool[UEXPR_ONE] = (struct uexpr){.kind = UEXPR_ONE};
   s->pool[UEXPR_NEG_ONE] = (struct uexpr){.kind = UEXPR_NEG_ONE};

   if (ssa_alloc <= UMM_STACK_SSA) {
      s->node_id = s->stack_node_id;
      s->pm_state = s->stack_pm;
   } else {
      s->node_id = malloc(ssa_alloc * sizeof(*s->node_id));
      s->pm_state = calloc(ssa_alloc, sizeof(*s->pm_state));
      if (!s->node_id || !s->pm_state) {
         free(s->node_id);
         free(s->pm_state);
         s->node_id = NULL;
         s->pm_state = NULL;
         return false;
      }
   }
   if (s->pm_state == s->stack_pm && ssa_alloc > 0)
      memset(s->pm_state, 0, ssa_alloc * sizeof(*s->pm_state));
   if (ssa_alloc > 0)
      memset(s->node_id, -1, ssa_alloc * sizeof(*s->node_id));
   s->node_id_cap = ssa_alloc;
   s->pm_cap = ssa_alloc;

   s->seen_gen = s->stack_seen_gen;
   s->seen_out_gen = s->stack_seen_out_gen;
   s->seen_cap = UMM_STACK_UEXPR;
   s->seen_inited = false;
   s->gen = 0;

   s->inited = true;
   return true;
}

static void
umm_scratch_fini(struct umm_scratch *s)
{
   util_dynarray_fini(&s->entries);
   util_dynarray_fini(&s->nodes);
   if (!s->inited)
      return;
   if (s->pool && s->pool != s->stack_pool)
      free(s->pool);
   if (s->node_id && s->node_id != s->stack_node_id)
      free(s->node_id);
   if (s->pm_state && s->pm_state != s->stack_pm)
      free(s->pm_state);
   if (s->seen_gen && s->seen_gen != s->stack_seen_gen)
      free(s->seen_gen);
   if (s->seen_out_gen && s->seen_out_gen != s->stack_seen_out_gen)
      free(s->seen_out_gen);
   s->inited = false;
}

static void
umm_scratch_ensure_pm(struct umm_scratch *s, uint32_t needed)
{
   if (needed <= s->pm_cap)
      return;
   if (s->pm_state == s->stack_pm && needed <= UMM_STACK_SSA) {
      memset(s->pm_state + s->pm_cap, 0,
             (needed - s->pm_cap) * sizeof(*s->pm_state));
      s->pm_cap = needed;
      return;
   }
   uint32_t new_cap = MAX2(s->pm_cap * 2u, needed);
   uint8_t *new_pm;
   if (s->pm_state == s->stack_pm) {
      new_pm = calloc(new_cap, sizeof(*new_pm));
      if (!new_pm)
         return;
      if (s->pm_cap > 0)
         memcpy(new_pm, s->pm_state, s->pm_cap * sizeof(*new_pm));
   } else {
      new_pm = realloc(s->pm_state, new_cap * sizeof(*new_pm));
      if (!new_pm)
         return;
      memset(new_pm + s->pm_cap, 0, (new_cap - s->pm_cap) * sizeof(*new_pm));
   }
   s->pm_state = new_pm;
   s->pm_cap = new_cap;
}

static bool
umm_scratch_ensure_seen(struct umm_scratch *s, uint32_t nr_uexpr)
{
   if (!s->seen_inited) {
      if (nr_uexpr <= UMM_STACK_UEXPR) {
         memset(s->stack_seen_gen, 0, sizeof(s->stack_seen_gen));
         memset(s->stack_seen_out_gen, 0, sizeof(s->stack_seen_out_gen));
         s->seen_gen = s->stack_seen_gen;
         s->seen_out_gen = s->stack_seen_out_gen;
         s->seen_cap = UMM_STACK_UEXPR;
         s->gen = 0;
         s->seen_inited = true;
         return true;
      }
      s->seen_inited = true;
   }

   if (nr_uexpr <= s->seen_cap)
      return true;

   uint32_t new_cap = MAX2(s->pool_cap, nr_uexpr);
   uint32_t *new_seen = calloc(new_cap, sizeof(*new_seen));
   uint32_t *new_seen_out = calloc(new_cap, sizeof(*new_seen_out));
   if (!new_seen || !new_seen_out) {
      free(new_seen_out);
      free(new_seen);
      return false;
   }
   if (s->seen_gen && s->seen_gen != s->stack_seen_gen)
      free(s->seen_gen);
   if (s->seen_out_gen && s->seen_out_gen != s->stack_seen_out_gen)
      free(s->seen_out_gen);
   s->seen_gen = new_seen;
   s->seen_out_gen = new_seen_out;
   s->seen_cap = new_cap;
   s->gen = 0;
   return true;
}

static bool
is_preamble_movable(nir_def *def, struct umm_scratch *s, unsigned depth)
{
   const uint32_t idx = def->index;
   const bool cacheable = idx < s->pm_cap;
   if (cacheable) {
      uint8_t st = s->pm_state[idx];
      if (st != 0)
         return st == 2;
   }

   if (depth == 0)
      return false;

   /* Break cycles conservatively before recursing. */
   if (cacheable)
      s->pm_state[idx] = 1;

   bool ok = false;
   nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_load_const:
      ok = true;
      break;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      ok = true;
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (!is_preamble_movable(alu->src[i].src.ssa, s, depth - 1)) {
            ok = false;
            break;
         }
      }
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_sysval_agx:
      case nir_intrinsic_image_size:
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_bindless_image_size: {
         const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
         ok = true;
         for (unsigned i = 0; i < info->num_srcs; ++i) {
            if (!is_preamble_movable(intr->src[i].ssa, s, depth - 1)) {
               ok = false;
               break;
            }
         }
         break;
      }
      default:
         ok = false;
         break;
      }
      break;
   }
   default:
      ok = false;
      break;
   }

   if (cacheable)
      s->pm_state[idx] = ok ? 2 : 1;
   return ok;
}

static int32_t
uexpr_alloc(struct umm_ctx *ctx, struct uexpr e)
{
   if (ctx->nr_uexpr >= MAX_UEXPR) {
      ctx->overflow = true;
      return -1;
   }
   struct umm_scratch *s = ctx->s;
   if (ctx->nr_uexpr >= s->pool_cap) {
      uint32_t new_cap = MIN2(s->pool_cap * 2u, (uint32_t)MAX_UEXPR);
      struct uexpr *new_pool;
      if (s->pool == s->stack_pool) {
         new_pool = malloc(new_cap * sizeof(*new_pool));
         if (!new_pool) {
            ctx->overflow = true;
            return -1;
         }
         memcpy(new_pool, s->pool, ctx->nr_uexpr * sizeof(*new_pool));
      } else {
         new_pool = realloc(s->pool, new_cap * sizeof(*new_pool));
         if (!new_pool) {
            ctx->overflow = true;
            return -1;
         }
      }
      s->pool = new_pool;
      s->pool_cap = new_cap;
   }
   int32_t id = (int32_t)ctx->nr_uexpr++;
   s->pool[id] = e;
   return id;
}

static int32_t
uexpr_def(struct umm_ctx *ctx, nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      float f = nir_scalar_as_float(s);
      if (f == 0.0f)
         return UEXPR_ZERO;
      if (f == 1.0f)
         return UEXPR_ONE;
      if (f == -1.0f)
         return UEXPR_NEG_ONE;
   }
   return uexpr_alloc(ctx, (struct uexpr){
      .kind = UEXPR_DEF,
      .def = s,
      .cost = 0,
   });
}

static int32_t
uexpr_neg(struct umm_ctx *ctx, int32_t a)
{
   if (a < 0)
      return -1;
   if (a == UEXPR_ZERO)
      return UEXPR_ZERO;
   if (a == UEXPR_ONE)
      return UEXPR_NEG_ONE;
   if (a == UEXPR_NEG_ONE)
      return UEXPR_ONE;
   const struct uexpr *pool = ctx->s->pool;
   if (pool[a].kind == UEXPR_NEG)
      return pool[a].a;
   return uexpr_alloc(ctx, (struct uexpr){
      .kind = UEXPR_NEG,
      .a = a,
      .cost = pool[a].cost + 1,
   });
}

static int32_t
uexpr_mul(struct umm_ctx *ctx, int32_t a, int32_t b)
{
   if (a < 0 || b < 0)
      return -1;
   if (a == UEXPR_ZERO || b == UEXPR_ZERO)
      return UEXPR_ZERO;
   if (a == UEXPR_ONE)
      return b;
   if (b == UEXPR_ONE)
      return a;
   if (a == UEXPR_NEG_ONE)
      return uexpr_neg(ctx, b);
   if (b == UEXPR_NEG_ONE)
      return uexpr_neg(ctx, a);
   const struct uexpr *pool = ctx->s->pool;
   return uexpr_alloc(ctx, (struct uexpr){
      .kind = UEXPR_MUL,
      .a = a,
      .b = b,
      .cost = pool[a].cost + pool[b].cost + 1,
   });
}

static int32_t
uexpr_add(struct umm_ctx *ctx, int32_t a, int32_t b)
{
   if (a < 0 || b < 0)
      return -1;
   if (a == UEXPR_ZERO)
      return b;
   if (b == UEXPR_ZERO)
      return a;
   const struct uexpr *pool = ctx->s->pool;
   /* Collapse add(mul(x, y), z) into fma(x, y, z) to keep preamble tight. */
   if (pool[a].kind == UEXPR_MUL) {
      return uexpr_alloc(ctx, (struct uexpr){
         .kind = UEXPR_FMA,
         .a = pool[a].a,
         .b = pool[a].b,
         .c = b,
         .cost = pool[a].cost + pool[b].cost,
      });
   }
   if (pool[b].kind == UEXPR_MUL) {
      return uexpr_alloc(ctx, (struct uexpr){
         .kind = UEXPR_FMA,
         .a = pool[b].a,
         .b = pool[b].b,
         .c = a,
         .cost = pool[a].cost + pool[b].cost,
      });
   }
   return uexpr_alloc(ctx, (struct uexpr){
      .kind = UEXPR_ADD,
      .a = a,
      .b = b,
      .cost = pool[a].cost + pool[b].cost + 1,
   });
}

static nir_def *
uexpr_emit(struct umm_ctx *ctx, nir_builder *b, int32_t id)
{
   assert(id >= 0 && (uint32_t)id < ctx->nr_uexpr);
   struct uexpr *e = &ctx->s->pool[id];
   if (e->emitted)
      return e->emitted;

   nir_def *res = NULL;
   switch (e->kind) {
   case UEXPR_ZERO:
      res = nir_imm_float(b, 0.0f);
      break;
   case UEXPR_ONE:
      res = nir_imm_float(b, 1.0f);
      break;
   case UEXPR_NEG_ONE:
      res = nir_imm_float(b, -1.0f);
      break;
   case UEXPR_DEF:
      res = nir_channel(b, e->def.def, e->def.comp);
      break;
   case UEXPR_NEG:
      res = nir_fneg(b, uexpr_emit(ctx, b, e->a));
      break;
   case UEXPR_ADD:
      res = nir_fadd(b, uexpr_emit(ctx, b, e->a), uexpr_emit(ctx, b, e->b));
      break;
   case UEXPR_MUL:
      res = nir_fmul(b, uexpr_emit(ctx, b, e->a), uexpr_emit(ctx, b, e->b));
      break;
   case UEXPR_FMA:
      res = nir_ffma(b, uexpr_emit(ctx, b, e->a), uexpr_emit(ctx, b, e->b),
                     uexpr_emit(ctx, b, e->c));
      break;
   }
   e->emitted = res;
   return res;
}

static unsigned
uexpr_count_dag_ops(const struct umm_ctx *ctx, int32_t id,
                    uint32_t *seen_gen, uint32_t cur_gen)
{
   if (id < 3 || seen_gen[id] == cur_gen)
      return 0;
   seen_gen[id] = cur_gen;
   const struct uexpr *e = &ctx->s->pool[id];
   switch (e->kind) {
   case UEXPR_DEF:
      return 0;
   case UEXPR_NEG:
      return 1 + uexpr_count_dag_ops(ctx, e->a, seen_gen, cur_gen);
   case UEXPR_ADD:
   case UEXPR_MUL:
      return 1 + uexpr_count_dag_ops(ctx, e->a, seen_gen, cur_gen) +
             uexpr_count_dag_ops(ctx, e->b, seen_gen, cur_gen);
   case UEXPR_FMA:
      return 1 + uexpr_count_dag_ops(ctx, e->a, seen_gen, cur_gen) +
             uexpr_count_dag_ops(ctx, e->b, seen_gen, cur_gen) +
             uexpr_count_dag_ops(ctx, e->c, seen_gen, cur_gen);
   default:
      return 0;
   }
}

static bool
scalar_lt(nir_scalar a, nir_scalar b)
{
   if (a.def->index != b.def->index)
      return a.def->index < b.def->index;
   return a.comp < b.comp;
}

static bool
aff_from_scalar(struct umm_ctx *ctx, unsigned ssa_alloc, nir_scalar raw,
                struct aff_entry *out)
{
   nir_scalar s = nir_scalar_chase_movs(raw);
   if (!s.def || s.def->bit_size != 32)
      return false;

   struct umm_scratch *scratch = ctx->s;
   if (s.def->num_components == 1 && s.def->index < ssa_alloc) {
      int32_t nid = scratch->node_id[s.def->index];
      if (nid >= 0) {
         const struct aff_entry *entries = util_dynarray_begin(&scratch->entries);
         *out = entries[nid];
         return true;
      }
   }

   if (is_preamble_movable(s.def, scratch, 16)) {
      int32_t u = uexpr_def(ctx, s);
      if (u < 0)
         return false;
      *out = (struct aff_entry){
         .nbasis = 0,
         .bias = u,
      };
      return true;
   }

   *out = (struct aff_entry){
      .nbasis = 1,
      .basis = {s},
      .coeff = {UEXPR_ONE},
      .bias = UEXPR_ZERO,
   };
   return true;
}

static bool
aff_scale(struct umm_ctx *ctx, const struct aff_entry *in, int32_t u,
          struct aff_entry *out)
{
   if (u < 0)
      return false;
   if (u == UEXPR_ZERO) {
      *out = (struct aff_entry){
         .nbasis = 0,
         .bias = UEXPR_ZERO,
      };
      return true;
   }

   *out = (struct aff_entry){
      .nbasis = 0,
      .bias = uexpr_mul(ctx, in->bias, u),
   };
   if (out->bias < 0)
      return false;

   for (unsigned i = 0; i < in->nbasis; ++i) {
      int32_t c = uexpr_mul(ctx, in->coeff[i], u);
      if (c < 0)
         return false;
      if (c != UEXPR_ZERO) {
         out->basis[out->nbasis] = in->basis[i];
         out->coeff[out->nbasis] = c;
         out->nbasis++;
      }
   }
   return true;
}

static bool
aff_add(struct umm_ctx *ctx, const struct aff_entry *a,
        const struct aff_entry *b, struct aff_entry *out)
{
   *out = (struct aff_entry){
      .nbasis = 0,
      .bias = uexpr_add(ctx, a->bias, b->bias),
   };
   if (out->bias < 0)
      return false;

   unsigned ia = 0, ib = 0;
   while (ia < a->nbasis || ib < b->nbasis) {
      nir_scalar key;
      int32_t c;
      if (ib == b->nbasis ||
          (ia < a->nbasis && scalar_lt(a->basis[ia], b->basis[ib]))) {
         key = a->basis[ia];
         c = a->coeff[ia++];
      } else if (ia == a->nbasis || scalar_lt(b->basis[ib], a->basis[ia])) {
         key = b->basis[ib];
         c = b->coeff[ib++];
      } else {
         key = a->basis[ia];
         c = uexpr_add(ctx, a->coeff[ia++], b->coeff[ib++]);
         if (c < 0)
            return false;
      }
      if (c == UEXPR_ZERO)
         continue;
      if (out->nbasis >= MAX_BASIS)
         return false;
      out->basis[out->nbasis] = key;
      out->coeff[out->nbasis] = c;
      out->nbasis++;
   }
   return true;
}

static unsigned
uf_find(unsigned *uf, unsigned x)
{
   while (uf[x] != x) {
      uf[x] = uf[uf[x]];
      x = uf[x];
   }
   return x;
}

static void
uf_union(unsigned *uf, unsigned a, unsigned b)
{
   a = uf_find(uf, a);
   b = uf_find(uf, b);
   if (a != b)
      uf[b] = a;
}

static unsigned
aff_eval_ops(const struct aff_entry *e)
{
   if (e->nbasis == 0)
      return 0;
   return e->nbasis;
}

/* True when a multi-basis affine node is consumed more than once AND every
 * one of its underlying basis scalars is used strictly once in the shader
 * (so no other expression can ever share or cancel any basis term). Keeping
 * such a node as an opaque single basis variable avoids replicating its terms
 * across every consumer row and preserves compact 3D/4D matrix chains
 * (e.g. M2 * (M1 * (local_pos + 16 * chunk_offset))). */
static bool
aff_is_private_multiuse_leaf(const nir_alu_instr *alu,
                             const struct aff_entry *e)
{
   if (e->nbasis < 2)
      return false;

   unsigned uses = 0;
   nir_foreach_use_including_if(u, &alu->def) {
      if (++uses >= 2)
         break;
   }
   if (uses < 2)
      return false;

   for (unsigned i = 0; i < e->nbasis; ++i) {
      nir_def *bdef = e->basis[i].def;
      if (bdef->num_components != 1)
         return false;
      if (!list_is_singular(&bdef->uses))
         return false;
   }
   return true;
}

static bool
block_has_candidate_fp32_alu(const nir_block *block, unsigned min_count)
{
   unsigned count = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_alu)
         continue;
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
          alu->fp_math_ctrl != nir_fp_fast_math)
         continue;
      if (alu->op == nir_op_fneg || alu->op == nir_op_fadd ||
          alu->op == nir_op_fmul || alu->op == nir_op_ffma) {
         if (++count >= min_count)
            return true;
      }
   }
   return false;
}

static bool
opt_block(nir_block *block, unsigned ssa_alloc, bool preserve_scalar_dma,
          struct umm_scratch *s)
{
   struct umm_ctx ctx = {
      .s = s,
      .nr_uexpr = 3,
   };

   util_dynarray_clear(&s->nodes);
   util_dynarray_clear(&s->entries);

   /* Pass 1: build affine forms for single-component fast-math fp32 ALUs. */
   nir_foreach_instr(instr, block) {
      if (ctx.overflow)
         break;
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
          alu->fp_math_ctrl != nir_fp_fast_math)
         continue;

      if (is_preamble_movable(&alu->def, s, 16))
         continue;

      struct aff_entry res = {0};
      bool ok = false;

      if (alu->op == nir_op_fneg) {
         struct aff_entry a;
         if (aff_from_scalar(&ctx, ssa_alloc,
                             nir_scalar_chase_alu_src(
                                nir_get_scalar(&alu->def, 0), 0), &a) &&
             a.nbasis > 0) {
            ok = aff_scale(&ctx, &a, UEXPR_NEG_ONE, &res);
         }
      } else if (alu->op == nir_op_fadd) {
         struct aff_entry a, b;
         nir_scalar sc = nir_get_scalar(&alu->def, 0);
         if (aff_from_scalar(&ctx, ssa_alloc,
                             nir_scalar_chase_alu_src(sc, 0), &a) &&
             aff_from_scalar(&ctx, ssa_alloc,
                             nir_scalar_chase_alu_src(sc, 1), &b) &&
             (a.nbasis > 0 || b.nbasis > 0)) {
            ok = aff_add(&ctx, &a, &b, &res);
         }
      } else if (alu->op == nir_op_fmul) {
         struct aff_entry a, b;
         nir_scalar sc = nir_get_scalar(&alu->def, 0);
         if (aff_from_scalar(&ctx, ssa_alloc,
                             nir_scalar_chase_alu_src(sc, 0), &a) &&
             aff_from_scalar(&ctx, ssa_alloc,
                             nir_scalar_chase_alu_src(sc, 1), &b)) {
            if (a.nbasis == 0 && b.nbasis > 0)
               ok = aff_scale(&ctx, &b, a.bias, &res);
            else if (b.nbasis == 0 && a.nbasis > 0)
               ok = aff_scale(&ctx, &a, b.bias, &res);
         }
      } else if (alu->op == nir_op_ffma) {
         struct aff_entry a, b, c;
         nir_scalar sc = nir_get_scalar(&alu->def, 0);
         if (aff_from_scalar(&ctx, ssa_alloc,
                             nir_scalar_chase_alu_src(sc, 0), &a) &&
             aff_from_scalar(&ctx, ssa_alloc,
                             nir_scalar_chase_alu_src(sc, 1), &b) &&
             aff_from_scalar(&ctx, ssa_alloc,
                             nir_scalar_chase_alu_src(sc, 2), &c)) {
            struct aff_entry prod;
            if (a.nbasis == 0 && b.nbasis > 0 &&
                aff_scale(&ctx, &b, a.bias, &prod)) {
               ok = aff_add(&ctx, &prod, &c, &res);
            } else if (b.nbasis == 0 && a.nbasis > 0 &&
                       aff_scale(&ctx, &a, b.bias, &prod)) {
               ok = aff_add(&ctx, &prod, &c, &res);
            } else if (a.nbasis == 0 && b.nbasis == 0 && c.nbasis > 0) {
               int32_t p_u = uexpr_mul(&ctx, a.bias, b.bias);
               if (p_u >= 0) {
                  prod = (struct aff_entry){
                     .nbasis = 0,
                     .bias = p_u,
                  };
                  ok = aff_add(&ctx, &prod, &c, &res);
               }
            }
         }
      }

      if (ok && res.nbasis > 0 && !aff_is_private_multiuse_leaf(alu, &res)) {
         /* Guard against pathological coefficient blowup. */
         const struct uexpr *pool = s->pool;
         uint32_t max_cost = pool[res.bias].cost;
         for (unsigned i = 0; i < res.nbasis; ++i)
            max_cost = MAX2(max_cost, pool[res.coeff[i]].cost);
         if (max_cost <= 4096) {
            int32_t nid =
               (int32_t)util_dynarray_num_elements(&s->nodes, nir_alu_instr *);
            s->node_id[alu->def.index] = nid;
            util_dynarray_append(&s->nodes, alu);
            util_dynarray_append(&s->entries, res);
         }
      }
   }

   const unsigned nr_nodes =
      util_dynarray_num_elements(&s->nodes, nir_alu_instr *);
   bool progress = false;
   if (nr_nodes < 6 || ctx.overflow)
      goto cleanup;

   /* Pass 2: group matched divergent affine nodes into weakly connected
    * components (edges between matched nodes in this block). */
   unsigned stack_uf[UMM_STACK_NODES];
   bool stack_is_sink[UMM_STACK_NODES];
   bool stack_emit_sink[UMM_STACK_NODES];
   int32_t stack_comp_head[UMM_STACK_NODES];
   int32_t stack_comp_next[UMM_STACK_NODES];

   unsigned *uf = stack_uf;
   bool *is_sink = stack_is_sink;
   bool *emit_sink = stack_emit_sink;
   int32_t *comp_head = stack_comp_head;
   int32_t *comp_next = stack_comp_next;
   bool heap_nodes = nr_nodes > UMM_STACK_NODES;

   if (heap_nodes) {
      uf = malloc(nr_nodes * sizeof(*uf));
      is_sink = calloc(nr_nodes, sizeof(*is_sink));
      emit_sink = calloc(nr_nodes, sizeof(*emit_sink));
      comp_head = malloc(nr_nodes * sizeof(*comp_head));
      comp_next = malloc(nr_nodes * sizeof(*comp_next));
      if (!uf || !is_sink || !emit_sink || !comp_head || !comp_next) {
         free(comp_next);
         free(comp_head);
         free(emit_sink);
         free(is_sink);
         free(uf);
         goto cleanup;
      }
   } else {
      memset(is_sink, 0, nr_nodes * sizeof(*is_sink));
      memset(emit_sink, 0, nr_nodes * sizeof(*emit_sink));
   }

   for (unsigned i = 0; i < nr_nodes; ++i)
      uf[i] = i;

   nir_alu_instr **arr = util_dynarray_begin(&s->nodes);
   const struct aff_entry *entries = util_dynarray_begin(&s->entries);
   for (unsigned i = 0; i < nr_nodes; ++i) {
      nir_alu_instr *alu = arr[i];
      nir_scalar sc = nir_get_scalar(&alu->def, 0);
      unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned k = 0; k < nsrcs; ++k) {
         nir_scalar src = nir_scalar_chase_movs(nir_scalar_chase_alu_src(sc, k));
         if (src.def->num_components == 1 && src.def->index < ssa_alloc &&
             s->node_id[src.def->index] >= 0) {
            uf_union(uf, i, (unsigned)s->node_id[src.def->index]);
         }
      }

      /* A node is a sink if any of its uses is outside the matched set. */
      nir_foreach_use_including_if(u, &alu->def) {
         if (nir_src_is_if(u)) {
            is_sink[i] = true;
            break;
         }
         nir_instr *ui = nir_src_use_instr(u);
         nir_def *udef = nir_instr_def(ui);
         if (!udef || udef->index >= ssa_alloc || s->node_id[udef->index] < 0) {
            is_sink[i] = true;
            break;
         }
      }
   }

   /* Build O(N) intrusive per-root component lists in program order. */
   for (unsigned i = 0; i < nr_nodes; ++i)
      comp_head[i] = -1;
   for (unsigned j = nr_nodes; j-- > 0;) {
      unsigned root = uf_find(uf, j);
      comp_next[j] = comp_head[root];
      comp_head[root] = (int32_t)j;
   }

   /* Pass 3: evaluate each component for strict divergent ALU savings. */
   for (unsigned root = 0; root < nr_nodes; ++root) {
      if (comp_head[root] < 0)
         continue;

      unsigned old_ops = 0;
      unsigned new_ops = 0;
      unsigned nr_sinks = 0;
      unsigned max_nbasis = 0;

      for (int32_t j = comp_head[root]; j >= 0; j = comp_next[j]) {
         old_ops++;
         if (is_sink[j]) {
            const struct aff_entry *e = &entries[j];
            nr_sinks++;
            max_nbasis = MAX2(max_nbasis, e->nbasis);
            new_ops += aff_eval_ops(e);
         }
      }

      /* Require a multi-component divergent basis (nbasis >= 2) so scalar
       * single-input chains keep pure forwarding preambles (e.g. G17P uniform
       * DMA promotion) while 2D/3D/4D affine matrix chains collapse. */
      if (nr_sinks == 0 || nr_sinks > 16 ||
          (preserve_scalar_dma && max_nbasis < 2) ||
          old_ops < new_ops + 4)
         continue;

      /* Count exact unique uniform DAG ops emitted into the preamble (shared
       * intermediate matrix products are only emitted once) and the distinct
       * synthesized uniform outputs handed from the preamble to the main
       * shader. Skip components that synthesize more than 2x as many brand-new
       * preamble uniform scalars as divergent ALU ops they eliminate: when the
       * uniform file is tight or saturated, unhoisted or high-uniform
       * coefficients spill back into main-shader ALU/copies and bloat code. */
      if (!umm_scratch_ensure_seen(s, ctx.nr_uexpr))
         continue;
      if (s->gen == UINT32_MAX) {
         memset(s->seen_gen, 0, s->seen_cap * sizeof(*s->seen_gen));
         memset(s->seen_out_gen, 0, s->seen_cap * sizeof(*s->seen_out_gen));
         s->gen = 0;
      }
      const uint32_t cur_gen = ++s->gen;
      uint32_t *seen_gen = s->seen_gen;
      uint32_t *seen_out_gen = s->seen_out_gen;
      const struct uexpr *pool = s->pool;

      unsigned dag_uexpr_ops = 0;
      unsigned new_uexpr_outputs = 0;
      for (int32_t j = comp_head[root]; j >= 0; j = comp_next[j]) {
         if (!is_sink[j])
            continue;
         const struct aff_entry *e = &entries[j];
         dag_uexpr_ops += uexpr_count_dag_ops(&ctx, e->bias, seen_gen, cur_gen);
         if (e->bias >= 3 && pool[e->bias].kind != UEXPR_DEF &&
             seen_out_gen[e->bias] != cur_gen) {
            seen_out_gen[e->bias] = cur_gen;
            new_uexpr_outputs++;
         }
         for (unsigned b = 0; b < e->nbasis; ++b) {
            int32_t cid = e->coeff[b];
            dag_uexpr_ops += uexpr_count_dag_ops(&ctx, cid, seen_gen, cur_gen);
            if (cid >= 3 && pool[cid].kind != UEXPR_DEF &&
                seen_out_gen[cid] != cur_gen) {
               seen_out_gen[cid] = cur_gen;
               new_uexpr_outputs++;
            }
         }
      }
      if (dag_uexpr_ops > 512 ||
          (new_uexpr_outputs > 24u &&
           new_uexpr_outputs > 2u * (old_ops - new_ops)))
         continue;

      for (int32_t j = comp_head[root]; j >= 0; j = comp_next[j]) {
         if (is_sink[j])
            emit_sink[j] = true;
      }
   }

   /* Pass 4: emit all winning sinks in a single strict forward program-order
    * sweep across the block so lazily emitted uexprs always dominate later
    * sinks even when shared across multiple components. */
   for (unsigned j = 0; j < nr_nodes; ++j) {
      if (!emit_sink[j])
         continue;

      nir_alu_instr *alu = arr[j];
      const struct aff_entry *e = &entries[j];
      nir_builder b = nir_builder_at(nir_before_instr(&alu->instr));
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *acc = NULL;
      if (e->bias != UEXPR_ZERO)
         acc = uexpr_emit(&ctx, &b, e->bias);

      for (unsigned k = 0; k < e->nbasis; ++k) {
         nir_def *v = nir_channel(&b, e->basis[k].def, e->basis[k].comp);
         int32_t cid = e->coeff[k];
         if (!acc) {
            if (cid == UEXPR_ONE)
               acc = v;
            else if (cid == UEXPR_NEG_ONE)
               acc = nir_fneg(&b, v);
            else
               acc = nir_fmul(&b, uexpr_emit(&ctx, &b, cid), v);
         } else {
            if (cid == UEXPR_ONE)
               acc = nir_fadd(&b, v, acc);
            else if (cid == UEXPR_NEG_ONE)
               acc = nir_fadd(&b, nir_fneg(&b, v), acc);
            else
               acc = nir_ffma(&b, uexpr_emit(&ctx, &b, cid), v, acc);
         }
      }

      assert(acc != NULL);
      nir_def_rewrite_uses(&alu->def, acc);
      progress = true;
   }

   if (heap_nodes) {
      free(comp_next);
      free(comp_head);
      free(emit_sink);
      free(is_sink);
      free(uf);
   }

cleanup:
   /* Clear only the entries written for this block so multi-block shaders stay
    * O(instructions) instead of O(blocks * ssa_alloc). */
   util_dynarray_foreach(&s->nodes, nir_alu_instr *, alup) {
      s->node_id[(*alup)->def.index] = -1;
   }
   s->pool[UEXPR_ZERO].emitted = NULL;
   s->pool[UEXPR_ONE].emitted = NULL;
   s->pool[UEXPR_NEG_ONE].emitted = NULL;
   return progress;
}

bool
agx_nir_opt_uniform_matmul(nir_shader *shader, bool preserve_scalar_dma)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      bool has_rewritable_block = false;
      nir_foreach_block(block, impl) {
         if (block_has_candidate_fp32_alu(block, 6)) {
            has_rewritable_block = true;
            break;
         }
      }
      if (!has_rewritable_block) {
         nir_no_progress(impl);
         continue;
      }

      unsigned ssa_alloc = 0;
      bool impl_progress = false;

      struct umm_scratch scratch;
      scratch.inited = false;
      scratch.nodes = UTIL_DYNARRAY_INIT;
      scratch.entries = UTIL_DYNARRAY_INIT;

      nir_foreach_block(block, impl) {
         if (!block_has_candidate_fp32_alu(block, 1))
            continue;

         if (!scratch.inited) {
            nir_index_ssa_defs(impl);
            ssa_alloc = impl->ssa_alloc;
            if (!umm_scratch_init(&scratch, ssa_alloc))
               break;
         } else if (impl->ssa_alloc > scratch.pm_cap) {
            umm_scratch_ensure_pm(&scratch, impl->ssa_alloc);
         }

         impl_progress |=
            opt_block(block, ssa_alloc, preserve_scalar_dma, &scratch);
      }

      umm_scratch_fini(&scratch);

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}
