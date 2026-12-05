#include "ggml-hrx-ops.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <string>

// Row operations of the mixture-of-experts router (kernels/moe/rows.loom): SOFT_MAX without mask, ARGSORT, SUM_ROWS
// and GET_ROWS of f32 rows. One workgroup takes one row. SOFT_MAX with a mask: kernels/elementwise/soft_max.loom.

// Element strides that fit the 32-bit launch scalars.
static bool ggml_hrx_rows_strides(const ggml_tensor * t, int64_t s[GGML_MAX_DIMS]) {
    if (!ggml_hrx_elem_strides(t, s)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (s[i] >= INT_MAX) {
            return false;
        }
    }
    return ggml_nbytes(t) / ggml_type_size(t->type) < INT_MAX;
}

static int64_t ggml_hrx_rows_span(const ggml_tensor * t) {
    return (int64_t) (ggml_nbytes(t) / ggml_type_size(t->type));
}

static bool ggml_hrx_rows_grid_fits(const ggml_hrx_device_context * dev, const ggml_tensor * t) {
    const int64_t max_yz = dev->arch->max_workgroups_yz;
    return t->ne[1] < INT_MAX && t->ne[2] <= max_yz && t->ne[3] <= max_yz;
}

static int64_t ggml_hrx_rows_f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return (int64_t) u;
}

static ggml_hrx_kernel * ggml_hrx_rows_kernel(ggml_backend_hrx_context * ctx, const char * symbol) {
    ggml_hrx_kernel_desc desc;
    desc.file   = "moe/rows.loom";
    desc.symbol = symbol;
    desc.libs   = { "motifs/math.loom" };
    return ggml_hrx_get_kernel(ctx->device, desc);
}

// Without a mask and sinks: the router kernel of moe/rows.loom. With them (attention without FLASH_ATTN_EXT):
// elementwise/soft_max.loom. No ALiBi.
bool ggml_hrx_supports_soft_max(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * a     = op->src[0];
    const ggml_tensor * mask  = op->src[1];
    const ggml_tensor * sinks = op->src[2];
    int64_t             s[GGML_MAX_DIMS];
    if (a->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || ggml_get_op_params_f32(op, 1) != 0.0f ||
        !ggml_are_same_shape(a, op) || op->nb[0] != sizeof(float) || !ggml_hrx_rows_strides(a, s) ||
        !ggml_hrx_rows_strides(op, s) || ggml_is_empty(op)) {
        return false;
    }
    if (mask == nullptr && sinks == nullptr) {
        return ggml_hrx_rows_grid_fits(dev, op);
    }
    if (a->nb[0] != sizeof(float) || ggml_nrows(op) >= INT_MAX) {
        return false;
    }
    if (mask != nullptr &&
        ((mask->type != GGML_TYPE_F32 && mask->type != GGML_TYPE_F16) || mask->ne[0] != a->ne[0] ||
         mask->ne[1] != a->ne[1] || mask->nb[0] != ggml_type_size(mask->type) || !ggml_hrx_rows_strides(mask, s))) {
        return false;
    }
    return sinks == nullptr || (sinks->type == GGML_TYPE_F32 && ggml_is_contiguous(sinks) &&
                                ggml_nelements(sinks) >= a->ne[2] && ggml_nelements(sinks) < INT_MAX);
}

bool ggml_hrx_op_soft_max(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * a     = node->src[0];
    const ggml_tensor * mask  = node->src[1];
    const ggml_tensor * sinks = node->src[2];
    int64_t             as[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    ggml_hrx_rows_strides(a, as);
    ggml_hrx_rows_strides(node, ds);
    const int64_t scale = ggml_hrx_rows_f32_bits(ggml_get_op_params_f32(node, 0));
    if (mask == nullptr && sinks == nullptr) {
        return ggml_hrx_dispatch(ctx, ggml_hrx_rows_kernel(ctx, "ggml_soft_max_f32"), { node->ne[1], node->ne[2], node->ne[3] },
            {
                node->ne[0], as[0], as[1], as[2], as[3], ggml_hrx_rows_span(a),
                ds[1], ds[2], ds[3], ggml_hrx_rows_span(node), scale,
            },
            { a, node });
    }
    int64_t ms[GGML_MAX_DIMS] = { 0, 0, 0, 0 };
    if (mask != nullptr) {
        ggml_hrx_rows_strides(mask, ms);
    }
    const int64_t n_rows = ggml_nrows(node);
    // One step covers a row of at most 4 * wg values. Few rows (decode) take 1024 work items.
    const int64_t wg = std::min<int64_t>(GGML_PAD((node->ne[0] + 3) / 4, 64), n_rows <= 64 ? 1024 : 256);
    ggml_hrx_kernel_desc desc;
    desc.file   = "elementwise/soft_max.loom";
    desc.symbol = "ggml_soft_max_ext_f32";
    desc.config = { { "ggml.sm.mask", mask == nullptr ? "0" : mask->type == GGML_TYPE_F16 ? "2" : "1" },
                    { "ggml.sm.sinks", sinks != nullptr ? "1" : "0" },
                    { "ggml.sm.wg_size", std::to_string(wg) } };
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n_rows },
        {
            node->ne[0], node->ne[1], node->ne[2],
            as[1], as[2], as[3], ggml_hrx_rows_span(a),
            mask != nullptr ? mask->ne[2] : 1, mask != nullptr ? mask->ne[3] : 1,
            ms[1], ms[2], ms[3], mask != nullptr ? ggml_hrx_rows_span(mask) : 1,
            ds[1], ds[2], ds[3], ggml_hrx_rows_span(node),
            sinks != nullptr ? ggml_nelements(sinks) : 1, scale,
        },
        { a, mask != nullptr ? mask : a, sinks != nullptr ? sinks : a, node });
}

bool ggml_hrx_supports_sum_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * a = op->src[0];
    int64_t             s[GGML_MAX_DIMS];
    return a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && op->ne[0] == 1 && op->ne[1] == a->ne[1] &&
           op->ne[2] == a->ne[2] && op->ne[3] == a->ne[3] && ggml_hrx_rows_strides(a, s) &&
           ggml_hrx_rows_strides(op, s) && ggml_hrx_rows_grid_fits(dev, op) && !ggml_is_empty(op) && !ggml_is_empty(a);
}

bool ggml_hrx_op_sum_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * a = node->src[0];
    int64_t             as[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    ggml_hrx_rows_strides(a, as);
    ggml_hrx_rows_strides(node, ds);
    return ggml_hrx_dispatch(ctx, ggml_hrx_rows_kernel(ctx, "ggml_sum_rows_f32"), { node->ne[1], node->ne[2], node->ne[3] },
        { a->ne[0], as[0], as[1], as[2], as[3], ggml_hrx_rows_span(a), ds[1], ds[2], ds[3], ggml_hrx_rows_span(node) },
        { a, node });
}

// The kernel sorts a row of at most 1024 values in workgroup memory.
bool ggml_hrx_supports_argsort(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * a = op->src[0];
    int64_t             s[GGML_MAX_DIMS];
    const int           order = ggml_get_op_params_i32(op, 0);
    return a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 && a->ne[0] <= 1024 && ggml_are_same_shape(a, op) &&
           op->nb[0] == sizeof(int32_t) && (order == GGML_SORT_ORDER_ASC || order == GGML_SORT_ORDER_DESC) &&
           ggml_hrx_rows_strides(a, s) && ggml_hrx_rows_strides(op, s) && ggml_hrx_rows_grid_fits(dev, op) &&
           !ggml_is_empty(op);
}

bool ggml_hrx_op_argsort(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * a = node->src[0];
    int64_t             as[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    ggml_hrx_rows_strides(a, as);
    ggml_hrx_rows_strides(node, ds);
    int64_t n_pad = 1, log2_pad = 0;
    while (n_pad < a->ne[0]) {
        n_pad *= 2;
        log2_pad++;
    }
    const bool desc = ggml_get_op_params_i32(node, 0) == GGML_SORT_ORDER_DESC;
    return ggml_hrx_dispatch(ctx, ggml_hrx_rows_kernel(ctx, "ggml_argsort_f32"), { node->ne[1], node->ne[2], node->ne[3] },
        {
            a->ne[0], n_pad, log2_pad, desc ? 1 : 0, as[0], as[1], as[2], as[3], ggml_hrx_rows_span(a),
            ds[1], ds[2], ds[3], ggml_hrx_rows_span(node),
        },
        { a, node });
}

// dst[:, i10, i11, i12] = src0[:, ids[i10, i11, i12], i11, i12], f32 rows.
bool ggml_hrx_supports_get_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * a   = op->src[0];
    const ggml_tensor * ids = op->src[1];
    int64_t             s[GGML_MAX_DIMS];
    const int64_t       max_yz = dev->arch->max_workgroups_yz;
    // The kernel only moves 32-bit words, so I32 rows (gemma-4 E2B: the positions of the shared-KV layers) work too.
    const bool f32 = a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
    const bool i32 = a->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32;
    // f16 and Q8_0 rows give f32 values (the cache of the sparse attention indexer has the type of the KV cache).
    const bool f16 = a->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F32;
    const bool q8  = a->type == GGML_TYPE_Q8_0 && op->type == GGML_TYPE_F32 && a->ne[0] % 32 == 0 &&
                     a->view_offs % 2 == 0 && ggml_nbytes(a) < INT_MAX;
    // The other KV cache types with a row decoder (rows/kv_rows.loom).
    if (ggml_hrx_kv_rows_fits(a)) {
        return op->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && ids->ne[3] == 1 && op->nb[0] == sizeof(float) &&
               ggml_hrx_rows_strides(ids, s) && ggml_hrx_rows_strides(op, s) && ggml_nelements(op) / 8 < INT_MAX;
    }
    return (f32 || i32 || f16 || q8) && ids->type == GGML_TYPE_I32 && ids->ne[3] == 1 &&
           op->nb[0] == sizeof(float) && (q8 || ggml_hrx_rows_strides(a, s)) && ggml_hrx_rows_strides(ids, s) &&
           ggml_hrx_rows_strides(op, s) && ids->ne[0] * ((a->ne[0] + 4095) / 4096) < INT_MAX && ids->ne[1] <= max_yz && ids->ne[2] <= max_yz &&
           !ggml_is_empty(op) && !ggml_is_empty(a);
}

bool ggml_hrx_op_get_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * a   = node->src[0];
    const ggml_tensor * ids = node->src[1];
    int64_t             as[GGML_MAX_DIMS], rs[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    if (ggml_hrx_kv_rows_fits(a)) {
        return ggml_hrx_kv_rows(ctx, a, ids, node);
    }
    const bool q8 = a->type == GGML_TYPE_Q8_0;
    if (q8) {
        // Q8_0 rows: strides in bytes.
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            as[i] = (int64_t) a->nb[i];
        }
    } else {
        ggml_hrx_rows_strides(a, as);
    }
    ggml_hrx_rows_strides(ids, rs);
    ggml_hrx_rows_strides(node, ds);
    ggml_hrx_kernel_desc desc;
    desc.file   = "moe/rows.loom";
    desc.symbol = "ggml_get_rows_f32";
    desc.libs   = { "motifs/math.loom" };
    desc.config = { { "ggml.get_rows.src_type", q8 ? "2" : a->type == GGML_TYPE_F16 ? "1" : "0" } };
    // A workgroup takes at most 4096 values of a row. A long row (a recurrent state, 524288 values) is many
    // workgroups (as one workgroup: 735 us in a 512-token batch of Qwen4).
    const int64_t seg_len = std::min<int64_t>(GGML_PAD(a->ne[0], 256), 4096);
    const int64_t segs    = (a->ne[0] + seg_len - 1) / seg_len;
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { ids->ne[0] * segs, ids->ne[1], ids->ne[2] },
        {
            a->ne[0], as[0], as[1], as[2], as[3], q8 ? (int64_t) ggml_nbytes(a) : ggml_hrx_rows_span(a),
            rs[0], rs[1], rs[2], ggml_hrx_rows_span(ids),
            ds[1], ds[2], ds[3], ggml_hrx_rows_span(node), a->ne[1], segs, seg_len,
        },
        { a, ids, node });
}

// MUL(experts, weights) followed by the ADD chain over the expert slots (build_moe_ffn): out = sum over e of
// experts[:, e, t] * weights[e, t], one dispatch (kernels/moe/rows.loom ggml_moe_combine_f32).
bool ggml_hrx_can_moe_combine(const ggml_hrx_device_context * dev, const ggml_tensor * mul, const ggml_tensor * out) {
    const ggml_tensor * a = mul->src[0];
    const ggml_tensor * w = mul->src[1];
    int64_t             s[GGML_MAX_DIMS];
    // The kernel reads the experts and the weights while it writes out.
    if (ggml_hrx_mem_overlap(out, a) || ggml_hrx_mem_overlap(out, w)) {
        return false;
    }
    return mul->op == GGML_OP_MUL && a->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
           out->type == GGML_TYPE_F32 && a->ne[3] == 1 && w->ne[0] == 1 && w->ne[1] == a->ne[1] &&
           w->ne[2] == a->ne[2] && w->ne[3] == 1 && a->nb[0] == sizeof(float) && out->nb[0] == sizeof(float) &&
           out->ne[0] == a->ne[0] && out->ne[1] == a->ne[2] && out->ne[2] == 1 && out->ne[3] == 1 &&
           ggml_hrx_rows_strides(a, s) && ggml_hrx_rows_strides(w, s) && ggml_hrx_rows_strides(out, s) &&
           a->ne[2] <= dev->arch->max_workgroups_yz && a->ne[1] <= 1024;
}

bool ggml_hrx_op_moe_combine(ggml_backend_hrx_context * ctx, const ggml_tensor * mul, const ggml_tensor * out) {
    const ggml_tensor * a = mul->src[0];
    const ggml_tensor * w = mul->src[1];
    int64_t             as[GGML_MAX_DIMS], ws[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    ggml_hrx_rows_strides(a, as);
    ggml_hrx_rows_strides(w, ws);
    ggml_hrx_rows_strides(out, ds);
    return ggml_hrx_dispatch(ctx, ggml_hrx_rows_kernel(ctx, "ggml_moe_combine_f32"), { a->ne[0], a->ne[2], 1 },
        {
            a->ne[0], a->ne[1], as[1], as[2], ggml_hrx_rows_span(a),
            ws[1], ws[2], ggml_hrx_rows_span(w), ds[1], ggml_hrx_rows_span(out),
        },
        { a, w, out });
}
