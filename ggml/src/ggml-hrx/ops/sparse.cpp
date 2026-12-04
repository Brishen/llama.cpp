#include "ggml-hrx-ops.h"

#include <climits>
#include <cmath>
#include <cstring>
#include <string>

// Ops of the sparse attention indexer: kernels/sparse/.

#define GGML_HRX_TOP_K_MAX_ROW 65536

static int64_t ggml_hrx_sp_span(const ggml_tensor * t) {
    return (int64_t) (ggml_nbytes(t) / ggml_type_size(t->type));
}

// Element strides and a span that fit the 32-bit launch scalars.
static bool ggml_hrx_sp_strides(const ggml_tensor * t, ggml_type type, int64_t s[GGML_MAX_DIMS]) {
    if (t->type != type || !ggml_hrx_elem_strides(t, s)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (s[i] >= INT_MAX) {
            return false;
        }
    }
    return ggml_hrx_sp_span(t) < INT_MAX;
}

static ggml_hrx_kernel * ggml_hrx_sp_kernel(ggml_backend_hrx_context * ctx, const char * symbol,
                                            std::vector<std::pair<std::string, std::string>> config = {}) {
    ggml_hrx_kernel_desc desc;
    desc.file   = "sparse/indexer.loom";
    desc.symbol = symbol;
    desc.config = std::move(config);
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    return ggml_hrx_get_kernel(ctx->device, desc);
}

// f32 keys only.
bool ggml_hrx_supports_lightning_indexer(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * w = op->src[2];
    const ggml_tensor * m = op->src[3];
    int64_t             s[GGML_MAX_DIMS];
    return ggml_hrx_sp_strides(q, GGML_TYPE_F32, s) && s[0] == 1 && ggml_hrx_sp_strides(k, GGML_TYPE_F32, s) && s[0] == 1 &&
           ggml_hrx_sp_strides(w, GGML_TYPE_F32, s) && ggml_hrx_sp_strides(m, GGML_TYPE_F16, s) && s[0] == 1 &&
           q->ne[0] % 4 == 0 && q->ne[1] <= 65535 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
           ggml_nelements(op) < INT_MAX && !ggml_is_empty(op);
}

bool ggml_hrx_op_lightning_indexer(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * q = node->src[0];
    const ggml_tensor * k = node->src[1];
    const ggml_tensor * w = node->src[2];
    const ggml_tensor * m = node->src[3];
    const int64_t       n = ggml_nelements(node);
    int64_t             qs[GGML_MAX_DIMS], ks[GGML_MAX_DIMS], ws[GGML_MAX_DIMS], ms[GGML_MAX_DIMS];
    ggml_hrx_sp_strides(q, GGML_TYPE_F32, qs);
    ggml_hrx_sp_strides(k, GGML_TYPE_F32, ks);
    ggml_hrx_sp_strides(w, GGML_TYPE_F32, ws);
    ggml_hrx_sp_strides(m, GGML_TYPE_F16, ms);
    return ggml_hrx_dispatch(ctx, ggml_hrx_sp_kernel(ctx, "ggml_lightning_indexer_f32"), { n },
        {
            n, q->ne[0], q->ne[1], q->ne[2], k->ne[2],
            qs[1], qs[2], qs[3], ggml_hrx_sp_span(q),
            ks[2], ks[3], ggml_hrx_sp_span(k),
            ws[0], ws[1], ws[3], ggml_hrx_sp_span(w),
            ms[1], ms[3], m->ne[3], ggml_hrx_sp_span(m),
        },
        { q, k, w, m, node });
}

// One workgroup takes one row (sparse/top_k.loom). The limit keeps rows of the size of a vocabulary (sampling on the
// backend) on the CPU.
bool ggml_hrx_supports_top_k(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * a = op->src[0];
    return a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 && ggml_is_contiguous(a) && ggml_is_contiguous(op) &&
           a->ne[0] <= GGML_HRX_TOP_K_MAX_ROW && op->ne[0] <= a->ne[0] && ggml_nelements(a) < INT_MAX &&
           ggml_nrows(a) < INT_MAX && !ggml_is_empty(op) && !ggml_is_empty(a);
}

bool ggml_hrx_op_top_k(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * a = node->src[0];
    ggml_hrx_kernel_desc desc;
    desc.file   = "sparse/top_k.loom";
    desc.symbol = "ggml_top_k_f32";
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { ggml_nrows(a) },
        { a->ne[0], node->ne[0], ggml_nelements(a), ggml_nelements(node) }, { a, node });
}

bool ggml_hrx_supports_top_k_mask(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * mask   = op->src[0];
    const ggml_tensor * top_k  = op->src[1];
    const ggml_tensor * score  = op->src[2];
    const ggml_tensor * blocks = op->src[3];
    const ggml_tensor * extra  = op->src[4];
    int64_t             s[GGML_MAX_DIMS];
    if ((op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) || !ggml_is_contiguous(op) || ggml_is_empty(op) ||
        ggml_hrx_sp_span(op) >= INT_MAX) {
        return false;
    }
    if (!ggml_hrx_sp_strides(mask, op->type, s) || s[0] != 1 || !ggml_hrx_sp_strides(top_k, GGML_TYPE_I32, s)) {
        return false;
    }
    if ((score != nullptr && !ggml_hrx_sp_strides(score, GGML_TYPE_F32, s)) ||
        (blocks != nullptr && !ggml_hrx_sp_strides(blocks, GGML_TYPE_I32, s)) ||
        (extra != nullptr && !ggml_hrx_sp_strides(extra, GGML_TYPE_I32, s))) {
        return false;
    }
    const int64_t per_row = top_k->ne[0] + (extra != nullptr ? extra->ne[0] : 0);
    return per_row < INT_MAX && ggml_nrows(op) < INT_MAX && per_row * ggml_nrows(op) < INT_MAX;
}

bool ggml_hrx_op_top_k_mask(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * mask   = node->src[0];
    const ggml_tensor * top_k  = node->src[1];
    const ggml_tensor * score  = node->src[2];
    const ggml_tensor * blocks = node->src[3];
    const ggml_tensor * extra  = node->src[4];
    const bool          f16    = node->type == GGML_TYPE_F16;

    // All cells are -inf, then the kernel copies the mask cells that stay.
    hrx_buffer_ref_t ref;
    if (!ggml_hrx_tensor_ref(node, &ref)) {
        return false;
    }
    const float ninf = -INFINITY;
    uint32_t    pattern;
    std::memcpy(&pattern, &ninf, sizeof(ninf));
    if (f16) {
        pattern = ggml_fp32_to_fp16(ninf);
    }
    if (!GGML_HRX_CHECK(hrx_stream_fill_buffer(ctx->stream, ref.buffer, ref.offset, ggml_nbytes(node), &pattern,
                                               f16 ? sizeof(ggml_fp16_t) : sizeof(float)))) {
        return false;
    }

    const int64_t n_kv    = mask->ne[0];
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_extra = extra != nullptr ? extra->ne[0] : 0;
    const int64_t n_blk   = blocks != nullptr ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks != nullptr ? blocks->ne[1] : (score != nullptr ? score->ne[0] : n_kv);
    const int64_t n       = (n_top + n_extra) * ggml_nrows(node);
    if (n == 0) {
        return true;
    }
    int64_t ms[GGML_MAX_DIMS], ts[GGML_MAX_DIMS];
    int64_t ss[GGML_MAX_DIMS] = { 0, 0, 0, 0 }, bs[GGML_MAX_DIMS] = { 0, 0, 0, 0 }, es[GGML_MAX_DIMS] = { 0, 0, 0, 0 };
    ggml_hrx_sp_strides(mask, node->type, ms);
    ggml_hrx_sp_strides(top_k, GGML_TYPE_I32, ts);
    if (score != nullptr) {
        ggml_hrx_sp_strides(score, GGML_TYPE_F32, ss);
    }
    if (blocks != nullptr) {
        ggml_hrx_sp_strides(blocks, GGML_TYPE_I32, bs);
    }
    if (extra != nullptr) {
        ggml_hrx_sp_strides(extra, GGML_TYPE_I32, es);
    }
    ggml_hrx_kernel * kernel = ggml_hrx_sp_kernel(ctx, "ggml_top_k_mask",
        { { "ggml.tkm.f16", f16 ? "1" : "0" },
          { "ggml.tkm.score", score != nullptr ? "1" : "0" },
          { "ggml.tkm.blocks", blocks != nullptr ? "1" : "0" } });
    return ggml_hrx_dispatch(ctx, kernel, { n },
        {
            n, n_top, n_extra, n_blk, n_pick, n_kv, node->ne[1], node->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3], ms[1], ms[2], ms[3], ggml_hrx_sp_span(mask),
            ts[0], ts[1], ts[2], ts[3], ggml_hrx_sp_span(top_k),
            ss[0], ss[1], ss[2], ss[3], score != nullptr ? ggml_hrx_sp_span(score) : 1,
            bs[0], bs[1], blocks != nullptr ? ggml_hrx_sp_span(blocks) : 1,
            es[0], es[1], es[2], es[3], extra != nullptr ? ggml_hrx_sp_span(extra) : 1,
            ggml_hrx_sp_span(node),
        },
        { mask, top_k, score != nullptr ? score : top_k, blocks != nullptr ? blocks : top_k,
          extra != nullptr ? extra : top_k, node });
}
