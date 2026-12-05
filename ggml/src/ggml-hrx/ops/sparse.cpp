#include "ggml-hrx-ops.h"

#include <climits>
#include <cmath>
#include <cstring>
#include <string>

// Ops of the sparse attention indexer: kernels/sparse/.

#define GGML_HRX_TOP_K_MAX_ROW 65536

// sparse/indexer_rows.loom: the most keys of a subgroup, and the subgroups that a small node is split into (a
// subgroup takes its keys one after the other).
#define GGML_HRX_IXR_CHUNK 64
#define GGML_HRX_IXR_SUBGROUPS 1024
// The fewest keys for sparse/indexer_rows.loom: with 8 or more tokens, and with fewer tokens.
#define GGML_HRX_IXR_MIN_KEYS 1024
#define GGML_HRX_IXR_MIN_KEYS_1 10240
// sparse/indexer_wmma.loom: the most blocks of 16 keys of a subgroup (a node gets 64 subgroups for each group of
// 4 tokens or more), and the fewest tokens.
#define GGML_HRX_IXW_CHUNK 16
#define GGML_HRX_IXW_MIN_TOKENS 8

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
    // 128 values and at most 4 heads on wave32: sparse/indexer_rows.loom loads each key row once for all heads.
    // sparse/indexer.loom loads it once for each head and each token, 16 bytes for each lane, which is slower when
    // the keys are many. Qwen4-35B-A3B, tokens / s with indexer.loom / indexer_rows.loom:
    // - 512 tokens: 640 keys (depth 2048) 1309 / 1273, 2100 keys (depth 8192) 1004 / 1042, 15000 keys (depth 60000)
    //   377 / 427;
    // - 1 token: 2100 keys 42.0 / 41.8, 7500 keys (depth 30000) 40.4 / 39.8, 11250 keys 38.5 / 38.4, 15000 keys
    //   34.7 / 37.4.
    const int64_t rows_min = q->ne[2] >= 8 ? GGML_HRX_IXR_MIN_KEYS : GGML_HRX_IXR_MIN_KEYS_1;
    const int64_t n_tokens = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t max_yz   = ctx->device->arch->max_workgroups_yz;
    // The matrix op with f16 queries and keys (sparse/indexer_wmma.loom), 4 tokens for each subgroup: the scores
    // are a product of 4 n_tokens rows and n_kv columns with K = 128. sparse/indexer_rows.loom takes 4 subgroup
    // reductions for each key and token. Qwen4-35B-A3B, 512 tokens, tokens / s with indexer_rows.loom / this:
    // 2048 keys (depth 8192) 1097 / 1290, 7680 keys (depth 30000) 673 / 918 (the node: 21.8 ms before).
    // 1 token at depth 30000 and batches of 4 tokens at depth 8192 are the same with both, so those keep the f32
    // kernels and their results.
    const int64_t n_tok_groups = (n_tokens + 3) / 4;
    if (ctx->device->arch->matrix_op == GGML_HRX_MATRIX_OP_WMMA_GFX11 && ctx->device->arch->wave32 && q->ne[0] == 128 &&
        q->ne[1] == 4 && ws[0] == 1 && n_tokens >= GGML_HRX_IXW_MIN_TOKENS && n_tok_groups <= max_yz && n_stream <= max_yz) {
        ggml_hrx_kernel_desc desc;
        desc.file   = "sparse/indexer_wmma.loom";
        desc.symbol = "ggml_lightning_indexer_wmma";
        const int64_t n_blocks = (k->ne[2] + 15) / 16;
        const int64_t chunk    = std::max<int64_t>(1, std::min<int64_t>(GGML_HRX_IXW_CHUNK, n_blocks / 64));
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc),
            { (n_blocks + 8 * chunk - 1) / (8 * chunk), n_tok_groups, n_stream },
            {
                n_tokens, k->ne[2],
                qs[1], qs[2], qs[3], ggml_hrx_sp_span(q),
                ks[2], ks[3], ggml_hrx_sp_span(k),
                ws[1], ws[3], ggml_hrx_sp_span(w),
                ms[1], ms[3], m->ne[3], ggml_hrx_sp_span(m), n, chunk,
            },
            { q, k, w, m, node });
    }
    if (ctx->device->arch->wave32 && q->ne[0] == 128 && q->ne[1] <= 4 && n_tokens <= max_yz && n_stream <= max_yz &&
        k->ne[2] >= rows_min) {
        ggml_hrx_kernel_desc desc;
        desc.file   = "sparse/indexer_rows.loom";
        desc.symbol = "ggml_lightning_indexer_rows";
        const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>({ GGML_HRX_IXR_CHUNK, n / GGML_HRX_IXR_SUBGROUPS, (k->ne[2] + 7) / 8 }));
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc),
            { (k->ne[2] + 8 * chunk - 1) / (8 * chunk), n_tokens, n_stream },
            {
                q->ne[1], n_tokens, k->ne[2],
                qs[1], qs[2], qs[3], ggml_hrx_sp_span(q),
                ks[2], ks[3], ggml_hrx_sp_span(k),
                ws[0], ws[1], ws[3], ggml_hrx_sp_span(w),
                ms[1], ms[3], m->ne[3], ggml_hrx_sp_span(m), n, chunk,
            },
            { q, k, w, m, node });
    }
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
    if (!GGML_HRX_CHECK(hrx_stream_fill_buffer_linear(ctx->stream, ref.buffer, ref.offset, ggml_nbytes(node), &pattern,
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
