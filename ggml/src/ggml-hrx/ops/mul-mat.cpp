#include "ggml-hrx-ops.h"

#include <algorithm>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

// The matrix-op kernel (kernels/matmul/mul_mat_wmma.loom) gets wave32 providers for gfx11 and gfx12 from motifs/wmma.loom.
// Other archs use the tiled kernel without matrix ops until their layout is validated.
static bool ggml_hrx_mul_mat_wmma_arch(const ggml_hrx_device_context * dev) {
    const ggml_hrx_matrix_op op = dev->arch->matrix_op;
    return (op == GGML_HRX_MATRIX_OP_WMMA_GFX11 || op == GGML_HRX_MATRIX_OP_WMMA_GFX12) && dev->arch->wave32;
}

// Weight type config value of kernels/matmul/lib/mm_core.loom. The value is -1 if the type is not supported.
static int ggml_hrx_mul_mat_weight_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0: return 2;
        case GGML_TYPE_Q8_0: return 3;
        case GGML_TYPE_Q6_K: return 4;
        case GGML_TYPE_Q4_K: return 5;
        case GGML_TYPE_Q5_K: return 6;
        case GGML_TYPE_Q5_0: return 9;
        default:             return -1;
    }
}

// Weight type config value of the matrix-op kernels (@ggml.weight.wmma16): the quantized types above, 7 for F16,
// 8 for F32 and 10 for BF16 (motifs/float.loom). 11 is BF16 with the bf16 matrix op (see ggml_hrx_op_mul_mat).
static int ggml_hrx_mul_mat_wmma_weight_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:  return 7;
        case GGML_TYPE_F32:  return 8;
        case GGML_TYPE_BF16: return 10;
        default:             return ggml_hrx_mul_mat_weight_type(type);
    }
}

static bool ggml_hrx_mul_mat_float_weights(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

// Weight strides and spans are in halves. Q4_0, Q8_0, Q5_0 and Q6_K blocks have only 2-byte alignment.
static bool ggml_hrx_mul_mat_weight_strides(const ggml_tensor * w, int64_t s[GGML_MAX_DIMS]) {
    if (w->view_offs % 2 != 0) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (w->nb[i] % 2 != 0) {
            return false;
        }
        s[i] = (int64_t) (w->nb[i] / 2);
    }
    return true;
}

// llama.cpp rotates Q, K and V for quantized KV caches with a Walsh-Hadamard matrix and marks the MUL_MAT with
// GGML_HINT_SRC0_IS_HADAMARD. kernels/matmul/fwht.loom computes it as a fast transform and does not read src0.
static bool ggml_hrx_mul_mat_is_fwht(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    const int64_t       n = x->ne[0];
    return ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD && w->type == GGML_TYPE_F32 &&
           x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && w->ne[0] == n && w->ne[1] == n &&
           n >= 2 && n <= 4096 && (n & (n - 1)) == 0 && ggml_is_contiguous(x) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(x, op) && ggml_nrows(x) <= UINT32_MAX && ggml_nelements(x) < INT_MAX;
}

static bool ggml_hrx_op_fwht(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * x = node->src[1];
    const int64_t       n = x->ne[0];
    if (ggml_is_empty(node)) {
        return true;
    }
    int64_t log2_n = 0;
    while ((int64_t(1) << log2_n) < n) {
        log2_n++;
    }
    const float scale = 1.0f / std::sqrt((float) n);
    uint32_t    scale_bits;
    std::memcpy(&scale_bits, &scale, sizeof(scale_bits));

    ggml_hrx_kernel_desc desc;
    desc.file   = "matmul/fwht.loom";
    desc.symbol = "ggml_fwht_f32";
    // Up to 4096 / n rows for each workgroup, keeping 2 workgroups for each compute unit (decode has few rows).
    const int64_t rows_per = std::max<int64_t>(1, std::min<int64_t>(4096 / n, ggml_nrows(x) / (2 * ctx->device->n_cu)));
    const int64_t n_groups = (ggml_nrows(x) + rows_per - 1) / rows_per;
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n_groups },
                             { n, log2_n, rows_per, ggml_nelements(x), ggml_nelements(node), (int64_t) scale_bits }, { x, node });
}

// Whether the precision hint of src[1] (ggml_prec_set_src) allows converting it to prec: the WMMA kernels round the
// input to f16 (GGML_PREC_F16), the 2 to 16 column kernels quantize it to 8 bits (GGML_PREC_Q8). The other kernels
// keep it in f32.
static bool ggml_hrx_src1_allows(const ggml_tensor * node, ggml_prec prec) {
    const ggml_prec p = ggml_prec_get_src(node, 1);
    return p == GGML_PREC_UNDEFINED || p >= prec;
}

// f32, f16 and bf16 weights (matmul/mul_mat_f32.loom), for small matrices such as the mixture-of-experts router.
static bool ggml_hrx_supports_mul_mat_f32(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (!ggml_hrx_mul_mat_float_weights(w->type) || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        ggml_is_empty(op)) {
        return false;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_elem_strides(w, s) || !ggml_hrx_elem_strides(x, s) || !ggml_hrx_elem_strides(op, s) ||
        w->nb[0] != ggml_type_size(w->type) || x->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t max_yz = dev->arch->max_workgroups_yz;
    return x->ne[1] <= max_yz && x->ne[2] * x->ne[3] <= max_yz && ggml_nbytes(w) <= INT_MAX &&
           ggml_nbytes(x) <= INT_MAX && ggml_nbytes(op) <= INT_MAX;
}

static bool ggml_hrx_op_mul_mat_f32(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    int64_t ws[GGML_MAX_DIMS], xs[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(w, ws);
    ggml_hrx_elem_strides(x, xs);
    ggml_hrx_elem_strides(node, ds);
    // One row of at most 64 values for each of many batches (the dilated depthwise conv of the Qwen4 per-layer
    // embedding: 4 values, 8192 batches): one work item for each result value (matmul/mul_mat_dots.loom). The
    // kernels below have a workgroup for each row and batch: 512 columns 10.9 ms, 1 column 163 us.
    const int64_t n_batch = x->ne[2] * x->ne[3];
    if (w->ne[1] == 1 && w->ne[0] <= 64 && n_batch >= 64 && w->type != GGML_TYPE_BF16 &&
        x->ne[1] * n_batch < INT_MAX) {
        const int64_t n = x->ne[1] * n_batch;
        ggml_hrx_kernel_desc ddesc;
        ddesc.file   = "matmul/mul_mat_dots.loom";
        ddesc.symbol = "ggml_mul_mat_dots";
        ddesc.config = { { "ggml.mul_mat.dots_w16", w->type == GGML_TYPE_F16 ? "1" : "0" },
                         ggml_hrx_elementwise_wg_config(ctx->device) };
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, ddesc), { n },
            {
                n, w->ne[0], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
                ws[2], ws[3], (int64_t) (ggml_nbytes(w) / ggml_type_size(w->type)),
                xs[1], xs[2], xs[3], (int64_t) (ggml_nbytes(x) / sizeof(float)),
                ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
            },
            { w, x, node });
    }
    ggml_hrx_kernel_desc desc;
    desc.file   = "matmul/mul_mat_f32.loom";
    // Few columns: one row per workgroup (ggml_mul_mat_f32_row), else 8 rows (gemma-4-26B-A4B router, 1 column:
    // 16 workgroups for 128 rows with 8 rows each).
    // Up to 4 columns with K and the strides multiples of 8: 8 consecutive values per load (ggml_mul_mat_f32_row8).
    bool vec8 = x->ne[1] <= 4 && w->ne[0] % 8 == 0 && w->view_offs % 32 == 0 && x->view_offs % 32 == 0;
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        vec8 = vec8 && ws[i] % 8 == 0 && xs[i] % 8 == 0;
    }
    // 64 rows or more: one subgroup for each row (ggml_mul_mat_f32_rows8). ggml_mul_mat_f32_row8 has a workgroup of
    // 256 work items for each row, and with K = 256 only 32 of them have values. gemma-4-E2B has 2 such products in
    // each layer (256 -> 1536 and 1536 -> 256, f32): decode 94.7 -> 100.3 tokens / s. gemma-4-26B-A4B (the router,
    // 128 rows of 2816 values) does not change.
    const bool rows8 = vec8 && w->ne[1] >= 64;
    desc.symbol = rows8 ? "ggml_mul_mat_f32_rows8" : vec8 ? "ggml_mul_mat_f32_row8" : x->ne[1] <= 8 ? "ggml_mul_mat_f32_row" : "ggml_mul_mat_f32";
    desc.libs   = { "matmul/lib/mm_core.loom" };
    desc.config = { { "ggml.mul_mat.f32_w16", w->type == GGML_TYPE_F16 ? "1" : w->type == GGML_TYPE_BF16 ? "2" : "0" } };
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { w->ne[1], x->ne[1], x->ne[2] * x->ne[3] },
        {
            w->ne[0], w->ne[1], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
            ws[1], ws[2], ws[3], (int64_t) (ggml_nbytes(w) / ggml_type_size(w->type)),
            xs[1], xs[2], xs[3], (int64_t) (ggml_nbytes(x) / sizeof(float)),
            ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
        },
        { w, x, node });
}

// Row stride of the f16 input copy: K rounded up to 64, plus 64 (see matmul/x_f16.loom).
static int64_t ggml_hrx_mul_mat_x16_stride(int64_t k_size) {
    return (k_size + 63) / 64 * 64 + 64;
}

// Makes the f16 (or bf16) copy of x (matmul/x_f16.loom) at the start of a scratch buffer of at least scratch_bytes:
// n_batch batches of n_cols rows. A matmul that follows with the same input reuses the copy (attn_q, attn_k and
// attn_v; ffn_gate and ffn_up). The copy is at ctx->x16_offset of the scratch buffer. Returns nullptr on failure.
static hrx_buffer_t ggml_hrx_mul_mat_x16(ggml_backend_hrx_context * ctx, const ggml_tensor * x, int64_t n_cols,
                                         int64_t n_batch, int64_t ne12, const int64_t xs[GGML_MAX_DIMS],
                                         size_t scratch_bytes, bool bf16 = false) {
    const int64_t k_size     = x->ne[0];
    const int64_t x16_stride = ggml_hrx_mul_mat_x16_stride(k_size);
    const int64_t x16_n      = n_batch * n_cols * x16_stride;
    if (ctx->x16_src == x && !ctx->x16_q8 && ctx->x16_stride == x16_stride && ctx->x16_bf16 == bf16 &&
        ctx->x16_offset + scratch_bytes <= ctx->scratch_size) {
        return ctx->scratch;
    }
    hrx_buffer_t     scratch = ggml_hrx_scratch(ctx, scratch_bytes);
    ctx->x16_offset = 0;
    hrx_buffer_ref_t x_ref;
    if (scratch == nullptr || !ggml_hrx_tensor_ref(x, &x_ref)) {
        return nullptr;
    }
    const hrx_buffer_ref_t x16_ref = { scratch, 0, (size_t) x16_n * sizeof(ggml_fp16_t) };
    ggml_hrx_kernel_desc   desc;
    desc.file   = "matmul/x_f16.loom";
    desc.symbol = "ggml_mul_mat_x_f16";
    desc.config = { { "ggml.mul_mat.x_bf16", bf16 ? "1" : "0" } };
    if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, desc), { x16_stride / 8, n_cols, n_batch },
            { k_size, x16_stride, n_cols, ne12, xs[1], xs[2], xs[3], (int64_t) (ggml_nbytes(x) / sizeof(float)), x16_n },
            { x_ref, x16_ref })) {
        return nullptr;
    }
    ctx->x16_src    = x;
    ctx->x16_stride = x16_stride;
    ctx->x16_bf16   = bf16;
    ctx->x16_q8     = false;
    return scratch;
}

bool ggml_hrx_mul_mat_x16_claim(ggml_backend_hrx_context * ctx, const ggml_tensor * x, hrx_buffer_ref_t * ref, int64_t * stride) {
    const int64_t x16_stride = ggml_hrx_mul_mat_x16_stride(x->ne[0]);
    const int64_t x16_n      = x->ne[1] * x16_stride;
    if (x->ne[2] != 1 || x->ne[3] != 1 || x16_n >= INT_MAX) {
        return false;
    }
    const size_t bytes   = (size_t) x16_n * sizeof(ggml_fp16_t);
    hrx_buffer_t scratch = ggml_hrx_scratch(ctx, bytes);
    if (scratch == nullptr) {
        return false;
    }
    ctx->x16_src    = x;
    ctx->x16_stride = x16_stride;
    ctx->x16_bf16   = false;
    ctx->x16_q8     = false;
    ctx->x16_offset = 0;
    *ref    = { scratch, 0, bytes };
    *stride = x16_stride;
    return true;
}

// f16 and bf16 weights with the packed dot product (matmul/mul_mat_dot2.loom): the input is rounded to the weight
// type, so the src1 precision request must allow that.
static bool ggml_hrx_mul_mat_use_dot2(const ggml_tensor * node, const int64_t xs[GGML_MAX_DIMS]) {
    const ggml_tensor * w = node->src[0];
    if (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16) {
        return false;
    }
    if (!ggml_hrx_src1_allows(node, w->type == GGML_TYPE_F16 ? GGML_PREC_F16 : GGML_PREC_BF16)) {
        return false;
    }
    // Small K: the padded rows of the input copy would take more memory than the input.
    const int64_t x16_stride = ggml_hrx_mul_mat_x16_stride(w->ne[0]);
    return xs[0] == 1 && w->ne[0] % 8 == 0 && x16_stride <= 2 * w->ne[0];
}

static bool ggml_hrx_op_mul_mat_dot2(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    int64_t ws[GGML_MAX_DIMS], xs[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(w, ws);
    ggml_hrx_elem_strides(x, xs);
    ggml_hrx_elem_strides(node, ds);
    const bool    bf16       = w->type == GGML_TYPE_BF16;
    const int64_t n_cols     = x->ne[1];
    const int64_t n_batch    = x->ne[2] * x->ne[3];
    const int64_t x16_stride = ggml_hrx_mul_mat_x16_stride(w->ne[0]);
    const int64_t x16_n      = n_batch * n_cols * x16_stride;
    const size_t  x16_bytes  = (size_t) x16_n * sizeof(ggml_fp16_t);
    hrx_buffer_t  scratch    = ggml_hrx_mul_mat_x16(ctx, x, n_cols, n_batch, x->ne[2], xs, x16_bytes, bf16);
    hrx_buffer_ref_t w_ref, d_ref;
    if (scratch == nullptr || !ggml_hrx_tensor_ref(w, &w_ref) || !ggml_hrx_tensor_ref(node, &d_ref)) {
        return false;
    }
    const hrx_buffer_ref_t x16_ref = { scratch, ctx->x16_offset, x16_bytes };
    ggml_hrx_kernel_desc desc;
    desc.file   = "matmul/mul_mat_dot2.loom";
    desc.symbol = "ggml_mul_mat_dot2";
    desc.libs   = { "matmul/lib/mm_core.loom" };
    desc.config = {
        { "ggml.mul_mat.dot2_bf16", bf16 ? "1" : "0" },
        { "ggml.mul_mat.dot2_cols", std::to_string(std::min<int64_t>(n_cols, 8)) },
    };
    return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, desc), { w->ne[1], n_cols, n_batch },
        {
            w->ne[0], w->ne[1], n_cols, x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
            ws[1], ws[2], ws[3], (int64_t) (ggml_nbytes(w) / ggml_type_size(w->type)),
            x16_stride, n_cols * x16_stride, x->ne[2] * n_cols * x16_stride, x16_n,
            ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
        },
        { w_ref, x16_ref, d_ref });
}

bool ggml_hrx_supports_mul_mat(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    // The kernels do not apply the optional weight and activation scales of ggml_mul_mat_ext.
    if (op->src[2] != nullptr || op->src[3] != nullptr) {
        return false;
    }
    if (ggml_hrx_mul_mat_is_fwht(op)) {
        return true;
    }
    if (ggml_hrx_mul_mat_float_weights(w->type)) {
        return ggml_hrx_supports_mul_mat_f32(dev, op);
    }
    if (ggml_hrx_mul_mat_weight_type(w->type) < 0 || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    // The kernels read K in whole blocks.
    if (w->ne[0] % ggml_blck_size(w->type) != 0) {
        return false;
    }
    // Q5_K: no ggml_mul_mat_tiled; 1 column (vec1), 2 to 8 (q8x, 8-bit input) or the matrix-op kernels (f16 input).
    if (w->type == GGML_TYPE_Q5_K) {
        const ggml_prec p     = ggml_prec_get_src(op, 1);
        const bool      to_q8 = p == GGML_PREC_UNDEFINED || p >= GGML_PREC_Q8;
        const bool      to_16 = p == GGML_PREC_UNDEFINED || p >= GGML_PREC_F16;
        const bool      ok    = x->ne[1] == 1 || (x->ne[1] <= 8 && to_q8 && w->ne[0] <= 32768) ||
                                (x->ne[1] > 8 && to_16 && ggml_hrx_mul_mat_wmma_arch(dev));
        if (!ok || x->nb[0] != sizeof(float)) {
            return false;
        }
    }
    // graph_compute skips an empty dst (for example no output rows).
    if (ggml_is_empty(op)) {
        return true;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_mul_mat_weight_strides(w, s) || !ggml_hrx_elem_strides(x, s) || !ggml_hrx_elem_strides(op, s)) {
        return false;
    }
    if (x->view_offs % sizeof(float) != 0 || op->nb[0] != sizeof(float)) {
        return false;
    }
    // An empty tensor cannot be a buffer binding.
    if (ggml_is_empty(w) || ggml_is_empty(x)) {
        return false;
    }
    // The tiled kernels use one workgroup in y for each 32 rows or columns.
    const int64_t max_yz = dev->arch->max_workgroups_yz;
    if ((w->ne[1] + 31) / 32 > max_yz || (x->ne[1] + 31) / 32 > max_yz || x->ne[2] * x->ne[3] > max_yz) {
        return false;
    }
    // Indices, strides and spans are 32-bit launch scalars.
    return ggml_nbytes(w) <= INT_MAX && ggml_nbytes(x) <= INT_MAX && ggml_nbytes(op) <= INT_MAX;
}

// The matrix-op kernel needs contiguous input rows.
// It converts src1 to F16. The src1 precision request must allow this.
static bool ggml_hrx_mul_mat_use_wmma(const ggml_tensor * node, const int64_t xs[GGML_MAX_DIMS]) {
    const ggml_prec prec_src1 = ggml_prec_get_src(node, 1);
    if (prec_src1 != GGML_PREC_UNDEFINED && prec_src1 < GGML_PREC_F16) {
        return false;
    }
    return xs[0] == 1;
}

// Whether the 128-row tile kernels take the product: gfx11, and 4096 rows or 48 tiles of 128 x 128.
static bool ggml_hrx_mul_mat_tiles128(const ggml_hrx_device_context * dev, const ggml_tensor * w, const ggml_tensor * x) {
    const int64_t tiles128 = ((w->ne[1] + 127) / 128) * ((x->ne[1] + 127) / 128) * x->ne[2] * x->ne[3];
    return (w->ne[1] >= 4096 || tiles128 >= 48) && dev->arch->matrix_op == GGML_HRX_MATRIX_OP_WMMA_GFX11;
}

// Whether a 128-row tile product uses 128 x 256 tiles (mul_mat_wmma256.loom).
// A product with at most 512 rows takes them with the K split from 17 columns (the runs of
// ggml_hrx_mul_mat_q8x_runs come first). Qwen4-35B-A3B, ms for a batch with the split from 129 columns / from 17:
// 32 tokens 95.3 / 93.9, 48 tokens 111.4 / 108.2, 64 tokens 124.9 / 122.3, 96 tokens 141.2 / 130.7, 128 tokens
// 159.0 / 147.1. For products with more rows it was slower (64 tokens 126.8 ms, 128 tokens 152.3 ms).
static bool ggml_hrx_mul_mat_tiles256(const ggml_tensor * w, const ggml_tensor * x) {
    // At most 512 rows in one batch (the products of ggml_hrx_mul_mat_ksplit_route): from 17 columns.
    const int64_t min_cols = w->ne[1] <= 512 && x->ne[2] * x->ne[3] == 1 ? 16 : 128;
    return x->ne[1] > min_cols && (w->type != GGML_TYPE_Q4_0 || w->ne[0] < 8192);
}

// Subgroups that a product with a K split gets at least, if K has enough steps (GGML_HRX_KSPLIT_MIN_STEPS for each
// segment). Qwen4-35B-A3B, 512 columns: 640, 1024 and 2048 give the same prefill speed.
#define GGML_HRX_KSPLIT_SUBGROUPS 1024
#define GGML_HRX_KSPLIT_MIN_STEPS 4

// A product with few 128 x 256 tiles (few output rows) below the tile limit of ggml_hrx_mul_mat_tiles128: it takes
// ggml_mul_mat_wmma256 with the K range split over more workgroups, which store partial sums, and
// matmul/ksum.loom adds them. Without the split a workgroup goes through all of K and most of the device has no
// work. Against ggml_mul_mat_wmma (128 x 64 tiles, f32 input) for a 512-token batch of Qwen4-35B-A3B, us with a
// synchronize after each node: Q8_0 2048 -> 64 rows 163 -> 72, 2048 -> 512 154 -> 123, 8192 -> 260 596 -> 520,
// BF16 2048 -> 128 972 -> below 70.
static bool ggml_hrx_mul_mat_ksplit_route(const ggml_hrx_device_context * dev, const ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    // More than 512 rows (4 row tiles) keep ggml_mul_mat_wmma: gemma-4-12B, 256 columns, was 2% slower with the split.
    return dev->arch->matrix_op == GGML_HRX_MATRIX_OP_WMMA_GFX11 && ggml_hrx_mul_mat_tiles256(w, x) && w->ne[1] <= 512 &&
           x->ne[2] * x->ne[3] == 1 && node->nb[1] == (size_t) w->ne[1] * sizeof(float) && (w->ne[1] * x->ne[1]) % 4 == 0;
}

// The segments of a K split: the count and the K values of each. 1 segment: no split.
static int64_t ggml_hrx_mul_mat_ksplit(const ggml_tensor * w, const ggml_tensor * x, int64_t * seg_len) {
    const int64_t waves = ((w->ne[1] + 127) / 128) * ((x->ne[1] + 255) / 256) * 16;
    const int64_t steps = (w->ne[0] + 63) / 64;
    const int64_t want  = std::min<int64_t>({ (GGML_HRX_KSPLIT_SUBGROUPS + waves - 1) / waves,
                                               steps / GGML_HRX_KSPLIT_MIN_STEPS, 64 });
    if (want <= 1) {
        *seg_len = 64;
        return 1;
    }
    *seg_len = (steps + want - 1) / want * 64;
    return (w->ne[0] + *seg_len - 1) / *seg_len;
}

// 2 to 16 columns (speculative decoding verify, short turns, parallel streams): mul_mat_vec_q8x.loom reads each
// weight block once for all columns with 8-bit input codes.
// 9 to 16 columns (ggml_mul_mat_vec_q8r16) need up to 215 registers for each lane, and the subgroups of a workgroup
// must all be on the device at one time: gfx1151 has 6144 registers for a workgroup (28 subgroups run, 29 do not
// return from the barrier). The limit is 24 subgroups (K = 24576).
static bool ggml_hrx_mul_mat_use_q8x(const ggml_tensor * node, const int64_t xs[GGML_MAX_DIMS]) {
    const ggml_tensor * w        = node->src[0];
    const ggml_tensor * x        = node->src[1];
    const int64_t       max_cols = w->ne[0] <= 24576 ? 16 : 8;
    return !ggml_hrx_mul_mat_float_weights(w->type) && ggml_hrx_src1_allows(node, GGML_PREC_Q8) && x->ne[1] >= 2 &&
           x->ne[1] <= max_cols && xs[0] == 1 && w->ne[0] % 32 == 0 && w->ne[0] <= 32768;
}

// More than 16 columns: ggml_mul_mat_vec_q8r16 for runs of at most 16 columns.
// At most 512 output rows and K of 4096 or more, up to 128 columns: the matrix-op kernels have few workgroups for
// such a product and a cost that does not depend on the column count. Qwen4-35B-A3B, Q8_0 8192 -> 260 (80 for a batch), us with a synchronize after each node: 16 columns
// 59, 17 columns 238 with the matrix-op kernel. Tokens / s of a batch, the matrix-op kernel / the runs: 17 tokens
// 167 / 192, 33 tokens 287 / 321, 64 tokens 466 / 507, 128 tokens 755 / 787, 192 tokens 1063 / 1024.
// Other products: 2 runs for 17 to 24 columns, and for 25 to 32 columns of a weight of 32M values or more. Tokens / s
// of a batch, the matrix-op kernels / runs for all products: gemma-4-31B Q4_K_M 24 tokens 75 / 113, 32 tokens
// 100 / 126, 48 tokens 143 / 128; gemma-4-12B 232 / 292, 307 / 342, 442 / 362; gemma-4-E2B 1534 / 1566,
// 2020 / 1827, 2926 / 2338; Qwen4-35B-A3B 247 / 250, 308 / 303, 397 / 363.
#define GGML_HRX_Q8X_RUNS_MAX_COLS 128
#define GGML_HRX_Q8X_RUNS_LARGE    (32 * 1024 * 1024)

static bool ggml_hrx_mul_mat_q8x_runs(const ggml_tensor * node, const int64_t xs[GGML_MAX_DIMS]) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    // Few rows and a long K, any product with up to 24 columns, a large weight with up to 32.
    const bool few   = w->ne[1] <= 512 && w->ne[0] >= 4096 && x->ne[1] <= GGML_HRX_Q8X_RUNS_MAX_COLS;
    const bool two   = x->ne[1] <= 24;
    const bool large = x->ne[1] <= 32 && w->ne[0] * w->ne[1] >= GGML_HRX_Q8X_RUNS_LARGE;
    if (x->ne[1] <= 16 || !(few || two || large) || x->ne[2] * x->ne[3] != 1) {
        return false;
    }
    ggml_tensor xh = *x;
    ggml_tensor nh = *node;
    xh.ne[1]  = 16;
    nh.ne[1]  = 16;
    nh.src[1] = &xh;
    return ggml_hrx_mul_mat_use_q8x(&nh, xs);
}

// matmul/mul_mat_direct.loom: the matrix op with fragments loaded from the buffers (weights) and the f16 input copy,
// without staged tiles. A product gets about GGML_HRX_DIRECT_SUBGROUPS subgroups through a split of K
// (matmul/ksum.loom adds the partial sums), each with GGML_HRX_DIRECT_MIN_STEPS steps of 64 K values or more.
// It takes
// - 17 to 64 columns (one group of columns for a subgroup) and a weight of at most GGML_HRX_DIRECT_MAX_WEIGHTS values.
//   Without the limit: gemma-4-12B q4_0 (3840 -> 15360) 24 / 48 / 64 tokens 294 -> 239, 445 -> 403, 575 -> 494
//   tokens / s, gemma-4-31B Q4_K_M (5376 -> 21504) 112 -> 55, 144 -> 101, 183 -> 126. With it: gemma-4-12B 32 / 48 /
//   64 tokens 321 -> 350, 445 -> 465, 576 -> 594, gemma-4-31B the same, gemma-4-E2B 24 / 32 / 48 / 64 tokens
//   1601 -> 2188, 2030 -> 2798, 2961 -> 3861, 3843 -> 4722,
// - 65 to 128 columns with at most 512 rows,
// - 9 to 16 columns with K of at most 512: the 8-bit kernels for 9 to 16 columns have few lane groups with a short K
//   (Qwen4 Q8_0 256 -> 8192, 79 for a batch: 7.0 ms of a 68 ms batch of 16 tokens).
// Qwen4-35B-A3B UD-Q4_K_XL, us for a product with 64 columns, the kernels before / this (GPU timestamps between the
// nodes): Q8_0 2048 -> 12288 341 / 288, 4096 -> 2048 145 / 115, 2048 -> 8192 264 / 184, 8192 -> 260 83 / 53,
// 2048 -> 512 43 / 34, 256 -> 8192 52 / 42, f32 2048 -> 256 58 / 51.
// ms for a batch without / with: 12 tokens 60.3 / 54.3, 16 tokens 70.0 / 57.1, 24 tokens 89.9 / 65.6, 32 tokens
// 94.4 / 71.6, 48 tokens 106.3 / 85.9, 64 tokens 119.3 / 99.3, 96 tokens 129.5 / 123.3, 128 tokens 151.0 / 137.4.
// Q8_0 weights have their own fragment code in the kernel (16 codes to f16, times the f16 scale): 2048 -> 12288
// 278 -> 224 us, 4096 -> 2048 117 -> 97, 8192 -> 260 54 -> 49; a batch of 64 tokens 99.7 -> 93.2 ms with it and the
// same change in motifs/q8_0.loom. Fragment code of that kind for f32, f16 and bf16 weights gave nothing (those
// products are few and small).
// The same kernel for 9 to 16 columns of the other products was slower than the 8-bit kernels (12 tokens
// 56.5 -> 57.2 ms, 15 tokens 59.3 -> 62.1).
// With more rows and 65 to 128 columns the tile kernels are faster (96 tokens 123.3 / 125.9 ms, 128 tokens
// 137.4 / 145.5): a subgroup reads the input columns again for each 16 rows.
#define GGML_HRX_DIRECT_SUBGROUPS 512
#define GGML_HRX_DIRECT_MAX_WEIGHTS (32 * 1024 * 1024)
#define GGML_HRX_DIRECT_MIN_STEPS 2

static bool ggml_hrx_mul_mat_direct_route(const ggml_hrx_device_context * dev, const ggml_tensor * node,
                                          const int64_t xs[GGML_MAX_DIMS]) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    // One group of 64 columns, more columns for few rows, fewer columns for a short K.
    const bool one_grp  = x->ne[1] >= 17 && x->ne[1] <= 64 && w->ne[0] * w->ne[1] <= GGML_HRX_DIRECT_MAX_WEIGHTS;
    const bool few_rows = w->ne[1] <= 512 && x->ne[1] >= 17 && x->ne[1] <= 128;
    const bool short_k  = w->ne[0] <= 512 && x->ne[1] >= 9 && x->ne[1] <= 64;
    int64_t ws[GGML_MAX_DIMS];
    // The partial sums have the order of dst, and matmul/ksum.loom takes 4 values at a time.
    return dev->arch->matrix_op == GGML_HRX_MATRIX_OP_WMMA_GFX11 && dev->arch->wave32 && (few_rows || one_grp || short_k) &&
           ggml_hrx_src1_allows(node, GGML_PREC_F16) && ggml_hrx_mul_mat_use_wmma(node, xs) &&
           ggml_hrx_mul_mat_wmma_weight_type(w->type) >= 2 && ggml_hrx_mul_mat_weight_strides(w, ws) &&
           w->ne[0] % 64 == 0 && w->ne[2] * w->ne[3] == 1 && x->ne[2] * x->ne[3] == 1 &&
           node->nb[1] == (size_t) w->ne[1] * sizeof(float) && (w->ne[1] * x->ne[1]) % 4 == 0;
}

// f32, f16 and bf16 weights take the matrix-op kernels with more input columns than this.
#define GGML_HRX_FLOAT_VEC_MAX_COLS 64

// The float weights are not included: they can take the bf16 copy or another kernel.
bool ggml_hrx_mul_mat_reads_x16(const ggml_hrx_device_context * dev, const ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    int64_t xs[GGML_MAX_DIMS];
    if (node->op != GGML_OP_MUL_MAT || !ggml_hrx_supports_mul_mat(dev, node) || ggml_hrx_mul_mat_is_fwht(node) ||
        x->ne[2] != 1 || x->ne[3] != 1 || !ggml_hrx_elem_strides(x, xs)) {
        return false;
    }
    // matmul/mul_mat_direct.loom reads the f16 copy for all weight types.
    if (ggml_hrx_mul_mat_direct_route(dev, node, xs)) {
        return true;
    }
    if (ggml_hrx_mul_mat_float_weights(w->type)) {
        return false;
    }
    // More than 8 columns and not q8x: no vector kernel takes the product (see ggml_hrx_op_mul_mat).
    const ggml_hrx_mul_mat_vec_tune & mv = dev->tune->mul_mat_vec[w->type];
    return x->ne[1] > std::max<int64_t>(8, mv.max_cols) && !ggml_hrx_mul_mat_use_q8x(node, xs) &&
           !ggml_hrx_mul_mat_q8x_runs(node, xs) && ggml_hrx_mul_mat_wmma_arch(dev) && ggml_hrx_mul_mat_use_wmma(node, xs) &&
           (ggml_hrx_mul_mat_tiles128(dev, w, x) || ggml_hrx_mul_mat_ksplit_route(dev, node));
}

bool ggml_hrx_op_mul_mat(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    if (ggml_hrx_mul_mat_is_fwht(node)) {
        return ggml_hrx_op_fwht(ctx, node);
    }
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];

    int64_t ws[GGML_MAX_DIMS];
    int64_t xs[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_mul_mat_weight_strides(w, ws);
    ggml_hrx_elem_strides(x, xs);
    ggml_hrx_elem_strides(node, ds);

    if (ggml_hrx_mul_mat_direct_route(ctx->device, node, xs)) {
        // The segments of K.
        const int64_t n_rows  = w->ne[1];
        const int64_t n_cols  = x->ne[1];
        const int64_t subs    = ((n_rows + 15) / 16) * ((n_cols + 63) / 64);
        const int64_t steps   = w->ne[0] / 64;
        const int64_t want    = std::max<int64_t>(1, std::min<int64_t>({ (GGML_HRX_DIRECT_SUBGROUPS + subs - 1) / subs,
                                                                         steps / GGML_HRX_DIRECT_MIN_STEPS, 64 }));
        const int64_t seg_len = (steps + want - 1) / want * 64;
        const int64_t segs    = (w->ne[0] + seg_len - 1) / seg_len;
        const int64_t part    = n_rows * n_cols;
        ggml_hrx_kernel_desc ddesc;
        ddesc.file   = "matmul/mul_mat_direct.loom";
        ddesc.symbol = "ggml_mul_mat_direct";
        ddesc.libs   = { "motifs/common.loom", "motifs/q4_0.loom", "motifs/q8_0.loom", "motifs/q6_k.loom", "motifs/q4_k.loom",
                         "motifs/q5_0.loom", "matmul/lib/mm_core.loom", "matmul/lib/mm_vec.loom", "matmul/lib/mm_decode.loom",
                         "matmul/lib/mm_wmma.loom", "motifs/wmma.loom", "motifs/float.loom", "motifs/math.loom" };
        ddesc.config = { { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_wmma_weight_type(w->type)) } };
        ggml_hrx_kernel * dkernel = ggml_hrx_get_kernel(ctx->device, ddesc);
        // The kernel reads the f16 copy of the input (matmul/x_f16.loom). The partial sums of a segment are part
        // values in the order of dst; they are after the copy.
        const int64_t x16_stride = ggml_hrx_mul_mat_x16_stride(w->ne[0]);
        const int64_t x16_n      = n_cols * x16_stride;
        const size_t  p_offset   = GGML_PAD((size_t) x16_n * sizeof(ggml_fp16_t), 256);
        const size_t  p_bytes    = segs > 1 ? (size_t) (segs * part) * sizeof(float) : 0;
        hrx_buffer_t  scratch    = ggml_hrx_mul_mat_x16(ctx, x, n_cols, 1, x->ne[2], xs, p_offset + p_bytes);
        hrx_buffer_ref_t w_ref, d_ref;
        if (scratch == nullptr || !ggml_hrx_tensor_ref(w, &w_ref) || !ggml_hrx_tensor_ref(node, &d_ref)) {
            return false;
        }
        const hrx_buffer_ref_t x_ref  = { scratch, ctx->x16_offset, (size_t) x16_n * sizeof(ggml_fp16_t) };
        const int64_t          x_s1   = x16_stride;
        const int64_t          x_span = x16_n;
        if (segs == 1) {
            return ggml_hrx_dispatch_refs(ctx, dkernel, { n_rows, n_cols, 1 },
                { w->ne[0], n_rows, n_cols, ws[1], (int64_t) (ggml_nbytes(w) / 2), x_s1, x_span,
                  ds[1], (int64_t) (ggml_nbytes(node) / sizeof(float)), seg_len, 0 },
                { w_ref, x_ref, d_ref });
        }
        const hrx_buffer_ref_t p_ref = { scratch, ctx->x16_offset + p_offset, p_bytes };
        if (!ggml_hrx_dispatch_refs(ctx, dkernel, { n_rows, n_cols, segs },
                { w->ne[0], n_rows, n_cols, ws[1], (int64_t) (ggml_nbytes(w) / 2), x_s1, x_span,
                  n_rows, segs * part, seg_len, part },
                { w_ref, x_ref, p_ref })) {
            return false;
        }
        ggml_hrx_kernel_desc sdesc;
        sdesc.file   = "matmul/ksum.loom";
        sdesc.symbol = "ggml_mul_mat_ksum";
        sdesc.config = { ggml_hrx_elementwise_wg_config(ctx->device) };
        return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, sdesc), { part }, { part, segs, segs * part },
                                      { p_ref, d_ref });
    }

    if (ggml_hrx_mul_mat_q8x_runs(node, xs)) {
        // The parts as tensors of their own: runs of columns of about the same size, at most 16.
        const int64_t n_parts = (x->ne[1] + 15) / 16;
        const int64_t per     = (x->ne[1] + n_parts - 1) / n_parts;
        for (int64_t c0 = 0; c0 < x->ne[1]; c0 += per) {
            ggml_tensor xp = *x, np = *node;
            xp.ne[1]  = std::min<int64_t>(per, x->ne[1] - c0);
            xp.data   = (char *) x->data + c0 * x->nb[1];
            np.ne[1]  = xp.ne[1];
            np.data   = (char *) node->data + c0 * node->nb[1];
            np.src[1] = &xp;
            const bool ok = ggml_hrx_op_mul_mat(ctx, &np);
            // xp does not live after this call.
            ctx->x16_src = nullptr;
            if (!ok) {
                return false;
            }
        }
        return true;
    }

    const ggml_hrx_mul_mat_vec_tune & mv = ctx->device->tune->mul_mat_vec[w->type];
    // f32, f16 and bf16 weights: the matrix-op kernels (motifs/float.loom) for many columns, else the packed dot
    // product (matmul/mul_mat_dot2.loom, f16 and bf16) or matmul/mul_mat_f32.loom.
    // f16 weights, 4096 x 4096, mul_mat_f32 against mul_mat_dot2: 1 column 91 -> 54 us, 4 columns 105 -> 78 us,
    // 8 columns 685 -> 106 us. 8192 x 8192 (not cached): 1 column 572 -> 564 us, 8 columns 2634 -> 601 us.
    // The matrix-op kernels load float weights 8 at a time and give zeros past K, so K is a multiple of 8
    // (Qwen4 vision tower ffn_down, bf16, K = 4304, 8464 columns: 39 ms with mul_mat_dot2, 3.6 ms with these).
    // With few columns the matrix-op kernels have a cost that does not depend on the column count (the input copy,
    // the K split and its sum). Qwen4-35B-A3B, the float products of a batch (router f32 2048 -> 256, bf16 2048 -> 128,
    // 512, 2048 and 8192), ms with the matrix-op kernels / these: 16 columns 16.6 / 8.0, 32 columns 25.2 / 12.5,
    // 64 columns 26.8 / 17.2, 128 columns 27.3 / 25.4.
    const bool float_w = ggml_hrx_mul_mat_float_weights(w->type);
    if (float_w && !(x->ne[1] > GGML_HRX_FLOAT_VEC_MAX_COLS && w->ne[0] % 8 == 0 &&
                     ggml_hrx_mul_mat_wmma_arch(ctx->device) && ggml_hrx_src1_allows(node, GGML_PREC_F16) &&
                     ggml_hrx_mul_mat_use_wmma(node, xs) && ggml_hrx_mul_mat_weight_strides(w, ws))) {
        if (ggml_hrx_mul_mat_use_dot2(node, xs)) {
            return ggml_hrx_op_mul_mat_dot2(ctx, node);
        }
        return ggml_hrx_op_mul_mat_f32(ctx, node);
    }
    // The vector kernel reads K in 256-value superblocks with 4-wide activation loads.
    // The choice does not depend on the column count. Thus a column gets the same result for each batch size.
    const bool k_tail = w->ne[0] % 256 != 0;
    // vec1 (1 column) and q8x (2 to 16 columns) take the small batches. vec_xs (Q4_0) and vec_blocks remain for the
    // inputs those do not take (K not a multiple of 32, x not contiguous, K above 32768).
    const bool is_q4_0 = w->type == GGML_TYPE_Q4_0;
    // gemma-4-31B, 4 columns: ffn_gate 0.30 ms against 0.53 ms (vec_blocks).
    const bool q8x     = ggml_hrx_mul_mat_use_q8x(node, xs);
    // 9 to 16 columns: ggml_mul_mat_vec_q8r16. With 2 to 8 columns it is slower than ggml_mul_mat_vec_q8r on
    // gemma-4-12B and gemma-4-E2B (0.88 to 0.98 times the speed) and faster only on gemma-4-31B from 6 columns.
    const bool q8r16   = q8x && x->ne[1] > 8;
    // 1 column (decode): q8r1 quantizes x in-kernel and uses integer dot4i; vec1 stays as fallback for K > 32768
    // or when src1 precision forbids 8-bit quantization.
    // In a model every layer reads a different matrix, so decode runs at memory bandwidth and the row width K
    // decides which kernel wastes less of it. Q4_0, >= 140 MB of weights (GB/s, vec1 against q8r1): K = 3840
    // 213/206, 4096 213/194, 5120 212/210, 5376 209/211, 7168 203/211, 8192 207/202, 9216 205/210,
    // 15360 200/208, 21504 185/213. Matrices that stay cached (<= 33 MB re-read by a benchmark) are 1.5x
    // faster with q8r1 at every K, which does not happen in a model.
    // Q4_K and Q5_K follow Q4_0 (K = 4096 -9/-10 %, 8192 -3 %, 21504 +11/+8 %). Q6_K gains from K = 12288
    // (+1 to +5 %) and is within 1.5 % below. Q5_0 gains only from K = 16384 (+2 %; -1 to -9 % below).
    // Q8_0 loses at multiples of 4096 (K = 4096 -20 %, 8192 -11 %, 12288 -6 %) and gains 3 % at 15360 and 21504.
    const int64_t k_w  = w->ne[0];
    // Few rows do not pay for the pass that quantizes x: gemma-4-E2B ffn_down (K = 12288 and 6144, 1536 rows)
    // decodes 4 % slower with q8r1 (Q4_K_M 88.4 t/s against 92.1).
    const bool q8r1_k  = w->ne[1] < 4096 ? false :
                         w->type == GGML_TYPE_Q5_0 ? k_w >= 16384 :
                         w->type == GGML_TYPE_Q8_0 ? k_w > 12288 && k_w % 4096 != 0 :
                         w->type == GGML_TYPE_Q6_K ? k_w >= 12288 :
                                                     k_w > 5120 && k_w != 8192;
    const bool q8r1    = !float_w && ggml_hrx_src1_allows(node, GGML_PREC_Q8) && x->ne[1] == 1 && q8r1_k &&
                         xs[0] == 1 && w->ne[0] % 32 == 0 && w->ne[0] <= 32768;
    const bool vec1    = !float_w && !q8x && !q8r1 && x->ne[1] == 1 && xs[0] == 1 && w->ne[0] % 32 == 0;
    const bool vec_xs  = !vec1 && !q8x && !q8r1 && is_q4_0 && x->ne[1] <= mv.max_cols && w->ne[0] <= mv.xs_max_k && xs[0] == 1;
    const bool blocks  = !float_w && !vec1 && !q8x && !q8r1 && !vec_xs && x->ne[1] <= 4 && xs[0] == 1 && w->ne[0] % 32 == 0;
    const bool vec     = vec_xs || blocks || q8x || q8r1 || vec1;
    // The matrix-op kernels stage weights through @ggml.weight.wmma16, which every weight type has.
    const bool wmma    = !vec && x->ne[1] > mv.max_cols && ggml_hrx_mul_mat_wmma_arch(ctx->device) &&
                         ggml_hrx_src1_allows(node, GGML_PREC_F16) &&
                         ggml_hrx_mul_mat_use_wmma(node, xs);

    const int64_t n_batch = x->ne[2] * x->ne[3];

    ggml_hrx_kernel_desc desc;
    // gfx11: 128 x 128 workgroup tiles (matmul/mul_mat_wmma128.loom), from 4096 rows or 48 tiles. With fewer tiles
    // they give too few workgroups (gemma-4-12B, 64 columns, 30 tiles: pp64 565 -> 529 t/s).
    // 512 columns, 128 x 64 tiles against these: gemma-4-12B ffn_down (3840 rows) 3.90 -> 2.06 ms, gemma-4-E2B
    // ffn_down (1536 rows) 0.59 -> 0.42 ms, gemma-4-31B attn_k (2048 rows) 0.52 -> 0.38 ms.
    const bool ks_route = wmma && ggml_hrx_mul_mat_ksplit_route(ctx->device, node);
    const bool wmma128  = wmma && (ggml_hrx_mul_mat_tiles128(ctx->device, w, x) || ks_route);
    // 128 x 256 tiles (matmul/mul_mat_wmma256.loom) halve the dequantization per product, which pays off for the K
    // quants. Q4_0 dequantization is cheap: with K >= 8192 the extra workgroups of 128 x 128 tiles are faster
    // (gemma-4-31B, 512 columns: Q4_K/Q6_K ffn_gate 1.3-2.1x faster, Q4_0 K = 5376 1.0-1.25x, Q4_0 K >= 8192 0.86-0.95x).
    const bool wmma256 = wmma128 && ggml_hrx_mul_mat_tiles256(w, x);
    desc.file   = vec1 ? "matmul/mul_mat_vec1.loom" : (q8x || q8r1) ? "matmul/mul_mat_vec_q8x.loom" : wmma256 ? "matmul/mul_mat_wmma256.loom" : wmma128 ? "matmul/mul_mat_wmma128.loom" : wmma ? "matmul/mul_mat_wmma.loom" : "matmul/mul_mat.loom";
    desc.symbol = vec1 ? "ggml_mul_mat_vec1" : q8r1 ? "ggml_mul_mat_vec_q8r1" : q8r16 ? "ggml_mul_mat_vec_q8r16" : q8x ? "ggml_mul_mat_vec_q8r" : wmma256 ? "ggml_mul_mat_wmma256" : wmma128 ? "ggml_mul_mat_wmma128" : wmma ? "ggml_mul_mat_wmma" : blocks ? "ggml_mul_mat_vec_blocks" : vec ? "ggml_mul_mat_vec_xs" : "ggml_mul_mat_tiled";
    desc.libs   = { "motifs/common.loom", "motifs/q4_0.loom", "motifs/q8_0.loom", "motifs/q6_k.loom", "motifs/q4_k.loom", "motifs/q5_0.loom", "matmul/lib/mm_core.loom", "matmul/lib/mm_vec.loom", "matmul/lib/mm_decode.loom" };
    if (wmma) {
        desc.libs.push_back("matmul/lib/mm_wmma.loom");
        desc.libs.push_back("motifs/wmma.loom");
        desc.libs.push_back("motifs/float.loom");
        desc.libs.push_back("motifs/math.loom");
    }
    // gfx11: the bf16 matrix op takes the bf16 weights as stored and the input rounded to bf16, as the CPU backend
    // does (weight type 11). Else the weights go through f16 (weight type 10). 4096 x 4096, 512 columns: 1229 -> 1117 us.
    const bool bf16_op = wmma && w->type == GGML_TYPE_BF16 &&
                         ctx->device->arch->matrix_op == GGML_HRX_MATRIX_OP_WMMA_GFX11;
    desc.config = { { "ggml.mul_mat.weight_type", bf16_op ? "11" : std::to_string(ggml_hrx_mul_mat_wmma_weight_type(w->type)) } };
    // The 128-row tile kernels read an f16 copy of the input with padded rows (matmul/x_f16.loom): half the bytes,
    // and no row stride that is a multiple of 4096 bytes (gemma-4-31B ffn_down, K = 21504: 10.1 ms -> 7.3 ms with
    // the padding alone).
    if (wmma128) {
        desc.config.push_back({ "ggml.mul_mat.x_f16", "1" });
    }
    int64_t       ks_len = 64;
    const int64_t ksplit = wmma256 && ks_route ? ggml_hrx_mul_mat_ksplit(w, x, &ks_len) : 1;
    if (wmma256) {
        desc.config.push_back({ "ggml.mul_mat.geglu", "0" });
        desc.config.push_back({ "ggml.mul_mat.ksplit", ksplit > 1 ? "1" : "0" });
    }
    if (vec1) {
        desc.config.push_back({ "ggml.mul_mat.vec1_rows", "1" });
    } else if (q8r1) {
        desc.config.push_back({ "ggml.mul_mat.q8x_cols", "1" });
        desc.config.push_back({ "ggml.mul_mat.q8r_slots", "2" });
    } else if (q8x) {
        desc.config.push_back({ "ggml.mul_mat.q8x_cols", std::to_string(x->ne[1]) });
        desc.config.push_back({ "ggml.mul_mat.q8r_slots", x->ne[1] <= 2 ? "2" : x->ne[1] <= 4 ? "4" : "8" });
    } else if (vec) {
        desc.config.push_back({ "ggml.mul_mat.vec_cols", std::to_string(x->ne[1]) });
        desc.config.push_back({ "ggml.mul_mat.vec_xs_workgroups", std::to_string(mv.xs_wg_per_cu * ctx->device->n_cu) });
        desc.config.push_back({ "ggml.mul_mat.vec_xs_depth", std::to_string(mv.xs_depth) });
        desc.config.push_back({ "ggml.mul_mat.vec_k_tail", k_tail ? "1" : "0" });
    }
    if (q8x) {
        // The input is quantized once (ggml_mul_mat_x_q8) into the scratch buffer; ggml_mul_mat_vec_q8r reads the
        // codes (see mul_mat_vec_q8x.loom). The matmuls that follow with the same input reuse the codes (attn_q,
        // attn_k and attn_v; ffn_gate and ffn_up).
        const int64_t n_groups = w->ne[0] / 32;
        const int64_t n_rec    = n_batch * x->ne[1] * n_groups;
        const size_t  bytes    = (size_t) n_rec * 40;
        const bool    reuse    = ctx->x16_src == x && ctx->x16_q8 && bytes <= ctx->scratch_size;
        hrx_buffer_t  scratch  = reuse ? ctx->scratch : ggml_hrx_scratch(ctx, bytes);
        hrx_buffer_ref_t w_ref, x_ref, d_ref;
        if (scratch == nullptr || !ggml_hrx_tensor_ref(w, &w_ref) || !ggml_hrx_tensor_ref(x, &x_ref) ||
            !ggml_hrx_tensor_ref(node, &d_ref)) {
            return false;
        }
        const hrx_buffer_ref_t q_ref = { scratch, 0, bytes };
        ggml_hrx_kernel_desc qdesc = desc;
        qdesc.symbol = "ggml_mul_mat_x_q8";
        if (!reuse) {
            if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, qdesc), { n_groups, x->ne[1], n_batch },
                    { w->ne[0], x->ne[1], x->ne[2], xs[1], xs[2], xs[3], (int64_t) (ggml_nbytes(x) / sizeof(float)), n_rec,
                      (int64_t) bytes },
                    { x_ref, q_ref })) {
                return false;
            }
            ctx->x16_src    = x;
            ctx->x16_q8     = true;
            ctx->x16_offset = 0;
        }
        return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, desc), { w->ne[1], w->ne[0], n_batch },
            {
                w->ne[0], w->ne[1], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
                ws[1], ws[2], ws[3], (int64_t) (ggml_nbytes(w) / 2),
                n_rec, ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
            },
            { w_ref, q_ref, d_ref });
    }
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    std::vector<int64_t> workload;
    if (vec) {
        workload = { w->ne[1], w->ne[0], n_batch };
    } else {
        workload = { w->ne[1], x->ne[1], n_batch };
    }

    if (wmma128) {
        const int64_t x16_stride = ggml_hrx_mul_mat_x16_stride(w->ne[0]);
        const int64_t n_cols     = x->ne[1];
        const int64_t x16_n      = n_batch * n_cols * x16_stride;
        const size_t  x16_bytes  = (size_t) x16_n * sizeof(ggml_fp16_t);
        // With a K split the partial sums are after the input copy in the scratch buffer.
        const int64_t part       = w->ne[1] * n_cols;
        const size_t  p_offset   = GGML_PAD(x16_bytes, 256);
        const size_t  p_bytes    = ksplit > 1 ? (size_t) (ksplit * part) * sizeof(float) : 0;
        hrx_buffer_t  scratch    = ggml_hrx_mul_mat_x16(ctx, x, n_cols, n_batch, x->ne[2], xs, p_offset + p_bytes, bf16_op);
        hrx_buffer_ref_t w_ref, d_ref;
        if (scratch == nullptr || !ggml_hrx_tensor_ref(w, &w_ref) || !ggml_hrx_tensor_ref(node, &d_ref)) {
            return false;
        }
        const hrx_buffer_ref_t x16_ref = { scratch, ctx->x16_offset, x16_bytes };
        if (ksplit > 1) {
            // Workgroup z is the segment. The partial sums of a segment are part values in order.
            const hrx_buffer_ref_t p_ref = { scratch, ctx->x16_offset + p_offset, p_bytes };
            if (!ggml_hrx_dispatch_refs(ctx, kernel, { w->ne[1], n_cols, ksplit },
                    {
                        w->ne[0], w->ne[1], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
                        ws[1], ws[2], ws[3], (int64_t) (ggml_nbytes(w) / 2),
                        1, x16_stride, n_cols * x16_stride, x->ne[2] * n_cols * x16_stride, x16_n,
                        w->ne[1], 0, 0, ksplit * part, ksplit, ks_len, part, 1, 1,
                    },
                    { w_ref, w_ref, x16_ref, p_ref, p_ref })) {
                return false;
            }
            ggml_hrx_kernel_desc sdesc;
            sdesc.file   = "matmul/ksum.loom";
            sdesc.symbol = "ggml_mul_mat_ksum";
            sdesc.config = { ggml_hrx_elementwise_wg_config(ctx->device) };
            return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, sdesc), { part },
                                          { part, ksplit, ksplit * part }, { p_ref, d_ref });
        }
        // mul_mat_wmma256.loom has a second weight buffer for its GEGLU mode.
        const std::vector<hrx_buffer_ref_t> refs = wmma256 ? std::vector<hrx_buffer_ref_t>{ w_ref, w_ref, x16_ref, d_ref, d_ref }
                                                           : std::vector<hrx_buffer_ref_t>{ w_ref, x16_ref, d_ref };
        std::vector<int64_t> tile_scalars = {
            w->ne[0], w->ne[1], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
            ws[1], ws[2], ws[3], (int64_t) (ggml_nbytes(w) / 2),
            1, x16_stride, n_cols * x16_stride, x->ne[2] * n_cols * x16_stride, x16_n,
            ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
        };
        if (wmma256) {
            // One segment (see @ggml.mul_mat.ksplit), no f16 copy of the result.
            tile_scalars.insert(tile_scalars.end(), { 1, 64, 0, 1, 1 });
        }
        return ggml_hrx_dispatch_refs(ctx, kernel, workload, tile_scalars, refs);
    }

    return ggml_hrx_dispatch(ctx, kernel, workload,
        {
            w->ne[0], w->ne[1], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
            ws[1], ws[2], ws[3], (int64_t) (ggml_nbytes(w) / 2),
            xs[0], xs[1], xs[2], xs[3], (int64_t) (ggml_nbytes(x) / sizeof(float)),
            ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
        },
        { w, x, node });
}

// MUL_MAT(gate, x), MUL_MAT(up, x), GEGLU(gate . x, up . x) as one dispatch: with one input column
// (ggml_mul_mat_vec1_geglu), or with the columns of the 128 x 256 tile kernel (mul_mat_wmma256.loom, GEGLU mode).
static bool ggml_hrx_mul_mat_geglu_tiles(const ggml_hrx_device_context * dev, const ggml_tensor * gate_mm,
                                         const ggml_tensor * up_mm, const ggml_tensor * glu) {
    const ggml_tensor * wg = gate_mm->src[0];
    const ggml_tensor * x  = gate_mm->src[1];
    int64_t xs[GGML_MAX_DIMS];
    if (x->ne[2] != 1 || x->ne[3] != 1 || !ggml_hrx_elem_strides(x, xs) || xs[0] != 1 ||
        x->view_offs % sizeof(float) != 0 || ggml_nbytes(x) > INT_MAX || ggml_nbytes(glu) > INT_MAX) {
        return false;
    }
    if (glu->ne[0] != wg->ne[1] || glu->ne[1] != x->ne[1] || ggml_nelements(glu) != wg->ne[1] * x->ne[1]) {
        return false;
    }
    return ggml_hrx_mul_mat_wmma_arch(dev) && ggml_hrx_src1_allows(gate_mm, GGML_PREC_F16) &&
           ggml_hrx_src1_allows(up_mm, GGML_PREC_F16) && ggml_hrx_mul_mat_tiles128(dev, wg, x) &&
           ggml_hrx_mul_mat_tiles256(wg, x);
}

bool ggml_hrx_can_fuse_mul_mat_geglu(const ggml_hrx_device_context * dev, const ggml_tensor * gate_mm,
                                     const ggml_tensor * up_mm, const ggml_tensor * glu) {
    const ggml_tensor * wg = gate_mm->src[0];
    const ggml_tensor * wu = up_mm->src[0];
    const ggml_tensor * x  = gate_mm->src[1];
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_GEGLU || ggml_get_op_params_i32(glu, 1) != 0 ||
        glu->src[0] != gate_mm || glu->src[1] != up_mm || up_mm->src[1] != x) {
        return false;
    }
    for (const ggml_tensor * mm : { gate_mm, up_mm }) {
        if (mm->src[2] != nullptr || mm->src[3] != nullptr || mm->type != GGML_TYPE_F32) {
            return false;
        }
    }
    if (ggml_hrx_mul_mat_weight_type(wg->type) < 0 || wg->type != wu->type || !ggml_are_same_shape(wg, wu) ||
        !ggml_are_same_stride(wg, wu) || wg->ne[0] % 32 != 0 || wg->ne[0] % ggml_blck_size(wg->type) != 0 ||
        ggml_nrows(wg) != wg->ne[1] || wg->ne[0] != x->ne[0]) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu)) {
        return false;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_mul_mat_weight_strides(wg, s) || ggml_nbytes(wg) > INT_MAX) {
        return false;
    }
    // The one-column kernel reads x while it writes the result. The tile kernel reads its f16 copy.
    const bool one_col = ggml_is_contiguous(x) && ggml_nelements(x) == wg->ne[0] && ggml_nelements(glu) == wg->ne[1] &&
                         !ggml_hrx_mem_overlap(glu, x);
    return one_col || ggml_hrx_mul_mat_geglu_tiles(dev, gate_mm, up_mm, glu);
}

bool ggml_hrx_op_mul_mat_geglu(ggml_backend_hrx_context * ctx, const ggml_tensor * gate_mm, const ggml_tensor * up_mm,
                               const ggml_tensor * glu, bool x16) {
    const ggml_tensor * wg = gate_mm->src[0];
    const ggml_tensor * wu = up_mm->src[0];
    const ggml_tensor * x  = gate_mm->src[1];
    int64_t ws[GGML_MAX_DIMS];
    ggml_hrx_mul_mat_weight_strides(wg, ws);

    if (ggml_nelements(x) != wg->ne[0]) {
        int64_t xs[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
        ggml_hrx_elem_strides(x, xs);
        ggml_hrx_elem_strides(glu, ds);
        const int64_t n_cols     = x->ne[1];
        const int64_t x16_stride = ggml_hrx_mul_mat_x16_stride(wg->ne[0]);
        const int64_t x16_n      = n_cols * x16_stride;
        const size_t  x16_bytes  = (size_t) x16_n * sizeof(ggml_fp16_t);
        // The kernel also writes the f16 copy of the result, after the copy of the input, for the product that
        // follows (ffn_down), which else has a pass of matmul/x_f16.loom over the result. 2048 tokens, tokens / s:
        // gemma-4-E2B 12586 -> 12799, gemma-4-12B 1180 -> 1203, gemma-4-31B 451.1 -> 453.5.
        const int64_t o16_stride = ggml_hrx_mul_mat_x16_stride(wg->ne[1]);
        const int64_t o16_n      = n_cols * o16_stride;
        const size_t  o16_at     = GGML_PAD(x16_bytes, 256);
        const bool    o16        = x16 && wg->ne[1] % 64 == 0 && o16_n < INT_MAX;
        const size_t  o16_bytes  = o16 ? (size_t) o16_n * sizeof(ggml_fp16_t) : 0;
        hrx_buffer_t  scratch    = ggml_hrx_mul_mat_x16(ctx, x, n_cols, 1, 1, xs, o16_at + o16_bytes);
        hrx_buffer_ref_t g_ref, u_ref, d_ref;
        if (scratch == nullptr || !ggml_hrx_tensor_ref(wg, &g_ref) || !ggml_hrx_tensor_ref(wu, &u_ref) ||
            !ggml_hrx_tensor_ref(glu, &d_ref)) {
            return false;
        }
        const size_t           x16_at  = ctx->x16_offset;
        const hrx_buffer_ref_t x16_ref = { scratch, x16_at, x16_bytes };
        const hrx_buffer_ref_t o16_ref = { scratch, x16_at + o16_at, o16_bytes };
        ggml_hrx_kernel_desc tdesc;
        tdesc.file   = "matmul/mul_mat_wmma256.loom";
        tdesc.symbol = "ggml_mul_mat_wmma256";
        tdesc.libs   = { "motifs/common.loom", "motifs/q4_0.loom", "motifs/q8_0.loom", "motifs/q6_k.loom", "motifs/q4_k.loom",
                         "motifs/q5_0.loom", "matmul/lib/mm_core.loom", "matmul/lib/mm_vec.loom", "matmul/lib/mm_decode.loom",
                         "matmul/lib/mm_wmma.loom", "motifs/wmma.loom", "motifs/float.loom", "motifs/math.loom" };
        tdesc.config = {
            { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_weight_type(wg->type)) },
            { "ggml.mul_mat.x_f16", "1" },
            { "ggml.mul_mat.geglu", o16 ? "2" : "1" },
            { "ggml.mul_mat.ksplit", "0" },
        };
        if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, tdesc), { wg->ne[1], n_cols, 1 },
                {
                    wg->ne[0], wg->ne[1], n_cols, 1, 1, 1,
                    ws[1], ws[2], ws[3], (int64_t) (ggml_nbytes(wg) / 2),
                    1, x16_stride, x16_n, x16_n, x16_n,
                    ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(glu) / sizeof(float)), 1, 64, 0,
                    o16 ? o16_stride : 1, o16 ? o16_n : 1,
                },
                { g_ref, u_ref, x16_ref, d_ref, o16 ? o16_ref : d_ref })) {
            return false;
        }
        if (o16) {
            ctx->x16_src    = glu;
            ctx->x16_stride = o16_stride;
            ctx->x16_bf16   = false;
            ctx->x16_q8     = false;
            ctx->x16_offset = x16_at + o16_at;
        }
        return true;
    }

    ggml_hrx_kernel_desc desc;
    desc.file   = "matmul/mul_mat_vec1.loom";
    desc.symbol = "ggml_mul_mat_vec1_geglu";
    desc.libs   = { "motifs/q4_k.loom", "motifs/q5_0.loom", "motifs/math.loom", "matmul/lib/mm_core.loom", "matmul/lib/mm_decode.loom" };
    desc.config = {
        { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_weight_type(wg->type)) },
        { "ggml.mul_mat.vec1_rows", "1" },
    };
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { wg->ne[1], wg->ne[0], 1 },
        {
            wg->ne[0], wg->ne[1], ws[1], (int64_t) (ggml_nbytes(wg) / 2),
            ggml_nelements(x), ggml_nelements(glu),
        },
        { wg, wu, x, glu });
}

// MUL_MAT_ID with the grouped kernels: the tiles of at most 8 entries take ggml_mul_mat_id_q8t
// (matmul/mul_mat_vec_q8x.loom) when an expert has fewer than this many entries on average (gemma-4-26B-A4B with 512
// tokens has 32 and was 1 to 2 % slower with it). A staged f16 weight tile
// for 1 or 2 entries costs more than reading the rows with 8-bit input codes, and with few tokens most experts of a
// batch have few entries (Qwen4-35B-A3B, llama-bench tokens: 16 tokens use about 50 of the 256 experts of a layer,
// 64 tokens about 82, 512 tokens about 122).
// Qwen4-35B-A3B UD-Q4_K_XL, ms for a batch, all tiles with the matrix op / this: 16 tokens 72.9 / 67.1, 24 tokens
// 97.1 / 90.6, 32 tokens 102.0 / 95.3, 48 tokens 118.5 / 111.4, 64 tokens 132.2 / 124.9, 96 tokens 146.5 / 141.2,
// 128 tokens 160.8 / 159.0, 256 and 512 tokens the same.
// Below 16 tokens ggml_mul_mat_id_q8r stays (4 tokens 35.9 / 40.4 ms, 8 tokens 42.4 / 47.8, 12 tokens 58.5 / 61.8).
#define GGML_HRX_ID_Q8T_MAX_AVG 16
// With at most this many entries for an expert on average the list has tiles of 8 entries and ggml_mul_mat_id_q8t
// takes all of them, with no f16 input copy and no matrix-op pass: an expert with many entries is read again for
// each 8, from the cache. Qwen4-35B-A3B, ms for a batch, both kernels / this: 16 tokens 60.3 / 54.9, 32 tokens
// 87.4 / 81.3, 48 tokens 98.4 / 95.5, 64 tokens 110.8 / 110.2, 96 tokens 130.0 / 133.8 (with 3), 128 tokens
// 147.6 / 159.6 (for all). gemma-4-26B-A4B: 16 tokens 43.8 / 40.7, 32 tokens 65.3 / 63.5, 64 tokens 76.9 / 81.7
// (with 4).
// What a batch of 64 tokens of Qwen4 costs in MUL_MAT_ID (GPU timestamps): the 8-bit tiles of the experts with few
// entries 33.5 ms (176 to 187 GB/s of expert weights: memory bandwidth), the experts with more than 8 entries 16 to
// 18 ms with either kernel, the list 3.3 ms before it was shared by the 3 products of a layer, the input codes
// 1.5 ms.
#define GGML_HRX_ID_Q8_ONLY_MAX_AVG 2

// MUL_MAT_ID (mixture-of-experts): ggml_mul_mat_id_vec1 (mul_mat_vec1.loom) reads the expert of each slot and token on
// the device and computes 8 rows of its matrix in each workgroup. The optional weight scale (src 3) is one value or
// one value for each expert; the activation scale (src 4) is not supported.
bool ggml_hrx_supports_mul_mat_id(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * as  = op->src[0];
    const ggml_tensor * b   = op->src[1];
    const ggml_tensor * ids = op->src[2];
    const ggml_tensor * sc  = op->src[3];
    if (op->src[4] != nullptr || ggml_hrx_mul_mat_weight_type(as->type) < 0 || b->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32 || ggml_is_empty(op)) {
        return false;
    }
    // The vec1 decode reads K in 32-value blocks (256 for Q4_K and Q6_K).
    if (as->ne[0] % 32 != 0 || as->ne[0] % ggml_blck_size(as->type) != 0) {
        return false;
    }
    if (sc != nullptr && (sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) || ggml_nelements(sc) != sc->ne[0] ||
                          (sc->ne[0] != 1 && sc->ne[0] != as->ne[2]))) {
        return false;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_mul_mat_weight_strides(as, s) || !ggml_hrx_elem_strides(b, s) || !ggml_hrx_elem_strides(ids, s) ||
        !ggml_hrx_elem_strides(op, s) || b->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t max_yz = dev->arch->max_workgroups_yz;
    return ids->ne[0] <= max_yz && ids->ne[1] <= max_yz && ggml_nbytes(as) <= INT_MAX && ggml_nbytes(b) <= INT_MAX &&
           ggml_nbytes(op) <= INT_MAX;
}

// Device memory for the entry list of the grouped MUL_MAT_ID kernels. It is not in the scratch buffer: the nodes with
// the same ids share the list, and other ops use the scratch buffer between them.
static hrx_buffer_t ggml_hrx_id_list_buffer(ggml_backend_hrx_context * ctx, size_t size) {
    if (size <= ctx->id_list_size) {
        return ctx->id_list;
    }
    ctx->id_list_begin = nullptr;
    // Dispatches in flight can still use the old buffer.
    if (ctx->id_list != nullptr) {
        if (!GGML_HRX_CHECK(hrx_stream_flush(ctx->stream)) || !GGML_HRX_CHECK(hrx_stream_synchronize(ctx->stream, HRX_WAIT_FLAG_NONE))) {
            return nullptr;
        }
        hrx_buffer_release(ctx->id_list);
        ctx->id_list      = nullptr;
        ctx->id_list_size = 0;
    }
    size = std::max(size, (size_t) 1 << 16);
    const hrx_buffer_params_t params = {
        HRX_MEMORY_TYPE_DEVICE_LOCAL,
        HRX_MEMORY_ACCESS_ALL,
        HRX_BUFFER_USAGE_DEFAULT,
    };
    if (!GGML_HRX_CHECK(hrx_allocator_allocate_buffer(hrx_device_allocator(ctx->device->device), params, size, &ctx->id_list))) {
        ctx->id_list = nullptr;
        return nullptr;
    }
    ctx->id_list_size = size;
    return ctx->id_list;
}

bool ggml_hrx_op_mul_mat_id(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * as  = node->src[0];
    const ggml_tensor * b   = node->src[1];
    const ggml_tensor * ids = node->src[2];
    const ggml_tensor * sc  = node->src[3];
    int64_t ws[GGML_MAX_DIMS], xs[GGML_MAX_DIMS], is[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    ggml_hrx_mul_mat_weight_strides(as, ws);
    ggml_hrx_elem_strides(b, xs);
    ggml_hrx_elem_strides(ids, is);
    ggml_hrx_elem_strides(node, ds);
    ggml_hrx_kernel_desc desc;
    desc.file   = "matmul/mul_mat_vec1.loom";
    desc.symbol = "ggml_mul_mat_id_vec1";
    desc.libs   = { "motifs/common.loom", "motifs/q4_0.loom", "motifs/q8_0.loom", "motifs/q6_k.loom", "motifs/q4_k.loom",
                    "motifs/q5_0.loom", "matmul/lib/mm_core.loom", "matmul/lib/mm_vec.loom", "matmul/lib/mm_decode.loom" };
    desc.config = {
        { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_weight_type(as->type)) },
        { "ggml.mul_mat.vec1_rows", "1" },
    };
    const int64_t scale_mode = sc == nullptr ? 0 : sc->ne[0] == 1 ? 1 : 2;

    // Many tokens: group the products by expert (matmul/mul_mat_id_wmma.loom) so that each staged weight tile serves
    // up to 128 (token, slot) pairs. The input is the f16 copy of matmul/x_f16.loom.
    const int64_t n_slots   = ids->ne[0];
    const int64_t n_tokens  = ids->ne[1];
    const int64_t n_entries = n_slots * n_tokens;
    static constexpr int64_t grouped_min_tokens = 16;
    // 8-bit input codes for the grouped kernels, and tiles of 8 entries with ggml_mul_mat_id_q8t alone for a batch
    // with few entries for each expert (see GGML_HRX_ID_Q8_ONLY_MAX_AVG). That mode is used from 3 tokens, also below
    // grouped_min_tokens: against ggml_mul_mat_id_q8r (chunks of tokens, the rows of an expert read for each chunk),
    // ms for a batch of 3 / 4 / 8 / 12 / 15 tokens: Qwen4-35B-A3B 33.5 -> 31.7, 36.0 -> 34.4, 41.7 -> 39.4,
    // 56.5 -> 49.3, 59.3 -> 52.9; gemma-4-26B-A4B 22.1 -> 21.4, 24.0 -> 23.1, 31.9 -> 28.8, 45.1 -> 37.1 (12 tokens).
    // 2 tokens are the same with both (30.3 / 30.5 ms) and stay on ggml_mul_mat_id_vec1.
    const bool    q8_ok     = ggml_hrx_src1_allows(node, GGML_PREC_Q8) && as->ne[0] <= 32768 &&
                              n_tokens * b->ne[1] * (as->ne[0] / 32) <= 67108863;
    const bool    all_q8    = q8_ok && n_tokens >= 3 && n_entries <= GGML_HRX_ID_Q8_ONLY_MAX_AVG * as->ne[2];
    // The list kernel counts with workgroup-memory atomics (any number of entries); the tiles are workgroups in y.
    const int64_t t_max_64 = (n_entries + 63) / 64 + as->ne[2] + 1;
    if ((n_tokens >= grouped_min_tokens || all_q8) && n_tokens <= 65535 && n_slots <= 65535 && as->ne[2] <= 1023 &&
        t_max_64 <= ctx->device->arch->max_workgroups_yz &&
        ggml_hrx_src1_allows(node, GGML_PREC_F16) &&
        ctx->device->arch->matrix_op == GGML_HRX_MATRIX_OP_WMMA_GFX11 && ctx->device->arch->wave32) {
        const int64_t k_size     = as->ne[0];
        const int64_t ne11       = b->ne[1];
        const int64_t x16_stride = ggml_hrx_mul_mat_x16_stride(k_size);
        const int64_t x16_n      = n_tokens * ne11 * x16_stride;
        const size_t  x16_bytes  = ((size_t) x16_n * sizeof(ggml_fp16_t) + 255) / 256 * 256;
        // Tiles of 64 entries when an expert has fewer than 192 on average (gemma-4-26B-A4B, 512 / 2048 tokens: 32 / 128), else 128.
        const int64_t tile_w     = all_q8 ? 8 : n_entries < 192 * as->ne[2] ? 64 : 128;
        // A tile has at least one entry.
        const int64_t t_max      = std::min((n_entries + tile_w - 1) / tile_w + as->ne[2] + 1, n_entries);
        const int64_t list_n     = 1 + 3 * t_max + n_entries;
        const size_t  list_bytes = GGML_PAD((size_t) list_n * sizeof(int32_t), 256);
        // Tiles of at most 8 entries go to ggml_mul_mat_id_q8t (8-bit input codes, no staged weight tile) when the
        // experts have few entries on average. The codes are after the list.
        const int64_t q8_groups  = k_size / 32;
        const int64_t q8_rec     = n_tokens * ne11 * q8_groups;
        const bool    q8t        = q8_ok && (all_q8 || n_entries < GGML_HRX_ID_Q8T_MAX_AVG * as->ne[2]);
        const size_t  q8_bytes   = q8t ? (size_t) q8_rec * 40 : 0;
        // The copy has one batch for each token (b has 3 dims).
        const int64_t xs_copy[GGML_MAX_DIMS] = { xs[0], xs[1], xs[2], 0 };
        hrx_buffer_t  scratch    = all_q8 ? ggml_hrx_scratch(ctx, q8_bytes) :
                                            ggml_hrx_mul_mat_x16(ctx, b, ne11, n_tokens, n_tokens, xs_copy, x16_bytes + q8_bytes);
        hrx_buffer_t  list_buf   = ggml_hrx_id_list_buffer(ctx, list_bytes);
        hrx_buffer_ref_t w_ref, i_ref, s_ref, d_ref;
        if (scratch == nullptr || list_buf == nullptr || !ggml_hrx_tensor_ref(as, &w_ref) ||
            !ggml_hrx_tensor_ref(ids, &i_ref) || !ggml_hrx_tensor_ref(sc != nullptr ? sc : as, &s_ref) ||
            !ggml_hrx_tensor_ref(node, &d_ref)) {
            return false;
        }
        const hrx_buffer_ref_t x16_ref  = { scratch, ctx->x16_offset, (size_t) x16_n * sizeof(ggml_fp16_t) };
        const hrx_buffer_ref_t list_ref = { list_buf, 0, list_bytes };

        ggml_hrx_kernel_desc gdesc;
        gdesc.file   = "matmul/mul_mat_id_wmma.loom";
        gdesc.libs   = { "motifs/common.loom", "motifs/q4_0.loom", "motifs/q8_0.loom", "motifs/q6_k.loom", "motifs/q4_k.loom",
                         "motifs/q5_0.loom", "matmul/lib/mm_core.loom", "matmul/lib/mm_vec.loom", "matmul/lib/mm_wmma.loom", "motifs/wmma.loom" };
        gdesc.config = {
            { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_weight_type(as->type)) },
            { "ggml.mul_mat.x_f16", "1" },
            { "ggml.mul_mat.id_small", q8t ? "8" : "0" },
        };
        gdesc.symbol = "ggml_mul_mat_id_list";
        // The list of the ids: the gate, up and down products of a layer have the same ids.
        const ggml_tensor * ids_root   = ids->view_src != nullptr ? ids->view_src : ids;
        const int64_t       list_key[8] = { (int64_t) (intptr_t) ids->data, is[0], is[1], n_slots, n_tokens, as->ne[2], tile_w, t_max };
        if (ctx->id_list_begin == nullptr || memcmp(ctx->id_list_key, list_key, sizeof(list_key)) != 0) {
            ctx->id_list_begin = nullptr;
            if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, gdesc), { 1 },
                    { as->ne[2], n_slots, n_tokens, is[0], is[1], (int64_t) (ggml_nbytes(ids) / sizeof(int32_t)), t_max, list_n,
                      tile_w },
                    { i_ref, list_ref })) {
                return false;
            }
            memcpy(ctx->id_list_key, list_key, sizeof(list_key));
            ctx->id_list_begin = (const char *) ids_root->data;
            ctx->id_list_end   = ctx->id_list_begin + ggml_nbytes(ids_root);
        }
        gdesc.symbol = tile_w == 64 ? "ggml_mul_mat_id_wmma64" : "ggml_mul_mat_id_wmma";
        if (!all_q8 && !ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, gdesc), { as->ne[1], t_max, 1 },
                {
                    k_size, as->ne[1], as->ne[2], ws[1], ws[2], (int64_t) (ggml_nbytes(as) / 2),
                    x16_stride, x16_n, ne11, n_slots, ds[1], ds[2], (int64_t) (ggml_nbytes(node) / sizeof(float)),
                    t_max, list_n, scale_mode, sc != nullptr ? sc->ne[0] : 1,
                },
                { w_ref, x16_ref, list_ref, s_ref, d_ref })) {
            return false;
        }
        if (!q8t) {
            return true;
        }
        hrx_buffer_ref_t x_ref;
        if (!ggml_hrx_tensor_ref(b, &x_ref)) {
            return false;
        }
        const hrx_buffer_ref_t q_ref = { scratch, all_q8 ? 0 : ctx->x16_offset + x16_bytes, q8_bytes };
        ggml_hrx_kernel_desc qdesc;
        qdesc.file   = "matmul/mul_mat_vec_q8x.loom";
        qdesc.symbol = "ggml_mul_mat_x_q8";
        qdesc.libs   = desc.libs;
        qdesc.config = {
            { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_weight_type(as->type)) },
            { "ggml.mul_mat.q8x_cols", "8" },
            { "ggml.mul_mat.q8r_slots", "8" },
        };
        if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, qdesc), { q8_groups, ne11, n_tokens },
                { k_size, ne11, n_tokens, xs[1], xs[2], 0, (int64_t) (ggml_nbytes(b) / sizeof(float)), q8_rec,
                  (int64_t) q8_bytes },
                { x_ref, q_ref })) {
            return false;
        }
        qdesc.symbol = "ggml_mul_mat_id_q8t";
        qdesc.config.push_back({ "ggml.mul_mat.q8t_waves", std::to_string((q8_groups + 31) / 32) });
        return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, qdesc), { as->ne[1], k_size, t_max },
            {
                k_size, as->ne[1], as->ne[2], ne11, n_slots, ws[1], ws[2], (int64_t) (ggml_nbytes(as) / 2),
                q8_rec, ds[1], ds[2], (int64_t) (ggml_nbytes(node) / sizeof(float)),
                scale_mode, sc != nullptr ? sc->ne[0] : 1, t_max, list_n,
            },
            { w_ref, q_ref, list_ref, s_ref, d_ref });
    }

    // 3 to 15 tokens (parallel streams, speculative verify, short turns): ggml_mul_mat_id_q8r reads the rows of an
    // expert once for the tokens of a chunk that have it, with 8-bit input codes. ggml_mul_mat_id_vec1 reads them for
    // each token. Tokens / s, ggml_mul_mat_id_vec1 / this:
    // - gemma-4-26B-A4B Q4_K_M, llama-server -np 4 -kvu with 4 requests: 117 / 147.
    // - gemma-4-26B-A4B, llama-batched-bench -kvu (random tokens), 3 / 4 / 8 sequences: 116 / 122, 134 / 152, 157 / 198.
    // - one sequence in batches of 4 / 8 / 12 tokens: gemma-4-26B-A4B 139 / 156, 179 / 227, 193 / 238; Qwen4-35B-A3B
    //   117 / 123, 169 / 205, 176 / 215.
    // 2 tokens are slower with it (gemma-4-26B-A4B, 2 sequences: 84 / 81 with 4 columns for each workgroup).
    const int64_t n_groups = as->ne[0] / 32;
    const int64_t n_rec    = n_tokens * b->ne[1] * n_groups;
    if (n_tokens >= 3 && n_tokens < grouped_min_tokens && !all_q8 && ggml_hrx_src1_allows(node, GGML_PREC_Q8) &&
        as->ne[0] <= 32768 && n_entries <= ctx->device->arch->max_workgroups_yz && n_rec <= 67108863) {
        const int64_t slots   = n_tokens <= 4 ? 4 : 8;
        const size_t  bytes   = (size_t) n_rec * 40;
        // The column map (ggml_mul_mat_id_q8r_map) is after the codes: 8 values for each slot and token.
        const size_t  m_offset = GGML_PAD(bytes, 256);
        const int64_t map_n    = n_entries * 8;
        hrx_buffer_t  scratch  = ggml_hrx_scratch(ctx, m_offset + (size_t) map_n * sizeof(int32_t));
        hrx_buffer_ref_t w_ref, x_ref, i_ref, s_ref, d_ref;
        if (scratch == nullptr || !ggml_hrx_tensor_ref(as, &w_ref) || !ggml_hrx_tensor_ref(b, &x_ref) ||
            !ggml_hrx_tensor_ref(ids, &i_ref) || !ggml_hrx_tensor_ref(sc != nullptr ? sc : as, &s_ref) ||
            !ggml_hrx_tensor_ref(node, &d_ref)) {
            return false;
        }
        const hrx_buffer_ref_t q_ref = { scratch, 0, bytes };
        const hrx_buffer_ref_t m_ref = { scratch, m_offset, (size_t) map_n * sizeof(int32_t) };
        ggml_hrx_kernel_desc qdesc;
        qdesc.file   = "matmul/mul_mat_vec_q8x.loom";
        qdesc.symbol = "ggml_mul_mat_x_q8";
        qdesc.libs   = desc.libs;
        qdesc.config = {
            { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_weight_type(as->type)) },
            { "ggml.mul_mat.q8x_cols", std::to_string(slots) },
            { "ggml.mul_mat.q8r_slots", std::to_string(slots) },
        };
        if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, qdesc), { n_groups, b->ne[1], n_tokens },
                { as->ne[0], b->ne[1], n_tokens, xs[1], xs[2], 0, (int64_t) (ggml_nbytes(b) / sizeof(float)), n_rec,
                  (int64_t) bytes },
                { x_ref, q_ref })) {
            return false;
        }
        qdesc.symbol = "ggml_mul_mat_id_q8r_map";
        if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, qdesc), { n_entries },
                { as->ne[2], n_slots, n_tokens, is[0], is[1], (int64_t) (ggml_nbytes(ids) / sizeof(int32_t)), map_n },
                { i_ref, m_ref })) {
            return false;
        }
        qdesc.symbol = "ggml_mul_mat_id_q8r";
        return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, qdesc), { as->ne[1], as->ne[0], n_entries },
            {
                as->ne[0], as->ne[1], as->ne[2], b->ne[1], n_slots, n_tokens,
                is[0], is[1], (int64_t) (ggml_nbytes(ids) / sizeof(int32_t)),
                ws[1], ws[2], (int64_t) (ggml_nbytes(as) / 2),
                n_rec, ds[1], ds[2], (int64_t) (ggml_nbytes(node) / sizeof(float)),
                scale_mode, sc != nullptr ? sc->ne[0] : 1, map_n,
            },
            { w_ref, q_ref, i_ref, m_ref, s_ref, d_ref });
    }

    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { as->ne[1], ids->ne[0], ids->ne[1] },
        {
            as->ne[0], as->ne[1], as->ne[2], b->ne[1],
            is[0], is[1], (int64_t) (ggml_nbytes(ids) / sizeof(int32_t)),
            ws[1], ws[2], (int64_t) (ggml_nbytes(as) / 2),
            xs[1], xs[2], (int64_t) (ggml_nbytes(b) / sizeof(float)),
            ds[1], ds[2], (int64_t) (ggml_nbytes(node) / sizeof(float)),
            scale_mode, sc != nullptr ? sc->ne[0] : 1,
        },
        { as, b, ids, sc != nullptr ? sc : as, node });
}
