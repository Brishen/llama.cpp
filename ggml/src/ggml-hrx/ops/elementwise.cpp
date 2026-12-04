#include "ggml-hrx-ops.h"

#include <climits>
#include <cmath>
#include <cstring>
#include <string>

// Indices, strides and spans are 32-bit launch scalars.
static bool ggml_hrx_ew_fits(const ggml_tensor * t) {
    int64_t s[GGML_MAX_DIMS];
    if (t->type != GGML_TYPE_F32 || !ggml_hrx_elem_strides(t, s)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (s[i] >= INT_MAX) {
            return false;
        }
    }
    return ggml_nelements(t) < INT_MAX && (int64_t) (ggml_nbytes(t) / sizeof(float)) < INT_MAX;
}

static int64_t ggml_hrx_ew_span(const ggml_tensor * t) {
    return (int64_t) (ggml_nbytes(t) / sizeof(float));
}

// The kernels do not read the stride of a size-1 dim. Set it to 0 so that broadcast views stay in range.
static void ggml_hrx_ew_strides(const ggml_tensor * t, int64_t s[GGML_MAX_DIMS]) {
    ggml_hrx_elem_strides(t, s);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] == 1) {
            s[i] = 0;
        }
    }
}

// The 4-value kernels read a tensor as one run of values.
static bool ggml_hrx_ew_vec4(const ggml_tensor * t) {
    return ggml_is_contiguous(t) && ggml_nelements(t) % 4 == 0;
}

// Values of b if b is a run of values that repeats over a: 1, or a multiple of 4. 0 if not.
static int64_t ggml_hrx_ew_repeat_n(const ggml_tensor * a, const ggml_tensor * b) {
    const int64_t n = ggml_nelements(b);
    if (!ggml_is_contiguous(b) || (n != 1 && n % 4 != 0)) {
        return 0;
    }
    // The dims of b are the first dims of a.
    bool rest = false;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (b->ne[i] != a->ne[i]) {
            rest = true;
        }
        if (rest && b->ne[i] != 1) {
            return 0;
        }
    }
    return n;
}

static int64_t ggml_hrx_f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return (int64_t) u;
}

// ADD SUB MUL DIV

static int ggml_hrx_binary_code(ggml_op op) {
    switch (op) {
        case GGML_OP_ADD: return 0;
        case GGML_OP_SUB: return 1;
        case GGML_OP_MUL: return 2;
        case GGML_OP_DIV: return 3;
        default:          return -1;
    }
}

bool ggml_hrx_supports_binary(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    return ggml_hrx_binary_code(op->op) >= 0 && ggml_hrx_ew_fits(a) && ggml_hrx_ew_fits(b) && ggml_hrx_ew_fits(op) &&
           ggml_are_same_shape(a, op) && ggml_can_repeat(b, a);
}

bool ggml_hrx_op_binary(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    const int64_t       n = ggml_nelements(node);
    if (n == 0) {
        return true;
    }
    int64_t as[GGML_MAX_DIMS], bs[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    ggml_hrx_ew_strides(a, as);
    ggml_hrx_ew_strides(b, bs);
    ggml_hrx_ew_strides(node, ds);

    ggml_hrx_kernel_desc desc;
    desc.file   = "elementwise/binary.loom";
    desc.config = { { "ggml.binary.op", std::to_string(ggml_hrx_binary_code(node->op)) } };
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    const int64_t b_n = ggml_hrx_ew_vec4(a) && ggml_hrx_ew_vec4(node) ? ggml_hrx_ew_repeat_n(a, b) : 0;
    if (b_n > 0) {
        desc.symbol = "ggml_binary_f32_vec";
        desc.config.push_back({ "ggml.binary.b_mode", b_n == n ? "0" : (b_n == 1 ? "2" : "1") });
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n }, { n, b_n }, { a, b, node });
    }
    desc.symbol = "ggml_binary_f32";
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n },
        {
            n, node->ne[0], node->ne[1], node->ne[2],
            as[0], as[1], as[2], as[3], ggml_hrx_ew_span(a),
            b->ne[0], b->ne[1], b->ne[2], b->ne[3],
            bs[0], bs[1], bs[2], bs[3], ggml_hrx_ew_span(b),
            ds[0], ds[1], ds[2], ds[3], ggml_hrx_ew_span(node),
        },
        { a, b, node });
}

// SCALE, CLAMP and UNARY (TANH GELU SILU SIGMOID SOFTPLUS SQRT SGN ABS)

static int ggml_hrx_unary_code(const ggml_tensor * op) {
    if (op->op == GGML_OP_SCALE) {
        return 0;
    }
    if (op->op == GGML_OP_CLAMP) {
        return 4;
    }
    if (op->op == GGML_OP_SQRT) {
        return 7;
    }
    if (op->op != GGML_OP_UNARY) {
        return -1;
    }
    switch (ggml_get_unary_op(op)) {
        case GGML_UNARY_OP_TANH: return 1;
        case GGML_UNARY_OP_GELU: return 2;
        case GGML_UNARY_OP_SILU: return 3;
        case GGML_UNARY_OP_SIGMOID:  return 5;
        case GGML_UNARY_OP_SOFTPLUS: return 6;
        case GGML_UNARY_OP_SGN:      return 8;
        case GGML_UNARY_OP_ABS:      return 9;
        default:                 return -1;
    }
}

bool ggml_hrx_supports_unary(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    return ggml_hrx_unary_code(op) >= 0 && ggml_hrx_ew_fits(op->src[0]) && ggml_hrx_ew_fits(op) &&
           ggml_are_same_shape(op->src[0], op);
}

bool ggml_hrx_op_unary(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * a = node->src[0];
    const int64_t       n = ggml_nelements(node);
    if (n == 0) {
        return true;
    }
    int64_t as[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    ggml_hrx_ew_strides(a, as);
    ggml_hrx_ew_strides(node, ds);
    // SCALE: x * p0 + p1. CLAMP: min(max(x, p0), p1).
    const bool  params = node->op == GGML_OP_SCALE || node->op == GGML_OP_CLAMP;
    const float s = params ? ggml_get_op_params_f32(node, 0) : 0.0f;
    const float b = params ? ggml_get_op_params_f32(node, 1) : 0.0f;

    ggml_hrx_kernel_desc desc;
    desc.file   = "elementwise/unary.loom";
    desc.symbol = "ggml_unary_f32";
    desc.libs   = { "motifs/math.loom" };
    desc.config = { { "ggml.unary.op", std::to_string(ggml_hrx_unary_code(node)) } };
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    if (ggml_hrx_ew_vec4(a) && ggml_hrx_ew_vec4(node)) {
        desc.symbol = "ggml_unary_f32_vec";
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n },
                                 { n, ggml_hrx_f32_bits(s), ggml_hrx_f32_bits(b) }, { a, node });
    }
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n },
        {
            n, node->ne[0], node->ne[1], node->ne[2],
            as[0], as[1], as[2], as[3], ggml_hrx_ew_span(a),
            ds[0], ds[1], ds[2], ds[3], ggml_hrx_ew_span(node),
            ggml_hrx_f32_bits(s), ggml_hrx_f32_bits(b),
        },
        { a, node });
}

// GLU with separate gate and up tensors (GEGLU SWIGLU)

static int ggml_hrx_glu_code(const ggml_tensor * op) {
    switch (ggml_get_glu_op(op)) {
        case GGML_GLU_OP_GEGLU:  return 0;
        case GGML_GLU_OP_SWIGLU: return 1;
        default:                 return -1;
    }
}

bool ggml_hrx_supports_glu(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    // The single-tensor form splits src0 in halves. Only the two-tensor form is supported.
    return b != nullptr && ggml_hrx_glu_code(op) >= 0 && ggml_get_op_params_i32(op, 1) == 0 && ggml_hrx_ew_fits(a) &&
           ggml_hrx_ew_fits(b) && ggml_hrx_ew_fits(op) && ggml_are_same_shape(a, op) && ggml_are_same_shape(b, op);
}

bool ggml_hrx_op_glu(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    const int64_t       n = ggml_nelements(node);
    if (n == 0) {
        return true;
    }
    int64_t as[GGML_MAX_DIMS], bs[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    ggml_hrx_ew_strides(a, as);
    ggml_hrx_ew_strides(b, bs);
    ggml_hrx_ew_strides(node, ds);

    ggml_hrx_kernel_desc desc;
    desc.file   = "elementwise/unary.loom";
    desc.symbol = "ggml_glu_f32";
    desc.libs   = { "motifs/math.loom" };
    desc.config = { { "ggml.glu.op", std::to_string(ggml_hrx_glu_code(node)) } };
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    if (ggml_hrx_ew_vec4(a) && ggml_hrx_ew_vec4(b) && ggml_hrx_ew_vec4(node)) {
        desc.symbol = "ggml_glu_f32_vec";
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n }, { n }, { a, b, node });
    }
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n },
        {
            n, node->ne[0], node->ne[1], node->ne[2],
            as[0], as[1], as[2], as[3], ggml_hrx_ew_span(a),
            bs[0], bs[1], bs[2], bs[3], ggml_hrx_ew_span(b),
            ds[0], ds[1], ds[2], ds[3], ggml_hrx_ew_span(node),
        },
        { a, b, node });
}

// Work items of the workgroup of a row. vec: a work item takes 4 values in each step, and one step covers the row
// if the row has at most 4 * max values.
static int64_t ggml_hrx_row_wg(int64_t ne0, bool vec, int64_t max) {
    return vec ? std::min<int64_t>(GGML_PAD(ne0 / 4, 64), max) : max;
}

// RMS_NORM and NORM, optionally fused with the MUL that follows them, and L2_NORM

static bool ggml_hrx_rows_contiguous(const ggml_tensor * t) {
    return t->nb[0] == sizeof(float);
}

bool ggml_hrx_supports_rms_norm(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * a = op->src[0];
    return ggml_hrx_ew_fits(a) && ggml_hrx_ew_fits(op) && ggml_are_same_shape(a, op) && ggml_hrx_rows_contiguous(a) &&
           ggml_hrx_rows_contiguous(op) && ggml_nrows(op) < INT_MAX;
}

bool ggml_hrx_can_fuse_rms_norm_mul(const ggml_tensor * norm, const ggml_tensor * mul) {
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    if (ggml_hrx_mem_overlap_part(mul, norm->src[0]) || ggml_hrx_mem_overlap(mul, w)) {
        return false;
    }
    return ggml_hrx_ew_fits(w) && ggml_hrx_ew_fits(mul) && ggml_hrx_rows_contiguous(w) && ggml_hrx_rows_contiguous(mul) &&
           ggml_are_same_shape(mul, norm) && w->ne[0] == norm->ne[0] && ggml_can_repeat(w, norm);
}

bool ggml_hrx_op_rms_norm(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const ggml_tensor * mul, bool x16) {
    const ggml_tensor * a   = node->src[0];
    const ggml_tensor * dst = mul != nullptr ? mul : node;
    const ggml_tensor * w   = mul == nullptr ? a : (mul->src[0] == node ? mul->src[1] : mul->src[0]);
    if (ggml_nelements(node) == 0) {
        return true;
    }
    int64_t as[GGML_MAX_DIMS], ws[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    ggml_hrx_ew_strides(a, as);
    ggml_hrx_ew_strides(w, ws);
    ggml_hrx_ew_strides(dst, ds);
    const float eps = ggml_get_op_params_f32(node, 0);

    ggml_hrx_kernel_desc desc;
    desc.file   = "elementwise/norm.loom";
    desc.symbol = "ggml_rms_norm_f32";
    // A wide row in a small batch (decode) is one workgroup. 1024 work items cut its serial loop:
    // gemma-4-31B, 5376 values: 7.5 us -> 3.1 us; gemma-4-E2B, 1536 values: 2.8 us -> 1.8 us.
    const bool wide = node->ne[0] >= 1024 && ggml_nrows(node) <= 64;
    hrx_buffer_ref_t a_ref, w_ref, d_ref, x16_ref;
    int64_t          x16_stride = 0;
    if (!ggml_hrx_tensor_ref(a, &a_ref) || !ggml_hrx_tensor_ref(w, &w_ref) || !ggml_hrx_tensor_ref(dst, &d_ref)) {
        return false;
    }
    x16 = x16 && ggml_hrx_mul_mat_x16_claim(ctx, dst, &x16_ref, &x16_stride);
    if (!x16) {
        x16_ref = d_ref;
    }
    const bool vec = node->ne[0] % 4 == 0;
    desc.config = { { "ggml.norm.fuse_mul", mul != nullptr ? "1" : "0" },
                    { "ggml.norm.l2", node->op == GGML_OP_L2_NORM ? "1" : node->op == GGML_OP_NORM ? "2" : "0" },
                    { "ggml.norm.vec", vec ? "1" : "0" },
                    { "ggml.norm.x16", x16 ? "1" : "0" },
                    { "ggml.norm.wg_size", std::to_string(ggml_hrx_row_wg(node->ne[0], vec, wide ? 1024 : 256)) } };
    return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, desc), { ggml_nrows(node) },
        {
            node->ne[0], node->ne[1], node->ne[2],
            as[1], as[2], as[3], ggml_hrx_ew_span(a),
            w->ne[1], w->ne[2], w->ne[3], ws[1], ws[2], ws[3], ggml_hrx_ew_span(w),
            ds[1], ds[2], ds[3], ggml_hrx_ew_span(dst),
            ggml_hrx_f32_bits(eps),
            x16_stride, x16 ? (int64_t) (x16_ref.length / sizeof(ggml_fp16_t)) : 1,
        },
        { a_ref, w_ref, d_ref, x16_ref });
}

// Norm chain

static bool ggml_hrx_nc_row(const ggml_tensor * t, const ggml_tensor * like) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_are_same_shape(t, like) && ggml_hrx_ew_fits(t);
}

static bool ggml_hrx_nc_vec(const ggml_tensor * t, int64_t n) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n && t->ne[0] == n;
}

bool ggml_hrx_can_norm_chain(const ggml_hrx_norm_chain & c) {
    const ggml_tensor * a = c.norm1->src[0];
    if (!ggml_hrx_nc_row(a, a) || !ggml_hrx_nc_vec(c.w1, a->ne[0]) || !ggml_hrx_nc_row(c.b, a) ||
        !ggml_hrx_nc_row(c.r, a) || ggml_nrows(a) > INT32_MAX) {
        return false;
    }
    if (c.s != nullptr && (c.s->type != GGML_TYPE_F32 || ggml_nelements(c.s) != 1)) {
        return false;
    }
    if (c.norm2 != nullptr && (!ggml_hrx_nc_vec(c.w2, a->ne[0]) || !ggml_hrx_nc_row(c.y, a))) {
        return false;
    }
    // The results must not take the memory of a source, except a row in place.
    for (const ggml_tensor * dst : { c.r, c.y }) {
        if (dst == nullptr) {
            continue;
        }
        if (ggml_hrx_mem_overlap_part(dst, a) || ggml_hrx_mem_overlap_part(dst, c.b) || ggml_hrx_mem_overlap(dst, c.w1) ||
            (c.s != nullptr && ggml_hrx_mem_overlap(dst, c.s)) || (c.w2 != nullptr && ggml_hrx_mem_overlap(dst, c.w2))) {
            return false;
        }
    }
    return true;
}

bool ggml_hrx_op_norm_chain(ggml_backend_hrx_context * ctx, const ggml_hrx_norm_chain & c, bool x16) {
    const ggml_tensor * a     = c.norm1->src[0];
    const bool          norm2 = c.norm2 != nullptr;
    if (ggml_nelements(a) == 0) {
        return true;
    }
    ggml_hrx_kernel_desc desc;
    desc.file   = "elementwise/norm_chain.loom";
    desc.symbol = "ggml_rms_norm_chain_f32";
    const bool wide = a->ne[0] >= 1024 && ggml_nrows(a) <= 64;
    const ggml_tensor * y = norm2 ? c.y : c.r;
    const std::vector<const ggml_tensor *> tensors = { a, c.w1, c.b, c.s != nullptr ? c.s : c.w1, norm2 ? c.w2 : c.w1, c.r, y };
    std::vector<hrx_buffer_ref_t> refs(tensors.size() + 1);
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (!ggml_hrx_tensor_ref(tensors[i], &refs[i])) {
            return false;
        }
    }
    int64_t x16_stride = 0;
    x16 = x16 && norm2 && ggml_hrx_mul_mat_x16_claim(ctx, y, &refs.back(), &x16_stride);
    if (!x16) {
        refs.back() = refs[tensors.size() - 1];
    }
    const bool vec = a->ne[0] % 4 == 0;
    desc.config = { { "ggml.nc.scale", c.s != nullptr ? "1" : "0" },
                    { "ggml.nc.norm2", norm2 ? "1" : "0" },
                    { "ggml.nc.vec", vec ? "1" : "0" },
                    { "ggml.nc.x16", x16 ? "1" : "0" },
                    { "ggml.nc.wg_size", std::to_string(ggml_hrx_row_wg(a->ne[0], vec, wide ? 1024 : 256)) } };
    return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, desc), { ggml_nrows(a) },
        {
            a->ne[0], (int64_t) (a->nb[1] / sizeof(float)), ggml_hrx_ew_span(a), a->ne[0],
            (int64_t) (c.b->nb[1] / sizeof(float)), ggml_hrx_ew_span(c.b), a->ne[0],
            (int64_t) (c.r->nb[1] / sizeof(float)), ggml_hrx_ew_span(c.r),
            (int64_t) (y->nb[1] / sizeof(float)), ggml_hrx_ew_span(y),
            ggml_hrx_f32_bits(ggml_get_op_params_f32(c.norm1, 0)),
            ggml_hrx_f32_bits(norm2 ? ggml_get_op_params_f32(c.norm2, 0) : 0.0f),
            x16_stride, x16 ? (int64_t) (refs.back().length / sizeof(ggml_fp16_t)) : 1,
        },
        refs);
}

// ROPE without YaRN

// 0: one position for each token, 1: MROPE, 2: IMROPE, 3: VISION. -1: not supported.
static int ggml_hrx_rope_multi(int mode) {
    switch (mode) {
        case GGML_ROPE_TYPE_NORMAL:
        case GGML_ROPE_TYPE_NEOX:   return 0;
        case GGML_ROPE_TYPE_MROPE:  return 1;
        case GGML_ROPE_TYPE_IMROPE: return 2;
        case GGML_ROPE_TYPE_VISION: return 3;
        default:                    return -1;
    }
}

// The section sizes of ggml_rope_multi, as launch scalars.
static void ggml_hrx_rope_sections(const ggml_tensor * op, int64_t s[GGML_MROPE_SECTIONS]) {
    for (int i = 0; i < GGML_MROPE_SECTIONS; ++i) {
        s[i] = ggml_get_op_params_i32(op, 11 + i);
    }
}

bool ggml_hrx_supports_rope(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * a   = op->src[0];
    const ggml_tensor * pos = op->src[1];
    const ggml_tensor * ff  = op->src[2];
    const int           n_dims = ggml_get_op_params_i32(op, 1);
    const int           mode   = ggml_get_op_params_i32(op, 2);
    const float         ext_factor = ggml_get_op_params_f32(op, 7);
    const int           multi  = ggml_hrx_rope_multi(mode);
    if (multi < 0) {
        return false;
    }
    // n_dims 0 rotates nothing: a copy. llama-model-loader probes the device of rope_freqs with it; refusing put
    // that weight in host memory, and each ROPE that reads it then started a new graph split.
    if (n_dims == 0) {
        return ff == nullptr || ff->type == GGML_TYPE_F32 ? ggml_hrx_supports_cpy(dev, op) : false;
    }
    if (ext_factor != 0.0f || n_dims < 0 || n_dims % 2 != 0 || n_dims > a->ne[0] || a->ne[0] % 2 != 0) {
        return false;
    }
    if (mode == GGML_ROPE_TYPE_VISION && 2 * n_dims != a->ne[0]) {
        return false;
    }
    // The kernels rotate the first n_dims values. An offset (ggml_rope_set_offset) is not supported.
    if (ggml_get_op_params_i32(op, 15) != 0) {
        return false;
    }
    if (pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos) || pos->ne[0] != (multi != 0 ? 4 : 1) * a->ne[2]) {
        return false;
    }
    if (multi != 0) {
        int64_t sect[GGML_MROPE_SECTIONS];
        ggml_hrx_rope_sections(op, sect);
        int64_t sum = 0;
        for (int64_t v : sect) {
            if (v < 0 || v > 0xffffff) {
                return false;
            }
            sum += v;
        }
        if (sum == 0) {
            return false;
        }
    }
    if (ff != nullptr && (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff) || ff->ne[0] < n_dims / 2)) {
        return false;
    }
    return ggml_hrx_ew_fits(a) && ggml_hrx_ew_fits(op) && ggml_are_same_shape(a, op);
}

bool ggml_hrx_can_rope_norm(const ggml_hrx_device_context * dev, const ggml_tensor * norm, const ggml_tensor * mul,
                            const ggml_tensor * rope) {
    const ggml_tensor * a = norm->src[0];
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    if (rope->src[0] != mul || !ggml_hrx_supports_rope(dev, rope) || ggml_get_op_params_i32(rope, 1) <= 0 ||
        ggml_get_op_params_i32(rope, 2) == GGML_ROPE_TYPE_VISION) {
        return false;
    }
    if (ggml_hrx_mem_overlap_part(rope, a) || ggml_hrx_mem_overlap(rope, w) || ggml_hrx_mem_overlap(rope, rope->src[1])) {
        return false;
    }
    return a->type == GGML_TYPE_F32 && ggml_is_contiguous(a) && ggml_are_same_shape(a, rope) &&
           ggml_are_same_shape(a, mul) && rope->type == GGML_TYPE_F32 && ggml_is_contiguous(rope) &&
           w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_nelements(w) == a->ne[0] && a->ne[0] % 2 == 0 &&
           ggml_hrx_ew_fits(a) && ggml_hrx_ew_fits(rope) && ggml_nrows(a) <= INT32_MAX;
}

bool ggml_hrx_op_rope_norm(ggml_backend_hrx_context * ctx, const ggml_tensor * norm, const ggml_tensor * mul,
                           const ggml_tensor * rope) {
    const ggml_tensor * a   = norm->src[0];
    const ggml_tensor * w   = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * pos = rope->src[1];
    const ggml_tensor * ff  = rope->src[2];
    if (ggml_nelements(a) == 0) {
        return true;
    }
    const int   n_dims      = ggml_get_op_params_i32(rope, 1);
    const int   mode        = ggml_get_op_params_i32(rope, 2);
    const float freq_base   = ggml_get_op_params_f32(rope, 5);
    const float freq_scale  = ggml_get_op_params_f32(rope, 6);
    const float attn_factor = ggml_get_op_params_f32(rope, 8);

    ggml_hrx_kernel_desc desc;
    desc.file   = "elementwise/rope_norm.loom";
    desc.symbol = "ggml_rope_norm_f32";
    desc.libs   = { "motifs/math.loom", "motifs/rope.loom" };
    // The 4-pair form takes the pairs (j, j + ne0 / 2) from two runs of 4 values.
    const bool vec = mode != GGML_ROPE_TYPE_NORMAL && n_dims == a->ne[0] && a->ne[0] % 8 == 0;
    int64_t    sect[GGML_MROPE_SECTIONS];
    ggml_hrx_rope_sections(rope, sect);
    desc.config = {
        { "ggml.rope.neox", mode != GGML_ROPE_TYPE_NORMAL ? "1" : "0" },
        { "ggml.rope.multi", std::to_string(ggml_hrx_rope_multi(mode)) },
        { "ggml.rope.freq_factors", ff != nullptr ? "1" : "0" },
        { "ggml.rope_norm.vec", vec ? "1" : "0" },
        { "ggml.rope_norm.wg_size", std::to_string(ggml_hrx_row_wg(a->ne[0], vec, 256)) },
    };
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { ggml_nrows(a) },
        {
            a->ne[0], a->ne[0] / 2, a->ne[1], a->ne[2], n_dims,
            ggml_hrx_ew_span(a), a->ne[0], ggml_hrx_ew_span(rope), pos->ne[0], ff != nullptr ? ff->ne[0] : 1,
            sect[0], sect[1], sect[2], sect[3],
            ggml_hrx_f32_bits(ggml_get_op_params_f32(norm, 0)),
            ggml_hrx_f32_bits((float) std::log((double) freq_base)), ggml_hrx_f32_bits(freq_scale),
            ggml_hrx_f32_bits(attn_factor),
        },
        { a, w, pos, ff != nullptr ? ff : a, rope });
}

bool ggml_hrx_op_rope(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * a   = node->src[0];
    const ggml_tensor * pos = node->src[1];
    const ggml_tensor * ff  = node->src[2];
    const int64_t       n   = ggml_nelements(node) / 2;
    if (n == 0) {
        return true;
    }
    if (ggml_get_op_params_i32(node, 1) == 0) {
        return ggml_hrx_op_cpy(ctx, node);
    }
    int64_t as[GGML_MAX_DIMS], ds[GGML_MAX_DIMS];
    ggml_hrx_ew_strides(a, as);
    ggml_hrx_ew_strides(node, ds);
    const int   mode        = ggml_get_op_params_i32(node, 2);
    const bool  vision      = mode == GGML_ROPE_TYPE_VISION;
    // VISION rotates the pairs (j, j + ne0 / 2) with n_dims = ne0 / 2 in the exponent: the kernels take it as
    // n_dims = ne0 with 2 * log(freq_base).
    const int   n_dims      = vision ? (int) node->ne[0] : ggml_get_op_params_i32(node, 1);
    const float freq_base   = ggml_get_op_params_f32(node, 5);
    const float log_base    = (float) ((vision ? 2.0 : 1.0) * std::log((double) freq_base));
    const float freq_scale  = ggml_get_op_params_f32(node, 6);
    const float attn_factor = ggml_get_op_params_f32(node, 8);

    ggml_hrx_kernel_desc desc;
    desc.file   = "elementwise/rope.loom";
    desc.symbol = "ggml_rope_f32";
    desc.libs   = { "motifs/math.loom", "motifs/rope.loom" };
    int64_t sect[GGML_MROPE_SECTIONS];
    ggml_hrx_rope_sections(node, sect);
    desc.config = {
        { "ggml.rope.neox", mode != GGML_ROPE_TYPE_NORMAL ? "1" : "0" },
        { "ggml.rope.multi", std::to_string(ggml_hrx_rope_multi(mode)) },
        { "ggml.rope.freq_factors", ff != nullptr ? "1" : "0" },
    };
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    // The 4-pair kernel rotates all values of contiguous rows.
    if (n_dims == node->ne[0] && node->ne[0] % 8 == 0 && ggml_is_contiguous(a) && ggml_is_contiguous(node)) {
        desc.symbol = "ggml_rope_f32_vec";
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n / 4 },
            {
                n / 4, node->ne[0] / 8, node->ne[1], node->ne[2], ggml_nelements(node),
                pos->ne[0], ff != nullptr ? ff->ne[0] : 1, sect[0], sect[1], sect[2], sect[3],
                ggml_hrx_f32_bits(log_base), ggml_hrx_f32_bits(freq_scale), ggml_hrx_f32_bits(attn_factor),
            },
            { a, pos, ff != nullptr ? ff : a, node });
    }
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n },
        {
            n, node->ne[0] / 2, node->ne[1], node->ne[2], n_dims,
            as[0], as[1], as[2], as[3], ggml_hrx_ew_span(a),
            ds[0], ds[1], ds[2], ds[3], ggml_hrx_ew_span(node),
            pos->ne[0], ff != nullptr ? ff->ne[0] : 1, sect[0], sect[1], sect[2], sect[3],
            ggml_hrx_f32_bits(log_base), ggml_hrx_f32_bits(freq_scale), ggml_hrx_f32_bits(attn_factor),
        },
        { a, pos, ff != nullptr ? ff : a, node });
}
