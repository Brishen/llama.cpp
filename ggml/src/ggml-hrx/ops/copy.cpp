#include "ggml-hrx-ops.h"

#include <climits>
#include <cstring>
#include <string>
#include <utility>

// Must match the dst type codes in copy/cpy_f32.loom and rows/set_rows_f32.loom.
static int ggml_hrx_cpy_dst_code(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: return 0;
        case GGML_TYPE_F16: return 1;
        default:            return -1;
    }
}

static int64_t ggml_hrx_span(const ggml_tensor * t) {
    return (int64_t) (ggml_nbytes(t) / ggml_type_size(t->type));
}

// Indices and spans are 32-bit launch scalars.
static bool ggml_hrx_fits_i32(const ggml_tensor * t) {
    return ggml_nelements(t) < INT_MAX && ggml_hrx_span(t) < INT_MAX;
}

// The kernel does not use the stride of a size-1 dim. Set it to 0.
static bool ggml_hrx_launch_strides(const ggml_tensor * t, int64_t s[GGML_MAX_DIMS]) {
    if (!ggml_hrx_elem_strides(t, s)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] == 1) {
            s[i] = 0;
        }
        if (s[i] >= INT_MAX) {
            return false;
        }
    }
    return true;
}

bool ggml_hrx_supports_cpy(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * src = op->src[0];
    if (src == nullptr || src->type != GGML_TYPE_F32 || ggml_hrx_cpy_dst_code(op->type) < 0 ||
        ggml_nelements(src) != ggml_nelements(op)) {
        return false;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_launch_strides(src, s) || !ggml_hrx_launch_strides(op, s)) {
        return false;
    }
    return ggml_hrx_fits_i32(src) && ggml_hrx_fits_i32(op);
}

bool ggml_hrx_op_cpy(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * src    = node->src[0];
    const ggml_tensor * dst    = node;
    const int64_t       n      = ggml_nelements(dst);
    const bool          vec4   = n > 0 && n % 4 == 0 && ggml_is_contiguous(src) && ggml_is_contiguous(dst);
    const int64_t       groups = vec4 && dst->type == GGML_TYPE_F32 ? ggml_hrx_stream_groups(ctx->device, n) : 0;
    if (groups > 0) {
        ggml_hrx_kernel_desc desc;
        desc.file   = "copy/cpy_f32.loom";
        desc.symbol = "ggml_cpy_f32_stream";
        desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { groups }, { n, groups }, { src, dst });
    }
    if (vec4) {
        ggml_hrx_kernel_desc desc;
        desc.file   = "copy/cpy_f32.loom";
        desc.symbol = "ggml_cpy_f32_vec";
        desc.config = { { "ggml.cpy.dst_type", std::to_string(ggml_hrx_cpy_dst_code(dst->type)) } };
        desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n }, { n }, { src, dst });
    }

    int64_t ss[GGML_MAX_DIMS];
    int64_t ts[GGML_MAX_DIMS];
    ggml_hrx_launch_strides(src, ss);
    ggml_hrx_launch_strides(dst, ts);

    ggml_hrx_kernel_desc desc;
    desc.file   = "copy/cpy_f32.loom";
    desc.symbol = "ggml_cpy_f32";
    desc.config = { { "ggml.cpy.dst_type", std::to_string(ggml_hrx_cpy_dst_code(dst->type)) } };
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    // src and dst can have different shapes. Both use logical element order.
    return ggml_hrx_dispatch(ctx, kernel, { n },
        {
            n,
            src->ne[0], src->ne[1], src->ne[2], ss[0], ss[1], ss[2], ss[3], ggml_hrx_span(src),
            dst->ne[0], dst->ne[1], dst->ne[2], ts[0], ts[1], ts[2], ts[3], ggml_hrx_span(dst),
        },
        { src, dst });
}

// Type code of rows/kv_rows.loom and rows/set_rows_kv.loom, -1 for the other types.
static int ggml_hrx_kv_rows_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_BF16: return 0;
        case GGML_TYPE_Q4_0: return 1;
        case GGML_TYPE_Q4_1: return 2;
        case GGML_TYPE_Q5_0: return 3;
        case GGML_TYPE_Q5_1: return 4;
        default:             return -1;
    }
}

// Q8_0 dst, and the dst types of rows/set_rows_kv.loom: rows are whole blocks of 32 values. dst strides are in halves.
// src dim 0 is contiguous.
static bool ggml_hrx_set_rows_q8_0_strides(const ggml_tensor * op, int64_t ds[GGML_MAX_DIMS]) {
    if (op->ne[0] % ggml_blck_size(GGML_TYPE_Q8_0) != 0 || op->nb[0] != ggml_type_size(op->type) || op->view_offs % 2 != 0) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (op->nb[i] % 2 != 0 || op->nb[i] / 2 >= INT_MAX) {
            return false;
        }
        ds[i] = (int64_t) (op->nb[i] / 2);
    }
    return ggml_nbytes(op) / 2 < INT_MAX;
}

static bool ggml_hrx_supports_set_rows_q8_0(const ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * ids = op->src[1];
    int64_t s[GGML_MAX_DIMS];
    if (src->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I64 || !ggml_hrx_set_rows_q8_0_strides(op, s)) {
        return false;
    }
    if (!ggml_hrx_elem_strides(src, s) || s[0] != 1 || !ggml_hrx_elem_strides(ids, s)) {
        return false;
    }
    return ggml_hrx_fits_i32(src) && ggml_hrx_fits_i32(ids) && op->ne[1] < INT_MAX;
}

static bool ggml_hrx_op_set_rows_q8_0(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * src = node->src[0];
    const ggml_tensor * ids = node->src[1];
    const int64_t       nbr = src->ne[0] / ggml_blck_size(GGML_TYPE_Q8_0);
    const int64_t       n   = nbr * src->ne[1] * src->ne[2] * src->ne[3];
    if (n == 0) {
        return true;
    }
    int64_t ss[GGML_MAX_DIMS];
    int64_t is[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(src, ss);
    ggml_hrx_elem_strides(ids, is);
    ggml_hrx_set_rows_q8_0_strides(node, ds);

    ggml_hrx_kernel_desc desc;
    desc.file   = "rows/set_rows_q8_0.loom";
    desc.symbol = "ggml_set_rows_q8_0";
    desc.config = { ggml_hrx_elementwise_wg_config(ctx->device) };
    if (node->type != GGML_TYPE_Q8_0) {
        desc.file   = "rows/set_rows_kv.loom";
        desc.symbol = "ggml_set_rows_kv";
        desc.config.push_back({ "ggml.srk.dst_type", std::to_string(ggml_hrx_kv_rows_type(node->type)) });
    }
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n },
        {
            n, nbr, src->ne[1], src->ne[2],
            ss[1], ss[2], ss[3], ggml_hrx_span(src),
            ids->ne[1], ids->ne[2], is[0], is[1], is[2], ggml_hrx_span(ids),
            node->ne[1], ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / 2),
        },
        { src, ids, node });
}

// dst types without a kernel that ggml can quantize (the KV cache types F8_E4M3 and IQ4_NL, and rows that are not
// whole blocks of 32 values): the host quantizes the rows with the reference code of ggml. The op waits for the stream.
static bool ggml_hrx_supports_set_rows_host(const ggml_tensor * op) {
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * ids = op->src[1];
    return src->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I64 && ggml_is_contiguous(src) && ggml_is_contiguous(ids) &&
           ggml_get_type_traits(op->type)->from_float_ref != nullptr && op->ne[0] % ggml_blck_size(op->type) == 0 &&
           op->nb[0] == ggml_type_size(op->type) && op->ne[0] == src->ne[0] && ids->ne[0] == src->ne[1] && ids->ne[3] == 1;
}

static bool ggml_hrx_op_set_rows_host(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * src = node->src[0];
    const ggml_tensor * ids = node->src[1];
    if (ggml_nelements(src) == 0) {
        return true;
    }
    static bool warned = false;
    if (!warned) {
        warned = true;
        GGML_LOG_WARN("%s: SET_ROWS to %s rows runs on the host\n", __func__, ggml_type_name(node->type));
    }
    std::vector<float>   x(ggml_nelements(src));
    std::vector<int64_t> idx(ggml_nelements(ids));
    if (!ggml_hrx_read_tensor(ctx, src, x.data()) || !ggml_hrx_read_tensor(ctx, ids, idx.data()) || !ggml_hrx_read_wait(ctx)) {
        return false;
    }
    const ggml_from_float_t from_float = ggml_get_type_traits(node->type)->from_float_ref;
    const size_t            row_size   = ggml_row_size(node->type, node->ne[0]);
    // Rows that follow each other in dst go in one write.
    std::vector<uint8_t> run;
    size_t               run_offset = 0;
    bool                 ok         = true;
    const auto           flush      = [&]() {
        if (!run.empty()) {
            ok = ok && ggml_hrx_write_tensor(ctx, node, run_offset, run.data(), run.size());
            run.clear();
        }
    };
    for (int64_t i3 = 0; i3 < src->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < src->ne[2]; ++i2) {
            for (int64_t i = 0; i < src->ne[1]; ++i) {
                const int64_t row = idx[i + ids->ne[0] * ((i2 % ids->ne[1]) + ids->ne[1] * (i3 % ids->ne[2]))];
                if (row < 0 || row >= node->ne[1]) {
                    continue;
                }
                const size_t offset = (size_t) row * node->nb[1] + (size_t) i2 * node->nb[2] + (size_t) i3 * node->nb[3];
                if (offset != run_offset + run.size()) {
                    flush();
                    run_offset = offset;
                }
                run.resize(run.size() + row_size);
                from_float(&x[(size_t) src->ne[0] * (i + src->ne[1] * (i2 + src->ne[2] * i3))], run.data() + run.size() - row_size, src->ne[0]);
            }
        }
    }
    flush();
    return ok;
}

bool ggml_hrx_supports_set_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * ids = op->src[1];
    if (op->type == GGML_TYPE_Q8_0) {
        return ggml_hrx_supports_set_rows_q8_0(op);
    }
    if (ggml_hrx_cpy_dst_code(op->type) < 0) {
        return (ggml_hrx_kv_rows_type(op->type) >= 0 && ggml_hrx_supports_set_rows_q8_0(op)) || ggml_hrx_supports_set_rows_host(op);
    }
    if (src->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I64) {
        return false;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_elem_strides(src, s) || !ggml_hrx_elem_strides(ids, s) || !ggml_hrx_elem_strides(op, s)) {
        return false;
    }
    return ggml_hrx_fits_i32(op) && ggml_hrx_fits_i32(src) && ggml_hrx_fits_i32(ids);
}

bool ggml_hrx_op_set_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    if (node->type == GGML_TYPE_Q8_0) {
        return ggml_hrx_op_set_rows_q8_0(ctx, node);
    }
    if (ggml_hrx_cpy_dst_code(node->type) < 0) {
        if (ggml_hrx_kv_rows_type(node->type) >= 0 && ggml_hrx_supports_set_rows_q8_0(node)) {
            return ggml_hrx_op_set_rows_q8_0(ctx, node);
        }
        return ggml_hrx_op_set_rows_host(ctx, node);
    }
    const ggml_tensor * src = node->src[0];
    const ggml_tensor * ids = node->src[1];

    const int64_t n = ggml_nelements(src);
    if (n == 0) {
        return true;
    }

    int64_t ss[GGML_MAX_DIMS];
    int64_t is[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(src, ss);
    ggml_hrx_elem_strides(ids, is);
    ggml_hrx_elem_strides(node, ds);

    ggml_hrx_kernel_desc desc;
    desc.file   = "rows/set_rows_f32.loom";
    desc.symbol = "ggml_set_rows_f32";
    // A work item moves 4 values of a row if dim 0 is contiguous.
    const bool    vec   = src->ne[0] % 4 == 0 && ss[0] == 1 && ds[0] == 1;
    const int64_t width = vec ? 4 : 1;
    desc.config = { { "ggml.set_rows.dst_type", std::to_string(ggml_hrx_cpy_dst_code(node->type)) },
                    { "ggml.set_rows.vec", vec ? "1" : "0" } };
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    // node is the dst view. Its binding covers only the rows that the kernel can write.
    return ggml_hrx_dispatch(ctx, kernel, { n / width },
        {
            n / width, src->ne[0] / width, src->ne[1], src->ne[2],
            ss[0], ss[1], ss[2], ss[3], ggml_hrx_span(src),
            ids->ne[1], ids->ne[2], is[0], is[1], is[2], ggml_hrx_span(ids),
            node->ne[1], ds[0], ds[1], ds[2], ds[3], ggml_hrx_span(node),
        },
        { src, ids, node });
}

// rows/kv_rows.loom: rows of BF16, Q4_0, Q4_1, Q5_0 or Q5_1 as f16 or f32 rows.

// Rows of whole blocks of 32 values. The kernel takes the strides in halves.
bool ggml_hrx_kv_rows_fits(const ggml_tensor * src) {
    if (ggml_hrx_kv_rows_type(src->type) < 0 || src->ne[0] % 32 != 0 || src->nb[0] != ggml_type_size(src->type) ||
        src->view_offs % 2 != 0 || ggml_is_empty(src)) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (src->nb[i] % 2 != 0 || src->nb[i] / 2 >= INT_MAX) {
            return false;
        }
    }
    return ggml_nbytes(src) / 2 < INT_MAX && ggml_nelements(src) / 8 < INT_MAX;
}

// dst (f16 or f32, dim 0 contiguous): the rows of src that ids (i32) names, or all rows of src without ids.
bool ggml_hrx_kv_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * src, const ggml_tensor * ids, const ggml_tensor * dst) {
    const int64_t n = dst->ne[0] / 8 * dst->ne[1] * dst->ne[2] * dst->ne[3];
    if (n == 0) {
        return true;
    }
    int64_t is[GGML_MAX_DIMS] = { 0, 0, 0, 0 };
    int64_t ds[GGML_MAX_DIMS];
    if ((ids != nullptr && !ggml_hrx_elem_strides(ids, is)) || !ggml_hrx_elem_strides(dst, ds)) {
        return false;
    }
    ggml_hrx_kernel_desc desc;
    desc.file   = "rows/kv_rows.loom";
    desc.symbol = "ggml_kv_rows";
    desc.config = { { "ggml.kvr.src_type", std::to_string(ggml_hrx_kv_rows_type(src->type)) },
                    { "ggml.kvr.dst_f16", dst->type == GGML_TYPE_F16 ? "1" : "0" },
                    { "ggml.kvr.ids", ids != nullptr ? "1" : "0" },
                    ggml_hrx_elementwise_wg_config(ctx->device) };
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n },
        {
            n, dst->ne[0] / 32, dst->ne[1], dst->ne[2], src->ne[1],
            (int64_t) (src->nb[1] / 2), (int64_t) (src->nb[2] / 2), (int64_t) (src->nb[3] / 2), (int64_t) (ggml_nbytes(src) / 2),
            is[0], is[1], is[2], ids != nullptr ? ggml_hrx_span(ids) : 1,
            ds[1], ds[2], ds[3], ggml_hrx_span(dst),
        },
        { src, ids != nullptr ? ids : src, dst });
}

// REPEAT and CONCAT (copy/box.loom): values of 32 or 16 bits move without a change of the bits.

static int ggml_hrx_box_elem(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:  return 0;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I16:  return 1;
        default:             return -1;
    }
}

static bool ggml_hrx_box_tensor(const ggml_tensor * t, ggml_type type) {
    int64_t s[GGML_MAX_DIMS];
    return t->type == type && ggml_hrx_elem_strides(t, s) && s[0] < INT_MAX && s[1] < INT_MAX && s[2] < INT_MAX &&
           s[3] < INT_MAX && ggml_hrx_fits_i32(t);
}

// Copies src, repeated to the box ne, into dst from the element offset d_base.
static bool ggml_hrx_box_copy(ggml_backend_hrx_context * ctx, const ggml_tensor * src, const ggml_tensor * dst,
                              const int64_t ne[GGML_MAX_DIMS], int64_t d_base) {
    const int64_t n = ne[0] * ne[1] * ne[2] * ne[3];
    if (n == 0) {
        return true;
    }
    int64_t ss[GGML_MAX_DIMS], ds[GGML_MAX_DIMS], bn[GGML_MAX_DIMS], sn[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(src, ss);
    ggml_hrx_elem_strides(dst, ds);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        bn[i] = ne[i];
        sn[i] = src->ne[i];
    }
    // The kernel goes through dim 0 first. A transposed source has its short stride on dim 1: with dims 0 and 1
    // swapped, the work items that follow each other read values that follow each other.
    // Conv state of Qwen4 + 512 new columns of 8192 channels: 731 us -> 354 us.
    if (bn[1] > 1 && ss[1] < ss[0]) {
        std::swap(bn[0], bn[1]);
        std::swap(sn[0], sn[1]);
        std::swap(ss[0], ss[1]);
        std::swap(ds[0], ds[1]);
    }

    ggml_hrx_kernel_desc desc;
    desc.file   = "copy/box.loom";
    desc.symbol = "ggml_box_copy";
    bool repeat = false;
    int  dims   = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        repeat = repeat || sn[i] != bn[i];
        if (bn[i] != 1) {
            dims = i + 1;
        }
    }
    desc.config = { { "ggml.box.elem", std::to_string(ggml_hrx_box_elem(dst->type)) },
                    { "ggml.box.repeat", repeat ? "1" : "0" },
                    { "ggml.box.dims", std::to_string(dims) } };
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n },
        {
            n, bn[0], bn[1], bn[2],
            sn[0], sn[1], sn[2], sn[3], ss[0], ss[1], ss[2], ss[3], ggml_hrx_span(src),
            d_base, ds[0], ds[1], ds[2], ds[3], ggml_hrx_span(dst),
        },
        { src, dst });
}

bool ggml_hrx_supports_repeat(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * src = op->src[0];
    return ggml_hrx_box_elem(op->type) >= 0 && ggml_hrx_box_tensor(src, op->type) && ggml_hrx_box_tensor(op, op->type) &&
           ggml_can_repeat(src, op) && !ggml_is_empty(src);
}

bool ggml_hrx_op_repeat(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    return ggml_hrx_box_copy(ctx, node->src[0], node, node->ne, 0);
}

bool ggml_hrx_supports_concat(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    return ggml_hrx_box_elem(op->type) >= 0 && ggml_hrx_box_tensor(op->src[0], op->type) &&
           ggml_hrx_box_tensor(op->src[1], op->type) && ggml_hrx_box_tensor(op, op->type);
}

bool ggml_hrx_op_concat(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * a   = node->src[0];
    const ggml_tensor * b   = node->src[1];
    const int           dim = ggml_get_op_params_i32(node, 0);
    int64_t             ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(node, ds);
    return ggml_hrx_box_copy(ctx, a, node, a->ne, 0) && ggml_hrx_box_copy(ctx, b, node, b->ne, a->ne[dim] * ds[dim]);
}

// PAD with zeros (not circular): the host sets the result to 0, then the source goes to its place (copy/box.loom).

bool ggml_hrx_supports_pad(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    if (ggml_get_op_params_i32(op, 8) != 0 || !ggml_is_contiguous(op)) {
        return false;
    }
    for (int i = 0; i < 8; ++i) {
        if (ggml_get_op_params_i32(op, i) < 0) {
            return false;
        }
    }
    return ggml_hrx_box_elem(op->type) >= 0 && ggml_hrx_box_tensor(op->src[0], op->type) &&
           ggml_hrx_box_tensor(op, op->type);
}

bool ggml_hrx_op_pad(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * src = node->src[0];
    hrx_buffer_ref_t    ref;
    if (!ggml_hrx_tensor_ref(node, &ref)) {
        return false;
    }
    const uint32_t zero = 0;
    if (!GGML_HRX_CHECK(hrx_stream_fill_buffer_linear(ctx->stream, ref.buffer, ref.offset, ggml_nbytes(node), &zero,
                                               ggml_type_size(node->type)))) {
        return false;
    }
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(node, ds);
    int64_t d_base = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        d_base += ggml_get_op_params_i32(node, 2 * i) * ds[i];
    }
    return ggml_hrx_box_copy(ctx, src, node, src->ne, d_base);
}

// IM2COL of an f32 image to f32 or f16 (copy/im2col.loom). The kernel tensor gives the shape only.

bool ggml_hrx_supports_im2col(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * k    = op->src[0];
    const ggml_tensor * img  = op->src[1];
    const bool          is2d = ggml_get_op_params_i32(op, 6) == 1;
    int64_t             s[GGML_MAX_DIMS];
    if (img->type != GGML_TYPE_F32 || (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) ||
        !ggml_is_contiguous(op) || ggml_is_empty(op) ||
        !ggml_hrx_fits_i32(img) || !ggml_hrx_fits_i32(op) || !ggml_hrx_launch_strides(img, s)) {
        return false;
    }
    // The rows of the image are in order.
    if (img->nb[0] != sizeof(float) || (is2d && img->nb[1] != img->ne[0] * sizeof(float))) {
        return false;
    }
    for (int i = 0; i < 6; ++i) {
        const int32_t v = ggml_get_op_params_i32(op, i);
        if (v < 0 || v > 65535) {
            return false;
        }
    }
    return k->ne[0] <= 65535 && (!is2d || k->ne[1] <= 65535);
}

bool ggml_hrx_op_im2col(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * k    = node->src[0];
    const ggml_tensor * img  = node->src[1];
    const bool          is2d = ggml_get_op_params_i32(node, 6) == 1;
    const int64_t       n    = ggml_nelements(node);
    int64_t             s[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(img, s);

    ggml_hrx_kernel_desc desc;
    desc.file   = "copy/im2col.loom";
    desc.symbol = "ggml_im2col_f32";
    desc.config = { ggml_hrx_elementwise_wg_config(ctx->device), { "ggml.im2col.f16", node->type == GGML_TYPE_F16 ? "1" : "0" } };
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n },
        {
            n, k->ne[0], is2d ? k->ne[1] : 1, is2d ? img->ne[2] : img->ne[1], node->ne[1], is2d ? node->ne[2] : 1,
            img->ne[0], is2d ? img->ne[1] : 1,
            ggml_get_op_params_i32(node, 0), ggml_get_op_params_i32(node, 1), ggml_get_op_params_i32(node, 2),
            ggml_get_op_params_i32(node, 3), ggml_get_op_params_i32(node, 4), ggml_get_op_params_i32(node, 5),
            is2d ? s[3] : s[2], is2d ? s[2] : s[1], ggml_hrx_span(img),
        },
        { img, node });
}

// UPSCALE of dims 0 and 1, nearest or bilinear without antialias (copy/upscale.loom).

static int64_t ggml_hrx_up_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return (int64_t) u;
}

bool ggml_hrx_supports_upscale(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * src   = op->src[0];
    const int32_t       flags = ggml_get_op_params_i32(op, 0);
    const int32_t       mode  = flags & 0xFF;
    int64_t             s[GGML_MAX_DIMS];
    if (src->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || ggml_is_empty(op) ||
        !ggml_hrx_fits_i32(src) || !ggml_hrx_fits_i32(op) || !ggml_hrx_launch_strides(src, s)) {
        return false;
    }
    if ((mode != GGML_SCALE_MODE_NEAREST && mode != GGML_SCALE_MODE_BILINEAR) || (flags & GGML_SCALE_FLAG_ANTIALIAS) != 0) {
        return false;
    }
    // The kernel does the index math in f32.
    const int64_t max_side = 1 << 24;
    return op->ne[2] == src->ne[2] && op->ne[3] == src->ne[3] && op->ne[0] < max_side && op->ne[1] < max_side &&
           src->ne[0] < max_side && src->ne[1] < max_side;
}

bool ggml_hrx_op_upscale(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * src   = node->src[0];
    const int32_t       flags = ggml_get_op_params_i32(node, 0);
    const int64_t       n     = ggml_nelements(node);
    int64_t             s[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(src, s);
    // As ggml-cpu.
    float sf0          = (float) node->ne[0] / src->ne[0];
    float sf1          = (float) node->ne[1] / src->ne[1];
    float pixel_offset = 0.5f;
    if (flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        pixel_offset = 0.0f;
        sf0 = node->ne[0] > 1 && src->ne[0] > 1 ? (float) (node->ne[0] - 1) / (src->ne[0] - 1) : sf0;
        sf1 = node->ne[1] > 1 && src->ne[1] > 1 ? (float) (node->ne[1] - 1) / (src->ne[1] - 1) : sf1;
    }

    ggml_hrx_kernel_desc desc;
    desc.file   = "copy/upscale.loom";
    desc.symbol = "ggml_upscale_f32";
    desc.config = { ggml_hrx_elementwise_wg_config(ctx->device),
                    { "ggml.upscale.mode", (flags & 0xFF) == GGML_SCALE_MODE_BILINEAR ? "1" : "0" } };
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n },
        {
            n, node->ne[0], node->ne[1], node->ne[2], src->ne[0], src->ne[1],
            s[0], s[1], s[2], s[3], ggml_hrx_span(src),
            ggml_hrx_up_bits(sf0), ggml_hrx_up_bits(sf1), ggml_hrx_up_bits(pixel_offset),
        },
        { src, node });
}
