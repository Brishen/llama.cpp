#include "ggml-hrx-ops.h"

#include <climits>
#include <cstring>
#include <string>

static int64_t ggml_hrx_fa_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return (int64_t) u;
}

static bool ggml_hrx_fa_strides(const ggml_tensor * t, int64_t s[GGML_MAX_DIMS]) {
    if (!ggml_hrx_elem_strides(t, s) || s[0] != 1) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (s[i] >= INT_MAX) {
            return false;
        }
    }
    return (int64_t) (ggml_nbytes(t) / ggml_type_size(t->type)) < INT_MAX;
}

static int64_t ggml_hrx_fa_span(const ggml_tensor * t) {
    return (int64_t) (ggml_nbytes(t) / ggml_type_size(t->type));
}

// kv_type config value of kernels/motifs/kv.loom. The value is -1 if the type is not supported.
static int ggml_hrx_fa_kv_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:  return 0;
        case GGML_TYPE_Q8_0: return 1;
        default:             return -1;
    }
}

// K and V strides and spans are in halves. A Q8_0 row is a whole number of 34-byte blocks.
static bool ggml_hrx_fa_kv_strides(const ggml_tensor * t, int64_t s[GGML_MAX_DIMS]) {
    if (t->nb[0] != ggml_type_size(t->type) || t->view_offs % 2 != 0) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t->nb[i] % 2 != 0 || t->nb[i] / 2 >= INT_MAX) {
            return false;
        }
        s[i] = (int64_t) (t->nb[i] / 2);
    }
    return ggml_nbytes(t) / 2 < INT_MAX;
}

bool ggml_hrx_supports_flash_attn(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * q    = op->src[0];
    const ggml_tensor * k    = op->src[1];
    const ggml_tensor * v    = op->src[2];
    const ggml_tensor * mask = op->src[3];
    if (op->src[4] != nullptr) {
        return false; // sinks
    }
    if (q->type != GGML_TYPE_F32 || ggml_hrx_fa_kv_type(k->type) < 0 || ggml_hrx_fa_kv_type(v->type) < 0 ||
        op->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t d = q->ne[0];
    if ((d != 256 && d != 512) || k->ne[0] != d || v->ne[0] != d || op->ne[0] != d) {
        return false;
    }
    if (ggml_get_op_params_f32(op, 1) != 0.0f) {
        return false; // max_bias (ALiBi)
    }
    if (k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2] || q->ne[2] % k->ne[2] != 0 || k->ne[3] != q->ne[3] ||
        v->ne[3] != q->ne[3]) {
        return false;
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
                            mask->ne[0] < k->ne[1] || mask->ne[1] < q->ne[1])) {
        return false;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_fa_strides(q, s) || !ggml_hrx_fa_kv_strides(k, s) || !ggml_hrx_fa_kv_strides(v, s) ||
        !ggml_hrx_fa_strides(op, s) || (mask != nullptr && !ggml_hrx_fa_strides(mask, s))) {
        return false;
    }
    const int64_t max_yz = dev->arch->max_workgroups_yz;
    return q->ne[1] < INT_MAX && q->ne[2] <= max_yz && q->ne[3] <= max_yz;
}

bool ggml_hrx_op_flash_attn(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * q    = node->src[0];
    const ggml_tensor * k    = node->src[1];
    const ggml_tensor * v    = node->src[2];
    const ggml_tensor * mask = node->src[3];
    if (ggml_is_empty(node)) {
        return true;
    }
    int64_t qs[GGML_MAX_DIMS], ks[GGML_MAX_DIMS], vs[GGML_MAX_DIMS], ms[GGML_MAX_DIMS] = { 0 }, os[GGML_MAX_DIMS];
    ggml_hrx_fa_strides(q, qs);
    ggml_hrx_fa_kv_strides(k, ks);
    ggml_hrx_fa_kv_strides(v, vs);
    ggml_hrx_fa_strides(node, os);
    if (mask != nullptr) {
        ggml_hrx_fa_strides(mask, ms);
    }
    const float scale   = ggml_get_op_params_f32(node, 0);
    const float softcap = ggml_get_op_params_f32(node, 2);
    // ggml applies the soft cap as softcap * tanh(scale * qk / softcap). The kernel takes scale * qk as input.
    const float kernel_scale = scale;

    // Few query rows: the subgroups of a workgroup split the KV positions of one row.
    // Many query rows: each subgroup takes one row, and the 8 rows of a workgroup share the K and V reads.
    // With gfx11 matrix ops, a workgroup takes 16 rows of the query heads of one KV head (one subgroup each).
    static constexpr int64_t rows_min = 8;
    const bool           rows     = q->ne[1] >= rows_min;
    const int64_t        gqa      = q->ne[2] / k->ne[2];
    const int64_t        n_pass   = q->ne[0] / 128;
    const bool           wmma     = rows && ctx->device->arch->matrix_op == GGML_HRX_MATRIX_OP_WMMA_GFX11 &&
                                    ctx->device->arch->wave32 && gqa <= 8 &&
                                    n_pass * q->ne[3] <= ctx->device->arch->max_workgroups_yz;

    ggml_hrx_kernel_desc desc;
    desc.file   = wmma ? "attention/flash_attn_wmma.loom" : rows ? "attention/flash_attn_rows.loom" : "attention/flash_attn.loom";
    desc.symbol = wmma ? "ggml_flash_attn_wmma_f16" : rows ? "ggml_flash_attn_rows_f16" : "ggml_flash_attn_f16";
    desc.libs   = { "motifs/math.loom", "motifs/kv.loom" };
    desc.config = {
        { "ggml.fa.has_mask", mask != nullptr ? "1" : "0" },
        { "ggml.fa.softcap", softcap != 0.0f ? "1" : "0" },
        { "ggml.fa.k_type", std::to_string(ggml_hrx_fa_kv_type(k->type)) },
        { "ggml.fa.v_type", std::to_string(ggml_hrx_fa_kv_type(v->type)) },
    };
    if (wmma) {
        desc.config.push_back({ "ggml.fa.n_frag", std::to_string(q->ne[0] / 16) });
        desc.config.push_back({ "ggml.fa.gqa", std::to_string(gqa) });
        // Row tiles per workgroup: 8 subgroups share each staged K and V tile when gqa divides 8.
        desc.config.push_back({ "ggml.fa.tpw", std::to_string(8 % gqa == 0 ? 8 / gqa : 1) });
    } else {
        desc.config.push_back({ "ggml.fa.n_pass", q->ne[0] == 512 ? "2" : "1" });
    }
    std::vector<int64_t> scalars = {
        q->ne[0], k->ne[1], q->ne[2] / k->ne[2],
        qs[1], qs[2], qs[3], ggml_hrx_fa_span(q),
        ks[1], ks[2], ks[3], (int64_t) (ggml_nbytes(k) / 2),
        vs[1], vs[2], vs[3], (int64_t) (ggml_nbytes(v) / 2),
        ms[1], mask != nullptr ? ggml_hrx_fa_span(mask) : 1,
        os[1], os[2], os[3], ggml_hrx_fa_span(node),
        ggml_hrx_fa_bits(kernel_scale), ggml_hrx_fa_bits(softcap != 0.0f ? softcap : 1.0f),
    };
    if (rows) {
        scalars.push_back(q->ne[1]);
    }
    const std::vector<int64_t> workload = wmma ? std::vector<int64_t>{ q->ne[1], k->ne[2], n_pass * q->ne[3] }
                                               : std::vector<int64_t>{ q->ne[1], q->ne[2], q->ne[3] };
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), workload, scalars,
                             { q, k, v, mask != nullptr ? mask : k, node });
}
