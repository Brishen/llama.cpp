#include "ggml-hrx-ops.h"

#include <climits>
#include <cstring>
#include <string>

// Fused hyper-connection ops (kernels/elementwise/hc.loom).

static bool ggml_hrx_hc_run(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) < INT_MAX;
}

static int64_t ggml_hrx_hc_f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return (int64_t) u;
}

static ggml_hrx_kernel * ggml_hrx_hc_kernel(ggml_backend_hrx_context * ctx, const char * symbol) {
    ggml_hrx_kernel_desc desc;
    desc.file   = "elementwise/hc.loom";
    desc.symbol = symbol;
    desc.libs   = { "motifs/math.loom" };
    desc.config = { ggml_hrx_elementwise_wg_config(ctx->device) };
    return ggml_hrx_get_kernel(ctx->device, desc);
}

// Only the form with a gate for each value.
bool ggml_hrx_supports_dsv4_hc_pre(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * x    = op->src[0];
    const ggml_tensor * gate = op->src[1];
    return ggml_get_op_params_i32(op, 1) != 0 && ggml_hrx_hc_run(x) && ggml_hrx_hc_run(gate) && ggml_hrx_hc_run(op) &&
           ggml_are_same_shape(x, gate) && x->ne[1] <= 1024 && x->ne[3] == 1;
}

bool ggml_hrx_op_dsv4_hc_pre(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * x   = node->src[0];
    const int64_t       n   = ggml_nelements(node);
    const bool          vec = x->ne[0] % 4 == 0;
    return ggml_hrx_dispatch(ctx, ggml_hrx_hc_kernel(ctx, vec ? "ggml_dsv4_hc_pre_gated_f32_vec" : "ggml_dsv4_hc_pre_gated_f32"),
        { n }, { n, x->ne[0], x->ne[1], ggml_nelements(x), ggml_hrx_hc_f32_bits(ggml_get_op_params_f32(node, 0)) },
        { x, node->src[1], node });
}

// Only the form without comb: each stream keeps its residual.
bool ggml_hrx_supports_dsv4_hc_post(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * x    = op->src[0];
    const ggml_tensor * res  = op->src[1];
    const ggml_tensor * post = op->src[2];
    return op->src[3] == nullptr && ggml_hrx_hc_run(x) && ggml_hrx_hc_run(res) && ggml_hrx_hc_run(post) &&
           ggml_hrx_hc_run(op) && ggml_are_same_shape(res, op) && res->ne[1] <= 1024 && res->ne[3] == 1;
}

bool ggml_hrx_op_dsv4_hc_post(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * x    = node->src[0];
    const ggml_tensor * res  = node->src[1];
    const ggml_tensor * post = node->src[2];
    const int64_t       n    = ggml_nelements(node);
    const bool          vec  = x->ne[0] % 4 == 0;
    return ggml_hrx_dispatch(ctx, ggml_hrx_hc_kernel(ctx, vec ? "ggml_dsv4_hc_post_f32_vec" : "ggml_dsv4_hc_post_f32"),
        { n }, { n, x->ne[0], res->ne[1], ggml_nelements(x), ggml_nelements(post) }, { x, res, post, node });
}
