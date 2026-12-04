#include "ggml-hrx-ops.h"

#include <climits>
#include <string>

// Ops of the recurrent (gated delta net) layers: kernels/recurrent/.

static int64_t ggml_hrx_rec_span(const ggml_tensor * t) {
    return (int64_t) (ggml_nbytes(t) / sizeof(float));
}

// f32 with dim 0 in order, and element strides that fit the 32-bit launch scalars.
static bool ggml_hrx_rec_rows(const ggml_tensor * t, int64_t s[GGML_MAX_DIMS]) {
    if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || !ggml_hrx_elem_strides(t, s)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (s[i] >= INT_MAX) {
            return false;
        }
    }
    return ggml_hrx_rec_span(t) < INT_MAX;
}

bool ggml_hrx_supports_ssm_conv(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * sx = op->src[0];
    const ggml_tensor * c  = op->src[1];
    int64_t             s[GGML_MAX_DIMS];
    return ggml_hrx_rec_rows(sx, s) && s[1] == sx->ne[0] && ggml_hrx_rec_rows(c, s) && ggml_is_contiguous(c) &&
           op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && ggml_nelements(op) < INT_MAX && c->ne[0] <= 4096;
}

bool ggml_hrx_op_ssm_conv(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * sx = node->src[0];
    const ggml_tensor * c  = node->src[1];
    const int64_t       n  = ggml_nelements(node);
    int64_t             s[GGML_MAX_DIMS];
    ggml_hrx_rec_rows(sx, s);

    ggml_hrx_kernel_desc desc;
    desc.file   = "recurrent/ssm_conv.loom";
    desc.symbol = "ggml_ssm_conv_f32";
    desc.config = { { "ggml.ssm_conv.k4", c->ne[0] == 4 ? "1" : "0" }, ggml_hrx_elementwise_wg_config(ctx->device) };
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { n },
        { n, c->ne[0], sx->ne[0], node->ne[0], node->ne[1], s[2], ggml_hrx_rec_span(sx), ggml_hrx_rec_span(c) },
        { sx, c, node });
}

// A scalar gate. The kernel keeps 64 rows of at most 128 values in workgroup memory.
bool ggml_hrx_supports_gated_delta_net(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * q     = op->src[0];
    const ggml_tensor * k     = op->src[1];
    const ggml_tensor * v     = op->src[2];
    const ggml_tensor * g     = op->src[3];
    const ggml_tensor * beta  = op->src[4];
    const ggml_tensor * state = op->src[5];
    const int64_t       S     = v->ne[0];
    const int64_t       max_yz = dev->arch->max_workgroups_yz;
    int64_t             s[GGML_MAX_DIMS];
    const int32_t       n_slots = ggml_get_op_params_i32(op, 0);
    if (n_slots < 1 || n_slots > 65535) {
        return false;
    }
    if (op->src[6] != nullptr) {
        const ggml_tensor * pk    = op->src[6];
        const ggml_tensor * pv    = op->src[7];
        const ggml_tensor * pgb   = op->src[8];
        const ggml_tensor * n_rep = op->src[9];
        if (n_slots != 1 || pgb->ne[0] != 1 || !ggml_hrx_rec_rows(pk, s) || !ggml_hrx_rec_rows(pv, s) ||
            !ggml_hrx_rec_rows(pgb, s) || n_rep->type != GGML_TYPE_I32 || !ggml_is_contiguous(n_rep)) {
            return false;
        }
    }
    if (S < 4 || S > 128 || S % 4 != 0 || g->ne[0] != 1 || q->ne[0] != S || k->ne[0] != S) {
        return false;
    }
    // q and k repeat over the heads of v, not over the tokens or the sequences.
    if (q->ne[2] != v->ne[2] || k->ne[2] != v->ne[2] || q->ne[3] != v->ne[3] || k->ne[3] != v->ne[3]) {
        return false;
    }
    return ggml_hrx_rec_rows(q, s) && ggml_hrx_rec_rows(k, s) && ggml_hrx_rec_rows(v, s) && ggml_hrx_rec_rows(g, s) &&
           ggml_hrx_rec_rows(beta, s) && ggml_hrx_rec_rows(state, s) && ggml_is_contiguous(state) &&
           op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && ggml_hrx_rec_span(op) < INT_MAX &&
           v->ne[1] <= std::min<int64_t>(max_yz, 65535) && v->ne[3] <= std::min<int64_t>(max_yz, 65535);
}

bool ggml_hrx_op_gated_delta_net(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * q     = node->src[0];
    const ggml_tensor * k     = node->src[1];
    const ggml_tensor * v     = node->src[2];
    const ggml_tensor * g     = node->src[3];
    const ggml_tensor * beta  = node->src[4];
    const ggml_tensor * state = node->src[5];
    const int64_t       S     = v->ne[0];
    const int64_t       H     = v->ne[1];
    int64_t             qs[GGML_MAX_DIMS], ks[GGML_MAX_DIMS], vs[GGML_MAX_DIMS], gs[GGML_MAX_DIMS], bs[GGML_MAX_DIMS],
                        ss[GGML_MAX_DIMS];
    ggml_hrx_rec_rows(q, qs);
    ggml_hrx_rec_rows(k, ks);
    ggml_hrx_rec_rows(v, vs);
    ggml_hrx_rec_rows(g, gs);
    ggml_hrx_rec_rows(beta, bs);
    ggml_hrx_rec_rows(state, ss);

    // Without replay the kernel does not read the 4 replay buffers.
    const bool          replay = node->src[6] != nullptr;
    const ggml_tensor * pk     = replay ? node->src[6] : k;
    const ggml_tensor * pv     = replay ? node->src[7] : v;
    const ggml_tensor * pgb    = replay ? node->src[8] : g;
    const ggml_tensor * n_rep  = replay ? node->src[9] : g;
    int64_t             pks[GGML_MAX_DIMS], pvs[GGML_MAX_DIMS], pgs[GGML_MAX_DIMS];
    ggml_hrx_rec_rows(pk, pks);
    ggml_hrx_rec_rows(pv, pvs);
    ggml_hrx_rec_rows(pgb, pgs);

    ggml_hrx_kernel_desc desc;
    // Rows of 128 values: the kernel with the row in registers, 8 rows for each workgroup. Others: 64 rows in
    // workgroup memory.
    const bool reg = S == 128;
    desc.file   = reg ? "recurrent/gdn_r.loom" : "recurrent/gdn.loom";
    desc.symbol = reg ? "ggml_gated_delta_net_r_f32" : "ggml_gated_delta_net_f32";
    desc.config = { { "ggml.gdn.replay", replay ? "1" : "0" } };
    return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { reg ? S / 8 : (S + 63) / 64, H, v->ne[3] },
        {
            S, H, v->ne[2], v->ne[3], q->ne[1], k->ne[1], ggml_get_op_params_i32(node, 0),
            qs[1], qs[2], qs[3], ggml_hrx_rec_span(q),
            ks[1], ks[2], ks[3], ggml_hrx_rec_span(k),
            vs[1], vs[2], vs[3], ggml_hrx_rec_span(v),
            gs[1], gs[2], gs[3], ggml_hrx_rec_span(g),
            bs[1], bs[2], bs[3], ggml_hrx_rec_span(beta),
            ss[3], ggml_hrx_rec_span(state), ggml_hrx_rec_span(node),
            replay ? ggml_get_op_params_i32(node, 1) : 0, replay ? (ggml_get_op_params_i32(node, 2) != 0 ? 1 : 0) : 0,
            pks[1], pks[2], pks[3], ggml_hrx_rec_span(pk),
            pvs[1], pvs[2], pvs[3], ggml_hrx_rec_span(pv),
            pgs[1], pgs[2], pgs[3], ggml_hrx_rec_span(pgb),
            replay ? ggml_nelements(n_rep) : 1,
        },
        { q, k, v, g, beta, state, pk, pv, pgb, n_rep, node });
}
