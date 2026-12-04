#include "ggml-hrx-ops.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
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

// A TOP_K_MASK mask of one query row: the kernel takes copies of the live keys if the KV cache has at least this
// many times the keys that the mask can keep.
static constexpr int64_t GGML_HRX_FA_GATHER_MIN = 2;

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

// The most cells of a mask row that are not -inf, if the mask is the result of TOP_K_MASK. Else 0.
static int64_t ggml_hrx_fa_mask_live_max(const ggml_tensor * mask) {
    if (mask == nullptr) {
        return 0;
    }
    const ggml_tensor * m = mask->view_src != nullptr ? mask->view_src : mask;
    if (m->op != GGML_OP_TOP_K_MASK || mask->view_offs != 0) {
        return 0;
    }
    const ggml_tensor * blocks = m->src[3];
    const ggml_tensor * extra  = m->src[4];
    return m->src[1]->ne[0] * (blocks != nullptr ? blocks->ne[0] : 1) + (extra != nullptr ? extra->ne[0] : 0);
}

// Head sizes with their own kernels. The other sizes use the kernels that take 8 values in each lane.
static bool ggml_hrx_fa_tuned_size(int64_t d) {
    return d == 128 || d == 256 || d == 512;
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
    if (k->ne[0] != d || v->ne[0] != d || op->ne[0] != d) {
        return false;
    }
    // A lane loads 8 values of a row, and a Q8_0 row is whole blocks of 32 values.
    if (!ggml_hrx_fa_tuned_size(d) &&
        (d % 8 != 0 || d > 256 || ((k->type == GGML_TYPE_Q8_0 || v->type == GGML_TYPE_Q8_0) && d % 32 != 0))) {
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

    // Few query rows (attention/flash_attn.loom): the subgroups of a workgroup split the KV positions of one row.
    // Many query rows: each subgroup takes one row, and the 8 rows of a workgroup share the K and V reads
    // (attention/flash_attn_rows.loom). With gfx11 matrix ops: attention/flash_attn_dsplit.loom.
    static constexpr int64_t rows_min = 8;
    const bool    rows = q->ne[1] >= rows_min;
    const int64_t gqa  = q->ne[2] / k->ne[2];
    const bool    wmma_arch = ctx->device->arch->matrix_op == GGML_HRX_MATRIX_OP_WMMA_GFX11 && ctx->device->arch->wave32;
    const bool    tuned = ggml_hrx_fa_tuned_size(q->ne[0]);
    // A head of less than 128 values (vision towers) with many rows: flash_attn_dsplit.loom on copies of Q, K and V
    // with rows of 128 values and zeros after the head (attention/fa_rows16.loom); the first values of each output
    // row are copied back. Qwen4 vision tower, head size 72, 8464 rows and 16 heads: 20 ms, against about 2000 ms
    // with flash_attn_rows.loom.
    const bool    pad  = !tuned && rows && wmma_arch && gqa <= 64 && q->ne[0] < 128 && k->type == GGML_TYPE_F16 &&
                         v->type == GGML_TYPE_F16;
    const bool    wmma = rows && wmma_arch && gqa <= 64 && (tuned || pad);
    // Few query rows (decode, speculative verify) with matrix ops: flash_attn_dsplit.loom's decode mode. The rows of
    // a KV head are its query heads x query rows, so each KV tile is read once for all of them and the scores of 16
    // keys take 8 matrix ops, and the KV tiles are split over workgroups. It is used for head size 512 with a single
    // KV head and 2 to 7 query rows (speculative verify on gemma-4-12B and E2B global layers, 4 rows, 32768
    // positions: 775 against 1515 us and 486 against 776 us with flash_attn_gqa.loom), and where flash_attn_gqa.loom
    // has no subgroup layout for the head count.
    const bool    decode = !rows && wmma_arch && q->ne[0] == 512 && gqa * q->ne[1] <= 64 && gqa * q->ne[1] >= 8 &&
                        k->ne[1] >= 512;

    // Few query rows: attention/flash_attn_gqa.loom (after loom-fun's gd512_attention_split): one subgroup per query
    // head of a KV head, all walking the same keys, 4 keys per step. Its workgroups are query rows x KV heads x
    // splits of the KV positions.
    // Splits: at least 32 keys, and at most 16 splits (32 with one KV head). 64 splits of about 32 keys were up to
    // 2 times slower (gemma-4-31B sliding-window layer, 1536 positions, Q8_0: 49 -> 33 us; gemma-4-12B global
    // layer, 8192 positions: 143 -> 118 us). With 4 or more KV heads a split has at most 512 keys (gemma-4-31B
    // global layer, 32768 positions, f16: 2040 us with 16 splits, 1670 us with 64).
    const int64_t gqa_waves = gqa <= 16 ? gqa : (gqa % 16 == 0 ? 16 : 0);
    const bool    decode_1kv = decode && k->ne[2] == 1 && q->ne[1] > 1;
    if (!rows && !decode_1kv && ctx->device->arch->wave32 && gqa_waves > 0 && tuned) {
        const int64_t d          = q->ne[0];
        // Head size 512, 8 subgroups and 16384 or more keys: attention/flash_attn_gqa_wg.loom loads each K and V row
        // once for the workgroup and shares it through workgroup memory. With flash_attn_gqa.loom each subgroup
        // loads each row, and the loads stay under the memory bandwidth. 32768 positions, Q8_0: gemma-4-31B global
        // layer 1137 -> 829 us, gemma-4-26B-A4B 540 -> 407 us, gemma-4-E2B 262 -> 241 us.
        // It is not used where llama-bench decode did not gain, whatever the time of the kernel alone:
        // - fewer keys: gemma-4-26B-A4B at 8192 positions 58.7 -> 56.9 t/s (kernel 119 -> 116 us), gemma-4-31B equal;
        // - 16 subgroups (gemma-4-12B global layer, 32768 positions): 25.2 -> 24.7 t/s (kernel 413 -> 411 us).
        // One query row with a TOP_K_MASK mask that keeps few of the keys (Qwen4 sparse attention: about 2050 of
        // the context): attention/fa_live.loom lists the live keys, attention/fa_rows16.loom copies their K and V
        // rows to scratch, and the kernel runs on the copies. Qwen4-35B-A3B, 60160 keys: 930 us -> 300 us for a layer.
        const int64_t live_max   = ggml_hrx_fa_mask_live_max(mask);
        const bool    gather     = live_max > 0 && q->ne[1] == 1 && q->ne[3] == 1 && k->type == GGML_TYPE_F16 &&
                                   v->type == GGML_TYPE_F16 && k->ne[1] >= GGML_HRX_FA_GATHER_MIN * live_max;
        const int64_t n_kv       = gather ? live_max : k->ne[1];
        const bool    shared     = d == 512 && gqa_waves == 8 && n_kv >= 16384;
        const int64_t max_chunks = k->ne[2] == 1 || (shared && k->ne[2] < 4 && k->type == GGML_TYPE_Q8_0) ? 32 : 16;
        const int64_t few        = std::max<int64_t>(1, std::min<int64_t>(max_chunks, (n_kv + 31) / 32));
        const int64_t n_chunks   = k->ne[2] >= 4 ? std::max<int64_t>(few, (n_kv + 511) / 512) : few;
        const int64_t kv_chunk   = (n_kv + n_chunks - 1) / n_chunks;
        const bool    split      = n_chunks > 1 && n_chunks * q->ne[3] <= ctx->device->arch->max_workgroups_yz;
        const int64_t chunks     = split ? n_chunks : 1;
        const int64_t rec_n      = split ? q->ne[1] * q->ne[2] * q->ne[3] * chunks * (d + 4) : 0;
        ggml_hrx_kernel_desc gdesc;
        gdesc.file   = "attention/flash_attn_gqa.loom";
        gdesc.symbol = "ggml_flash_attn_gqa";
        gdesc.libs   = { "attention/lib/fa_keys.loom" };
        gdesc.config = {
            { "ggml.fa.wide", d == 512 ? "1" : "0" },
            { "ggml.fa.lanes", d == 128 ? "16" : "32" },
            { "ggml.fa.waves", std::to_string(gqa_waves) },
            { "ggml.fa.has_mask", mask != nullptr ? "1" : "0" },
            { "ggml.fa.softcap", softcap != 0.0f ? "1" : "0" },
            { "ggml.fa.k_type", std::to_string(ggml_hrx_fa_kv_type(k->type)) },
            { "ggml.fa.v_type", std::to_string(ggml_hrx_fa_kv_type(v->type)) },
        };
        // Head size 128: 2 query rows per workgroup.
        const std::vector<int64_t> gw = { d == 128 ? (q->ne[1] + 1) / 2 : q->ne[1], k->ne[2] * (gqa / gqa_waves), q->ne[3] * chunks };
        if (shared) {
            gdesc.file   = "attention/flash_attn_gqa_wg.loom";
            gdesc.symbol = "ggml_flash_attn_gqa_wg";
            gdesc.config = {
                { "ggml.fa.waves", std::to_string(gqa_waves) },
                { "ggml.fa.has_mask", mask != nullptr ? "1" : "0" },
                { "ggml.fa.softcap", softcap != 0.0f ? "1" : "0" },
                { "ggml.fa.k_type", std::to_string(ggml_hrx_fa_kv_type(k->type)) },
                { "ggml.fa.v_type", std::to_string(ggml_hrx_fa_kv_type(v->type)) },
            };
        }
        // Scratch: the split records, then the list of the live keys, their mask values and their K and V rows.
        // The kernel loads the rows of a step before it knows that they are past the last key: 16 more rows.
        const int64_t g_n       = gather ? d * (n_kv + 16) * k->ne[2] : 0;
        const size_t  rec_size  = ((size_t) rec_n * sizeof(float) + 255) / 256 * 256;
        const size_t  list_size = ((size_t) n_kv * sizeof(int32_t) + 255) / 256 * 256;
        const size_t  lm_size   = ((size_t) n_kv * sizeof(ggml_fp16_t) + 255) / 256 * 256;
        const size_t  g_size    = ((size_t) g_n * sizeof(ggml_fp16_t) + 255) / 256 * 256;
        hrx_buffer_t  scratch   = nullptr;
        if (split || gather) {
            scratch = ggml_hrx_scratch(ctx, rec_size + (gather ? list_size + lm_size + 2 * g_size : 0));
            if (scratch == nullptr) {
                return false;
            }
        }
        hrx_buffer_ref_t q_ref, k_ref, v_ref, m_ref, o_ref;
        if (!ggml_hrx_tensor_ref(q, &q_ref) || !ggml_hrx_tensor_ref(k, &k_ref) || !ggml_hrx_tensor_ref(v, &v_ref) ||
            !ggml_hrx_tensor_ref(mask != nullptr ? mask : k, &m_ref) || !ggml_hrx_tensor_ref(node, &o_ref)) {
            return false;
        }
        if (gather) {
            const hrx_buffer_ref_t list_ref = { scratch, rec_size, (size_t) n_kv * sizeof(int32_t) };
            const hrx_buffer_ref_t lm_ref   = { scratch, rec_size + list_size, (size_t) n_kv * sizeof(ggml_fp16_t) };
            const hrx_buffer_ref_t kg_ref   = { scratch, rec_size + list_size + lm_size, (size_t) g_n * sizeof(ggml_fp16_t) };
            const hrx_buffer_ref_t vg_ref   = { scratch, rec_size + list_size + lm_size + g_size, (size_t) g_n * sizeof(ggml_fp16_t) };
            const int64_t          gss[GGML_MAX_DIMS] = { 1, d, d * (n_kv + 16), d * (n_kv + 16) * k->ne[2] };
            const int64_t          n_items = d * n_kv * k->ne[2] / 8;
            ggml_hrx_kernel_desc ldesc;
            ldesc.file   = "attention/fa_live.loom";
            ldesc.symbol = "ggml_fa_live";
            ggml_hrx_kernel_desc rdesc;
            rdesc.file   = "attention/fa_rows16.loom";
            rdesc.symbol = "ggml_fa_rows16";
            rdesc.config = { ggml_hrx_elementwise_wg_config(ctx->device), { "ggml.fa.rows16.list", "1" } };
            if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, ldesc), { 1 },
                    { k->ne[1], n_kv, ggml_hrx_fa_span(mask) }, { m_ref, list_ref, lm_ref }) ||
                !ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, rdesc), { n_items },
                    { n_items, d, d, n_kv, k->ne[2], ks[1], ks[2], ks[3], (int64_t) (ggml_nbytes(k) / 2),
                      gss[1], gss[2], gss[3], g_n, n_kv },
                    { k_ref, kg_ref, list_ref }) ||
                !ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, rdesc), { n_items },
                    { n_items, d, d, n_kv, v->ne[2], vs[1], vs[2], vs[3], (int64_t) (ggml_nbytes(v) / 2),
                      gss[1], gss[2], gss[3], g_n, n_kv },
                    { v_ref, vg_ref, list_ref })) {
                return false;
            }
            k_ref = kg_ref;
            v_ref = vg_ref;
            m_ref = lm_ref;
            for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                ks[i] = gss[i];
                vs[i] = gss[i];
            }
            ms[1] = n_kv;
        }
        const std::vector<int64_t> gs = {
            n_kv, gqa, qs[1], qs[2], qs[3], ggml_hrx_fa_span(q),
            ks[1], ks[2], ks[3], vs[1], vs[2], vs[3], ms[1],
            os[1], os[2], os[3], split ? rec_n : ggml_hrx_fa_span(node),
            ggml_hrx_fa_bits(kernel_scale), ggml_hrx_fa_bits(softcap != 0.0f ? softcap : 1.0f),
            kv_chunk, chunks, q->ne[1], q->ne[2], d,
        };
        if (!split) {
            return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, gdesc), gw, gs, { q_ref, k_ref, v_ref, m_ref, o_ref });
        }
        const hrx_buffer_ref_t r_ref = { scratch, 0, (size_t) rec_n * sizeof(float) };
        if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, gdesc), gw, gs, { q_ref, k_ref, v_ref, m_ref, r_ref })) {
            return false;
        }
        ggml_hrx_kernel_desc cdesc;
        cdesc.file   = "attention/flash_attn_combine.loom";
        cdesc.symbol = "ggml_flash_attn_combine";
        cdesc.libs   = { "motifs/math.loom" };
        return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, cdesc), { q->ne[1], q->ne[2], q->ne[3] },
            { d, chunks, q->ne[1], q->ne[2], rec_n, os[1], os[2], os[3], ggml_hrx_fa_span(node) }, { r_ref, o_ref });
    }

    if (wmma || decode) {
        // The kernel reads a scaled f16 copy of Q (attention/fa_q_f16.loom): rows of D halves.
        const int64_t d     = pad ? 128 : q->ne[0];
        const int64_t q16_n = d * q->ne[1] * q->ne[2] * q->ne[3];
        // Live-tile flags of the mask (attention/fa_mask_tiles.loom) after the Q copy: 16 rows x 16 keys per flag.
        const int64_t n_qt     = (q->ne[1] + 15) / 16;
        const int64_t n_kt     = (k->ne[1] + 15) / 16;
        const int64_t f_n      = n_qt * n_kt;
        const size_t  q16_size = ((size_t) q16_n * sizeof(ggml_fp16_t) + 255) / 256 * 256;
        const bool    flags    = !decode && mask != nullptr && n_qt <= ctx->device->arch->max_workgroups_yz;
        const size_t  f_size   = ((size_t) f_n * sizeof(int32_t) + 255) / 256 * 256;
        // Decode: the virtual rows, the row tiles of a workgroup and the KV chunks (about 4 workgroups per CU, at least
        // 4 KV tiles each).
        const int64_t parts    = d / 128;
        const int64_t n_rows   = decode ? gqa * q->ne[1] : q->ne[1];
        const int64_t d_tiles  = std::min<int64_t>(16 / parts, (n_rows + 15) / 16);
        const int64_t d_groups = (n_rows + 16 * d_tiles - 1) / (16 * d_tiles);
        const int64_t base_wg  = d_groups * k->ne[2] * q->ne[3];
        const int64_t want     = std::max<int64_t>(1, (4 * ctx->device->n_cu + base_wg - 1) / base_wg);
        const int64_t ckt      = decode ? std::max<int64_t>(4, (n_kt + want - 1) / want) : n_kt;
        int64_t       n_chunks = decode ? (n_kt + ckt - 1) / ckt : 1;
        if (n_chunks * q->ne[3] > ctx->device->arch->max_workgroups_yz) {
            n_chunks = 1;
        }
        const int64_t rec_n    = n_chunks > 1 ? q->ne[1] * q->ne[2] * q->ne[3] * n_chunks * (d + 4) : 0;
        const size_t  rec_size = ((size_t) std::max<int64_t>(rec_n, 1) * sizeof(float) + 255) / 256 * 256;
        // The K, V and output copies with rows of d values.
        const int64_t kp_n     = pad ? d * k->ne[1] * k->ne[2] * k->ne[3] : 0;
        const int64_t op_n     = pad ? d * q->ne[1] * q->ne[2] * q->ne[3] : 0;
        const size_t  kp_size  = ((size_t) kp_n * sizeof(ggml_fp16_t) + 255) / 256 * 256;
        if (pad && (kp_n >= INT_MAX || op_n >= INT_MAX / 2)) {
            return false;
        }
        hrx_buffer_t  scratch  = ggml_hrx_scratch(ctx, q16_size + f_size + rec_size + 2 * kp_size + (size_t) op_n * sizeof(float));
        hrx_buffer_ref_t q_ref, k_ref, v_ref, m_ref, o_ref;
        if (scratch == nullptr || !ggml_hrx_tensor_ref(q, &q_ref) || !ggml_hrx_tensor_ref(k, &k_ref) ||
            !ggml_hrx_tensor_ref(v, &v_ref) || !ggml_hrx_tensor_ref(mask != nullptr ? mask : k, &m_ref) ||
            !ggml_hrx_tensor_ref(node, &o_ref)) {
            return false;
        }
        const hrx_buffer_ref_t q16_ref = { scratch, 0, (size_t) q16_n * sizeof(ggml_fp16_t) };
        const hrx_buffer_ref_t f_ref   = { scratch, q16_size, (size_t) f_n * sizeof(int32_t) };
        const hrx_buffer_ref_t r_ref   = { scratch, q16_size + f_size, (size_t) std::max<int64_t>(rec_n, 1) * sizeof(float) };
        ggml_hrx_kernel_desc qdesc;
        qdesc.file   = "attention/fa_q_f16.loom";
        qdesc.symbol = "ggml_fa_q_f16";
        if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, qdesc), { q->ne[1], q->ne[2], q->ne[3] },
                { q->ne[0], q->ne[1], q->ne[2], qs[1], qs[2], qs[3], ggml_hrx_fa_span(q), q16_n, ggml_hrx_fa_bits(kernel_scale), d },
                { q_ref, q16_ref })) {
            return false;
        }
        int64_t k_span = (int64_t) (ggml_nbytes(k) / 2);
        int64_t v_span = (int64_t) (ggml_nbytes(v) / 2);
        int64_t o_span = ggml_hrx_fa_span(node);
        const hrx_buffer_ref_t op_ref = { scratch, q16_size + f_size + rec_size + 2 * kp_size, (size_t) std::max<int64_t>(op_n, 1) * sizeof(float) };
        const int64_t          ops[GGML_MAX_DIMS] = { 1, d, d * q->ne[2], d * q->ne[2] * q->ne[1] };
        ggml_hrx_kernel_desc pdesc;
        pdesc.file   = "attention/fa_rows16.loom";
        pdesc.symbol = "ggml_fa_rows16";
        pdesc.config = { ggml_hrx_elementwise_wg_config(ctx->device), { "ggml.fa.rows16.list", "0" } };
        if (pad) {
            const int64_t          kps[GGML_MAX_DIMS] = { 1, d, d * k->ne[1], d * k->ne[1] * k->ne[2] };
            const hrx_buffer_ref_t kp_ref = { scratch, q16_size + f_size + rec_size, (size_t) kp_n * sizeof(ggml_fp16_t) };
            const hrx_buffer_ref_t vp_ref = { scratch, q16_size + f_size + rec_size + kp_size, (size_t) kp_n * sizeof(ggml_fp16_t) };
            const int64_t          n_items = kp_n / 8;
            if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, pdesc), { n_items },
                    { n_items, q->ne[0], d, k->ne[1], k->ne[2], ks[1], ks[2], ks[3], k_span, kps[1], kps[2], kps[3], kp_n, 1 },
                    { k_ref, kp_ref, k_ref }) ||
                !ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, pdesc), { n_items },
                    { n_items, q->ne[0], d, v->ne[1], v->ne[2], vs[1], vs[2], vs[3], v_span, kps[1], kps[2], kps[3], kp_n, 1 },
                    { v_ref, vp_ref, v_ref })) {
                return false;
            }
            k_ref = kp_ref;
            v_ref = vp_ref;
            for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                ks[i] = kps[i];
                vs[i] = kps[i];
            }
            k_span = kp_n;
            v_span = kp_n;
            o_span = op_n;
        }
        const int64_t * const kos = pad ? ops : os;
        // 8 subgroups for D <= 256 (LDS fits 2 WGs per CU for barrier/memory overlap), 16 for D == 512.
        const int64_t max_waves = parts <= 2 ? 8 : 16;
        int64_t       heads = 1;
        for (int64_t hc : { 4, 2 }) {
            if (!decode && gqa % hc == 0 && hc * parts <= max_waves) {
                heads = hc;
                break;
            }
        }
        if (flags) {
            ggml_hrx_kernel_desc mdesc;
            mdesc.file   = "attention/fa_mask_tiles.loom";
            mdesc.symbol = "ggml_fa_mask_tiles";
            if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, mdesc), { n_kt, n_qt, 1 },
                    { q->ne[1], k->ne[1], n_kt, ms[1], ggml_hrx_fa_span(mask), f_n }, { m_ref, f_ref })) {
                return false;
            }
        }
        ggml_hrx_kernel_desc desc;
        desc.file   = "attention/flash_attn_dsplit.loom";
        desc.symbol = "ggml_flash_attn_dsplit";
        desc.libs   = { "motifs/kv.loom" };
        desc.config = {
            { "ggml.fa.parts", std::to_string(parts) },
            { "ggml.fa.dsteps", std::to_string(pad ? (q->ne[0] + 15) / 16 : 8) },
            { "ggml.fa.heads", std::to_string(heads) },
            { "ggml.fa.tiles", std::to_string(decode ? d_tiles : std::min<int64_t>(8, max_waves / (parts * heads))) },
            { "ggml.fa.has_mask", mask != nullptr ? "1" : "0" },
            { "ggml.fa.softcap", softcap != 0.0f ? "1" : "0" },
            { "ggml.fa.k_type", std::to_string(ggml_hrx_fa_kv_type(k->type)) },
            { "ggml.fa.v_type", std::to_string(ggml_hrx_fa_kv_type(v->type)) },
            { "ggml.fa.has_flags", flags ? "1" : "0" },
            { "ggml.fa.decode", decode ? "1" : "0" },
        };
        const bool split = n_chunks > 1;
        if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, desc),
            { n_rows, decode ? k->ne[2] : k->ne[2] * (gqa / heads), q->ne[3] * n_chunks },
            {
                d, k->ne[1], decode ? 1 : gqa, n_rows, decode ? k->ne[2] : q->ne[2], q16_n,
                ks[1], ks[2], ks[3], k_span,
                vs[1], vs[2], vs[3], v_span,
                ms[1], mask != nullptr ? ggml_hrx_fa_span(mask) : 1,
                kos[1], kos[2], kos[3], split ? rec_n : o_span,
                ggml_hrx_fa_bits(softcap != 0.0f ? softcap : 1.0f), flags ? n_kt : 1, flags ? f_n : 1,
                n_chunks, ckt, decode ? q->ne[1] : 1, decode ? gqa : 1,
            },
            { q16_ref, k_ref, v_ref, m_ref, flags ? f_ref : q16_ref, split ? r_ref : pad ? op_ref : o_ref })) {
            return false;
        }
        if (pad) {
            // Rows of f32 as 2 units for each value.
            const int64_t n_items = q->ne[0] * q->ne[1] * q->ne[2] * q->ne[3] / 4;
            return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, pdesc), { n_items },
                { n_items, 2 * q->ne[0], 2 * q->ne[0], q->ne[2], q->ne[1], 2 * ops[1], 2 * ops[2], 2 * ops[3], 2 * op_n,
                  2 * os[1], 2 * os[2], 2 * os[3], 2 * ggml_hrx_fa_span(node), 1 },
                { op_ref, o_ref, op_ref });
        }
        if (!split) {
            return true;
        }
        ggml_hrx_kernel_desc cdesc;
        cdesc.file   = "attention/flash_attn_combine.loom";
        cdesc.symbol = "ggml_flash_attn_combine";
        cdesc.libs   = { "motifs/math.loom" };
        return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, cdesc), { q->ne[1], q->ne[2], q->ne[3] },
            { d, n_chunks, q->ne[1], q->ne[2], rec_n, os[1], os[2], os[3], ggml_hrx_fa_span(node) }, { r_ref, o_ref });
    }

    ggml_hrx_kernel_desc desc;
    desc.file   = rows ? "attention/flash_attn_rows.loom" : "attention/flash_attn.loom";
    desc.symbol = rows ? "ggml_flash_attn_rows_f16" : "ggml_flash_attn_f16";
    desc.libs   = { "motifs/math.loom", "motifs/kv.loom" };
    desc.config = {
        { "ggml.fa.has_mask", mask != nullptr ? "1" : "0" },
        { "ggml.fa.softcap", softcap != 0.0f ? "1" : "0" },
        { "ggml.fa.k_type", std::to_string(ggml_hrx_fa_kv_type(k->type)) },
        { "ggml.fa.v_type", std::to_string(ggml_hrx_fa_kv_type(v->type)) },
        { "ggml.fa.n_pass", q->ne[0] == 512 ? "2" : "1" },
    };
    // Few rows: the workgroup takes 2 query heads of one KV head and reads each K and V row once for them
    // (gemma-4-31B, 32768 positions: 3715 -> 2945 us; 4 heads need too many registers: 5272 us).
    int64_t fa_heads = 1;
    if (!rows) {
        fa_heads = gqa % 2 == 0 ? 2 : 1;
        desc.config.push_back({ "ggml.fa.heads", std::to_string(fa_heads) });
    }
    // Few query rows: with at least 2 chunks of kv_chunk KV positions, the workgroups of each row and head split the
    // KV positions (attention/flash_attn.loom ggml.fa.split) and attention/flash_attn_combine.loom merges them.
    // Without the split, gemma-4-31B decode ran one workgroup for each head, far below memory bandwidth.
    // At most 512: 64 .. 1024 measured on gemma-4-31B decode (4096 positions: 538, 475, 458, 454, 518 us).
    // Few rows and heads also split, into chunks of at least 64 positions, until there are about 4 workgroups per
    // CU: gemma-4-E2B decode (8 heads, a few hundred positions) ran 8 workgroups. tg512 after 64: 91.7 -> 107.8 t/s.
    const int64_t n_rowheads = q->ne[1] * (q->ne[2] / fa_heads) * q->ne[3];
    const int64_t want       = std::max<int64_t>(1, (4 * ctx->device->n_cu + n_rowheads - 1) / n_rowheads);
    const int64_t fit        = (k->ne[1] + want - 1) / want;
    const int64_t kv_chunk   = std::min<int64_t>(512, std::max<int64_t>(64, (fit + 63) / 64 * 64));
    const int64_t n_chunks = rows ? 1 : (k->ne[1] + kv_chunk - 1) / kv_chunk;
    const bool    split    = n_chunks >= 2 && n_chunks * q->ne[3] <= ctx->device->arch->max_workgroups_yz;
    if (!rows) {
        desc.config.push_back({ "ggml.fa.split", split ? "1" : "0" });
    }
    std::vector<int64_t> scalars = {
        q->ne[0], k->ne[1], gqa,
        qs[1], qs[2], qs[3], ggml_hrx_fa_span(q),
        ks[1], ks[2], ks[3], (int64_t) (ggml_nbytes(k) / 2),
        vs[1], vs[2], vs[3], (int64_t) (ggml_nbytes(v) / 2),
        ms[1], mask != nullptr ? ggml_hrx_fa_span(mask) : 1,
        os[1], os[2], os[3], ggml_hrx_fa_span(node),
        ggml_hrx_fa_bits(kernel_scale), ggml_hrx_fa_bits(softcap != 0.0f ? softcap : 1.0f),
    };
    if (rows) {
        scalars.push_back(q->ne[1]);
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { q->ne[1], q->ne[2], q->ne[3] }, scalars,
                                 { q, k, v, mask != nullptr ? mask : k, node });
    }
    scalars.push_back(kv_chunk);
    scalars.push_back(split ? n_chunks : 1);
    scalars.push_back(q->ne[1]);
    scalars.push_back(q->ne[2]);
    if (!split) {
        return ggml_hrx_dispatch(ctx, ggml_hrx_get_kernel(ctx->device, desc), { q->ne[1], q->ne[2] / fa_heads, q->ne[3] },
                                 scalars, { q, k, v, mask != nullptr ? mask : k, node });
    }
    const int64_t rec_len = q->ne[0] + 4;
    const int64_t p_n     = q->ne[1] * q->ne[2] * q->ne[3] * n_chunks * rec_len;
    hrx_buffer_t  scratch = ggml_hrx_scratch(ctx, (size_t) p_n * sizeof(float));
    hrx_buffer_ref_t q_ref, k_ref, v_ref, m_ref, o_ref;
    if (scratch == nullptr || !ggml_hrx_tensor_ref(q, &q_ref) || !ggml_hrx_tensor_ref(k, &k_ref) ||
        !ggml_hrx_tensor_ref(v, &v_ref) || !ggml_hrx_tensor_ref(mask != nullptr ? mask : k, &m_ref) ||
        !ggml_hrx_tensor_ref(node, &o_ref)) {
        return false;
    }
    const hrx_buffer_ref_t p_ref = { scratch, 0, (size_t) p_n * sizeof(float) };
    // The kernel writes the chunk records instead of the output: the output span becomes the records' span.
    scalars[scalars.size() - 7] = p_n;
    if (!ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, desc), { q->ne[1], q->ne[2] / fa_heads, q->ne[3] * n_chunks },
                                scalars, { q_ref, k_ref, v_ref, m_ref, p_ref })) {
        return false;
    }
    ggml_hrx_kernel_desc cdesc;
    cdesc.file   = "attention/flash_attn_combine.loom";
    cdesc.symbol = "ggml_flash_attn_combine";
    cdesc.libs   = { "motifs/math.loom" };
    return ggml_hrx_dispatch_refs(ctx, ggml_hrx_get_kernel(ctx->device, cdesc), { q->ne[1], q->ne[2], q->ne[3] },
        { q->ne[0], n_chunks, q->ne[1], q->ne[2], p_n, os[1], os[2], os[3], ggml_hrx_fa_span(node) },
        { p_ref, o_ref });
}
