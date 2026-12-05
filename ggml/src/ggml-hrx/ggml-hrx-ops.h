#pragma once

#include "ggml-hrx-common.h"

// supports_X must return true only for nodes that op_X can run. op_X returns false on failure.

bool ggml_hrx_supports_cpy(const ggml_hrx_device_context * dev, const ggml_tensor * op); // CPY DUP CONT
bool ggml_hrx_op_cpy(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

// The values move without a change of the bits (ops/copy.cpp).
bool ggml_hrx_supports_repeat(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_repeat(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_concat(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_concat(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_pad(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_pad(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_im2col(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_im2col(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_upscale(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_upscale(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_set_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_set_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_mul_mat(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_mul_mat(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// Whether the MUL_MAT node reads its input from the f16 copy in the scratch buffer (128-row tile kernels, one batch).
bool ggml_hrx_mul_mat_reads_x16(const ggml_hrx_device_context * dev, const ggml_tensor * node);
// For a kernel that writes the f16 copy of its result x (2 dims) itself: the scratch range of the copy and its row
// stride in halves. Layout as matmul/x_f16.loom. The matmuls that read x then skip their copy pass.
bool ggml_hrx_mul_mat_x16_claim(ggml_backend_hrx_context * ctx, const ggml_tensor * x, hrx_buffer_ref_t * ref, int64_t * stride);

bool ggml_hrx_supports_binary(const ggml_hrx_device_context * dev, const ggml_tensor * op); // ADD SUB MUL DIV
bool ggml_hrx_op_binary(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_unary(const ggml_hrx_device_context * dev, const ggml_tensor * op); // SCALE CLAMP and the UNARY ops
bool ggml_hrx_op_unary(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

// DSV4_HC_PRE with a gate and DSV4_HC_POST without comb (ops/hc.cpp).
bool ggml_hrx_supports_dsv4_hc_pre(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_dsv4_hc_pre(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_dsv4_hc_post(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_dsv4_hc_post(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

// The recurrent layers (ops/recurrent.cpp).
bool ggml_hrx_supports_ssm_conv(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_ssm_conv(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_gated_delta_net(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_gated_delta_net(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

// The sparse attention indexer (ops/sparse.cpp).
bool ggml_hrx_supports_lightning_indexer(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_lightning_indexer(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
// Rows of a KV cache type without an attention kernel (kernels/rows/kv_rows.loom) as f16 or f32 rows of dst: the
// rows that ids names, or all rows without ids.
bool ggml_hrx_kv_rows_fits(const ggml_tensor * src);
bool ggml_hrx_kv_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * src, const ggml_tensor * ids, const ggml_tensor * dst);
bool ggml_hrx_supports_top_k(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_top_k(ggml_backend_hrx_context * ctx, const ggml_tensor * node);
bool ggml_hrx_supports_top_k_mask(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_top_k_mask(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_glu(const ggml_hrx_device_context * dev, const ggml_tensor * op); // GEGLU SWIGLU, two tensors
bool ggml_hrx_op_glu(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

// mul is the MUL node that follows node, or nullptr. With mul, the kernel writes mul and the norm result is not stored.
// x16: the kernel also writes the f16 copy of its result for the matmuls (ggml_hrx_mul_mat_x16_claim).
bool ggml_hrx_supports_rms_norm(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_can_fuse_rms_norm_mul(const ggml_tensor * norm, const ggml_tensor * mul);
bool ggml_hrx_op_rms_norm(ggml_backend_hrx_context * ctx, const ggml_tensor * node, const ggml_tensor * mul, bool x16 = false);
// The chain RMS_NORM, MUL w1, ADD b [, MUL s] [, RMS_NORM, MUL w2] (elementwise/norm_chain.loom). r is the ADD (or
// the scale MUL), norm2 / y the second RMS_NORM and its MUL, or nullptr.
struct ggml_hrx_norm_chain {
    const ggml_tensor * norm1 = nullptr;
    const ggml_tensor * w1    = nullptr;
    const ggml_tensor * b     = nullptr;
    const ggml_tensor * s     = nullptr;
    const ggml_tensor * r     = nullptr;
    const ggml_tensor * norm2 = nullptr;
    const ggml_tensor * w2    = nullptr;
    const ggml_tensor * y     = nullptr;
};
bool ggml_hrx_can_norm_chain(const ggml_hrx_norm_chain & c);
// RMS_NORM, MUL w, ROPE (elementwise/rope_norm.loom).
bool ggml_hrx_can_rope_norm(const ggml_hrx_device_context * dev, const ggml_tensor * norm, const ggml_tensor * mul,
                            const ggml_tensor * rope);
bool ggml_hrx_op_rope_norm(ggml_backend_hrx_context * ctx, const ggml_tensor * norm, const ggml_tensor * mul,
                           const ggml_tensor * rope);
// x16: the kernel also writes the f16 copy of y.
bool ggml_hrx_op_norm_chain(ggml_backend_hrx_context * ctx, const ggml_hrx_norm_chain & c, bool x16 = false);

bool ggml_hrx_supports_rope(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_rope(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_flash_attn(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_flash_attn(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

// MUL_MAT(gate, x), MUL_MAT(up, x), GEGLU as one dispatch: one input column (decode FFN) or the columns of the
// 128 x 256 tile kernel (prefill FFN).
bool ggml_hrx_can_fuse_mul_mat_geglu(const ggml_hrx_device_context * dev, const ggml_tensor * gate_mm,
                                     const ggml_tensor * up_mm, const ggml_tensor * glu);
// x16: the tile kernel also writes the f16 copy of the result for the next matmul.
bool ggml_hrx_op_mul_mat_geglu(ggml_backend_hrx_context * ctx, const ggml_tensor * gate_mm, const ggml_tensor * up_mm,
                               const ggml_tensor * glu, bool x16);

// Mixture-of-experts router rows (ops/moe.cpp) and expert matrix products (ops/mul-mat.cpp).
bool ggml_hrx_supports_soft_max(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_soft_max(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_sum_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_sum_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_argsort(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_argsort(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_get_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_get_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

bool ggml_hrx_supports_mul_mat_id(const ggml_hrx_device_context * dev, const ggml_tensor * op);
bool ggml_hrx_op_mul_mat_id(ggml_backend_hrx_context * ctx, const ggml_tensor * node);

// MUL(experts, router weights) and the ADD chain that sums the expert slots, as one dispatch.
bool ggml_hrx_can_moe_combine(const ggml_hrx_device_context * dev, const ggml_tensor * mul, const ggml_tensor * out);
bool ggml_hrx_op_moe_combine(ggml_backend_hrx_context * ctx, const ggml_tensor * mul, const ggml_tensor * out);
