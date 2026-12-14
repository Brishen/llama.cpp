#pragma once

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-hrx-arch.h"
#include "hrx_runtime.h"
#include "loom-jit.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// embed-kernels.cmake generates these sources.
struct ggml_hrx_kernel_source {
    const char *          path;
    const unsigned char * data;
    size_t                size;
};

extern const ggml_hrx_kernel_source ggml_hrx_kernel_sources[];
extern const size_t                 ggml_hrx_kernel_source_count;

struct ggml_hrx_kernel {
    hrx_executable_t               executable     = nullptr;
    uint32_t                       export_ordinal = 0;
    hrx_executable_export_info_t   export_info    = {};
    ggml_hrx_loom_launch_program * launch         = nullptr;
    size_t                         n_scalars      = 0;
    size_t                         scalar_size    = 0;

    ~ggml_hrx_kernel();
};

struct ggml_hrx_kernel_desc {
    const char *                                     file   = nullptr; // Path relative to kernels/.
    const char *                                     symbol = nullptr;
    std::vector<const char *>                        libs;
    std::vector<std::pair<std::string, std::string>> config;
};

struct ggml_hrx_device_context {
    int         index = 0;
    std::string name;
    std::string description;
    size_t      memory_total = 0;
    uint32_t    n_cu         = 0;

    const ggml_hrx_arch * arch = nullptr;
    const ggml_hrx_tune * tune = nullptr;

    // The HRX device, its queues and buffer_stream exist only after ggml_hrx_device_open. Registration only probes the
    // device: a process that holds HRX queues keeps the GPU busy at full clock while another process also holds them
    // (the llama-server router and its model instances), so a process that never uses the device must not hold them.
    std::string        uri;
    hrx_runtime_t      runtime = nullptr; // Borrowed from the registration.
    hrx_device_group_t group   = nullptr;
    std::once_flag     open_once;
    bool               open_ok = false;

    hrx_device_t device         = nullptr;
    hrx_queue_t  transfer_queue = nullptr;
    hrx_queue_t  stream_queue   = nullptr;

    // Locks buffer fills, copies and uploads that run outside a backend stream.
    std::mutex   buffer_mutex;
    hrx_stream_t buffer_stream  = nullptr;
    // True until the host waits for buffer_stream. A flush is not enough: transfer_queue reads do not wait for buffer_stream.
    bool         upload_pending = false;

    ggml_backend_buffer_type buft = {};

    std::mutex                                              kernel_mutex;
    ggml_hrx_loom_jit *                                     jit = nullptr;
    std::map<std::string, std::unique_ptr<ggml_hrx_kernel>> kernels;
};

struct ggml_backend_hrx_context {
    ggml_hrx_device_context * device      = nullptr;
    hrx_stream_t              stream      = nullptr;
    std::string               name;
    uint64_t                  upload_wait = 0; // Last buffer_stream timeline value that this stream waits on.

    // Mapped host memory for get_tensor_async. The stream copies into it. synchronize copies it to the caller memory.
    struct readback_copy {
        void * dst;
        size_t offset;
        size_t size;
    };
    hrx_buffer_t               readback        = nullptr;
    const uint8_t *            readback_host   = nullptr;
    size_t                     readback_size   = 0;
    size_t                     readback_used   = 0;
    bool                       readback_failed = false;
    std::vector<readback_copy> readback_copies;

    // Device memory for the intermediate values of one op (ggml_hrx_scratch).
    hrx_buffer_t scratch      = nullptr;
    size_t       scratch_size = 0;
    // Device memory for copies of op inputs that the op reads as tensors (ggml_hrx_stage).
    ggml_backend_buffer_t stage = nullptr;
    // The matmul input whose f16 or bf16 copy (matmul/x_f16.loom) is at the start of scratch, and the row stride of the copy.
    // nullptr when scratch has other content. The matmuls with the same input share the copy. A norm kernel can write
    // the copy of its result (ggml_hrx_mul_mat_x16_claim).
    // x16_q8: the copy is the 8-bit codes of ggml_mul_mat_x_q8 (matmul/mul_mat_vec_q8x.loom) instead.
    const ggml_tensor * x16_src    = nullptr;
    int64_t             x16_stride = 0;
    bool                x16_bf16   = false;
    bool                x16_q8     = false;
    // The copy starts at this byte of scratch (the result copy of the GEGLU tile kernel is after its input copy).
    size_t              x16_offset = 0;
    // The entry list of ggml_mul_mat_id_list (matmul/mul_mat_id_wmma.loom) for the ids in the memory id_list_begin ..
    // id_list_end, with the parameters id_list_key. The MUL_MAT_ID nodes of a layer (gate, up, down) have the same
    // ids and share the list. id_list_begin is nullptr when there is none.
    hrx_buffer_t id_list        = nullptr;
    size_t       id_list_size   = 0;
    const char * id_list_begin  = nullptr;
    const char * id_list_end    = nullptr;
    int64_t      id_list_key[8] = {};
};

// Logs a failed status and returns false. It frees the status.
bool ggml_hrx_check(hrx_status_t status, const char * expr, const char * file, int line);
#define GGML_HRX_CHECK(expr) ggml_hrx_check((expr), #expr, __FILE__, __LINE__)

// Compiles each kernel one time for each device. Returns nullptr on failure.
ggml_hrx_kernel * ggml_hrx_get_kernel(ggml_hrx_device_context * dev, const ggml_hrx_kernel_desc & desc);

// workload: the root kernel.def arguments. They set the launch config.
// scalars: the launch() index arguments, in order. Each value must be >= 0.
// buffers: the launch() buffer arguments, in order. Each binds the data range of its tensor, with the view offset.
bool ggml_hrx_dispatch(ggml_backend_hrx_context *         ctx,
                       ggml_hrx_kernel *                  kernel,
                       const std::vector<int64_t> &       workload,
                       const std::vector<int64_t> &       scalars,
                       const std::vector<const ggml_tensor *> & buffers);

// ggml_hrx_dispatch with buffer ranges instead of tensors.
bool ggml_hrx_dispatch_refs(ggml_backend_hrx_context *            ctx,
                            ggml_hrx_kernel *                     kernel,
                            const std::vector<int64_t> &          workload,
                            const std::vector<int64_t> &          scalars,
                            const std::vector<hrx_buffer_ref_t> & refs);

// The buffer range of a tensor in an HRX buffer, with the view offset. Returns false if the tensor is not in one.
bool ggml_hrx_tensor_ref(const ggml_tensor * t, hrx_buffer_ref_t * ref);

// Device memory for the intermediate values of one op, at least size bytes. Each backend context has one scratch
// buffer: the stream runs the dispatches in order, so an op can reuse it after the ops before it. Growing the buffer
// waits for the stream. Returns nullptr on failure.
hrx_buffer_t ggml_hrx_scratch(ggml_backend_hrx_context * ctx, size_t size);

// Puts the data of each tensor (type, shape and strides are set) one after the other in the stage buffer of the
// context. The content is lost at the next call.
bool ggml_hrx_stage(ggml_backend_hrx_context * ctx, const std::vector<ggml_tensor *> & tensors);

// Host access in the middle of a graph, for ops without a kernel. ggml_hrx_read_tensor queues a copy of t to data;
// the data is there after ggml_hrx_read_wait, which waits for all work of the stream.
bool ggml_hrx_read_tensor(ggml_backend_hrx_context * ctx, const ggml_tensor * t, void * data);
bool ggml_hrx_read_wait(ggml_backend_hrx_context * ctx);
// Queues size bytes for t at a byte offset. The data is copied now.
bool ggml_hrx_write_tensor(ggml_backend_hrx_context * ctx, const ggml_tensor * t, size_t offset, const void * data, size_t size);

// Whether a and b share memory. A fused dispatch reads the sources of the nodes that it skips. The graph allocator
// can give their memory to the result, because they are dead when the last node of the group runs.
inline bool ggml_hrx_mem_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a->data == nullptr || b->data == nullptr || a->buffer != b->buffer) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// ggml_hrx_mem_overlap, but not if a and b are the same range: a kernel that reads a row before it writes it can
// run in place.
inline bool ggml_hrx_mem_overlap_part(const ggml_tensor * a, const ggml_tensor * b) {
    return ggml_hrx_mem_overlap(a, b) && !(a->data == b->data && ggml_nbytes(a) == ggml_nbytes(b));
}

inline bool ggml_hrx_elem_strides(const ggml_tensor * t, int64_t s[GGML_MAX_DIMS]) {
    const size_t ts = ggml_type_size(t->type);
    if (ggml_blck_size(t->type) != 1) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t->nb[i] % ts != 0) {
            return false;
        }
        s[i] = (int64_t) (t->nb[i] / ts);
    }
    return true;
}

// Config of the kernels that use @ggml.elementwise.wg_size.
inline std::pair<std::string, std::string> ggml_hrx_elementwise_wg_config(const ggml_hrx_device_context * dev) {
    return { "ggml.elementwise.wg_size", std::to_string(dev->tune->elementwise_wg_size) };
}

// Workgroups of a grid-stride kernel that moves n f32 values, 4 for each lane in one pass.
// Returns 0 if the tune disables the grid-stride kernels.
inline int64_t ggml_hrx_stream_groups(const ggml_hrx_device_context * dev, int64_t n) {
    const int64_t per_group = 4 * dev->tune->elementwise_wg_size;
    const int64_t limit     = dev->tune->stream_wg_per_cu * dev->n_cu;
    return limit > 0 ? std::min((n + per_group - 1) / per_group, limit) : 0;
}
