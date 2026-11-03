// Reuse the course kernels with GPU buffers that live across calls.
// Only ar_create/ar_destroy allocate, copy, or synchronize.
#include <cfloat>
#include <new>
#include <vector>

#include "combine.cu"
#include "softmax_kernel.cu"
#include "flash_attention_forward.cu"

namespace attention_resident {

constexpr uint64_t kPlanTag = UINT64_C(0x4154544e52455331);
constexpr int kLayouts = 6;
enum LayoutId { kQkv, kKeyTranspose, kScore, kRow, kMask, kScalar };

struct Layout {
    int shape[3];
    int strides[3];
};

struct Plan {
    uint64_t tag = kPlanTag;
    const float* q = nullptr;
    const float* k = nullptr;
    const float* v = nullptr;
    float* out = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    float* score = nullptr;
    float* row_max = nullptr;
    float* row_sum = nullptr;
    float* mask = nullptr;
    float* scale = nullptr;
    Layout* layout = nullptr;
    int b = 0, h = 0, n = 0, d = 0, heads = 0;
    int score_elements = 0, rows = 0, device = 0;
    bool causal = false;
};

cudaError_t release(Plan* plan, cudaError_t status) {
    if (plan->workspace != nullptr) {
        const cudaError_t cleanup = cudaFree(plan->workspace);
        if (status == cudaSuccess) status = cleanup;
        plan->workspace = nullptr;
    }
    plan->tag = 0;
    delete plan;
    return status;
}

cudaError_t check_buffers(const float* q, const float* k, const float* v,
                          float* out, size_t bytes, int device) {
    if (!valid_span(q, bytes) || !valid_span(k, bytes)
        || !valid_span(v, bytes) || !valid_span(out, bytes)
        || spans_overlap(out, bytes, q, bytes)
        || spans_overlap(out, bytes, k, bytes)
        || spans_overlap(out, bytes, v, bytes)) {
        return cudaErrorInvalidValue;
    }
    for (const float* pointer : {q, k, v, static_cast<const float*>(out)}) {
        cudaPointerAttributes attributes{};
        const cudaError_t status = cudaPointerGetAttributes(&attributes, pointer);
        if (status != cudaSuccess) return status;
        if (attributes.type != cudaMemoryTypeDevice || attributes.device != device) {
            return cudaErrorInvalidDevicePointer;
        }
    }
    return cudaSuccess;
}

cudaError_t prepare(Plan* p) {
    const int nd = p->n * p->d;
    const int nn = p->n * p->n;
    const Layout host_layout[kLayouts] = {
        {{p->heads, p->n, p->d}, {nd, p->d, 1}},
        {{p->heads, p->d, p->n}, {nd, 1, p->d}},
        {{p->heads, p->n, p->n}, {nn, p->n, 1}},
        {{p->heads, p->n, 1}, {p->n, 1, 1}},
        {{1, p->n, p->n}, {nn, p->n, 1}},
        {{1, 1, 1}, {1, 1, 1}},
    };
    const size_t mask_elements = p->causal ? static_cast<size_t>(nn) : 0;
    const size_t float_elements = static_cast<size_t>(p->score_elements)
        + 2 * static_cast<size_t>(p->rows) + mask_elements + 1;
    p->workspace_bytes = float_elements * sizeof(float) + sizeof(host_layout);
    cudaError_t status = cudaMalloc(&p->workspace, p->workspace_bytes);
    if (status != cudaSuccess) return status;
    p->score = static_cast<float*>(p->workspace);
    p->row_max = p->score + p->score_elements;
    p->row_sum = p->row_max + p->rows;
    p->mask = p->row_sum + p->rows;
    p->scale = p->mask + mask_elements;
    p->layout = reinterpret_cast<Layout*>(p->scale + 1);

    status = cudaMemcpy(p->layout, host_layout, sizeof(host_layout), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) return status;
    // Match the old FP32 divide: round sqrt(D), then take its reciprocal.
    const float scale = 1.0f / static_cast<float>(std::sqrt(static_cast<double>(p->d)));
    status = cudaMemcpy(p->scale, &scale, sizeof(scale), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) return status;
    if (p->causal) {
        std::vector<float> mask(mask_elements, 0.0f);
        for (int row = 0; row < p->n; ++row) {
            for (int col = row + 1; col < p->n; ++col) {
                mask[static_cast<size_t>(row) * p->n + col] = -FLT_MAX;
            }
        }
        status = cudaMemcpy(p->mask, mask.data(), mask_elements * sizeof(float),
                            cudaMemcpyHostToDevice);
    }
    return status;
}

unsigned blocks_for(int elements) {
    return static_cast<unsigned>((static_cast<size_t>(elements) + BASE_THREAD_NUM - 1)
                                 / BASE_THREAD_NUM);
}

cudaError_t map_in_place(Plan* p, float* data, LayoutId id, int count,
                         int function, cudaStream_t stream) {
    Layout* meta = p->layout + id;
    mapKernel<<<blocks_for(count), BASE_THREAD_NUM, 0, stream>>>(
        data, meta->shape, meta->strides, count,
        data, meta->shape, meta->strides, 3, function);
    return cudaGetLastError();
}

cudaError_t zip_score(Plan* p, float* other, LayoutId other_id,
                      int function, cudaStream_t stream) {
    Layout* score = p->layout + kScore;
    Layout* rhs = p->layout + other_id;
    zipKernel<<<blocks_for(p->score_elements), BASE_THREAD_NUM, 0, stream>>>(
        p->score, score->shape, score->strides, p->score_elements, 3,
        p->score, score->shape, score->strides, 3,
        other, rhs->shape, rhs->strides, 3, function);
    return cudaGetLastError();
}

cudaError_t reduce_rows(Plan* p, float* out, int function, float initial,
                        cudaStream_t stream) {
    Layout* score = p->layout + kScore;
    Layout* row = p->layout + kRow;
    reduceKernel<<<blocks_for(p->rows), BASE_THREAD_NUM, 0, stream>>>(
        out, row->shape, row->strides, p->rows,
        p->score, score->shape, score->strides, 2, initial, 3, function);
    return cudaGetLastError();
}

cudaError_t matmul(Plan* p, bool output, cudaStream_t stream) {
    Layout* qkv = p->layout + kQkv;
    Layout* kt = p->layout + kKeyTranspose;
    Layout* score = p->layout + kScore;
    Layout* result = output ? qkv : score;
    Layout* left = output ? score : qkv;
    Layout* right = output ? qkv : kt;
    const int columns = output ? p->d : p->n;
    const dim3 grid((p->n + TILE - 1) / TILE,
                    (columns + TILE - 1) / TILE, p->heads);
    MatrixMultiplyKernel<<<grid, dim3(TILE, TILE), 0, stream>>>(
        output ? p->out : p->score, result->shape, result->strides,
        output ? p->score : const_cast<float*>(p->q), left->shape, left->strides,
        const_cast<float*>(output ? p->v : p->k), right->shape, right->strides);
    return cudaGetLastError();
}

cudaError_t fused_softmax(Plan* p, cudaStream_t stream) {
    using namespace lightseq::cuda;
    dim3 grid(1, p->b, p->h);
    // Keep the HW4 dispatch. The causal mask was already added to the scores.
    if (p->n <= 32) {
        ker_attn_softmax_lt32<float, 32, 1><<<grid, 32, 0, stream>>>(
            p->score, nullptr, p->n, p->n, false);
    } else if (p->n <= 64) {
        ker_attn_softmax_lt32<float, 32, 2><<<grid, 32, 0, stream>>>(
            p->score, nullptr, p->n, p->n, false);
    } else if (p->n <= 128) {
        grid.x = 16;
        ker_attn_softmax<float, 64, 2><<<grid, 64, 0, stream>>>(
            p->score, nullptr, p->n, p->n, false);
    } else if (p->n <= 256) {
        grid.x = 32;
        ker_attn_softmax<float, 128, 2><<<grid, 128, 0, stream>>>(
            p->score, nullptr, p->n, p->n, false);
    } else if (p->n <= 512) {
        grid.x = 64;
        ker_attn_softmax<float, 256, 2><<<grid, 256, 0, stream>>>(
            p->score, nullptr, p->n, p->n, false);
    } else {
        grid.x = 128;
        ker_attn_softmax<float, 512, 2><<<grid, 512, 0, stream>>>(
            p->score, nullptr, p->n, p->n, false);
    }
    return cudaGetLastError();
}

cudaError_t ordinary_forward(Plan* p, bool fused, cudaStream_t stream) {
    cudaError_t status = matmul(p, false, stream);
    if (status != cudaSuccess) return status;
    status = zip_score(p, p->scale, kScalar, MUL_FUNC, stream);
    if (status != cudaSuccess) return status;
    if (p->causal) {
        status = zip_score(p, p->mask, kMask, ADD_FUNC, stream);
        if (status != cudaSuccess) return status;
    }
    if (fused) {
        status = fused_softmax(p, stream);
        if (status != cudaSuccess) return status;
    } else {
        // Reuse buffers, but keep each original softmax operation separate.
        status = reduce_rows(p, p->row_max, MAX_FUNC, -1e9f, stream);
        if (status != cudaSuccess) return status;
        status = map_in_place(p, p->row_max, kRow, p->rows, NEG_FUNC, stream);
        if (status != cudaSuccess) return status;
        status = zip_score(p, p->row_max, kRow, ADD_FUNC, stream);
        if (status != cudaSuccess) return status;
        status = map_in_place(p, p->score, kScore, p->score_elements, EXP_FUNC, stream);
        if (status != cudaSuccess) return status;
        status = reduce_rows(p, p->row_sum, ADD_FUNC, 0.0f, stream);
        if (status != cudaSuccess) return status;
        status = map_in_place(p, p->row_sum, kRow, p->rows, INV_FUNC, stream);
        if (status != cudaSuccess) return status;
        status = zip_score(p, p->row_sum, kRow, MUL_FUNC, stream);
        if (status != cudaSuccess) return status;
    }
    return matmul(p, true, stream);
}

}  // namespace attention_resident

extern "C" int ar_abi_version() { return 1; }

extern "C" const char* ar_error_string(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}

// Borrow contiguous GPU [B,H,N,D] buffers. Keep them alive until ar_destroy.
extern "C" int ar_create(void** handle, const float* q, const float* k,
                          const float* v, float* out,
                          int b, int h, int n, int d, int causal) {
    using namespace attention_resident;
    if (handle == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    *handle = nullptr;
    if (b <= 0 || h <= 0 || n <= 0 || n > 1024 || d <= 0 || d > 128
        || (causal != 0 && causal != 1)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t heads = static_cast<size_t>(b) * h;
    if (heads > 65535) return static_cast<int>(cudaErrorInvalidValue);
    const size_t rows = heads * n;
    const size_t elements = rows * d;
    const size_t scores = rows * n;
    if (elements > INT_MAX || scores > INT_MAX) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int device = 0;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return static_cast<int>(status);
    status = check_buffers(q, k, v, out, elements * sizeof(float), device);
    if (status != cudaSuccess) return static_cast<int>(status);
    Plan* p = new (std::nothrow) Plan;
    if (p == nullptr) return static_cast<int>(cudaErrorMemoryAllocation);
    p->q = q; p->k = k; p->v = v; p->out = out;
    p->b = b; p->h = h; p->n = n; p->d = d;
    p->heads = static_cast<int>(heads);
    p->rows = static_cast<int>(rows);
    p->score_elements = static_cast<int>(scores);
    p->causal = causal != 0;
    p->device = device;
    try {
        status = prepare(p);
    } catch (const std::bad_alloc&) {
        status = cudaErrorMemoryAllocation;
    } catch (...) {
        status = cudaErrorUnknown;
    }
    if (status != cudaSuccess) return static_cast<int>(release(p, status));
    *handle = p;
    return static_cast<int>(cudaSuccess);
}

// Asynchronous; a plan cannot be used by concurrent streams or host threads.
extern "C" int ar_forward(void* handle, int method, cudaStream_t stream) {
    using namespace attention_resident;
    Plan* p = static_cast<Plan*>(handle);
    if (p == nullptr || p->tag != kPlanTag || method < 0 || method > 2) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int device = 0;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return static_cast<int>(status);
    if (device != p->device) return static_cast<int>(cudaErrorInvalidDevice);
    if (method == 2) {
        return fa_forward_device(p->q, p->k, p->v, p->out, nullptr,
                                 p->b, p->h, p->n, p->d, p->causal ? 1 : 0, stream);
    }
    return static_cast<int>(ordinary_forward(p, method == 1, stream));
}

// This reports the shared plan allocation, not any method's peak memory.
extern "C" size_t ar_workspace_bytes(void* handle) {
    auto* p = static_cast<attention_resident::Plan*>(handle);
    return p != nullptr && p->tag == attention_resident::kPlanTag ? p->workspace_bytes : 0;
}

extern "C" int ar_destroy(void* handle) {
    using namespace attention_resident;
    if (handle == nullptr) return static_cast<int>(cudaSuccess);
    Plan* p = static_cast<Plan*>(handle);
    if (p->tag != kPlanTag) return static_cast<int>(cudaErrorInvalidValue);
    int device = 0;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return static_cast<int>(status);
    if (device != p->device) return static_cast<int>(cudaErrorInvalidDevice);
    status = cudaDeviceSynchronize();
    return static_cast<int>(release(p, status));
}
