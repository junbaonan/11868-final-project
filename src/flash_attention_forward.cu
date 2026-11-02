// Standalone FP32 SIMT FlashAttention forward. No dropout or backward yet.
// This is a project implementation, not the official Tensor Core kernel.
#include <cuda_runtime.h>
#include <math_constants.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

constexpr int kWarpSize = 32;
constexpr int kQueryRows = 4;
constexpr int kKeyRows = 32;
constexpr int kThreads = kQueryRows * kWarpSize;
constexpr unsigned kFullWarp = 0xffffffffu;

__device__ __forceinline__ float warp_max(float value) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(kFullWarp, value, delta));
    }
    return value;
}

__device__ __forceinline__ float warp_sum(float value) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        value += __shfl_xor_sync(kFullWarp, value, delta);
    }
    return value;
}

template <int HeadCapacity, bool Causal>
__global__ void forward_kernel(
    const float* Q, const float* K, const float* V, float* O, float* LSE,
    int N, int D, int query_tiles
) {
    // Padding keeps the transposed stores from sharing one bank.
    __shared__ float keys[HeadCapacity * (kKeyRows + 1)];
    __shared__ float values[kKeyRows * HeadCapacity];

    constexpr int kFeaturesPerLane = HeadCapacity / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    const size_t head = blockIdx.x / query_tiles;
    const int query_start = (blockIdx.x % query_tiles) * kQueryRows;
    const int query = query_start + warp;
    const bool valid_query = query < N;
    const size_t head_offset = head * static_cast<size_t>(N) * D;
    const float scale = 1.0f / sqrtf(static_cast<float>(D));

    float q[kFeaturesPerLane];
    float output[kFeaturesPerLane];
    #pragma unroll
    for (int part = 0; part < kFeaturesPerLane; ++part) {
        const int feature = part * kWarpSize + lane;
        q[part] = (valid_query && feature < D)
            ? Q[head_offset + static_cast<size_t>(query) * D + feature]
            : 0.0f;
        output[part] = 0.0f;
    }

    float row_max = -CUDART_INF_F;
    float row_sum = 0.0f;
    int key_tiles = N / kKeyRows + (N % kKeyRows != 0);
    if (Causal) {
        const int last_query = min(query_start + kQueryRows - 1, N - 1);
        key_tiles = last_query / kKeyRows + 1;
    }

    for (int tile = 0; tile < key_tiles; ++tile) {
        const int key_start = tile * kKeyRows;

        // All warps help load the next tile, including padded query rows.
        for (int index = threadIdx.x; index < kKeyRows * HeadCapacity;
             index += kThreads) {
            const int local_key = index / HeadCapacity;
            const int feature = index % HeadCapacity;
            const int global_key = key_start + local_key;
            float key_value = 0.0f;
            float value = 0.0f;
            if (global_key < N && feature < D) {
                const size_t offset = head_offset
                    + static_cast<size_t>(global_key) * D + feature;
                key_value = K[offset];
                value = V[offset];
            }
            keys[feature * (kKeyRows + 1) + local_key] = key_value;
            values[index] = value;
        }
        __syncthreads();

        // Each lane owns one score in this query's 32-key row.
        float score = 0.0f;
        #pragma unroll
        for (int feature = 0; feature < HeadCapacity; ++feature) {
            const float query_value = __shfl_sync(
                kFullWarp, q[feature / kWarpSize], feature % kWarpSize);
            score = fmaf(query_value,
                         keys[feature * (kKeyRows + 1) + lane], score);
        }
        score *= scale;
        const int key = key_start + lane;
        const bool valid_score = valid_query && key < N
            && (!Causal || key <= query);
        if (!valid_score) {
            score = -CUDART_INF_F;
        }

        const float tile_max = warp_max(score);
        // This branch is uniform within each warp.
        if (tile_max != -CUDART_INF_F) {
            const float new_max = fmaxf(row_max, tile_max);
            const float alpha = expf(row_max - new_max);
            const float beta = expf(tile_max - new_max);
            const float weight = expf(score - tile_max);
            const float tile_sum = warp_sum(weight);

            // P times V. Each lane keeps its output features in registers.
            #pragma unroll
            for (int part = 0; part < kFeaturesPerLane; ++part) {
                const int feature = part * kWarpSize + lane;
                float contribution = 0.0f;
                #pragma unroll
                for (int local_key = 0; local_key < kKeyRows; ++local_key) {
                    const float p = __shfl_sync(kFullWarp, weight, local_key);
                    contribution = fmaf(
                        p, values[local_key * HeadCapacity + feature], contribution);
                }
                output[part] = fmaf(alpha, output[part], beta * contribution);
            }
            row_sum = fmaf(alpha, row_sum, beta * tile_sum);
            row_max = new_max;
        }

        // Nobody can overwrite a tile while another warp still reads it.
        __syncthreads();
    }

    if (valid_query) {
        #pragma unroll
        for (int part = 0; part < kFeaturesPerLane; ++part) {
            const int feature = part * kWarpSize + lane;
            if (feature < D) {
                O[head_offset + static_cast<size_t>(query) * D + feature]
                    = output[part] / row_sum;
            }
        }
        if (LSE != nullptr && lane == 0) {
            LSE[head * static_cast<size_t>(N) + query]
                = row_max + logf(row_sum);
        }
    }
}

struct Shape {
    size_t elements;
    size_t tensor_bytes;
    size_t lse_bytes;
    int query_tiles;
    unsigned blocks;
};

bool multiply_size(size_t a, size_t b, size_t* result) {
    if (b != 0 && a > std::numeric_limits<size_t>::max() / b) {
        return false;
    }
    *result = a * b;
    return true;
}

bool valid_span(const float* pointer, size_t bytes) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
    return pointer != nullptr && address % alignof(float) == 0
        && address <= std::numeric_limits<uintptr_t>::max() - bytes;
}

bool spans_overlap(const float* a, size_t a_bytes, const float* b, size_t b_bytes) {
    const uintptr_t a_start = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b_start = reinterpret_cast<uintptr_t>(b);
    return a_start < b_start + b_bytes && b_start < a_start + a_bytes;
}

cudaError_t validate(
    const float* Q, const float* K, const float* V, float* O, float* LSE,
    int B, int H, int N, int D, int causal, Shape* shape
) {
    if (B <= 0 || H <= 0 || N <= 0 || D <= 0 || D > 128
        || (causal != 0 && causal != 1)) {
        return cudaErrorInvalidValue;
    }
    size_t heads = 0;
    size_t rows = 0;
    size_t blocks = 0;
    shape->query_tiles = N / kQueryRows + (N % kQueryRows != 0);
    if (!multiply_size(static_cast<size_t>(B), static_cast<size_t>(H), &heads)
        || !multiply_size(heads, static_cast<size_t>(N), &rows)
        || !multiply_size(rows, static_cast<size_t>(D), &shape->elements)
        || !multiply_size(shape->elements, sizeof(float), &shape->tensor_bytes)
        || !multiply_size(rows, sizeof(float), &shape->lse_bytes)
        || !multiply_size(heads, static_cast<size_t>(shape->query_tiles), &blocks)
        || blocks > static_cast<size_t>(INT_MAX)) {
        return cudaErrorInvalidValue;
    }
    shape->blocks = static_cast<unsigned>(blocks);
    const size_t bytes = shape->tensor_bytes;
    if (!valid_span(Q, bytes) || !valid_span(K, bytes)
        || !valid_span(V, bytes) || !valid_span(O, bytes)
        || (LSE != nullptr && !valid_span(LSE, shape->lse_bytes))) {
        return cudaErrorInvalidValue;
    }
    // Outputs must not overwrite inputs or one another.
    if (spans_overlap(O, bytes, Q, bytes)
        || spans_overlap(O, bytes, K, bytes)
        || spans_overlap(O, bytes, V, bytes)) {
        return cudaErrorInvalidValue;
    }
    if (LSE != nullptr
        && (spans_overlap(LSE, shape->lse_bytes, Q, bytes)
            || spans_overlap(LSE, shape->lse_bytes, K, bytes)
            || spans_overlap(LSE, shape->lse_bytes, V, bytes)
            || spans_overlap(LSE, shape->lse_bytes, O, bytes))) {
        return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

template <int HeadCapacity>
cudaError_t dispatch(
    const float* Q, const float* K, const float* V, float* O, float* LSE,
    int N, int D, bool causal, const Shape& shape, cudaStream_t stream
) {
    if (causal) {
        forward_kernel<HeadCapacity, true><<<shape.blocks, kThreads, 0, stream>>>(
            Q, K, V, O, LSE, N, D, shape.query_tiles);
    } else {
        forward_kernel<HeadCapacity, false><<<shape.blocks, kThreads, 0, stream>>>(
            Q, K, V, O, LSE, N, D, shape.query_tiles);
    }
    return cudaGetLastError();
}

struct DeviceAllocation {
    float* pointer = nullptr;

    DeviceAllocation() = default;
    DeviceAllocation(const DeviceAllocation&) = delete;
    DeviceAllocation& operator=(const DeviceAllocation&) = delete;

    ~DeviceAllocation() {
        if (pointer != nullptr) {
            cudaFree(pointer);
        }
    }

    cudaError_t release(cudaError_t status) {
        const cudaError_t free_status = cudaFree(pointer);
        pointer = nullptr;
        return status == cudaSuccess ? free_status : status;
    }
};

}  // namespace

extern "C" int fa_abi_version() {
    return 1;
}

extern "C" const char* fa_error_string(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}

// GPU pointers are contiguous FP32 [B,H,N,D]; optional LSE is [B,H,N].
// Inputs must be finite with finite dot products. Output buffers cannot alias inputs.
// This call is asynchronous. Keep the buffers alive until the stream completes.
extern "C" int fa_forward_device(
    const float* Q, const float* K, const float* V, float* O, float* LSE,
    int B, int H, int N, int D, int causal, cudaStream_t stream
) {
    Shape shape{};
    const cudaError_t status = validate(Q, K, V, O, LSE, B, H, N, D, causal, &shape);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    if (D <= 32) {
        return static_cast<int>(dispatch<32>(Q, K, V, O, LSE, N, D, causal != 0, shape, stream));
    }
    if (D <= 64) {
        return static_cast<int>(dispatch<64>(Q, K, V, O, LSE, N, D, causal != 0, shape, stream));
    }
    return static_cast<int>(dispatch<128>(Q, K, V, O, LSE, N, D, causal != 0, shape, stream));
}

// CPU pointers use the same layout. This path includes allocation and both copies.
extern "C" int fa_forward_host(
    const float* Q, const float* K, const float* V, float* O, float* LSE,
    int B, int H, int N, int D, int causal
) {
    Shape shape{};
    cudaError_t status = validate(Q, K, V, O, LSE, B, H, N, D, causal, &shape);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }

    size_t allocation_bytes = 0;
    if (!multiply_size(shape.tensor_bytes, 4, &allocation_bytes)
        || (LSE != nullptr
            && allocation_bytes > std::numeric_limits<size_t>::max() - shape.lse_bytes)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (LSE != nullptr) {
        allocation_bytes += shape.lse_bytes;
    }

    DeviceAllocation allocation;
    status = cudaMalloc(reinterpret_cast<void**>(&allocation.pointer), allocation_bytes);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    float* device_q = allocation.pointer;
    float* device_k = device_q + shape.elements;
    float* device_v = device_k + shape.elements;
    float* device_o = device_v + shape.elements;
    float* device_lse = LSE != nullptr ? device_o + shape.elements : nullptr;

    status = cudaMemcpy(device_q, Q, shape.tensor_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) {
        status = cudaMemcpy(device_k, K, shape.tensor_bytes, cudaMemcpyHostToDevice);
    }
    if (status == cudaSuccess) {
        status = cudaMemcpy(device_v, V, shape.tensor_bytes, cudaMemcpyHostToDevice);
    }
    if (status == cudaSuccess) {
        status = static_cast<cudaError_t>(fa_forward_device(
            device_q, device_k, device_v, device_o, device_lse,
            B, H, N, D, causal, nullptr));
    }
    if (status == cudaSuccess) {
        status = cudaStreamSynchronize(nullptr);
    }
    if (status == cudaSuccess) {
        status = cudaMemcpy(O, device_o, shape.tensor_bytes, cudaMemcpyDeviceToHost);
    }
    if (status == cudaSuccess && LSE != nullptr) {
        status = cudaMemcpy(LSE, device_lse, shape.lse_bytes, cudaMemcpyDeviceToHost);
    }
    return static_cast<int>(allocation.release(status));
}
