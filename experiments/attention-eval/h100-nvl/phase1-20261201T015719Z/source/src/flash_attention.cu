#include <cuda_runtime.h>
#include <math.h>

template <int block_row, int block_col>
__global__ void flash_attention_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float* m,
    float* l,
    int T,
    int d,
    bool causal
) 
{
    int head = blockIdx.x;
    int row = threadIdx.x;
    int offset = head * T * d;
    int stat_offset = head * T;
    float scale = 1 / sqrtf(d);

    extern __shared__ float shared[];
    float* Qi = shared;
    float* Kj = Qi + block_row * d; // Q needs block_row * d storage position, K storage start from the next position
    float* Vj = Kj + block_col * d;
    float* S = Vj + block_col * d;

    for (int i = row; i < T; i += blockDim.x) {
        m[stat_offset + i] = -INFINITY;
        l[stat_offset + i] = 0.0;
        for (int c = 0; c < d; c++)
        {
            O[offset + i * d + c] = 0.0;
        }
    }
    __syncthreads();

    for (int k_start = 0; k_start < T; k_start += block_col)
    {
        for (int p = row; p < block_col * d; p += blockDim.x) 
        {
            int key_row = k_start + p / d;
            int c = p % d;
            if (key_row < T)
            {
                Kj[p] = K[offset + key_row * d + c];
                Vj[p] = V[offset + key_row * d + c];
            }
            else
            {
                Kj[p] = 0;
                Vj[p] = 0;
            }
        }
        __syncthreads();

        for (int q_start = 0; q_start < T; q_start += block_row) {
            int query_row = q_start + row;

            for (int c = 0; c < d; ++c)
            {
                if (query_row < T)
                {
                    Qi[row * d + c] = Q[offset + query_row * d + c];
                }
                else
                {
                    Qi[row * d + c] = 0;
                }
            }
            __syncthreads();

            float block_max = -INFINITY;
            for (int j = 0; j < block_col; j++)
            {
                int key_row = k_start + j;
                float score = -INFINITY;
                if (query_row < T && key_row < T)
                {
                    if (!causal || key_row <= query_row)
                    {
                        score = 0;
                        for (int c = 0; c < d; ++c)
                        {
                            score += Qi[row * d + c] * Kj[j * d + c]; // Q i row * K.T j col == Q i row * K j row
                        }
                        score *= scale;
                    }
                }
                S[row * block_col + j] = score;
                block_max = fmaxf(block_max, score);
            }

            float block_sum = 0;
            for (int j = 0; j < block_col; j++)
            {
                int pos = row * block_col + j;
                if (S[pos] == -INFINITY)
                {
                    S[pos] = 0.0;
                } else
                {
                    S[pos] = expf(S[pos] - block_max); // exp(s_ij - m_block)
                }
                block_sum += S[pos];
            }
            if (query_row < T && block_sum > 0)
            {
                int stat_pos = stat_offset + query_row;
                float prev_max = m[stat_pos];
                float prev_sum = l[stat_pos];
                float merged_max = fmaxf(prev_max, block_max); // m
                float prev_rescale = expf(prev_max - merged_max); // exp(m_prev - m)
                float block_rescale = expf(block_max - merged_max); // exp(m_block - m)
                float prev_exp_sum = prev_rescale * prev_sum; // previous part exp sum after rescale
                float block_exp_sum = block_rescale * block_sum; // current block exp sum after rescale
                float merged_sum = prev_exp_sum + block_exp_sum; // after rescale, the merged denominator
                float prev_probability_mass = prev_exp_sum / merged_sum; // previous key's probability mass, since new key is here and the total prob need to be 1
                for (int c = 0; c < d; c++)
                {
                    int out_pos = offset + query_row * d + c;
                    float merged_out = prev_probability_mass * O[out_pos];
                    for (int j = 0; j < block_col; j++)
                    {
                        float block_probability = block_rescale * S[row * block_col + j] / merged_sum;
                        merged_out += block_probability * Vj[j * d + c];
                    }
                    O[out_pos] = merged_out;
                }
                m[stat_pos] = merged_max;
                l[stat_pos] = merged_sum;
            }
            __syncthreads();
        }
    }
}

template <int block_row, int block_col>
__global__ void flash_attention_forward_query_parallel(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float* m,
    float* l,
    int T,
    int d,
    bool causal
)
{
    int head = blockIdx.x;
    int row = threadIdx.x;
    int q_start = blockIdx.y * block_row; // this block only for one query block
    int query_row = q_start + row;
    int offset = head * T * d;
    int stat_offset = head * T;
    float scale = 1 / sqrtf(d);

    extern __shared__ float shared[];
    float* Qi = shared;
    float* Kj = Qi + block_row * d;
    float* Vj = Kj + block_col * d;
    float* S = Vj + block_col * d;

    for (int c = 0; c < d; c++)
    {
        if (query_row < T)
            Qi[row * d + c] = Q[offset + query_row * d + c];
        else
            Qi[row * d + c] = 0;
    }

    float prev_max = -INFINITY; // m so far
    float prev_sum = 0;         // l so far
    float out[64];              // O row so far
    for (int c = 0; c < d; c++)
        out[c] = 0;

    for (int k_start = 0; k_start < T; k_start += block_col)
    {
        for (int p = row; p < block_col * d; p += blockDim.x)
        {
            int key_row = k_start + p / d;
            int c = p % d;
            if (key_row < T)
            {
                Kj[p] = K[offset + key_row * d + c];
                Vj[p] = V[offset + key_row * d + c];
            }
            else
            {
                Kj[p] = 0;
                Vj[p] = 0;
            }
        }
        __syncthreads();

        float block_max = -INFINITY;
        for (int j = 0; j < block_col; j++)
        {
            int key_row = k_start + j;
            float score = -INFINITY;
            if (query_row < T && key_row < T)
            {
                if (!causal || key_row <= query_row)
                {
                    score = 0;
                    for (int c = 0; c < d; ++c)
                    {
                        score += Qi[row * d + c] * Kj[j * d + c];
                    }
                    score *= scale;
                }
            }
            S[row * block_col + j] = score;
            block_max = fmaxf(block_max, score);
        }

        float block_sum = 0;
        for (int j = 0; j < block_col; j++)
        {
            int pos = row * block_col + j;
            if (S[pos] == -INFINITY)
            {
                S[pos] = 0.0;
            } else
            {
                S[pos] = expf(S[pos] - block_max);
            }
            block_sum += S[pos];
        }
        if (query_row < T && block_sum > 0)
        {
            float merged_max = fmaxf(prev_max, block_max);
            float prev_rescale = expf(prev_max - merged_max);
            float block_rescale = expf(block_max - merged_max);
            float prev_exp_sum = prev_rescale * prev_sum;
            float block_exp_sum = block_rescale * block_sum;
            float merged_sum = prev_exp_sum + block_exp_sum;
            float prev_probability_mass = prev_exp_sum / merged_sum;
            for (int c = 0; c < d; c++)
            {
                float merged_out = prev_probability_mass * out[c];
                for (int j = 0; j < block_col; j++)
                {
                    float block_prob = block_rescale * S[row * block_col + j] / merged_sum;
                    merged_out += block_prob * Vj[j * d + c];
                }
                out[c] = merged_out;
            }
            prev_max = merged_max;
            prev_sum = merged_sum;
        }
        __syncthreads(); 
    }

    if (query_row < T)
    {
        for (int c = 0; c < d; c++)
        {
            O[offset + query_row * d + c] = out[c];
        }
        m[stat_offset + query_row] = prev_max;
        l[stat_offset + query_row] = prev_sum;
    }
}

extern "C" const char* flash_attention_error_string(int status)
{
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}

extern "C" int launch_flash_attention(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float* m,
    float* l,
    int batch_heads,
    int T,
    int d,
    bool causal,
    cudaStream_t stream
)
{
    if (batch_heads <= 0 || T <= 0 || d <= 0 || d > 64) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    size_t tensor_bytes = static_cast<size_t>(batch_heads) * T * d * sizeof(float); // [BH, T, d]
    size_t stat_bytes = static_cast<size_t>(batch_heads) * T * sizeof(float); // [BH, T]
    // will overflow if no converting to size_t
    float* gpu_Q = nullptr;
    float* gpu_K = nullptr;
    float* gpu_V = nullptr;
    float* gpu_O = nullptr;
    float* gpu_m = nullptr;
    float* gpu_l = nullptr;
    cudaError_t status = cudaSuccess;

    const int block_row = 32;
    const int block_col = 32;

    size_t shared_bytes = (
        block_row * d // Qi
        + block_col * d // Kj
        + block_col * d // Vj
        + block_row * block_col // S
    ) * sizeof(float);

#define FA_CUDA(call) do { status = (call); if (status != cudaSuccess) goto cleanup; } while (0)
    FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_Q), tensor_bytes));
    FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_K), tensor_bytes));
    FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_V), tensor_bytes));
    FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_O), tensor_bytes));
    FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_m), stat_bytes));
    FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_l), stat_bytes));

    FA_CUDA(cudaMemcpyAsync(gpu_Q, Q, tensor_bytes, cudaMemcpyHostToDevice, stream));
    FA_CUDA(cudaMemcpyAsync(gpu_K, K, tensor_bytes, cudaMemcpyHostToDevice, stream));
    FA_CUDA(cudaMemcpyAsync(gpu_V, V, tensor_bytes, cudaMemcpyHostToDevice, stream));

    flash_attention_forward<block_row, block_col>
        <<<batch_heads, block_row, shared_bytes, stream>>>(
            gpu_Q, gpu_K, gpu_V,
            gpu_O, gpu_m, gpu_l,
            T, d, causal
        );

    FA_CUDA(cudaGetLastError());
    FA_CUDA(cudaMemcpyAsync(O, gpu_O, tensor_bytes, cudaMemcpyDeviceToHost, stream));
    FA_CUDA(cudaMemcpyAsync(m, gpu_m, stat_bytes, cudaMemcpyDeviceToHost, stream));
    FA_CUDA(cudaMemcpyAsync(l, gpu_l, stat_bytes, cudaMemcpyDeviceToHost, stream));
    FA_CUDA(cudaStreamSynchronize(stream));

cleanup:
    if (status != cudaSuccess) cudaStreamSynchronize(stream);
    cudaFree(gpu_Q);
    cudaFree(gpu_K);
    cudaFree(gpu_V);
    cudaFree(gpu_O);
    cudaFree(gpu_m);
    cudaFree(gpu_l);
#undef FA_CUDA
    return static_cast<int>(status);
}

__global__ void flash_attention_backward_dq(
    int T,
    int d,
    const float* Q, 
    const float* K, 
    const float* V, 
    const float* O, 
    const float* m, 
    const float* l, 
    const float* dO,
    float * dQ,
    bool causal
)
{
    int head_idx = blockIdx.x;
    int query_row = blockIdx.y * blockDim.x + threadIdx.x;
    if (query_row >= T) return;
    int offset = head_idx * T * d;
    int stat_pos = head_idx * T + query_row;
    float scale = 1/sqrtf(d);

    const float* Qi = Q + offset + query_row * d;
    const float* Oi = O + offset + query_row * d;
    const float* dOi = dO + offset + query_row * d;
    float OidOi = 0;
    for (int c=0; c<d; c++)
        OidOi += dOi[c] * Oi[c];
    float dQi[64];
    for (int c=0; c<d; c++)
        dQi[c] = 0;

    int key_end;
    if(causal)
        key_end = query_row +1;
    else
        key_end = T;
    for (int key_row = 0; key_row < key_end; key_row++)
    {
        const float* Kj = K + offset + key_row * d;
        const float* Vj = V + offset + key_row * d;
        float score = 0;
        float dP = 0;
        for (int c = 0; c < d; c++)
        {
            score += Qi[c] * Kj[c];
            dP += dOi[c] * Vj[c];
        }
        score *= scale;
        float P = expf(score - m[stat_pos]) / l[stat_pos];
        float dS = P * (dP - OidOi);
        for (int c = 0; c < d; c++)
            dQi[c] += dS * Kj[c];
    }
    for (int c = 0; c < d; c++)
        dQ[offset + query_row * d + c] = dQi[c] * scale;
}

__global__ void flash_attention_backward_dkv(
    int T,
    int d,
    const float* Q, 
    const float* K, 
    const float* V, 
    const float* O, 
    const float* m, 
    const float* l, 
    const float* dO,
    float* dK,
    float* dV,
    bool causal
)
{
    int head_idx = blockIdx.x;
    int key_row = blockIdx.y * blockDim.x + threadIdx.x;
    if (key_row >= T) return;
    int offset = head_idx * T * d;
    int stat_offset = head_idx * T;
    float scale = 1 / sqrtf(d);

    const float* Kj = K + offset + key_row * d;
    const float* Vj = V + offset + key_row * d;
    float dKj[64];
    float dVj[64];
    for (int c = 0; c < d; c++)
    {
        dKj[c] = 0;
        dVj[c] = 0;
    }

    int query_begin = causal ? key_row : 0;
    for (int query_row = query_begin; query_row < T; query_row++)
    {
        const float* Qi = Q + offset + query_row * d;
        const float* Oi = O + offset + query_row * d;
        const float* dOi = dO + offset + query_row * d;
        int stat_pos = stat_offset + query_row;
        float score = 0;
        float dP = 0;
        float OidOi = 0;
        for (int c = 0; c < d; c++)
        {
            score += Qi[c] * Kj[c];
            dP += dOi[c] * Vj[c];
            OidOi += dOi[c] * Oi[c];
        }
        score *= scale;
        float P = expf(score - m[stat_pos]) / l[stat_pos];
        float dS = P * (dP - OidOi);
        for (int c = 0; c < d; c++)
        {
            dKj[c] += dS * Qi[c];
            dVj[c] += P * dOi[c];
        }
    }
    for (int c = 0; c < d; c++)
    {
        dK[offset + key_row * d + c] = dKj[c] * scale;
        dV[offset + key_row * d + c] = dVj[c];
    }
}

extern "C" int launch_flash_attention_backward(
    const float* Q,
    const float* K,
    const float* V,
    const float* O,
    const float* m,
    const float* l,
    const float* dO,
    float* dQ,
    float* dK,
    float* dV,
    int batch_heads,
    int T,
    int d,
    bool causal,
    cudaStream_t stream
)
{
    if (batch_heads <= 0 || T <= 0 || d <= 0 || d > 64)
        return static_cast<int>(cudaErrorInvalidValue);
    
    size_t tensor_bytes = static_cast<size_t>(batch_heads) * T * d * sizeof(float); // [BH, T, d]
    size_t stat_bytes = static_cast<size_t>(batch_heads) * T * sizeof(float); // [BH, T]

    float* gpu_Q = nullptr;
    float* gpu_K = nullptr;
    float* gpu_V = nullptr;
    float* gpu_O = nullptr;
    float* gpu_m = nullptr;
    float* gpu_l = nullptr;
    float* gpu_dO = nullptr;
    float* gpu_dQ = nullptr;
    float* gpu_dK = nullptr;
    float* gpu_dV = nullptr;
    cudaError_t status = cudaSuccess;

    const int threads = 128;
    dim3 grid(batch_heads, (T + threads - 1) / threads);

    #define FA_CUDA(call) do { status = (call); if (status != cudaSuccess) goto cleanup; } while (0)
        FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_Q), tensor_bytes));
        FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_K), tensor_bytes));
        FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_V), tensor_bytes));
        FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_O), tensor_bytes));
        FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_m), stat_bytes));
        FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_l), stat_bytes));
        FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_dO), tensor_bytes));
        FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_dQ), tensor_bytes));
        FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_dK), tensor_bytes));
        FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_dV), tensor_bytes));
    
        FA_CUDA(cudaMemcpyAsync(gpu_Q, Q, tensor_bytes, cudaMemcpyHostToDevice, stream));
        FA_CUDA(cudaMemcpyAsync(gpu_K, K, tensor_bytes, cudaMemcpyHostToDevice, stream));
        FA_CUDA(cudaMemcpyAsync(gpu_V, V, tensor_bytes, cudaMemcpyHostToDevice, stream));
        FA_CUDA(cudaMemcpyAsync(gpu_O, O, tensor_bytes, cudaMemcpyHostToDevice, stream));
        FA_CUDA(cudaMemcpyAsync(gpu_m, m, stat_bytes, cudaMemcpyHostToDevice, stream));
        FA_CUDA(cudaMemcpyAsync(gpu_l, l, stat_bytes, cudaMemcpyHostToDevice, stream));
        FA_CUDA(cudaMemcpyAsync(gpu_dO, dO, tensor_bytes, cudaMemcpyHostToDevice, stream));
    
        flash_attention_backward_dq<<<grid, threads, 0, stream>>>(
            T, d,
            gpu_Q, gpu_K, gpu_V, gpu_O, gpu_m, gpu_l, gpu_dO,
            gpu_dQ, causal
        );
        FA_CUDA(cudaGetLastError());
    
        flash_attention_backward_dkv<<<grid, threads, 0, stream>>>(
            T, d,
            gpu_Q, gpu_K, gpu_V, gpu_O, gpu_m, gpu_l, gpu_dO,
            gpu_dK, gpu_dV, causal
        );
        FA_CUDA(cudaGetLastError());
    
        FA_CUDA(cudaMemcpyAsync(dQ, gpu_dQ, tensor_bytes, cudaMemcpyDeviceToHost, stream));
        FA_CUDA(cudaMemcpyAsync(dK, gpu_dK, tensor_bytes, cudaMemcpyDeviceToHost, stream));
        FA_CUDA(cudaMemcpyAsync(dV, gpu_dV, tensor_bytes, cudaMemcpyDeviceToHost, stream));
        FA_CUDA(cudaStreamSynchronize(stream));
    
    cleanup:
        if (status != cudaSuccess) cudaStreamSynchronize(stream);
        cudaFree(gpu_Q);
        cudaFree(gpu_K);
        cudaFree(gpu_V);
        cudaFree(gpu_O);
        cudaFree(gpu_m);
        cudaFree(gpu_l);
        cudaFree(gpu_dO);
        cudaFree(gpu_dQ);
        cudaFree(gpu_dK);
        cudaFree(gpu_dV);
    #undef FA_CUDA
        return static_cast<int>(status);
}

extern "C" int launch_flash_attention_query_parallel(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float* m,
    float* l,
    int batch_heads,
    int T,
    int d,
    bool causal,
    cudaStream_t stream
)
{
    if (batch_heads <= 0 || T <= 0 || d <= 0 || d > 64) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    size_t tensor_bytes = static_cast<size_t>(batch_heads) * T * d * sizeof(float); // [BH, T, d]
    size_t stat_bytes = static_cast<size_t>(batch_heads) * T * sizeof(float); // [BH, T]
    float* gpu_Q = nullptr;
    float* gpu_K = nullptr;
    float* gpu_V = nullptr;
    float* gpu_O = nullptr;
    float* gpu_m = nullptr;
    float* gpu_l = nullptr;
    cudaError_t status = cudaSuccess;

    const int block_row = 32;
    const int block_col = 32;
    dim3 grid(batch_heads, (T + block_row - 1) / block_row);

    size_t shared_bytes = (
        block_row * d // Qi
        + block_col * d // Kj
        + block_col * d // Vj
        + block_row * block_col // S
    ) * sizeof(float);

#define FA_CUDA(call) do { status = (call); if (status != cudaSuccess) goto cleanup; } while (0)
    FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_Q), tensor_bytes));
    FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_K), tensor_bytes));
    FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_V), tensor_bytes));
    FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_O), tensor_bytes));
    FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_m), stat_bytes));
    FA_CUDA(cudaMalloc(reinterpret_cast<void**>(&gpu_l), stat_bytes));

    FA_CUDA(cudaMemcpyAsync(gpu_Q, Q, tensor_bytes, cudaMemcpyHostToDevice, stream));
    FA_CUDA(cudaMemcpyAsync(gpu_K, K, tensor_bytes, cudaMemcpyHostToDevice, stream));
    FA_CUDA(cudaMemcpyAsync(gpu_V, V, tensor_bytes, cudaMemcpyHostToDevice, stream));

    flash_attention_forward_query_parallel<block_row, block_col>
        <<<grid, block_row, shared_bytes, stream>>>(
            gpu_Q, gpu_K, gpu_V,
            gpu_O, gpu_m, gpu_l,
            T, d, causal
        );

    FA_CUDA(cudaGetLastError());
    FA_CUDA(cudaMemcpyAsync(O, gpu_O, tensor_bytes, cudaMemcpyDeviceToHost, stream));
    FA_CUDA(cudaMemcpyAsync(m, gpu_m, stat_bytes, cudaMemcpyDeviceToHost, stream));
    FA_CUDA(cudaMemcpyAsync(l, gpu_l, stat_bytes, cudaMemcpyDeviceToHost, stream));
    FA_CUDA(cudaStreamSynchronize(stream));

cleanup:
    if (status != cudaSuccess) cudaStreamSynchronize(stream);
    cudaFree(gpu_Q);
    cudaFree(gpu_K);
    cudaFree(gpu_V);
    cudaFree(gpu_O);
    cudaFree(gpu_m);
    cudaFree(gpu_l);
#undef FA_CUDA
    return static_cast<int>(status);
}