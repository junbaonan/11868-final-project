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

extern "C" void launch_flash_attention(
    float* Q,
    float* K,
    float* V,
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
    size_t tensor_bytes = static_cast<size_t>(batch_heads) * T * d * sizeof(float); // [BH, T, d]
    size_t stat_bytes = static_cast<size_t>(batch_heads) * T * sizeof(float); // [BH, T]
    // will overflow if no converting to size_t
    float* gpu_Q;
    float* gpu_K;
    float* gpu_V;
    float* gpu_O;
    float* gpu_m;
    float* gpu_l;

    cudaMalloc(reinterpret_cast<void**>(&gpu_Q), tensor_bytes);
    cudaMalloc(reinterpret_cast<void**>(&gpu_K), tensor_bytes);
    cudaMalloc(reinterpret_cast<void**>(&gpu_V), tensor_bytes);
    cudaMalloc(reinterpret_cast<void**>(&gpu_O), tensor_bytes);
    cudaMalloc(reinterpret_cast<void**>(&gpu_m), stat_bytes);
    cudaMalloc(reinterpret_cast<void**>(&gpu_l), stat_bytes);

    cudaMemcpyAsync(gpu_Q, Q, tensor_bytes, cudaMemcpyHostToDevice, stream); // target, from, space, cpu->gpu, which gpu task queue
    cudaMemcpyAsync(gpu_K, K, tensor_bytes, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(gpu_V, V, tensor_bytes, cudaMemcpyHostToDevice, stream);

    const int block_row = 32;
    const int block_col = 32;

    size_t shared_bytes = (
        block_row * d // Qi
        + block_col * d // Kj
        + block_col * d // Vj
        + block_row * block_col // S
    ) * sizeof(float);

    flash_attention_forward<block_row, block_col>
        <<<batch_heads, block_row, shared_bytes, stream>>>(
            gpu_Q, gpu_K, gpu_V,
            gpu_O, gpu_m, gpu_l,
            T, d, causal
        );

    cudaMemcpyAsync(O, gpu_O, tensor_bytes, cudaMemcpyDeviceToHost, stream); //return from gpu to cpu
    cudaMemcpyAsync(m, gpu_m, stat_bytes, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(l, gpu_l, stat_bytes, cudaMemcpyDeviceToHost, stream);

    cudaStreamSynchronize(stream); // waiting tasks in gpu stream all complete

    cudaFree(gpu_Q);
    cudaFree(gpu_K);
    cudaFree(gpu_V);
    cudaFree(gpu_O);
    cudaFree(gpu_m);
    cudaFree(gpu_l);
}
