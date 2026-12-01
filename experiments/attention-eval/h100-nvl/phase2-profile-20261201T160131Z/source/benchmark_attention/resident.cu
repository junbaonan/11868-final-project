// Benchmark-only device-pointer launchers. Kernel definitions are shared verbatim.
#include "../src/flash_attention.cu"

extern "C" int bench_forward(
    const float* q, const float* k, const float* v,
    float* o, float* m, float* l,
    int heads, int n, int d, bool causal, cudaStream_t stream, int version)
{
    constexpr int tile = 32;
    size_t shared = (3 * tile * d + tile * tile) * sizeof(float);
    if (version == 1) {
        flash_attention_forward<tile, tile><<<heads, tile, shared, stream>>>(
            q, k, v, o, m, l, n, d, causal);
    } else {
        dim3 grid(heads, (n + tile - 1) / tile);
        flash_attention_forward_query_parallel<tile, tile><<<grid, tile, shared, stream>>>(
            q, k, v, o, m, l, n, d, causal);
    }
    return cudaGetLastError();
}

extern "C" int bench_backward(
    const float* q, const float* k, const float* v,
    const float* o, const float* m, const float* l, const float* upstream,
    float* dq, float* dk, float* dv,
    int heads, int n, int d, bool causal, cudaStream_t stream)
{
    constexpr int threads = 128;
    dim3 grid(heads, (n + threads - 1) / threads);
    flash_attention_backward_dq<<<grid, threads, 0, stream>>>(
        n, d, q, k, v, o, m, l, upstream, dq, causal);
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    flash_attention_backward_dkv<<<grid, threads, 0, stream>>>(
        n, d, q, k, v, o, m, l, upstream, dk, dv, causal);
    return cudaGetLastError();
}
