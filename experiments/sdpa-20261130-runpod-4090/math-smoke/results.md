# Attention forward benchmark

Status: passed

| Case | B | H | N | D | Unfused ms | Fused ms | Flash ms | PyTorch SDPA ms | Unfused / Fused | Unfused / Flash | Unfused / PyTorch SDPA | Fused / Flash | Fused / PyTorch SDPA | Flash / PyTorch SDPA | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| length_39 | 1 | 8 | 39 | 32 | 2.3186 | 1.7025 | 0.4123 | 0.1861 | 1.362x | 5.623x | 12.460x | 4.129x | 9.149x | 2.216x | passed |

Times are median wall-clock milliseconds per complete forward call. All paths start with prepared CPU inputs and end with contiguous CPU [B,N,H*D] outputs.

Allocation, CPU/GPU transfers, causal masking and output merging are included. Input preparation, initialization, validation, Q/K/V projections, backward and training are excluded.

Each ratio divides the first method's median by the second method's median; above 1 means the second is faster. Compare methods within each row. Compare length trends only across rows with the same batch size. These are not isolated kernel timings or a full-training speedup. Peak memory is not measured.

PyTorch SDPA backend: `math` (forced), FP32, dropout off.
