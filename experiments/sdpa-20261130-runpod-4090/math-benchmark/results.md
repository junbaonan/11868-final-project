# Attention forward benchmark

Status: passed

| Case | B | H | N | D | Unfused ms | Fused ms | Flash ms | PyTorch SDPA ms | Unfused / Fused | Unfused / Flash | Unfused / PyTorch SDPA | Fused / Flash | Fused / PyTorch SDPA | Flash / PyTorch SDPA | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| train_shape | 128 | 8 | 39 | 32 | 42.9048 | 37.4524 | 3.6718 | 2.3212 | 1.146x | 11.685x | 18.484x | 10.200x | 16.135x | 1.582x | passed |
| length_39 | 1 | 8 | 39 | 32 | 2.2260 | 1.7570 | 0.4131 | 0.1779 | 1.267x | 5.388x | 12.513x | 4.253x | 9.876x | 2.322x | passed |
| length_128 | 1 | 8 | 128 | 32 | 3.6148 | 2.8382 | 1.1781 | 0.2056 | 1.274x | 3.068x | 17.584x | 2.409x | 13.807x | 5.731x | passed |
| length_512 | 1 | 8 | 512 | 32 | 42.7238 | 25.7609 | 11.8384 | 0.7047 | 1.658x | 3.609x | 60.628x | 2.176x | 36.556x | 16.799x | passed |

Times are median wall-clock milliseconds per complete forward call. All paths start with prepared CPU inputs and end with contiguous CPU [B,N,H*D] outputs.

Allocation, CPU/GPU transfers, causal masking and output merging are included. Input preparation, initialization, validation, Q/K/V projections, backward and training are excluded.

Each ratio divides the first method's median by the second method's median; above 1 means the second is faster. Compare methods within each row. Compare length trends only across rows with the same batch size. These are not isolated kernel timings or a full-training speedup. Peak memory is not measured.

PyTorch SDPA backend: `math` (forced), FP32, dropout off.
