# Attention forward benchmark

Status: passed

| Case | B | H | N | D | Unfused ms | Flash ms | Unfused / Flash | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| train_shape | 128 | 8 | 39 | 32 | 124.9285 | 6.5320 | 19.126x | passed |
| length_39 | 1 | 8 | 39 | 32 | 9.6432 | 0.4597 | 20.977x | passed |
| length_64 | 1 | 8 | 64 | 32 | 10.5879 | 0.4964 | 21.331x | passed |
| length_128 | 1 | 8 | 128 | 32 | 14.5892 | 0.5950 | 24.521x | passed |
| length_256 | 1 | 8 | 256 | 32 | 33.4337 | 0.8038 | 41.595x | passed |
| length_512 | 1 | 8 | 512 | 32 | 123.3357 | 1.3631 | 90.480x | passed |
| length_1024 | 1 | 8 | 1024 | 32 | 499.6658 | 2.1461 | 232.822x | passed |

Times are median wall-clock milliseconds per complete forward call. Both paths start with prepared CPU inputs and end with contiguous CPU [B,N,H*D] outputs.

Allocation, CPU/GPU transfers, causal masking and output merging are included. Input preparation, initialization, validation, Q/K/V projections, backward and training are excluded.

A ratio above 1 means Flash is faster; below 1 means it is slower. Train and sweep use different batch sizes; only compare the two methods within each row. These are not isolated kernel timings or a full-training speedup. Peak memory is not measured.
