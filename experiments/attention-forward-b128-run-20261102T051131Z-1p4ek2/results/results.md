# Attention forward benchmark

Status: passed

| Case | B | H | N | D | Unfused ms | Flash ms | Unfused / Flash | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| batch_128_length_39 | 128 | 8 | 39 | 32 | 120.0156 | 5.4526 | 22.011x | passed |
| batch_128_length_64 | 128 | 8 | 64 | 32 | 293.5246 | 11.0191 | 26.638x | passed |
| batch_128_length_128 | 128 | 8 | 128 | 32 | 1076.7881 | 22.0810 | 48.765x | passed |
| batch_128_length_256 | 128 | 8 | 256 | 32 | 3913.5670 | 42.9349 | 91.151x | passed |
| batch_128_length_512 | 128 | 8 | 512 | 32 | 14916.1371 | 87.1341 | 171.186x | passed |

Times are median wall-clock milliseconds per complete forward call. Both paths start with prepared CPU inputs and end with contiguous CPU [B,N,H*D] outputs.

Allocation, CPU/GPU transfers, causal masking and output merging are included. Input preparation, initialization, validation, Q/K/V projections, backward and training are excluded.

A ratio above 1 means Flash is faster; below 1 means it is slower. Train and sweep use different batch sizes; only compare the two methods within each row. These are not isolated kernel timings or a full-training speedup. Peak memory is not measured.
