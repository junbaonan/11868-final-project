# Attention forward benchmark

Status: passed

| Case | B | H | N | D | Unfused ms | Fused ms | Flash ms | Unfused / Fused | Unfused / Flash | Fused / Flash | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| length_39 | 1 | 8 | 39 | 32 | 7.3034 | 5.6123 | 0.6726 | 1.301x | 10.858x | 8.344x | passed |
| length_64 | 1 | 8 | 64 | 32 | 7.4424 | 5.7610 | 0.7314 | 1.292x | 10.175x | 7.876x | passed |
| length_128 | 1 | 8 | 128 | 32 | 9.0506 | 7.0209 | 1.4387 | 1.289x | 6.291x | 4.880x | passed |
| length_256 | 1 | 8 | 256 | 32 | 22.8967 | 18.6127 | 3.7507 | 1.230x | 6.105x | 4.962x | passed |
| length_512 | 1 | 8 | 512 | 32 | 105.2507 | 93.0424 | 12.6788 | 1.131x | 8.301x | 7.338x | passed |
| length_1024 | 1 | 8 | 1024 | 32 | 228.0856 | 177.5488 | 43.4769 | 1.285x | 5.246x | 4.084x | passed |

Times are median wall-clock milliseconds per complete forward call. All three paths start with prepared CPU inputs and end with contiguous CPU [B,N,H*D] outputs.

Allocation, CPU/GPU transfers, causal masking and output merging are included. Input preparation, initialization, validation, Q/K/V projections, backward and training are excluded.

Each ratio divides the first method's median by the second method's median; above 1 means the second is faster. Compare methods within each row. Compare length trends only across rows with the same batch size. These are not isolated kernel timings or a full-training speedup. Peak memory is not measured.
