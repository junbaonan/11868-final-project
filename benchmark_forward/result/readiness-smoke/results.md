# Attention forward benchmark

Status: passed

| Case | B | H | N | D | Unfused ms | Fused ms | Flash ms | Unfused / Fused | Unfused / Flash | Fused / Flash | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| length_39 | 1 | 8 | 39 | 32 | 7.6046 | 5.9221 | 0.6901 | 1.284x | 11.020x | 8.582x | passed |
| length_64 | 1 | 8 | 64 | 32 | 7.9987 | 6.1549 | 0.7590 | 1.300x | 10.539x | 8.110x | passed |
| length_128 | 1 | 8 | 128 | 32 | 9.0611 | 7.0353 | 1.4387 | 1.288x | 6.298x | 4.890x | passed |

Times are median wall-clock milliseconds per complete forward call. All three paths start with prepared CPU inputs and end with contiguous CPU [B,N,H*D] outputs.

Allocation, CPU/GPU transfers, causal masking and output merging are included. Input preparation, initialization, validation, Q/K/V projections, backward and training are excluded.

Each ratio divides the first method's median by the second method's median; above 1 means the second is faster. Compare methods within each row. Compare length trends only across rows with the same batch size. These are not isolated kernel timings or a full-training speedup. Peak memory is not measured.
