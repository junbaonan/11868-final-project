# Attention forward benchmark

Status: passed

| Case | B | H | N | D | Unfused ms | Fused ms | Flash ms | Unfused / Fused | Unfused / Flash | Fused / Flash | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| length_39 | 1 | 8 | 39 | 32 | 10.5595 | 8.1235 | 0.4764 | 1.300x | 22.165x | 17.051x | passed |
| length_64 | 1 | 8 | 64 | 32 | 11.2923 | 8.9624 | 0.5083 | 1.260x | 22.216x | 17.633x | passed |
| length_128 | 1 | 8 | 128 | 32 | 15.3999 | 12.0053 | 0.6090 | 1.283x | 25.288x | 19.714x | passed |
| length_256 | 1 | 8 | 256 | 32 | 36.1370 | 27.6087 | 0.8122 | 1.309x | 44.493x | 33.993x | passed |
| length_512 | 1 | 8 | 512 | 32 | 122.8875 | 92.1675 | 1.2250 | 1.333x | 100.316x | 75.239x | passed |
| length_1024 | 1 | 8 | 1024 | 32 | 515.5404 | 404.5580 | 2.1348 | 1.274x | 241.491x | 189.505x | passed |

Times are median wall-clock milliseconds per complete forward call. All three paths start with prepared CPU inputs and end with contiguous CPU [B,N,H*D] outputs.

Allocation, CPU/GPU transfers, causal masking and output merging are included. Input preparation, initialization, validation, Q/K/V projections, backward and training are excluded.

Each ratio divides the first method's median by the second method's median; above 1 means the second is faster. Compare methods within each row. Compare length trends only across rows with the same batch size. These are not isolated kernel timings or a full-training speedup. Peak memory is not measured.
