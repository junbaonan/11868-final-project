# Attention forward benchmark

Status: passed

| Case | B | H | N | D | Unfused ms | Fused ms | Flash ms | Unfused / Fused | Unfused / Flash | Fused / Flash | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| batch_128_length_39 | 128 | 8 | 39 | 32 | 122.0597 | 97.2202 | 6.5335 | 1.255x | 18.682x | 14.880x | passed |
| batch_128_length_64 | 128 | 8 | 64 | 32 | 307.8062 | 246.4551 | 11.5859 | 1.249x | 26.567x | 21.272x | passed |
| batch_128_length_128 | 128 | 8 | 128 | 32 | 1118.8104 | 904.7639 | 24.9886 | 1.237x | 44.773x | 36.207x | passed |
| batch_128_length_256 | 128 | 8 | 256 | 32 | 4107.5746 | 3285.7519 | 52.4424 | 1.250x | 78.325x | 62.654x | passed |
| batch_128_length_512 | 128 | 8 | 512 | 32 | 15345.5271 | 12107.2975 | 100.5854 | 1.267x | 152.562x | 120.368x | passed |

Times are median wall-clock milliseconds per complete forward call. All three paths start with prepared CPU inputs and end with contiguous CPU [B,N,H*D] outputs.

Allocation, CPU/GPU transfers, causal masking and output merging are included. Input preparation, initialization, validation, Q/K/V projections, backward and training are excluded.

Each ratio divides the first method's median by the second method's median; above 1 means the second is faster. Compare methods within each row. Compare length trends only across rows with the same batch size. These are not isolated kernel timings or a full-training speedup. Peak memory is not measured.
