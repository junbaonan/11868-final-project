# Attention forward benchmark

Status: passed

| Case | B | H | N | D | Unfused ms | Fused ms | Flash ms | Unfused / Fused | Unfused / Flash | Fused / Flash | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| length_39 | 1 | 8 | 39 | 32 | 7.4301 | 5.7096 | 0.6834 | 1.301x | 10.872x | 8.354x | passed |

Times are median wall-clock milliseconds per complete forward call. All three paths start with prepared CPU inputs and end with contiguous CPU [B,N,H*D] outputs.

Allocation, CPU/GPU transfers, causal masking and output merging are included. Input preparation, initialization, validation, Q/K/V projections, backward and training are excluded.

Each ratio divides the first method's median by the second method's median; above 1 means the second is faster. Compare methods within each row. Compare length trends only across rows with the same batch size. These are not isolated kernel timings or a full-training speedup. GPU memory, when available, is reported in a separate section.


## GPU allocation memory (separate untimed pass)

Status: passed

peak live bytes of device allocations created during one forward call; excludes pre-existing allocations, context, modules, host RAM and other processes

| Case | Standard peak MiB | Fused peak MiB | Flash peak MiB |
|---|---:|---:|---:|
| length_39 | 0.139343 | 0.139343 | 0.154724 |
