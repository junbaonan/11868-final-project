# Attention forward benchmark

Status: passed

| Case | B | H | N | D | Unfused ms | Fused ms | Flash ms | Unfused / Fused | Unfused / Flash | Fused / Flash | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| length_39 | 1 | 8 | 39 | 32 | 7.2335 | 5.6944 | 0.6717 | 1.270x | 10.769x | 8.478x | passed |
| length_64 | 1 | 8 | 64 | 32 | 7.6449 | 5.9997 | 0.7366 | 1.274x | 10.379x | 8.146x | passed |
| length_128 | 1 | 8 | 128 | 32 | 8.9507 | 6.9729 | 1.4364 | 1.284x | 6.231x | 4.854x | passed |
| length_256 | 1 | 8 | 256 | 32 | 23.9684 | 19.5220 | 3.7836 | 1.228x | 6.335x | 5.160x | passed |
| length_512 | 1 | 8 | 512 | 32 | 82.9561 | 71.3258 | 12.7282 | 1.163x | 6.517x | 5.604x | passed |
| length_1024 | 1 | 8 | 1024 | 32 | 903.5269 | 707.0126 | 43.1900 | 1.278x | 20.920x | 16.370x | passed |

Times are median wall-clock milliseconds per complete forward call. All three paths start with prepared CPU inputs and end with contiguous CPU [B,N,H*D] outputs.

Allocation, CPU/GPU transfers, causal masking and output merging are included. Input preparation, initialization, validation, Q/K/V projections, backward and training are excluded.

Each ratio divides the first method's median by the second method's median; above 1 means the second is faster. Compare methods within each row. Compare length trends only across rows with the same batch size. These are not isolated kernel timings or a full-training speedup. GPU memory, when available, is reported in a separate section.


## GPU allocation memory (separate untimed pass)

Status: passed

peak live bytes of device allocations created during one forward call; excludes pre-existing allocations, context, modules, host RAM and other processes

| Case | Standard peak MiB | Fused peak MiB | Flash peak MiB |
|---|---:|---:|---:|
| length_39 | 0.139343 | 0.139343 | 0.154724 |
| length_64 | 0.375092 | 0.375092 | 0.253906 |
| length_128 | 1.500092 | 1.500092 | 0.507812 |
| length_256 | 6.000092 | 6.000092 | 1.015625 |
| length_512 | 24.000092 | 24.000092 | 2.031250 |
| length_1024 | 96.000092 | 96.000092 | 4.062500 |
