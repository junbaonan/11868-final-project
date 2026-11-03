# Project forward integration

The experiment files were imported from Chen's branch at `69a1a8f`. Historical
result directories, logs and source snapshots are unchanged and describe his
earlier implementation, not `src/flash_attention.cu`.

## Active host-array path

- `project_flash_attention.py` adapts `launch_flash_attention` from the project
  library `minitorch/cuda_kernels/flash_attention.so`.
- `test_project_flash_attention.py` reuses Chen's FP64 reference and cases,
  explicitly skipping d > 64 for the initial 32x32 shared-memory tile.
- `benchmark_attention_forward.py` retains Chen's timing/reporting procedure,
  calls the project adapter, and computes HW4 unfused/fused baselines directly
  rather than calling the modified `MultiHeadAttention.self_attention`.
- LSE is derived as `m + log(l)` when requested. The kernel always produces m/l.

Run from the repository root inside an allocated GPU job after environment setup:

```bash
bash compile_cuda.sh
python -B experiments/check_attention_benchmark.py
python -B experiments/test_project_flash_attention.py
python -B experiments/benchmark_attention_forward.py --suite sweep --lengths 39 64 128 --warmup 3 --repeats 6
```

Do not run benchmark timings until correctness passes. Each benchmark run creates
a new output directory and records source/library hashes. Host-array timings
include allocation and CPU/GPU transfers; they are not device-resident timings.

## Preserved but not integrated

`test_flash_attention_forward.py` remains the original reference/helper and old
ABI test. Its standalone GPU CLI targets Chen's temporary implementation.
The resident benchmark and runner are preserved, but are not runnable with this
project kernel yet: they depend on `src/attention_resident.cu` and Chen's
`fa_forward_device` API. Those production source files and their compile scripts
were intentionally not imported. Historical source snapshots retain the old code.

CUDA allocation/copy/launch error handling in the project kernel still needs to be
completed before an actual GPU validation run. No GPU result for the project
implementation is claimed by this integration.
