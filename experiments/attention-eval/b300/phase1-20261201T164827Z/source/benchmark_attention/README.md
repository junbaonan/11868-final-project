# FlashAttention benchmark

Run from the repository root on the target GPU. The setup script retains a working CUDA-enabled PyTorch installation and adds pinned validation dependencies to a local environment. It derives the architecture from the visible GPU and checks that the CUDA toolkit supports it. Select a compatible toolkit and Torch wheel with `CUDA_HOME`, `TORCH_INDEX`, and `TORCH_VERSION` if needed. The same commands work on a supported Blackwell GPU with its own results directory.

```bash
run="experiments/attention-eval/h100-nvl/phase1-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$run"
bash benchmark_attention/setup.sh > "$run/setup.log" 2>&1
taskset -c 48 benchmark_attention/.venv/bin/python -B benchmark_attention/run.py --output "$run"
```

Choose affinity for the target machine. CPU 48 is on the H100 NVL's local NUMA node in the recorded environment. The worker uses one CPU thread for its reference checks and Python/PyTorch dispatch. Pointing `run.py` at the same output directory resumes missing case files with the original seed and protocol and verifies source and binary hashes. Pass `--budget-seconds` to select the wall-clock budget for the invocation. Keep the original compiled libraries when resuming. Use a fresh run directory after changes to source or binaries.

## Protocol

- The FP32 grid is B1/2/4/8/16/32 × N128/256/512/1024/2048 plus B1/N39 and B128/N39. Every shape uses H8/D32, causal masking, zero dropout, and the standard SDPA scale. The seed and input SHA-256 values cover Q, K, V, and dO. SDPA is forced to Math or Efficient with matching FP32 precision and autocast disabled.
- Before timing, both scopes exercise the archived FP64 edge cases with extra statistics checks for m, l, and reconstructed LSE. The full grid checks inference output, training output, and gradients against FP32 Math. The shared project backward runs with saved state from each forward. Unsupported and failed cases are recorded.
- GPU-resident timing uses same-stream CUDA events for forward, backward, and forward plus backward. Project output buffers are preallocated. SDPA retains its normal output and workspace allocations. Backward-only prepares fresh forward state outside the timed interval on every iteration.
- CPU-to-CPU timing synchronizes around the complete forward or forward-plus-backward operation, including pageable host transfers and allocation. Inputs and output retain `[B,H,N,D]` layout. Project host launchers transfer their m/l intermediates and copy them back for backward. PyTorch uses its native autograd graph. The host benchmark exposes forward plus backward as a matched training operation.
- The five-case pilot uses six warm-ups and 12 samples in three independent worker processes. Full runs use 20 warm-ups and 100 samples across three fresh workers by default. Untimed per-case scouts include backward preparation wall time. One common configuration for the entire comparison is reduced if projected per-repetition work exceeds 18 seconds. Each decision is saved under `protocol/`.
- The separate CUPTI activity pass records one invocation per case and sums the union of active GPU kernel intervals. CUDA event timings can encompass gaps between launches. No Nsight report or hardware-counter profiling is needed for this pass.
- A separate warm, cache-trimmed allocation pass measures incremental CUPTI driver allocations. Resident memory captures include input and buffer preparation, and backward captures include saved forward state. PyTorch allocator active and reserved totals, baselines, and deltas are retained in the raw files. Baseline runtime workspaces, segment rounding, and allocator reuse explain differences between active tensor bytes and new driver allocations. A reported zero new allocations requires unchanged nonzero Torch reservation and a functioning capture; native host launchers must emit allocation events. Calibration checks the exact bytes of a known six-allocation project forward.
- Effective TFLOP/s counts four, ten, or fourteen times `D × (B×H×N×(N+1)/2)` for forward, backward, and their combination. Tokens/s uses `B×N / seconds`. Speedups compare pooled medians in the same shape, precision, scope, phase and sampling protocol. Variability includes individual samples, quantiles and the medians of each independent repetition.

## Files in each run

- `environment.json`, `source/`, `execution.json`, `execution.log`, and worker logs record provenance and commands.
- `correctness/fp64.json` and per-shape correctness JSON contain tolerances, errors, backend availability and input fingerprints.
- `raw/{pilot,full}/` holds atomic case records for timing repetitions, kernel activity and memory. Historical pilot records can be kept beside the corrected pilot pass.
- `summary-{pilot,full}.csv` and JSON combine timings, coverage, throughput, speedup, kernel activity and memory. Regenerate summaries after an interruption with `benchmark_attention/.venv/bin/python -B benchmark_attention/summarize.py --output "$run"`.
