# Forward attention benchmark

Start the whole workflow:

```bash
/11868-final-project/benchmark_forward/.venv/bin/python -B /11868-final-project/benchmark_forward/run_benchmark.py
```

The entry point generates fresh random FP32 Q/K/V, saves and verifies temporary
NPZ inputs under `data/<run-id>/inputs/`, then compares standard attention,
HW4 fused-softmax attention, and current project FlashAttention. Each shape uses
identical inputs across methods and repetitions. Input generation, verification,
and disk loading happen before timing. Inputs are deleted after success,
failure, Ctrl+C, or a handled SIGTERM. A forced kill, power loss, or machine crash
can leave temporary files; remove the abandoned run directory before retrying.

Default cases: B1, H8, D32, causal, N39/64/128/256/512/1024. Each method receives
10 warmups and 54 timed repetitions per case (972 timed calls total). The six
method orders balance over 54 repetitions. Fused softmax cannot support N>1024.

Every run saves a new permanent folder in `result/` containing:

- `results.json`: every timing sample, correctness checks, medians, means,
  sample standard deviations, speedups, environment and source/library hashes.
- `results.csv` and `results.md`: per-case timing and GPU allocation memory reports.
- `memory.json`: separate CUPTI pass with per-method/shape allocation metrics.
- `input_manifest.json`: seed, per-array hashes and shapes; no array data.
- `workflow.json`, `run.log`, and `source/`: lifecycle status and workflow snapshot.

The worker's original reports are also retained in `measurement/`. Failed runs
preserve available reports and error logs. Nothing under `result/` is deleted
by the workflow. `result/summary.csv` and `summary.md` are regenerated after each
run; individual runs remain separate rather than pooling different devices or
measurement scopes. Previous smoke results are under `result/readiness-smoke/`.

Replay the same inputs:

```bash
/11868-final-project/benchmark_forward/.venv/bin/python -B /11868-final-project/benchmark_forward/run_benchmark.py --seed 11111
```

Choose a smaller workload if needed with `--lengths 39 64 128 --warmup 3 --repeats 12`.
To refresh only the combined summary, without running a benchmark:

```bash
/11868-final-project/benchmark_forward/.venv/bin/python -B /11868-final-project/benchmark_forward/summarize.py
```

## Portability

This folder contains the benchmark runner, temporary input generator, FlashAttention
adapter, reporting code, and CPU checks. The CUDA kernels and MiniTorch implementation
remain in the project repository. Copy this folder alongside `11868-final-project/`,
or pass `--project-root /path/to/repository`. Keep the complete repository available.
Rebuild its CUDA libraries with `bash -e compile_cuda.sh` from the repository root.

Use a CUDA-enabled PyTorch installation compatible with the machine, plus the
packages in requirements.txt. The local `.venv` inherits working system PyTorch;
recreate the environment on a different machine. See ENVIRONMENT.md for versions.
The folder's .gitignore excludes temporary data, environments, bytecode, and native
build artifacts. Raw inputs do not need to be committed. Results are not ignored.
This folder is inside the project Git checkout. No staging or publication is performed here.

## Verification and measurement scope

```bash
/11868-final-project/benchmark_forward/.venv/bin/python -B /11868-final-project/benchmark_forward/check_attention_benchmark.py
/11868-final-project/benchmark_forward/.venv/bin/python -B /11868-final-project/benchmark_forward/check_workflow.py
```

The CPU checks validate bookkeeping and cleanup without running the GPU benchmark.
The orchestrator passed a full timing sweep and a one-size GPU smoke test with
CUPTI memory reporting. CPU lifecycle checks cover cleanup and memory-pass failure.

Times measure complete CPU-to-CPU forward calls, including allocation, transfers,
masking and head merge. They exclude projections, backward and training. They are
not transfer-excluded GPU kernel measurements. GPU memory is measured in a separate process after latency timing: one warmed,
untimed forward call per method and input size. CUPTI traces driver/runtime
allocation and release events in the executing CUDA context. Reports include
peak live allocation bytes/MiB, total allocation churn, allocation count, and
bytes retained at call end. PyTorch's allocator cache is emptied before each
capture. Missing or dropped allocation events fail the memory pass rather than
silently recording zero. Previous results without memory fields stay unchanged.

This measures device allocations created during the call. It excludes pre-existing
context/module memory, host RAM, register/shared-memory usage, and other processes;
it is not total process VRAM. Allocator reservation can differ from tensor size.
CUPTI allocation events are documented at
https://docs.nvidia.com/cupti/api/structCUpti__ActivityMemory4.html .

Memory profiling requires CUDA 12.8 CUPTI headers/library and a C++17 compiler
(`g++`). The small native helper compiles automatically into ignored `.build/`.
Set `CUDA_HOME` if your CUDA toolkit is outside `/usr/local/cuda`. Profiling
permission errors are recorded as failures; latency reports are retained.

Additional checks:

```bash
/11868-final-project/benchmark_forward/.venv/bin/python -B /11868-final-project/benchmark_forward/check_memory.py
/11868-final-project/benchmark_forward/.venv/bin/python -B /11868-final-project/benchmark_forward/check_memory.py --gpu
```
