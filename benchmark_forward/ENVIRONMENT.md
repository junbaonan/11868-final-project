
Activate with `source /11868-final-project/benchmark_forward/.venv/bin/activate`, or use
`/11868-final-project/benchmark_forward/.venv/bin/python` explicitly. Run repository scripts from
`/11868-final-project`.

This environment inherits system packages, including torch 2.8.0+cu128, which
passed GPU checks on the RTX 4090. This differs from requirements.txt's torch
2.9.1 pin. NumPy 2.3.5, Numba 0.63.1, PyCUDA 2025.1.2, pytest 9.0.2 and
Hypothesis 6.148.7 match repository pins. Training/data-processing packages are
not needed for this attention-only benchmark and were not installed.
Full installed versions are recorded in environment-freeze.txt.

Built all four CUDA libraries using the existing `bash -e compile_cuda.sh`.
No repository source files were changed.

Validation on 2026-11-04:
- pip check: no broken requirements.
- CPU benchmark protocol: 30 passed.
- Current project GPU correctness: 21 passed, 6 skipped for head dimensions >64.
- Three-way smoke: N39,64,128 passed correctness and completed timing for all
  three paths, one warmup and six timed calls per method and size.
- Saved inputs verified under this environment, including exact regeneration.

Smoke reports are now in result/readiness-smoke/. These are preliminary
CPU-to-CPU timings including allocation and transfers.

The new entry point is run_benchmark.py; see README.md. Its temporary input
loading and cleanup workflow has CPU verification; no GPU benchmark has been



run after this refactor. Source and adapter are now local to this folder.
