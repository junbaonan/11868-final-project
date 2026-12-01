# H100-to-B300 protocol and environment differences

The B300 run reuses the archived causal FP32 benchmarks, packed input layout, seeds, tolerances, event and wall-clock timing, memory semantics, CUPTI kernel interval union, and all 160 archived per-comparison sampling plans. The benchmark source and CUDA kernel definitions in the H100 archive are the starting point. The B300 worktree changes are in `scripts/benchmark-harness.patch`.

| Item | H100 reference | B300 |
|---|---|---|
| GPU | NVIDIA H100 NVL, SM 9.0, 132 SMs, 60 MiB L2 | NVIDIA B300 SXM6 PC, SM 10.3, 148 SMs, 126 MiB L2 |
| NVML capacity and sampled power limit | 95,830 MiB and 310 W | 275,040 MiB and 1,100 W |
| Driver | 570.195.03 | 595.112.07 |
| Native toolchain | CUDA 12.8.93, generic `sm_90` | CUDA 12.9 Update 2 nvcc 12.9.86, generic `sm_103` |
| CUPTI helper build | CUDA 12.8 headers and library | CUPTI 13.2.86 / 2026.1.2, API revision 130202. Only the independent activity helpers link and call the new library. See worker maps and link records. |
| Torch wheel and bundled runtime | 2.8.0+cu128 | 2.8.0+cu128 selected in setup. See `environment.json` and worker maps for the active paths. |
| Host affinity | CPU 48 on GPU-local NUMA node 1 | CPU 64 on GPU-local NUMA node 1. B300 host uses dual AMD EPYC 9555, with its own PCIe and cgroup settings. |
| GPU kernel definitions, launch shapes and compiler optimization flags | Archived source and flags | Identical kernel definitions and launch configuration. Native architecture flag and CUDA compiler version differ. |
| Baseline verification | Exclusive SDPA policy and eligibility checks | Exclusive policy, eligibility and separate CPU-side ATen dispatch checks. |

The CUDA 12.8 activity probes returned `CUPTI_ERROR_INVALID_DEVICE` on B300 in fresh CUDA-context-only processes. The first pilot's CUDA 12.9.79 CUPTI also reported `CUPTI_ERROR_INVALID_DEVICE` at context ID lookup. CUDA 13.2 CUPTI passed initialization probes and uses `CUpti_ActivityKernel11` for the same kernel interval fields. Allocation still uses `CUpti_ActivityMemory4`. Torch's bundled CUDA 12.8 CUPTI remains mapped, and the benchmark helpers use `RTLD_DEEPBIND` with a separate SONAME and assert API revision 130202. The B300 toolkit was extracted from versioned NVIDIA packages. It incorporates three CUDA 12.8 cuBLAS declaration headers solely to satisfy the unused includes of the course softmax translation unit. The project attention source does not use those declarations. Torch continues using its wheel's cuBLAS libraries. The setup logs retain both failed attempts.

The archived full run adapted counts once on H100. B300 reads those exact files and records the same warm-up and iteration counts for all methods and repetitions. The scout wall times inside the files are H100 provenance. Each GPU uses its own driver, clocks, power/thermal conditions and host hardware. The native compiler and B300 CUPTI changes also constrain attribution. Results measure these two configurations. Separate CUPTI active-kernel data and synchronized device-event timings have distinct boundaries.
