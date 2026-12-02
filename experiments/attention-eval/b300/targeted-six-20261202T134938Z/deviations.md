# Reproduction and platform differences

The extracted benchmark matches the complete H100 source manifest. The archive was absent from the checkout. The pinned harness's deterministic `archive.py` rebuilt it in an isolated directory, and its SHA-256 matched the supplied pin. The same native CUDA sources, HW4 baseline, forced Math and Efficient backend implementations, timing and memory boundaries, FP64 reference, tolerances, seeds, layout and method rotation were used. The backward-only timer excludes fresh state preparation. Each method receives the same repetitions and sample counts within each shape/operation.

| Item | H100 NVL targeted | B300 targeted |
| --- | --- | --- |
| GPU | H100 NVL, compute capability 9.0 | B300 SXM6 PC, compute capability 10.3, 148 SMs, 275,040 MiB via NVML |
| Driver | 595.112.07 | 595.112.07 |
| Native toolkit / target | CUDA 12.8.93 / sm_90 | CUDA 12.9.86 / sm_103 |
| CUPTI | API 26 | CUDA 13.2.86, API 130202 |
| PyTorch | 2.8.0+cu128 | 2.8.0+cu128 |
| Host and affinity | CPU 4, GPU NUMA 0, targeted host CPU model unavailable in the checked-in records | AMD EPYC 9555, CPU 4, GPU-local CPUs 0–63 on NUMA 0 |
| Sample plan | H100 pilot-derived | See `plan-decision.json` and `sample-plan-comparison.csv` |

The historical B300 Phase 1 GPU used NUMA 1 and CPU 64. The current topology assigns the B300 to NUMA 0, and CPU 4 is online and in the allowed mask. CUDA 12.9 supports the generic sm_103 code target. Historical CUPTI 12.8 and 12.9 context probes on B300 failed with `CUPTI_ERROR_INVALID_DEVICE`. This run uses the same CUPTI 13.2 release as historical B300. CUPTI 13.2's generated metadata requires matching 13.2 runtime and driver development headers for the helper. Course transitive cuBLAS and cuRAND headers are supplied from the existing CUDA 12.8 toolkit through CPATH. These changes are confined to isolated build dependencies. The pinned C++ and CUDA sources are unchanged and the native kernels use the original optimization and link flags. PyTorch keeps its bundled runtime and libraries. The isolated Python venv matches the H100 core dependency versions. PyCUDA was built locally against CUDA 12.8.

CPU-to-CPU call speedups reflect the complete measured platforms, including host work, transfers, synchronization, layout conversions and software. GPU kernel speed and GPU utilization require separate measurements. Driver allocation measures peak live bytes issued inside the warmed capture, with PyTorch allocator peaks reported separately. That window excludes pre-existing reservations and saved state. A verified zero driver delta reflects allocation reuse.
