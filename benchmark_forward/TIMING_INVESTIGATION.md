# Forward timing investigation — 2026-11-04

The large timing variation is driven by host array allocation/copy work and CPU/NUMA placement. No timer arithmetic defect was found. It is not evidence that the Flash kernel itself became 4x faster. No project source code was changed during this investigation.

## Evidence

The first full run's N1024 medians were 228.09/177.55/43.48 ms for standard/fused/Flash, with isolated baseline outliers up to 12.14/11.10 seconds. The next run's medians were 903.53/707.01/43.19 ms with a sustained baseline slowdown.

Controlled diagnostic at N1024, B1 H8 D32 causal FP32, identical input seed 8345538075452395854, six balanced timing repetitions per method, fresh Python processes, same libraries, same hugepage setting:

| Placement | Standard median ms | Fused median ms | Flash median ms |
|---|---:|---:|---:|
| CPU 0, NUMA node 0 | 231.23 | 190.76 | 42.89 |
| CPU 32, NUMA node 1 | 1036.09 | 795.34 | 43.97 |

Both diagnostic comparisons passed output correctness checks. These are short diagnostic measurements, not replacement full benchmark results. No source changes or full sweep were made.

A GPU-free experiment repeatedly evaluating the exact baseline allocation expression `np.zeros((1,8,1024,1024)).astype(np.float32)` reproduced the difference in a single process, alternating CPU affinity:

| CPU | Median wall ms | Median kernel CPU ms |
|---|---:|---:|
| 0, first block | 4.689 | 3.323 |
| 32, first block | 26.800 | 23.255 |
| 0, second block | 5.928 | 4.159 |
| 32, second block | 26.615 | 24.700 |

Eight allocations per block. No CUDA imports or GPU operations in this microbenchmark. The effect follows placement immediately and is predominantly time inside the OS kernel.

## Why the baselines are sensitive

`minitorch/tensor_functions.py:566` creates zeros in NumPy's default float64 dtype, converts them to float32, flattens/copies them, and constructs TensorData. `minitorch/tensor_data.py:165` then calls astype again even for FP32. Matrix multiplication, elementwise operations, contiguous copies and softmax repeatedly allocate these arrays. `minitorch/modules_transfomer.py:56` recreates a full B,H,N,N causal mask every forward call. At N1024, each FP32 score-sized array is 32 MiB (float64 is 64 MiB).

cProfile found NumPy astype and flatten dominating baseline host time. With NumPy hugepage advice disabled from process startup, standard/fused still took ~788/623 ms; ~579–623/~470–493 ms of individual slow calls were OS kernel CPU time. Standard/fused incurred ~352,000/~271,000 minor faults per call in this mode; Flash incurred nearly none. No major page faults in these diagnostic calls. Hugepage-enabled slow calls had fewer faults but large system time and host-wide compaction counter increases.

The host has two AMD EPYC NUMA nodes; original runs allowed CPUs 0–127 and did not record actual per-call CPU placement. At inspection node0 had ~89 GiB free, node1 ~6.3 GiB free. The GPU is attached to node1. Host memory totals are ample, but node-local allocation behavior is very different. Hugepage compaction is a plausible contributor; host-wide vmstat counters are not per-process proof. NumPy hugepage flag toggling alone did not eliminate the effect and should not be presented as the fix.

The current Flash path performs attention in one native call, avoids quadratic host intermediate arrays/mask construction and has far fewer host allocations. Its stable latency therefore does not rule out host allocation stalls in the baselines. It is also a different host execution path, so the current speedup includes integration/allocation savings.

## Conclusions and next work

1. Existing values are CPU-to-CPU forward measurements including host allocations and transfers; do not describe their ratios as isolated GPU kernel speedups.
2. CPU/NUMA allocation environment is a reproduced major cause of variation. We cannot reconstruct exact historical per-sample placement from existing metadata; original multi-second outliers may have additional scheduling/allocator causes.
3. For reproducible end-to-end timing, use a documented fixed CPU/NUMA placement, record relevant settings and repeat separate runs. CPU0 was faster in this environment, but is remote from the GPU; choosing the fastest observed CPU alone is not a general profiling methodology.
4. The proposal's transfer-excluded comparison requires a separately validated GPU-resident scope; the current host-array Flash API does allocations/copies internally and cannot be made resident by merely placing CUDA events around it.
5. Reducing redundant host copies/zero allocations and mask rebuilding would address baseline overhead but changes implementation behavior/performance; no such changes were authorized or made.

## Raw logs

- forward-timing-profile.log: cProfile, CPU time and faults.
- forward-timing-hugepages-ab.log: same-process hugepage flag ABAB, six repetitions per block, correctness passed.
- forward-timing-fresh-thp-off.log: fresh process with NUMPY_MADVISE_HUGEPAGE=0; correctness passed.
- forward-timing-cpu0-thp-on.log: CPU0 controlled diagnostic; correctness passed.
- forward-timing-cpu32-thp-on.log: CPU32 controlled diagnostic; correctness passed.
- forward-timing-host-only.log: NumPy-only allocation CPU0/32/0/32.

NumPy documents the hugepage configuration at https://numpy.org/doc/stable/reference/global_state.html . Its advice is import-time; the fresh-process test respects that. Runtime private toggles were exploratory and not proposed as production code.
