# H100 NVL and B300 attention benchmark

Verification status **passed**. The B300 comparison includes 640 rows, 158,280 timed calls, 160 archived sampling plans, and 320 forced-backend dispatch checks.

| Scope | V1 | V2 | Math SDPA | Efficient SDPA |
|---|---:|---:|---:|---:|
| Resident forward | 1.11× (32/32) | 1.27× (32/32) | 1.64× (32/32) | 1.53× (32/32) |
| Resident backward | 1.35× (32/32) | 1.35× (32/32) | 1.85× (32/32) | 1.54× (32/32) |
| Resident forward + backward | 1.24× (32/32) | 1.34× (32/32) | 1.72× (32/32) | 1.60× (32/32) |
| Host forward | 1.14× (32/32) | 1.30× (32/32) | 1.55× (32/32) | 1.58× (32/32) |
| Host forward + backward | 1.28× (32/32) | 1.38× (32/32) | 1.57× (32/32) | 1.69× (32/32) |

Cells show the geometric mean of H100 median divided by B300 median and the number of matched shapes where B300 was faster. Each available shape has equal weight.

## Selected latency medians

| B, N | Scope | H100 V1 / V2 / Math / Efficient (ms) | B300 V1 / V2 / Math / Efficient (ms) |
|---|---|---:|---:|
| 1, 39 | Resident forward | 0.5072 / 0.2894 / 0.1328 / 0.0179 | 0.4471 / 0.2332 / 0.0632 / 0.0137 |
| 1, 2048 | Resident forward | 242.1175 / 9.1304 / 0.7306 / 0.2955 | 219.1686 / 7.5519 / 0.5189 / 0.1961 |
| 16, 512 | Resident backward | 29.3607 / 29.2834 / 0.6273 / 0.4818 | 25.4670 / 25.5642 / 0.3973 / 0.3788 |
| 32, 2048 | Resident forward + backward | 1639.0223 / 1519.8253 / 52.5756 / 17.4363 | 813.2637 / 654.1229 / 24.2032 / 10.8326 |
| 128, 39 | Host forward + backward | 7.3279 / 7.3087 / 3.2035 / 4.8104 | 5.1902 / 5.1724 / 2.3469 / 3.1078 |
| 16, 1024 | Host forward + backward | 218.5397 / 171.3127 / 57.3507 / 73.3834 | 157.5414 / 113.3792 / 27.2289 / 33.1515 |

## Scaling and anomalies

- H100 resident forward latency grew 150.4× for V1, 15.0× for V2, 5.4× for Math SDPA, 12.1× for Efficient SDPA from N=128 to N=2048 at B=1. From B=1 to B=32 at N=512 it grew 1.1× for V1, 4.5× for V2, 9.2× for Math SDPA, 5.3× for Efficient SDPA.
- H100 resident V2 forward was faster in 32/32 shapes and 4.46× faster by geometric mean. The speedup was 26.52× at B1/N2048 and 1.01× at B128/N39. At B16/N512, the resident shared-backward V1/V2 time ratio was 1.003×.
- H100 host-to-resident latency ratios have geometric means of 2.69× for forward and 2.87× for training, pooled across matched method/shape pairs. These scopes can differ in allocation, synchronization, transfer, and preparation.
- H100 had 28/256 host and 16/384 resident rows with a repetition-median max/min ratio above 1.25. Its highest host ratio was 11.15× at b16-n1024 host forward + backward for V2. Repetition medians were [167.3006615, 1865.4454675000002, 171.302912] ms.
- H100 maximum incremental driver peak was 17.41 GiB for Math SDPA at b32-n2048, resident backward.
- B300 resident forward latency grew 152.5× for V1, 15.3× for V2, 8.0× for Math SDPA, 10.9× for Efficient SDPA from N=128 to N=2048 at B=1. From B=1 to B=32 at N=512 it grew 1.1× for V1, 4.1× for V2, 11.2× for Math SDPA, 4.8× for Efficient SDPA.
- B300 resident V2 forward was faster in 32/32 shapes and 5.07× faster by geometric mean. The speedup was 29.02× at B1/N2048 and 1.04× at B128/N39. At B16/N512, the resident shared-backward V1/V2 time ratio was 0.996×.
- B300 host-to-resident latency ratios have geometric means of 2.68× for forward and 2.85× for training, pooled across matched method/shape pairs. These scopes can differ in allocation, synchronization, transfer, and preparation.
- B300 had 3/256 host and 1/384 resident rows with a repetition-median max/min ratio above 1.25. Its highest host ratio was 1.35× at b8-n2048 host forward + backward for Efficient SDPA. Repetition medians were [34.0628895, 26.975637499999998, 36.5130825] ms.
- B300 maximum incremental driver peak was 17.41 GiB for Math SDPA at b32-n2048, resident backward.

The largest matched speedup was 2.92× at b8-n2048 host forward + backward for V2. The lowest was 1.05× at b32-n2048 resident forward for V1. See the repetition spreads in the comparison CSV before using extremes as headline results.

## Interpretation

The H100 used 2.8.0+cu128 and the B300 used 2.8.0+cu128. The native compiler target, toolkit and driver differ. The RunPods also differ in CPU and topology. The ratios measure the two observed systems. Use resident results for the closest comparison to GPU execution, and host results for the CPU-to-CPU API.

V2 exposes a query-tile dimension to the grid and writes final row statistics once. Higher scheduling parallelism is a plausible explanation for V2 gains at long sequences and small batches. Revisited K/V tiles and the storage used for per-thread arrays may explain some shape sensitivity. This benchmark does not measure occupancy, local spills or DRAM bytes. Both V1 and V2 use the same gradient kernels.

CUPTI active duration is a single-call union of kernel intervals. CUDA-event spans can include intervals between kernels and host wall times also include data movement. Incremental allocation peaks describe new driver allocations over the warmed baseline. Torch reservation, active tensor bytes, and DRAM traffic have distinct meanings. Memory or latency differences are not direct evidence of bandwidth utilization.

## Poster and report evidence

- B1/N2048 shows the forward effect of query parallelism. B300 V2 is 29.02× faster than B300 V1, while Efficient SDPA still takes 0.1961 ms versus V2's 7.5519 ms. At B128/N39 V1 and V2 are within 4% on B300. For B1/N2048, V1 launches eight CTAs and V2 launches 512 by construction. This makes the shape an informative candidate for testing the parallelism hypothesis in a later phase.
- At B8/N2048 host-combined V2, the largest H100-to-B300 latency gain is 2.92× (614.77 → 210.54 ms). Its separate kernel-active ratio is 1.49× (295.88 → 198.35 ms). At B1/N2048 resident-forward V2 the latency and active ratios both round to 1.21×. These comparisons show how the reported gain depends on the measurement boundary.
- Efficient SDPA has the lowest resident-forward median on both GPUs for all 32 shapes. On B300 it also wins 31/32 resident combined cases and 21/32 resident backward cases. Math wins the remaining cases in those scopes. The native V1/V2 backward medians are essentially tied across the grid, consistent with both paths launching the same two gradient kernels. All 640 matched captures have the same number of kernels on both GPUs, including the SDPA captures.
- At B32/N2048, resident training used 532 MiB for each native implementation, 790 MiB for Efficient SDPA and 17,830 MiB for Math on both GPUs. The roughly 33.5× Math/native difference matches the expected storage contrast between a materialized attention matrix and online statistics. Resident-forward native Torch active deltas match at 260 MiB, while incremental driver allocations are 276 MiB on H100 and 256 MiB on B300. The allocator baselines distinguish these two metrics.

### Anomaly context

All three B300 host rows above the 1.25 repetition-spread threshold are Efficient SDPA combined. Their second repetition was the quickest. Those cases showed shifts across the repetition distributions with zero samples above twice the pooled median. The largest resident spread occurred for B16/N128 Math combined, where four first-repetition samples exceeded twice the pooled median. The host telemetry sampled only 3 of the 12 affected case-repetition windows, and the observed GPU-active clocks were 2,032 MHz. B300 sampled memory pressure was 0.00 at the reported precision. The available observations are insufficient to identify the cause. The H100 B16/N1024 host-V2 outlier remains in the archived raw data. Its run log records nearby host pressure as contemporaneous evidence.

### Next experimental phase

Use B1/N2048 and B128/N39 to test the V1/V2 parallelism and launch-overhead hypotheses. Use B32/N2048 to examine shared backward and memory traffic after confirming hardware-counter access. If the poster will make claims about host latency or architecture in isolation, first repeat representative cases under matched host and compiler conditions. The current results support system-level and scope-specific comparisons.

## Artifacts

- [Matched measurements](h100-vs-b300.csv), [speedup by scope and method](speedup-by-method-scope.csv), [selected shapes](selected-shapes.csv), [host versus resident](host-vs-resident.csv), and [variable timing rows](variable-rows.csv).
- [Sequence scaling](figures/resident-forward-sequence.pdf), [batch scaling](figures/resident-forward-batch.pdf), [training scaling](figures/resident-training-sequence.pdf), [cross-GPU speedups](figures/cross-gpu-speedup.pdf), and [peak device memory](figures/largest-shape-memory.pdf).
