# Targeted six-method CPU-to-CPU attention benchmark

The experiment uses only B/N = 1/39, 1/512, 1/1024, 16/512 and 128/39. Q, K,
V, dO, O, dQ, dK and dV are contiguous FP32 NumPy arrays in B/H/N/D order
with H=8 and D=32. Attention is causal, scaled by 1/sqrt(D), with zero
dropout. The campaign disables TF32 and CPU/CUDA autocast. It verifies
the four input hashes for every shape against `inputs-pinned.json`.
Inputs match the archived H100 Phase 1 shapes byte-for-byte.

## Methods and measurement

- Unfused and HW4 call the two branches of the archived
  `baseline/hw4/minitorch/modules_transfomer.py` attention function
  with the original CUDA backend and autograd. The adapter bypasses layer
  construction and binds the original mask method to the attention fields.
  It wraps Q/K/V, transposes K as expected by HW4, and converts the
  course output and upstream gradient between the public and course layouts.
  PyCUDA uses the CUDA primary context, shared with PyTorch.
- Flash V1 and V2 use their original host launchers. Each uses its own
  forward normalization state with the same native backward kernel.
- PyTorch performs one forced SDPA backend per call. Validation records
  the CPU-side ATen operators for both forward and backward. Math
  backward is composed autograd. Efficient has a dedicated backward operator.
- Forward includes Q/K/V handoff and returns O. Backward prepares fresh
  training forward state outside the measured interval, starts from CPU dO
  and that saved state, and returns CPU dQ/dK/dV. Forward-plus-backward
  returns O and all three CPU gradients. SDPA preserves GPU-resident saved
  state between forward and backward. The native Flash and HW4 host
  interfaces store state on the CPU and perform their native transfers.
  CPU preparation of random inputs, adapter construction and backend policy
  selection are outside the timing interval. There are no projections,
  LayerNorm, optimizer steps or model updates.
- CPU wall timing uses perf_counter_ns with a CUDA synchronization before
  and after each call. Each of three fresh processes runs six rotating
  warmup rounds and then the matched count of timed rounds per cell. Method
  order is cyclic within each round, with different offsets across cases,
  operations and repetitions. Quantiles pool samples across repetitions.
- The short pilot includes 12 recorded rounds per cell. The sample plan
  divides the ~6900 s timing target equally across eligible cells and
  repetitions, using pilot p80 complete round cost including any backward
  preparation. Counts round down to multiples of six (minimum 24).
  Pilot samples are excluded from the reported latency percentiles.
- Validation uses explicit causal attention and autograd in CPU FP64, one
  batch item at a time, with pointwise atol=2e-4 and rtol=2e-3. Each method
  and operation is independently gated on all expected tensors. Invalid
  cells carry failure records and are excluded from speedup comparisons.
- Memory uses a separate process and measured-operation boundary, with
  CUPTI MEMORY2 driver events scoped to the current CUDA context. It records
  one warmed capture per method and operation. It clears the Torch cache
  before warming each measurement and preserves it for capture.
  Backward state is prepared outside capture. Only allocations issued in
  the window contribute to the peak. Torch's active and reserved allocator
  deltas are reported separately. A Torch zero requires unchanged nonzero
  reservation and positive active increase, with successful native
  calibration before and after. This metric excludes already allocated
  memory, persistent context and module overhead, and host memory.
- These are attention-call timings and incorporate each implementation's
  host/device transfers and CPU work. They are not direct kernel or
  GPU-resident benchmarks. The FP64 reference measures FP32 numerical agreement
  on the five pinned inputs. Wall duration of GPU workers is separate from
  cumulative sampled call duration and GPU kernel-active time.

## Reproduction on H100 and B300

Use the source archive, which preserves the repository-relative paths, or
checkout the recorded base commit plus this directory. Verify the archive
SHA-256 and, after extraction, run `sha256sum -c SOURCES.sha256`. Use
Linux, Python 3.12 for the H100 environment, a CUDA-capable PyTorch install,
and G++, CUDA headers including cuBLAS and cuRAND, nvcc and CUPTI.
Torch 2.8.0+cu128 is pinned where available. Exact installed H100 package
versions are in the run's `environment.txt`.

```bash
python3 -m venv --system-site-packages ~/.venv-targeted-attention
source ~/.venv-targeted-attention/bin/activate
# Install this wheel only if the matching CUDA build is absent.
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
python -m pip install -c benchmark_attention_targeted/constraints.txt -r benchmark_attention_targeted/requirements.txt
python -c 'import torch; assert torch.__version__ == "2.8.0+cu128"; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
gpu_dir=h100-nvl                   # Set b300 on B300.
run="$PWD/experiments/attention-eval/$gpu_dir/targeted-six-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$run"
nvidia-smi topo -m
taskset -pc "$$"
gpu_cpu=4                         # Choose an allowed GPU-local CPU; 4 was used on this H100.
bash benchmark_attention_targeted/build.sh "$run" > "$run/build.log" 2>&1
bash benchmark_attention_targeted/campaign.sh "$run" "$gpu_cpu" 6900 pilot > "$run/pilot-execution.log" 2>&1
bash benchmark_attention_targeted/campaign.sh "$run" "$gpu_cpu" 6900 measure > "$run/measurement-execution.log" 2>&1
python benchmark_attention_targeted/summarize.py "$run"
```

Use the B300 nvcc toolkit with generic `sm_103` support (12.9.86 in the
archived B300 campaign). Set `CUDA_HOME` to that toolkit. If separate CUPTI
is needed, set `CUPTI_HOME` to the directory containing its `include` and
`lib` or `lib64` subdirectories. The prior B300 run used CUPTI 13.2.86
with `EXPECTED_CUPTI_API=130202`; the standard CUDA 12.8 CUPTI returned
`CUPTI_ERROR_INVALID_DEVICE` on that host. If the nvcc toolkit lacks
course-source dependency headers, add the directory containing the pinned
toolkit's missing headers to `CPATH`. The build queries compute capability
and compiles the same native sources for the local device. Native binaries
from H100 are excluded from the source archive. Record B300 package,
toolkit, driver, CUPTI, topology and selected CPU details for comparison.

To match H100 sample counts on B300, run the B300 pilot first, keep the B300
plan under a separate name and place the saved H100 `sample-plan.json`
in the B300 run directory before starting `measure`. Read the B300 pilot
costs first to check that the H100 counts fit the B300 time budget. If B300
retains its own adaptive counts, record that difference in the comparison.
Either choice keeps counts matched across all methods within each GPU.

Each worker writes a completion marker. Rerun the appropriate campaign
command to resume. Completed timing cells are recognized by the raw round
count. Preserve an incomplete JSONL file in an incident subdirectory and
rerun that cell from round zero. Keep progress.md and execution logs local.
Summaries derive from saved artifacts and can be regenerated without CUDA.
