# PyTorch SDPA forward baseline

The baseline uses PyTorch's `scaled_dot_product_attention` on FP32 Q/K/V
with layout `[B,H,T,d]`. It uses the standard `1/sqrt(d)` scale, no dropout,
and the same causal setting as MiniTorch. The benchmark forces one PyTorch
backend per run and reports its name. `math` is the FP32 reference baseline.
`efficient` is an optional CUDA backend. PyTorch reports an error if the
requested backend cannot run the inputs.

## Run the comparison

From the project root in the Linux CUDA environment used for backward validation:

```bash
bash -e compile_cuda.sh
python experiments/benchmark_attention_forward.py --sdpa-backend math --suite sweep \
  --lengths 39 --warmup 1 --repeats 2
```

Use this short run to verify CUDA and output agreement. For a balanced timing run:

```bash
python experiments/benchmark_attention_forward.py --sdpa-backend math --suite train
python experiments/benchmark_attention_forward.py --sdpa-backend math --suite sweep \
  --sweep-batch-size 1 --lengths 39 128 512
```

`--suite train` uses B=128, H=8, T=39, d=32. The second command adds three
single-sample sizes. Both benchmark suites use causal attention. Omit
`--sdpa-backend` to run the original three methods.

The four paths receive identical prepared CPU tensors and produce contiguous
CPU output in `[B,T,H*d]`. Timing includes device transfers, allocations,
attention and head merging. It excludes projection layers, backward,
verification and setup. For SDPA, the backend context is set before timing,
autocast is disabled and FP32 matmul uses `highest` precision. By default the
four paths cycle through all 24 orders for the timed repetitions. Comparisons
against unfused MiniTorch run before timing and after each set of timed calls.
Results with a failed comparison do not get speedup ratios. Read
`results.json` for the backend, input hashes, raw timings and error metrics.

## Use from another benchmark

For an existing device-resident path, keep the inputs and output on the device:

```python
from experiments.pytorch_sdpa import sdpa_forward, sdpa_policy

with sdpa_policy("math"):
    output = sdpa_forward(q, k, v, causal=True)
```

For a CPU-to-CPU comparison, use `prepare_sdpa_host_call((q, k, v),
device=..., causal=True)` on contiguous NumPy FP32 arrays to get a zero-argument
callable. Enter `sdpa_policy(...)` around the measurement loop. Keep the
timing scope consistent when comparing against another implementation.
