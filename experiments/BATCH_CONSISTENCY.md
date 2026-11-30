# FlashAttention batch consistency

Run the same FP32 Q/K/V sample alone and inside batches of 2, 32, and 128.
Use 8 heads, head width 32, and sequence lengths 39 and 65 with both causal
and unmasked attention. For each batch size, place the sample at the first,
middle, and last positions, skipping duplicate positions. The other items
are distinct random inputs. The script verifies that the embedded sample
matches the standalone input byte for byte.

The GPU run calls `Tensor.flash_attention` through the MiniTorch CUDA backend.
Compare the selected output against the standalone output on both batched
calls. Compare the entire batched output between calls to check repeatability
with the same inputs. The report also compares the standalone output with
explicit PyTorch FP64 attention on the CPU.

Batch comparisons use `atol=1e-6` and `rtol=1e-5`. The FP64 comparison uses
`atol=2e-4` and `rtol=2e-3`. The JSON records bitwise equality separately from
numerical agreement. This check covers forward attention output with fixed
inputs and no dropout.

## Run on Linux with a CUDA GPU

From the project root with the backward-validation environment active:

```bash
bash -e compile_cuda.sh
python experiments/check_flash_batch_consistency.py
```

On the existing Runpod environment, `source /workspace/activate-flash.sh`
activates Python, puts `nvcc` on the path, and enters the project directory.
Copy the new script into the Pod's `experiments` directory or use a checkout
that includes it. The script prints the path to the generated `results.json`.
The report includes the input hashes, error metrics, source and compiled
library hashes, and GPU environment.

## Check the harness on a CPU

```bash
python experiments/check_flash_batch_consistency.py --cpu-only
```

The CPU run uses PyTorch attention and reports
`cpu_harness_passed_gpu_not_run` when all checks pass.
