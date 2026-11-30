# MiniTorch backward integration and correctness handoff

Base: `junbaonan/11868-final-project`, main commit
`46fa89e160d976c7b449f0a591ca2663b36e98f7` (backward kernel bug fix).
Prepared on 2026-11-30. Junbao's CUDA source is unchanged.

PSC is no longer available. These scripts target a Linux NVIDIA GPU machine,
including the teammate's RTX 4090. They do not require Slurm or allocate a GPU.
The assistant has not rented compute or executed CUDA validation.

## Step 1: connect backward

- `tensor_ops.py` exposes `flash_attention_bw` through TensorBackend.
- `cuda_kernel_ops.py` binds the existing host-array backward launcher. Its
  arguments are Q, K, V, O, m, l, dO, dQ, dK, dV, BH, T, d, causal, stream.
  The launcher allocates GPU buffers, copies inputs, runs both gradient kernels,
  copies gradients back, and synchronizes before returning. Errors are raised.
- `tensor_functions.py` saves packed forward inputs and statistics, calls
  backward with packed dO, and returns dQ/dK/dV plus zero for the causal flag.
  It rejects incompatible shapes/backends and dimensions outside the current
  positive-size, d <= 64 scope. The public Tensor API is unchanged.

`ctx.save_for_backward` stores Q/K/V, O, m and l, not a full attention matrix.
The current host-array framework stores these values on the CPU between calls;
this integration does not turn MiniTorch into a GPU-resident framework.

## Additional integration fix found in step 2

The existing `View.backward` reused a gradient's raw storage when restoring the
input shape. After `permute`, that storage order can differ from the logical
tensor order. It now calls `contiguous()` before restoring the shape.

A CPU regression reproduces this without FlashAttention: starting with shape
`[2,3,4]`, apply `view(2,2,6).permute(0,2,1)` and backpropagate distinct values.
Before the fix, 20 of 24 gradient entries were wrong (maximum absolute error 5).
After the fix, the regression and both CPU-backed attention-module checks pass.
No CUDA numerical conclusion follows from this CPU result.

## Step 2: compare gradients

`validate_flash_attention_backward.py` computes explicit attention with PyTorch
FP64 on the CPU, then uses `torch.autograd.grad` with the same dO supplied to the
project implementation. Q/K/V and dO are generated as FP32 first, then converted
to FP64 for the reference. The objective is `sum(O * dO)`; there is no batch mean,
dropout, or independently regenerated input in either path.

Each of 27 cases compares O, dQ, dK and dV through two paths:

1. Direct native forward/backward launchers, bypassing MiniTorch autograd.
2. `Tensor.flash_attention` and a scalar loss's `.backward()`, including
   non-contiguous Q/K/V views and propagation to their original leaf tensors.

Coverage: T=1,2,31,32,33,65,129; d=1,16,32,64; multiple batches and heads;
causal and non-causal masks; uniform scores; large logits; zero dO; and a
future-mask probe. Seeds and input hashes are recorded. These are synthetic
numerical tests, not translation data or performance measurements.

Two further cases check a complete small `MultiHeadAttention` module (both mask
modes), comparing its output, input gradient, and all Q/K/V/output projection
weight and bias gradients. Shape is B=2, T=5, embedding=16, H=2, with dropout zero.
They do not run an optimizer or establish full-model training correctness.

The fixed per-element criterion is `abs(actual-reference) <= atol + rtol*abs(reference)`.
Normal cases and modules use atol=2e-4, rtol=2e-3. Large-logit cases use
atol=rtol=2e-3. Tolerances are set before any GPU run and are not auto-relaxed.
Each result includes maximum absolute error, RMS error and worst error/tolerance
ratio; non-finite values or wrong shapes fail. GPU validation stops after the
first failing case, retaining earlier results and marking later cases not run.

## Actual verification status

- 4 CPU autograd wiring tests passed using an affine substitute for attention.
- 13 CPU validator tests passed: analytic identities, finite differences,
  reference-input reproducibility, error rejection, the view regression,
  CPU-backed Tensor/module execution, and failure reporting when no GPU exists.
- All 27 CPU FP64 reference calculations completed with finite outputs/gradients.
- Python syntax, Bash syntax, and diff whitespace checks passed.
- CUDA compilation, 4 GPU smoke cases, 27 native/Tensor cases and 2 GPU module
  cases remain NOT RUN. A successful CPU-only run reports
  `reference_ready_gpu_not_run`, never GPU `passed`.

The local checks used an isolated macOS Python 3.12 environment with NumPy 2.5.5,
Numba 0.68.1 and PyTorch 2.15.0. The handoff's minimal dependency file keeps the
project's existing pinned versions (NumPy 2.3.5, Numba 0.63.1, PyTorch 2.9.1,
PyCUDA 2025.1.2). The runner records the actual GPU environment; it does not
assume the local and GPU environments match.

## Run on a teammate's Linux GPU machine

Use a new directory for the source bundle, or apply the companion patch to a
clean checkout of the base commit. Do not overwrite ongoing teammate changes.
With an existing project-compatible Python environment, run from the repo root:

```bash
bash experiments/run_flash_backward_validation.sh
```

For a fresh environment, first have a working NVIDIA driver, CUDA development
toolkit (`nvcc`), C++ compiler and Python 3.12. A CUDA runtime-only image is not
enough to compile these sources. Then:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-backward.txt
bash experiments/run_flash_backward_validation.sh
```

No translation datasets, model downloads or dataset packages are needed. Native
Windows is not targeted; Linux or a suitably configured WSL2 environment is needed.
For cloud use, a Linux CUDA development image with SSH access fits this workflow.

The runner performs CPU checks, rebuilds all four libraries, runs the 4 GPU smoke
cases, then runs the reference comparisons. It stops on build/runtime/numerical
failure. The existing shared-primary-context helper is reused for PyCUDA/PyTorch
streams. This is host-array execution and is not a speed benchmark.

The printed `Reports:` directory contains:

- `environment.txt`, source hashes, build and test logs, `exit-code.txt`.
- `validation/results.json`: per-case status, errors, source/library hashes and
  actual environment, including failed/not-run cases.
- `validation/errors.csv`: a table of numerical error measurements.
- Failure `.npz` files when arrays are available, for reproducing the issue.

Return the entire report directory even if the run fails. If the smoke/build
stage fails, the validation subdirectory will not yet exist; the earlier logs
still identify the failing stage.

For CPU-only preparation on the Mac, without importing CUDA backends:

```bash
python experiments/check_flash_backward_wiring.py
python experiments/check_flash_backward_validation.py
python experiments/validate_flash_attention_backward.py --reference-only
```

`--list-cases` lists the planned numerical cases. An explicitly supplied `--output`
must be a new directory so previous reports cannot be silently overwritten.

## Remaining work and Git

GPU numerical validation is pending the teammate's run. Batch-size consistency
and a callable SDPA baseline are the next implementation steps. Performance
measurement remains Yutong's task. No full training or performance claims are made.

Local working branch: `codex/backward-integration` in the separate checkout.
The v2 source archive contains current source files, not Git metadata or compiled
libraries. Its companion patch can be checked with `git apply --check` and applied
with `git apply` to the base checkout. No commit or push has been performed;
those remain human operations under the repository README.
