# B300 Phase 2 CUDA profiling

This experiment profiles the 11-868 FP32 causal attention workloads on NVIDIA B300 SXM6 PC. V1, V2, Math SDPA, and Efficient SDPA use H=8, D=32, the original packed tensors, explicit backend policy, zero dropout, and TF32 disabled. The H100 Phase 2 worker and event validator are snapshotted in `source/benchmark_attention/`. The repository CUDA source is unchanged.

## Evidence

- `analysis/findings.md` gives the report and figure captions. Figures are in `analysis/figures/` as vector PDF and 300 dpi PNG.
- `nsys/events/` contains allowlisted event tables and the validator result for each capture. `nsys/event-group-summary.csv` summarizes per-capture kernel, CUDA API, and copy events. The table's summed event durations can double-count overlap.
- `analysis/profile-summary.csv` describes 128 B300 traces. `analysis/matched-h100-b300-profiles.csv` joins 68 identical case names and repeat identifiers across the GPUs. `analysis/kernel-events-attributed.csv` and `analysis/recorded-gpu-gaps.csv` detail correlated launches and gaps. Launch end can follow kernel start when the CUDA API call and GPU execution overlap.
- `metadata/validation/` stores FP64 and FP32 correctness and CPU ATen dispatch checks. `metadata/pilot-approved.json`, `metadata/capture-matrix.json`, `metadata/counter-probe.json`, and `metadata/artifact-verification.json` record gates, inventory, and counter access. Per-case metadata holds hashes and telemetry.
- `SHA256SUMS` verifies the Git-ready directory. `metadata/private-artifacts.json` links the private capture files to their hashes. The private package contains its own `SHA256SUMS-private`.

Uninstrumented medians are from the two Phase 1 full sweeps. Instrumented NVTX durations include profiler overhead. GPU kernel-active and copy-active times are interval unions computed separately. CUDA API categories can overlap one another and GPU work. The leading, interior and trailing gaps are the complement of recorded GPU work within NVTX. They include possible launch delays and CPU-side work. They do not quantify SM or device-wide idle time. Resident refers to inputs, state and output on the GPU. Host scope is an attention call from CPU arrays to CPU outputs, including its own allocations and transfers. Neither scope includes projections or a full model step.

## Resume or reproduce

The original capture and analysis scripts are under `scripts/`. Private storage is outside the checkout and has mode 0700. On the original instance, `/root/attention-eval-private/current` names that directory. Retain private input and binary provenance when resuming. On another pod, use a new timestamped directory and rerun setup and qualification before collecting comparable traces. Keep the raw directory separate when exporting or copying evidence. No archived virtual environment is required.

From the repository root, set the three paths to the experiment directory, its private sibling, and the historical B300 benchmark:

```bash
run="$PWD/experiments/attention-eval/b300/phase2-profile-20261201T234128Z"
priv="/root/attention-eval-private/phase2-profile-20261201T234128Z"
phase1="$PWD/experiments/attention-eval/b300/phase1-20261201T164827Z"
```

- Fresh setup uses `bash "$run/scripts/setup.sh" "$priv"` after creating private `build`, `tools`, `downloads`, `raw`, `home`, `tmp`, `cache`, and `config` directories. The CUDA 12.9 packages are taken from the verified Phase 1 handoff package cache. When unavailable, use the exact NVIDIA package versions listed in Phase 1's `toolkit/debs.sha256`. Run `prepare_profiler.sh` with `"$priv" nsys` and `"$priv" ncu` to stage pinned profiler binaries.
- Qualify via `taskset -c 64 env CUDA_VISIBLE_DEVICES=0 "$priv/venv/bin/python" -B "$run/scripts/qualify.py" "$priv/build" "$phase1/input-manifest.json" "$run/metadata/validation" "$priv/runtime-maps.json"`. Check GPU-local NUMA affinity and tool compatibility on the target pod.
- The selected binary is `"$priv/tools/opt/nvidia/nsight-systems/2025.6.3/bin/nsys"`, with tool ID `nsys-2025.6.3`. Write the path and ID on separate lines to `"$priv/selected-nsys"`. Run `capture.py pilot --private "$priv" --archive "$phase1" --nsys "$nsys" --tool-id nsys-2025.6.3` with the private Python. Check `metadata/pilot-approved.json` before running `bash "$run/scripts/run_campaign.sh" "$priv"`. The runner uses the archived ordering for repeats and resumes already validated cases, preserving the private capture and logs for each attempt.
- Regenerate comparison CSVs, figures and raw-to-CSV checks with `bash "$run/scripts/run_analysis.sh" "$priv"`. The figures and main comparison consume only the H100 archived tables, B300 Phase 1 summary, and validated B300 exports. The verifier also reads private files when checking raw-to-export equality. Use the exact commands and stage logs recorded in the project progress log.
- Verify a downloaded copy with `(cd "$run" && sha256sum -c SHA256SUMS)`. For the private unpacked experiment, use `(cd "$priv" && sha256sum -c SHA256SUMS-private)`. The private manifest excludes tool unpack trees and both venv/cache directories because setup recreates them.

## Rebuild figures on a Mac or CPU-only machine

Use Python 3 with Matplotlib 3.10.7 and NumPy 2.3.5 in a local environment. From the repository root, with `run` and `phase1` set as above, run:

```bash
python -B "$run/scripts/analyze.py" \
  --h100-phase1 experiments/attention-eval/h100-nvl/phase1-20261201T015719Z \
  --h100-phase2 experiments/attention-eval/h100-nvl/phase2-profile-20261201T160131Z \
  --b300-phase1 "$phase1"
```

This command consumes archived benchmark CSVs and exported timeline events. On macOS, use `shasum -a 256 -c SHA256SUMS` to check the original downloaded copy before regenerating figures in another copy. Small differences in font versions, plot libraries, embedded PDF timestamps, or the operating system can change figure bytes. The private Mac-download bundle includes a portable manifest. After extracting it into a private directory, run `shasum -a 256 -c SHA256SUMS-portable`. It also contains the full private manifest for the original GPU instance, including checksums for the NVIDIA .deb packages that can be re-downloaded.

## Differences from Phase 1 and H100

This B300 pod matches the Phase 1 driver, GPU model, compiler target, Torch wheel, NUMA placement, and source. Phase 2 uses Nsight Systems 2025.6.3.541 for timeline collection. The earlier B300 activity helpers used CUPTI 13.2.86 in separate workers. The H100 timeline used Nsight Systems 2025.1.1. Its capture semantics and kernel validation carry over. Different profiler versions, runtime behavior, compiler targets, operating clocks, PCIe links, and host platform limit architecture-only interpretations. The measurements do not include concurrent tenants' GPU activity.

NVIDIA counter controls denied the Nsight Compute probe with `ERR_NVGPUCTRPERM`. No measured achieved occupancy, HBM throughput or physical DRAM traffic is reported. The analytical forward roofline uses effective FLOPs divided by measured kernel duration; both arithmetic intensity axes and the FP32/HBM curves are modeling assumptions.
