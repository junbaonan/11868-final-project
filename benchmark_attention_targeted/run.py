"""Workers for validation, pilot, independent repetitions, and CUPTI captures."""

import argparse
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from adapters import Attention, HostNative, METHODS, OPS, load_hw4

from benchmark_forward import memory_profile
from experiments.validate_flash_attention_backward import compare, inputs, reference

SHAPES = ((1, 39), (1, 512), (1, 1024), (16, 512), (128, 39))
NAMES = ("O", "dQ", "dK", "dV")
SYNC = torch.cuda.synchronize
WARMUP = 6
PILOT_ROUNDS = 12


def case_config(b, n, seed):
    return {"name": f"b{b}-n{n}", "shape": [b, 8, n, 32], "causal": True,
            "kind": "random", "seed": seed + b * 10000 + n,
            "atol": 2e-4, "rtol": 2e-3}


def config_torch():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.init()
    SYNC()


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def progress(message):
    print(message, flush=True)
    if path := os.environ.get("PROGRESS_LOG"):
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with Path(path).open("a") as log:
            log.write(f"\n- {stamp} — {message}\n")


def read(path):
    return json.loads(path.read_text())


def fingerprints(arrays):
    return {name: hashlib.sha256(array).hexdigest()
            for name, array in zip(("Q", "K", "V", "dO"), arrays)}


def prepare(attention, op):
    return attention.forward(training=True)[1] if op == "backward" else None


def verify_output(x, expected, case):
    return (compare(x, expected, case["atol"], case["rtol"])
            if x.dtype == np.float32 and x.flags.c_contiguous else
            {"passed": False, "reason": f"Expected contiguous FP32, got {x.dtype}, {x.strides}"})


def validate(run, case, arrays, methods):
    # Chunk only the reference to bound CPU double-precision graph memory.
    expected_chunks = [reference(*(x[i:i+1] for x in arrays), True)
                       for i in range(case["shape"][0])]
    expected = {name: np.concatenate([chunk[name] for chunk in expected_chunks])
                for name in NAMES}
    report = {"reference": "CPU FP64 explicit causal softmax/matmul and autograd",
              "case": case, "inputs_sha256": fingerprints(arrays), "methods": {}}
    for attention in methods:
        entry = report["methods"][attention.method] = {}
        for op in OPS:
            try:
                with attention.policy():
                    if attention.method in ("math", "efficient"):
                        # CPU activity records the ATen dispatch and autograd operator.
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                            actual = attention.run(op, prepare(attention, op))
                            SYNC()
                        names = sorted({event.key for event in prof.key_averages()
                                        if "scaled_dot_product" in event.key})
                        requested = "aten::_scaled_dot_product_attention_math"
                        if attention.method == "efficient":
                            requested = "aten::_scaled_dot_product_efficient_attention"
                        forward_ops = {n for n in names if n.startswith("aten::_scaled_dot_product")
                                       and not n.endswith("_backward")}
                        dispatch_ok = forward_ops == {requested}
                        if attention.method == "efficient" and op != "forward":
                            dispatch_ok &= f"{requested}_backward" in names
                        entry.setdefault("dispatch", {})[op] = {
                            "passed": dispatch_ok, "requested": requested, "operators": names}
                    else:
                        actual = attention.run(op, prepare(attention, op))
                        SYNC()
                quantities = {"forward": NAMES[:1], "backward": NAMES[1:], "training": NAMES}[op]
                metrics = {n: verify_output(x, expected[n], case)
                           for n, x in zip(quantities, actual, strict=True)}
                ok = all(m["passed"] for m in metrics.values())
                ok &= entry.get("dispatch", {}).get(op, {}).get("passed", True)
                entry[op] = {"passed": ok, "metrics": metrics}
            except Exception:
                entry[op] = {"passed": False, "error": traceback.format_exc()}
            print(case["name"], attention.method, op, entry[op]["passed"], flush=True)
    if fingerprints(arrays) != report["inputs_sha256"]:
        raise RuntimeError("A method modified shared CPU inputs")
    save(run / "correctness" / f'{case["name"]}.json', report)


def time_call(attention, op):
    overall = time.perf_counter_ns()
    with attention.policy():
        state = prepare(attention, op)
        SYNC()
        start = time.perf_counter_ns()
        output = attention.run(op, state)
        SYNC()
        elapsed = time.perf_counter_ns() - start
    return elapsed / 1e6, (time.perf_counter_ns() - overall) / 1e6


def ordered(methods, offset):
    offset %= len(methods)
    return methods[offset:] + methods[:offset]


def sample(run, case, methods, mode, rep, shape_index):
    eligible = read(run / "correctness" / f'{case["name"]}.json')["methods"]
    for op_index, op in enumerate(OPS):
        valid = [a for a in methods if eligible[a.method][op]["passed"]]
        if not valid:
            continue
        count = (PILOT_ROUNDS if mode == "pilot" else
                 read(run / "sample-plan.json")["cells"][case["name"]][op]["samples_per_method_rep"])
        offset = rep * 2 + shape_index + op_index
        for i in range(WARMUP):
            for attention in ordered(valid, offset + i):
                time_call(attention, op)
        path = run / mode / f'rep{rep}-{case["name"]}-{op}.jsonl'
        if path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            if len(rows) == count:
                continue
            raise RuntimeError(f"Preserve and move incomplete raw file before resuming: {path}")
        path.parent.mkdir(exist_ok=True)
        with path.open("x", buffering=1) as raw:
            begin = last_update = time.monotonic()
            for i in range(count):
                round_start = time.perf_counter_ns()
                calls = []
                for attention in ordered(valid, offset + i):
                    elapsed, cost = time_call(attention, op)
                    calls.append({"method": attention.method, "ms": elapsed, "cost_ms": cost})
                raw.write(json.dumps({"round": i, "calls": calls,
                                      "round_wall_ms": (time.perf_counter_ns()-round_start)/1e6}) + "\n")
                now = time.monotonic()
                if now - last_update >= 60:
                    progress(f'{mode} rep{rep} {case["name"]} {op} {i+1}/{count} rounds, '
                             f'elapsed={now-begin:.1f}s eta={(now-begin)*(count-i-1)/(i+1):.1f}s')
                    last_update = now
        progress(f'{mode} rep{rep} {case["name"]} {op} finished {count} rounds '
                 f'in {time.monotonic()-begin:.2f}s. Raw: {path}.')


def plan(run, target):
    cells = {}
    files = sorted((run / "pilot").glob("*.jsonl"))
    cost_by_cell = {}
    for path in files:
        _, b, n, op = path.stem.split("-")
        costs = [json.loads(line)["round_wall_ms"] / 1e3 for line in path.read_text().splitlines()]
        cost_by_cell[(f"{b}-{n}", op)] = {
            "median_round_s": statistics.median(costs),
            "p80_round_s": float(np.percentile(costs, 80))}
    if not cost_by_cell:
        raise RuntimeError("Pilot has no eligible samples")
    # Equal wall-budget per shape/operation. Round down to a multiple of six to
    # balance order positions.
    cell_budget = target / (3 * len(cost_by_cell))
    for (shape, op), estimates in cost_by_cell.items():
        count = max(24, 6 * math.floor(cell_budget / estimates["p80_round_s"] / 6))
        cells.setdefault(shape, {})[op] = {**estimates, "samples_per_method_rep": count}
    save(run / "sample-plan.json", {
        "rule": "Equal wall budget per eligible cell and repetition, divided by pilot p80 round time "
                "including preparation, rounded down to a multiple of six with minimum 24.",
        "target_s": target, "repetitions": 3, "warmup_rounds_per_cell": WARMUP,
        "pilot_rounds_per_cell": PILOT_ROUNDS, "cells": cells,
        "projected_s": 3 * sum(x["p80_round_s"] * x["samples_per_method_rep"]
                               for ops in cells.values() for x in ops.values())})


def capture(tracker, attention, op):
    with attention.policy():
        warm = attention.run(op, prepare(attention, op))
        SYNC()
        del warm
        state = prepare(attention, op)
        SYNC()
        base_active, base_reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        try:
            output, metrics = tracker.measure(lambda: attention.run(op, state), SYNC)
            metrics["status"] = "device_allocations_observed"
        except RuntimeError as error:
            if (str(error) != "No device allocation events captured; refusing to report zero memory"
                    or attention.method not in ("math", "efficient")
                    or not base_reserved or torch.cuda.max_memory_reserved() != base_reserved
                    or torch.cuda.max_memory_allocated() <= base_active):
                raise
            metrics = {"status": "verified_torch_allocator_reuse", "peak_live_bytes": 0,
                       "allocation_count": 0}
        metrics.update(torch_base_active_bytes=base_active,
                       torch_base_reserved_bytes=base_reserved,
                       torch_peak_active_delta_bytes=torch.cuda.max_memory_allocated()-base_active,
                       torch_peak_reserved_delta_bytes=torch.cuda.max_memory_reserved()-base_reserved,
                       events=[{name: getattr(event, name) for name, _ in memory_profile.Event._fields_}
                               for event in tracker.lib.trace_events()[:tracker.lib.trace_count()]])
    return metrics


def memory(run, tracker, case, methods):
    eligible = read(run / "correctness" / f'{case["name"]}.json')["methods"]
    report = {}
    for attention in methods:
        report[attention.method] = {}
        for op in OPS:
            if not eligible[attention.method][op]["passed"]:
                metrics = {"status": "skipped_invalid"}
            else:
                try:
                    torch.cuda.empty_cache()
                    metrics = capture(tracker, attention, op)
                except Exception:
                    metrics = {"status": "failed", "error": traceback.format_exc()}
            report[attention.method][op] = metrics
            print(case["name"], op, attention.method, metrics["status"],
                  metrics.get("peak_live_bytes"), flush=True)
            save(run / "memory" / f'{case["name"]}.json', report)


def calibrate(run, tracker, attention, case, name):
    _, h, n, d = case["shape"]
    expected = 4 * (4 * int(np.prod(case["shape"])) + 2 * case["shape"][0] * h * n)
    metrics = capture(tracker, attention, "forward")
    passed = (metrics["peak_live_bytes"] == expected and metrics["allocation_count"] == 6
              and metrics["retained_bytes"] == 0 and metrics["captured_event_count"] == 12)
    save(run / f"memory-calibration-{name}.json",
         {"expected_bytes": expected, "expected_allocations": 6, "passed": passed, "metrics": metrics})
    if not passed:
        raise RuntimeError("CUPTI Flash forward allocation calibration failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "pilot", "plan", "timing", "memory", "calibrate"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--repetition", type=int, choices=range(3), default=0)
    parser.add_argument("--target-seconds", type=float, default=6900)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    if args.mode == "plan":
        plan(run, args.target_seconds)
        return
    assert os.environ.get("NVIDIA_TF32_OVERRIDE") == "0", "Set NVIDIA_TF32_OVERRIDE=0 before launch"
    config_torch()
    os.chdir(run / "build")
    sys.path.insert(0, str(ROOT / "baseline/hw4"))
    hw4 = load_hw4()
    native = HostNative(run / "build")
    tracker = None
    if args.mode in ("memory", "calibrate"):
        cdll = ct.CDLL
        with (patch.object(memory_profile, "build_tracker", return_value=run / "build/memory_trace.so"),
              patch.object(ct, "CDLL", side_effect=lambda path: cdll(
                  path, mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND))):
            tracker = memory_profile.Tracker()
        revision = ct.c_uint32()
        tracker.check(tracker.lib.cuptiGetVersion(ct.byref(revision)))
        libraries = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                            if "libcupti.so" in line})
        print(f"CUPTI API revision {revision.value}. Mapped libraries: {libraries}", flush=True)
        if expected := os.environ.get("EXPECTED_CUPTI_API"):
            assert revision.value == int(expected), (revision.value, expected)
    cases = [case_config(*shape, 11111) for shape in SHAPES]
    manifest = []
    started = time.monotonic()
    with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
        for index, case in enumerate(cases):
            arrays = inputs(case)
            item = {"case": case, "inputs_sha256": fingerprints(arrays)}
            manifest.append(item)
            pinned_inputs = ROOT / "benchmark_attention_targeted/inputs-pinned.json"
            if pinned_inputs.is_file() and item != read(pinned_inputs)[index]:
                raise RuntimeError(f'Input fingerprint mismatch: {case["name"]}')
            methods = [Attention(m, arrays, native, hw4) for m in METHODS]
            if tracker and index == 0:
                calibrate(run, tracker, methods[2], case,
                          "pilot" if args.mode == "calibrate" else "before")
                if args.mode == "calibrate":
                    return
            if args.mode == "validate":
                validate(run, case, arrays, methods)
            elif args.mode == "memory":
                memory(run, tracker, case, methods)
            else:
                sample(run, case, methods, args.mode, args.repetition, index)
        if tracker:
            case = cases[0]
            calibrate(run, tracker, Attention("v1", inputs(case), native, hw4), case, "after")
    if args.mode == "validate":
        save(run / "input-manifest.json", manifest)
    print(f"{args.mode} worker wall seconds {time.monotonic()-started:.3f}", flush=True)


if __name__ == "__main__":
    main()
