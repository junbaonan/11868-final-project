"""Verify the ATen operators selected by the benchmark's forced SDPA policies."""
import argparse
from pathlib import Path
import sys

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "benchmark_attention"))

from bench import GROUPS, GRID, PILOT, case_config, config_torch, inputs, read, save
from adapters import Native, Operation

METHODS = ("math", "efficient")
EXPECTED_FORWARD = {
    "math": "aten::_scaled_dot_product_attention_math",
    "efficient": "aten::_scaled_dot_product_efficient_attention",
}
EFFICIENT_BACKWARD = "aten::_scaled_dot_product_efficient_attention_backward"


def trace(operation, method):
    with operation.policy():
        operation.check_eligibility()
        flags = {
            "math": torch.backends.cuda.math_sdp_enabled(),
            "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        }
        if flags != {name: name == method for name in flags}:
            raise RuntimeError(f"Unexpected enabled SDPA flags: {flags}")
        with profile(activities=[ProfilerActivity.CPU]) as capture:
            prepared = operation.prepare_backward() if operation.phase == "backward" else None
            values = operation.run(prepared)
            torch.cuda.synchronize()
        del prepared, values
    operators = sorted({event.key for event in capture.key_averages()
                        if "attention" in event.key or "softmax" in event.key})
    expected = {EXPECTED_FORWARD[method]}
    if operation.training and method == "efficient":
        expected.add(EFFICIENT_BACKWARD)
    required = expected - set(operators)
    unexpected = {name for name in operators
                  if ("_scaled_dot_product_" in name or "flash_attention" in name)
                  and name not in expected}
    if required or unexpected:
        raise RuntimeError(f"Missing operators {sorted(required)}, unexpected {sorted(unexpected)}, observed {operators}")
    return {"status": "passed", "enabled_backends": flags, "operators": operators}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "full"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    path = args.output / f"backend-dispatch-{args.stage}.json"
    if path.exists():
        rows = read(path)["rows"]
    else:
        rows = {}
    config_torch()
    native = Native(ROOT / "benchmark_attention/build/sm_103")
    for b, n in PILOT if args.stage == "pilot" else GRID:
        case = case_config(b, n, 11111)
        arrays = inputs(case)
        for scope, phase in GROUPS:
            for method in METHODS:
                key = f'{case["name"]}/{scope}-{phase}/{method}'
                if rows.get(key, {}).get("status") == "passed":
                    continue
                try:
                    op = Operation(native, method, arrays, True, scope, phase)
                    rows[key] = trace(op, method)
                    del op
                    torch.cuda.empty_cache()
                except (RuntimeError, ValueError) as error:
                    rows[key] = {"status": "failed", "reason": str(error)}
                save(path, {"stage": args.stage, "rows": rows})
                print(key, rows[key], flush=True)
    return int(any(row["status"] != "passed" for row in rows.values()))


if __name__ == "__main__":
    sys.exit(main())
