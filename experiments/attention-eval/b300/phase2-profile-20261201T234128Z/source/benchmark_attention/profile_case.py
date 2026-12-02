"""Capture one reproducible attention invocation for Nsight Systems."""

import argparse
from pathlib import Path

from bench import GROUPS, METHODS, Native, Operation, case_config, config_torch, digest, fingerprints, inputs, read, save
from validation import validate
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--scope", choices=("resident", "host"), required=True)
    parser.add_argument("--phase", choices=("forward", "backward", "training"), required=True)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--check-inputs-only", action="store_true")
    args = parser.parse_args()
    if (args.scope, args.phase) not in GROUPS or args.warmups < 0:
        parser.error("invalid phase/scope or warm-up count")
    archive = read(args.input_manifest)
    case = case_config(args.batch, args.length, archive["base_seed"])
    expected = next((row for row in archive["cases"] if row["case"] == case), None)
    arrays = inputs(case)
    hashes = fingerprints(arrays)
    if expected is None or hashes != expected["inputs_sha256"]:
        raise ValueError(f"Archived input fingerprint mismatch for {case['name']}")
    label = f"attention/{case['name']}/{args.method}/{args.scope}/{args.phase}"
    record = dict(case=case, label=label, method=args.method, scope=args.scope,
                  phase=args.phase, warmups=args.warmups, inputs_sha256=hashes)
    if args.check_inputs_only:
        save(args.metadata, record)
        return
    config_torch()
    record["build_sha256"] = {p.name: digest(p) for p in sorted(args.build_dir.glob("*.so"))}
    native = Native(args.build_dir)
    if args.validate_only:
        result = validate(native, case, False, {}, arrays)
        record["validation"] = result
        save(args.metadata, record)
        if len(result["paths"]) != 8 or any(
            item["status"] != "passed" for item in result["paths"].values()
        ):
            raise RuntimeError(f"Numerical validation failed for {case['name']}")
        return
    operation = Operation(native, args.method, arrays, case["causal"], args.scope, args.phase)
    with operation.policy():
        operation.check_eligibility()
        for _ in range(args.warmups):
            prepared = operation.prepare_backward() if args.phase == "backward" else None
            operation.run(prepared)
            torch.cuda.synchronize()
        prepared = operation.prepare_backward() if args.phase == "backward" else None
        torch.cuda.synchronize()
        with torch.cuda.profiler.profile(), torch.cuda.nvtx.range(label):
            output = operation.run(prepared)
            torch.cuda.synchronize()
    save(args.metadata, record)


if __name__ == "__main__":
    main()
