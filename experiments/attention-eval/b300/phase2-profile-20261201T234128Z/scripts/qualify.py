"""Validate the profile build, selected inputs, numeric paths, and actual SDPA dispatch."""

import argparse
from collections import Counter
import importlib.metadata
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source/benchmark_attention"))
from bench import GROUPS, Native, Operation, cases, config_torch, digest, fingerprints, inputs, read, save, torch
from check_dispatch import trace
from validation import validate

SHAPES = ((1, 39), (1, 1024), (16, 1024), (1, 2048), (128, 39), (32, 2048))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("private_metadata", type=Path)
    args = p.parse_args()
    config_torch()
    assert sorted(os.sched_getaffinity(0)) == [64]
    assert torch.__version__ == "2.8.0+cu128"
    assert importlib.metadata.version("numpy") == "2.3.5"
    assert torch.cuda.get_device_capability() == (10, 3)
    assert torch.cuda.mem_get_info()[0] > 40 * 2**30
    native = Native(args.build)
    archive = read(args.manifest)
    fp64 = []
    counts = Counter()
    for case in cases(archive["base_seed"]):
        report = validate(native, case, True, {})
        assert len(report["paths"]) == 8
        for path, result in report["paths"].items():
            status = result["status"]
            counts[status] += 1
            assert status == "passed" or (
                status == "unsupported" and case["shape"][-1] == 1 and path.endswith("/efficient")
            ), (case, path, result)
        fp64.append(report)
    assert counts == {"passed": 212, "unsupported": 4}, counts
    save(args.output / "fp64.json", {"reports": fp64, "counts": dict(counts)})
    print("FP64 gate:", dict(counts), flush=True)
    dispatch = {}
    index = {item["case"]["name"]: item for item in archive["cases"]}
    for b, n in SHAPES:
        tag = f"b{b}-n{n}"
        record = index[tag]
        case = record["case"]
        arrays = inputs(case)
        assert fingerprints(arrays) == record["inputs_sha256"], tag
        report = validate(native, case, False, {}, arrays)
        save(args.output / f"{tag}.json", report)
        assert len(report["paths"]) == 8 and all(
            item["status"] == "passed" for item in report["paths"].values()
        ), tag
        for scope, phase in GROUPS:
            for method in ("math", "efficient"):
                operation = Operation(native, method, arrays, case["causal"], scope, phase)
                dispatch[f"{tag}/{method}/{scope}/{phase}"] = trace(operation, method)
                del operation
                torch.cuda.empty_cache()
        save(args.output / "dispatch.json", dispatch)
        print(tag, "8 numeric paths and 10 dispatch checks passed", flush=True)
    assert len(dispatch) == 60
    props = torch.cuda.get_device_properties(0)
    maps = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                   if any(name in line for name in ("libcuda", "libcupti", "libnvrtc", "libcublas", "libtorch_cuda"))})
    packages = {name: importlib.metadata.version(name) for name in
                ("torch", "numpy", "nvidia-cuda-runtime-cu12", "nvidia-cuda-cupti-cu12", "nvidia-cublas-cu12")}
    save(args.private_metadata, {"library_maps": maps, "torch_config": torch.__config__.show()})
    save(args.output / "qualification.json", {
        "shapes": SHAPES, "fp64": dict(counts), "fp32_method_interface_pairs": 48,
        "dispatch_checks": len(dispatch), "torch_libraries": [Path(p).name for p in maps],
        "package_versions": packages, "sm_count": props.multi_processor_count,
        "device_memory_bytes": props.total_memory, "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "input_manifest_sha256": digest(args.manifest),
        "build_sha256": {p.name: digest(p) for p in sorted(args.build.glob("*.so"))},
    })


if __name__ == "__main__":
    main()
