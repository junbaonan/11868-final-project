#!/usr/bin/env python3
"""Generate or verify deterministic saved attention inputs; requires NumPy."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

LENGTHS = (39, 64, 128, 256, 512, 1024, 2048, 4096)


def digest(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def inputs(name, shape, seed):
    offset = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed + offset)
    return seed + offset, {key: rng.normal(size=shape).astype(np.float32)
                           for key in ("q", "k", "v")}


def verify(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    for case in manifest["cases"]:
        _, expected = inputs(case["name"], case["shape"], manifest["base_seed"])
        with np.load(directory / case["file"], allow_pickle=False) as data:
            if set(data.files) != {"q", "k", "v"}:
                raise ValueError("Unexpected arrays")
            for key, regenerated in expected.items():
                value = data[key]
                assert list(value.shape) == case["shape"]
                assert value.dtype == np.float32 and np.isfinite(value).all()
                assert digest(value) == case["sha256"][key]
                assert np.array_equal(value, regenerated)
    print(f"PASS: {len(manifest['cases'])} cases, {3 * len(manifest['cases'])} arrays; shapes, dtype, finite values, hashes and regeneration verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS[:6]))
    parser.add_argument("--seed", type=int, default=11111)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.output)
        return
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if not args.lengths or any(n <= 0 for n in args.lengths) or len(set(args.lengths)) != len(args.lengths):
        parser.error("lengths must be unique positive integers")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "base_seed": args.seed,
                "numpy_version": np.__version__, "distribution": "independent standard normal",
                "layout": "B,H,N,D", "dtype": "float32", "causal": True,
                "recommended_warmup": 10, "recommended_timed_repeats": 50,
                "timing": "Load inputs before timing; reuse identical inputs across methods and repeats.",
                "cases": []}
    for length in args.lengths:
        name = f"length_{length}"
        shape = [1, 8, length, 32]
        seed, arrays = inputs(name, shape, args.seed)
        filename = name + ".npz"
        np.savez(args.output / filename, **arrays)
        manifest["cases"].append({"name": name, "shape": shape, "seed": seed,
            "file": filename, "causal": True,
            "current_three_way_supported": length <= 1024,
            "sha256": {key: digest(value) for key, value in arrays.items()}})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    verify(args.output)


if __name__ == "__main__":
    main()
