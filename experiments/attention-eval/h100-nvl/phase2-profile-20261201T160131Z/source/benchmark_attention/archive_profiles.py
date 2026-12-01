"""Verify preserved Nsight artifacts and publish only checked CSVs and tool logs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def matches_secret(path, secrets):
    return any(value in path.read_bytes() for value in secrets)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--nsys", required=True, type=Path)
    cli.add_argument("--analysis-cpu", default="48")
    args = cli.parse_args()
    run = args.run.resolve()
    private = Path((run / "metadata/scratch-path.txt").read_text().strip())
    if private.stat().st_mode & 0o077:
        raise PermissionError("Raw profiling directory must be private")
    event_dirs = sorted((run / "nsys/events").iterdir())
    if len(event_dirs) != 68 or not all((p / "validation.json").is_file() for p in event_dirs):
        raise ValueError("Expected exactly 68 validated event exports")

    secrets = {value.encode() for name, value in os.environ.items()
               if len(value) >= 8 and re.search("TOKEN|SECRET|PASS|KEY|CREDENTIAL|AUTH|COOKIE", name, re.I)}
    stats = private / "stats"
    stats.mkdir(exist_ok=True)
    env = dict(HOME=str(private / "home"), TMPDIR=str(private / "tmp"),
               PATH="/usr/bin:/bin", LC_ALL="C.UTF-8")
    public = run / "nsys/stats"
    public.mkdir(exist_ok=True)
    raw_inventory, protected_databases, exported = {}, 0, 0
    for path in event_dirs:
        tag = path.name
        raw = [private / f"{tag}{ext}" for ext in (".nsys-rep", ".sqlite", ".log", "-export.log")]
        if not all(p.is_file() for p in raw):
            raise FileNotFoundError(f"Incomplete private raw artifacts for {tag}")
        protected_databases += matches_secret(raw[1], secrets)
        raw_inventory[tag] = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in raw}
        tool_log = stats / f"{tag}.log"
        if not all((stats / f"{tag}_{name}.csv").is_file() for name in (
            "cuda_gpu_kern_gb_sum", "cuda_gpu_mem_time_sum", "cuda_gpu_mem_size_sum", "cuda_api_sum"
        )):
            with tool_log.open("w") as output:
                subprocess.run(["taskset", "-c", args.analysis_cpu, str(args.nsys), "stats",
                                "--report", "cuda_gpu_kern_gb_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum",
                                "--format", "csv", "--output", str(stats / tag), str(raw[1])],
                               env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
        sources = sorted(stats.glob(f"{tag}_*.csv"))
        if len(sources) != 4:
            raise ValueError(f"Unexpected number of stats CSVs for {tag}")
        for source in sources:
            if matches_secret(source, secrets):
                raise ValueError(f"Sensitive data detected in stats CSV for {tag}")
            shutil.copy2(source, public / source.name)
            exported += 1
        for source, suffix in zip([raw[2], raw[3], tool_log], ["capture", "export", "stats"]):
            if not matches_secret(source, secrets):
                shutil.copy2(source, public / f"{tag}-{suffix}.log")

    write_json(run / "metadata/raw-artifact-manifest.json", {
        "access": "private raw reports and full SQLite exports retain environment metadata",
        "private_directory": str(private), "captures": raw_inventory,
    })
    checked = [p for p in run.rglob("*") if p.is_file() and
               not p.is_relative_to(run / "build/venv")]
    matches = [p.relative_to(run).as_posix() for p in checked if matches_secret(p, secrets)]
    if matches:
        raise ValueError(f"Sensitive value matches in public paths: {matches}")
    write_json(run / "metadata/artifact-verification.json", {
        "validated_captures": len(event_dirs), "raw_reports": len(raw_inventory),
        "raw_sqlite_exports": len(raw_inventory), "full_raw_sqlite_with_sensitive_metadata": protected_databases,
        "nsys_stats_csvs": exported, "artifact_files_checked": len(checked),
        "known_sensitive_value_matches_in_run": 0,
    })


if __name__ == "__main__":
    main()
