"""Verify private captures against exported events and build reproducibility manifests."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from statistics import median
import sys

from capture import RUN, TABLES, matrix, tag, validate_raw, write_json

PROTECTED_VARIABLES = re.compile("TOKEN|SECRET|PASS|KEY|CREDENTIAL|AUTH|COOKIE", re.I)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def info(path):
    return {"sha256": sha256(path), "bytes": path.stat().st_size}


def stats(out, case, kind, items):
    groups = defaultdict(list)
    for row in items:
        if kind == "kernels":
            geometry = "x".join(str(row[key]) for key in ("gridX","gridY","gridZ","blockX","blockY","blockZ"))
            key = (row["shortName"], geometry)
        elif kind == "copies":
            key = ({1:"H2D",2:"D2H",8:"D2D"}.get(row["copyKind"],str(row["copyKind"])), "")
        else:
            key = (row["nameId"], "")
        groups[key].append(row)
    for (name,geometry), rows in groups.items():
        spans = [(r["end"] - r["start"])/1e6 for r in rows]
        out.append({"capture": case, "record_type": kind, "name": name, "grid_then_block": geometry,
                    "calls": len(rows), "sum_duration_ms": sum(spans), "median_duration_ms": median(spans),
                    "min_duration_ms": min(spans), "max_duration_ms": max(spans),
                    "total_bytes": sum(r["bytes"] for r in rows) if kind == "copies" else ""})


def write_table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    p.add_argument("phase1", type=Path)
    p.add_argument("h100_phase2", type=Path)
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    assert args.private.stat().st_mode & 0o077 == 0
    matrix_file = json.loads((RUN / "metadata/capture-matrix.json").read_text())
    configured = {tag(case) for case in matrix()}
    captures = {path.parent.name for path in (RUN/"nsys/events").glob("*/validation.json")}
    assert captures == configured == set(matrix_file["captures"])
    h100 = {path.parent.name for path in (args.h100_phase2/"nsys/events").glob("*/validation.json")}
    assert len(h100) == 68 and h100 <= captures
    tool = matrix_file["tool"]["id"]
    raw = args.private / "raw" / tool
    assert {p.name for p in raw.glob("*") if p.is_dir()} == captures
    qualification = json.loads((RUN/"metadata/validation/qualification.json").read_text())
    assert all(sha256(args.private/"build"/p) == v for p,v in qualification["build_sha256"].items())
    manifest = args.phase1 / "input-manifest.json"
    assert sha256(manifest) == qualification["input_manifest_sha256"]
    expected = {r["case"]["name"]:r["inputs_sha256"] for r in json.loads(manifest.read_text())["cases"]}
    with (args.phase1 / "summary-full.csv").open(newline="") as f:
        prior_counts = {(q["case"],q["method"],q["scope"],q["phase"]):int(q["kernel_count"])
                        for q in csv.DictReader(f)}
    stats_rows, diagnostics = [], Counter()
    known_range_warnings = {"Not all NVTX events might have been collected.",
                            "Not all CUDA events might have been collected."}
    summary = {"total_kernels":0, "total_copies":0, "total_runtime_apis":0, "total_driver_apis":0,
               "total_synchronization_events":0, "min_phase1_kernel_ratio":math.inf, "max_phase1_kernel_ratio":0}
    for case in sorted(captures):
        data = raw/case
        meta = json.loads((RUN/"metadata"/f"{case}.json").read_text())
        assert meta["inputs_sha256"] == expected[meta["case"]["name"]]
        assert meta["build_sha256"] == qualification["build_sha256"] and meta["warmups"] == 3
        assert f"{meta['case']['name']}-{meta['method']}-{meta['scope']}-{meta['phase']}" == case.rsplit("-r",1)[0]
        assert (data/"capture.nsys-rep").stat().st_size > 0
        exported = validate_raw(data/"capture.sqlite",data/"capture.log",data/"export.log",meta)
        prior_key = (meta["case"]["name"], meta["method"], meta["scope"], meta["phase"])
        assert len(exported["kernels"][1]) == prior_counts[prior_key], case
        with sqlite3.connect((data/"capture.sqlite").as_uri() + "?mode=ro", uri=True) as db:
            for severity,text in db.execute(
                "SELECT s.label,d.text FROM DIAGNOSTIC_EVENT d JOIN ENUM_DIAGNOSTIC_SEVERITY_LEVEL s "
                "ON s.id=d.severity WHERE s.label IN ('Warning','Error') OR d.text LIKE '%tracing used%'"
            ):
                assert severity != "Error" and (severity != "Warning" or text in known_range_warnings), (case,text)
                diagnostics[text] += 1
        public = RUN/"nsys/events"/case
        validation = json.loads((public/"validation.json").read_text())
        assert validation["tool_id"] == tool and validation["sqlite_quick_check"] == "ok"
        for kind, (fields, rows) in exported.items():
            with (public/f"{kind}.csv").open(newline="") as f:
                reader = csv.DictReader(f)
                assert list(reader.fieldnames) == fields
                assert list(reader) == [{k: "" if v is None else str(v) for k,v in row.items()} for row in rows]
            assert validation["counts"][kind] == len(rows)
            if kind in ("kernels","copies","runtime","driver"):
                stats(stats_rows,case,kind,rows)
        for column,kind in (("total_kernels","kernels"),("total_copies","copies"),("total_runtime_apis","runtime"),
                            ("total_driver_apis","driver"),("total_synchronization_events","synchronization")):
            summary[column] += validation["counts"][kind]
        ratio = validation["ratio"]
        summary["min_phase1_kernel_ratio"] = min(summary["min_phase1_kernel_ratio"],ratio)
        summary["max_phase1_kernel_ratio"] = max(summary["max_phase1_kernel_ratio"],ratio)
    write_table(RUN/"nsys/event-group-summary.csv",stats_rows)
    if not args.final:
        return
    private_manifest = args.private/"SHA256SUMS-private"
    categories = ("raw", "counters", "build", "downloads")
    paths = [p for k in categories for p in (args.private/k).rglob("*") if p.is_file() and not p.is_symlink()]
    paths.extend(p for p in args.private.iterdir() if p.is_file() and
                 p.name != private_manifest.name and p.suffix in (".json",".log",".txt"))
    private_files = {p.relative_to(args.private).as_posix(): info(p) for p in sorted(set(paths))}
    private_manifest.write_text("".join(f"{d['sha256']}  {p}\n" for p,d in private_files.items()))
    write_json(RUN/"metadata/private-artifacts.json",{"manifest_sha256":sha256(private_manifest),
                     "files":len(private_files),"raw_report_count":128,"raw_sqlite_count":128,
                     "scope":"Private raw trials, counters, build binaries, downloads, and stage logs.",
                     "successful_captures":{
                         case:{ext:private_files[f"raw/{tool}/{case}/capture.{ext}"] for ext in ("nsys-rep","sqlite")}
                         for case in sorted(captures)}})
    write_json(RUN/"metadata/artifact-verification.json",{
        "validated_captures":len(captures),"matched_h100_captures":len(h100),
        "pilot_captures":len(json.loads((RUN/"metadata/pilot-approved.json").read_text())["captures"]),
        "exported_event_csvs":len(captures)*len(TABLES),"validated_sqlite_exports":len(captures),
        "event_group_summary_rows":len(stats_rows),"retained_private_files":len(private_files),
        "kernel_counts_equal_phase1":len(captures), "trace_diagnostics":dict(diagnostics),
        "checks":["complete capture matrix","binary and input digests","SQLite integrity and loss diagnostics",
                  "raw-to-CSV equality","launch, transfer and NVTX validation",
                  "Phase 1 kernel count equality","artifact hashes and privacy scan"],
        **summary})
    git_manifest = RUN/"SHA256SUMS"
    safe_files = sorted(p for p in RUN.rglob("*") if p.is_file() and p != git_manifest)
    secrets = [value.encode() for key,value in os.environ.items()
               if PROTECTED_VARIABLES.search(key) and len(value) >= 8]
    for path in safe_files:
        assert not path.is_symlink() and not path.name.endswith((".nsys-rep",".ncu-rep",".sqlite",".so",".pyc"))
        data = path.read_bytes()
        assert not any(s in data for s in secrets), f"Sensitive match in {path.relative_to(RUN)}"
    git_manifest.write_text("".join(f"{sha256(path)}  {path.relative_to(RUN)}\n" for path in safe_files))
    print(json.dumps({"git_ready_files":len(safe_files),"private_manifest_entries":len(private_files),**summary}))


if __name__ == "__main__":
    main()
