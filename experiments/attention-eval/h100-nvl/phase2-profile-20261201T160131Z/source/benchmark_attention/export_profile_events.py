"""Validate one Nsight capture and export only the attention event records."""

import argparse
import csv
import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

TABLES = {
    "kernels": ("CUPTI_ACTIVITY_KIND_KERNEL",
                "start end streamId correlationId shortName demangledName gridX gridY gridZ "
                "blockX blockY blockZ registersPerThread staticSharedMemory dynamicSharedMemory localMemoryPerThread"),
    "copies": ("CUPTI_ACTIVITY_KIND_MEMCPY",
               "start end streamId correlationId bytes copyKind srcKind dstKind"),
    "memsets": ("CUPTI_ACTIVITY_KIND_MEMSET", "start end streamId correlationId bytes"),
    "runtime": ("CUPTI_ACTIVITY_KIND_RUNTIME", "start end globalTid correlationId nameId returnValue"),
    "driver": ("CUPTI_ACTIVITY_KIND_DRIVER", "start end globalTid correlationId nameId returnValue"),
    "synchronization": ("CUPTI_ACTIVITY_KIND_SYNCHRONIZATION",
                        "start end streamId correlationId syncType"),
    "nvtx": ("NVTX_EVENTS", "start end rangeId globalTid endGlobalTid text textId"),
}
STRINGS = {"shortName", "demangledName", "nameId", "textId"}
FORWARDS = {"v1": "flash_attention_forward", "v2": "flash_attention_forward_query_parallel"}
BACKWARD = ("flash_attention_backward_dq", "flash_attention_backward_dkv")


def fields_and_rows(db, kind, tables):
    table, columns = TABLES[kind]
    fields = columns.split()
    if table not in tables:
        return fields, []
    query = []
    for field in fields:
        if field in STRINGS:
            query.append(f"(SELECT value FROM StringIds WHERE id = e.{field}) AS {field}")
        else:
            query.append(f"e.{field}")
    rows = db.execute(f"SELECT {', '.join(query)} FROM {table} e ORDER BY e.start")
    return fields, [dict(row) for row in rows]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate_events(events, meta):
    ranges = events["nvtx"]
    check(len(ranges) == 1 and (ranges[0]["text"] or ranges[0]["textId"]) == meta["label"],
          "missing or unexpected NVTX operation")
    lower, upper = ranges[0]["start"], ranges[0]["end"]
    check(upper > lower, "invalid operation range")
    kernels, copies = events["kernels"], events["copies"]
    check(kernels, "no kernel events")
    api_ids = {row["correlationId"] for kind in ("runtime", "driver") for row in events[kind]}
    for row in kernels + copies + events["memsets"]:
        check(lower <= row["start"] < row["end"] <= upper, "GPU event outside operation")
        check(row["correlationId"] in api_ids, "GPU event lacks CUDA API correlation")
    names = [row["shortName"] for row in kernels]
    method, scope, phase = (meta[k] for k in ("method", "scope", "phase"))
    batch, heads, length, width = meta["case"]["shape"]
    if method in FORWARDS:
        expected = ((FORWARDS[method],) if phase != "backward" else ())
        expected += BACKWARD if phase != "forward" else ()
        check(tuple(names) == expected, f"unexpected project kernel sequence: {names}")
        for row in kernels:
            name = row["shortName"]
            backward = name in BACKWARD
            expected_y = math.ceil(length / 128) if backward else (
                math.ceil(length / 32) if method == "v2" else 1
            )
            expected_shared = 0 if backward else (3 * 32 * width + 32 * 32) * 4
            observed = tuple(row[k] for k in (
                "gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ", "dynamicSharedMemory"
            ))
            check(observed == (batch * heads, expected_y, 1, 128 if backward else 32, 1, 1,
                               expected_shared), f"unexpected launch geometry for {name}: {observed}")
    elif method == "efficient":
        check(("fmha_cutlassF" in " ".join(names)) == (phase != "backward"), "Efficient forward dispatch")
        check(("fmha_cutlassB" in " ".join(names)) == (phase != "forward"), "Efficient backward dispatch")
    else:
        check(not any("fmha_cutlass" in name for name in names) and
              any(re.search("gemm|bmm|matmul", name, re.I) for name in names),
              f"unexpected Math dispatch: {names}")

    host_copies = [row for row in copies if row["copyKind"] in (1, 2)]
    if scope == "resident":
        check(not host_copies, "unexpected host/device payload in resident trace")
    else:
        vec = batch * heads * length * width * 4
        stat = batch * heads * length * 4
        if method in FORWARDS:
            expected = [(1, vec)] * 3 + [(2, vec)] + [(2, stat)] * 2
            if phase == "training":
                expected += [(1, vec)] * 5 + [(1, stat)] * 2 + [(2, vec)] * 3
        else:
            expected = [(1, vec)] * (4 if phase == "training" else 3)
            expected += [(2, vec)] * (4 if phase == "training" else 1)
        check(Counter((row["copyKind"], row["bytes"]) for row in host_copies) == Counter(expected),
              "host copy directions, counts or bytes do not match the interface")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sqlite", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    meta = json.loads(args.metadata.read_text())
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        exported = {kind: fields_and_rows(db, kind, tables) for kind in TABLES}
    events = {kind: rows for kind, (_, rows) in exported.items()}
    validate_events(events, meta)
    args.output.mkdir(parents=True, exist_ok=False)
    for kind, (fields, rows) in exported.items():
        with (args.output / f"{kind}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(rows)
    counts = {kind: len(rows) for kind, rows in events.items()}
    (args.output / "validation.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
