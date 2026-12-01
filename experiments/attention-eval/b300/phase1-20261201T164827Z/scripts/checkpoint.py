"""Print completion counts and estimate remaining timing worker time."""
from collections import defaultdict
import json
from pathlib import Path
import sys

run = Path(__file__).resolve().parents[1]
root = run / "raw/full"
plans = {str(p.relative_to(run / "protocol")): json.loads(p.read_text()) for p in (run / "protocol").glob("*/*.json")}
counts = defaultdict(int)
seen = set()
total = 0
seconds = 0
scout = 0
for path in root.glob("*-*/rep*/*.json"):
    group, rep, name = path.relative_to(root).parts
    counts[group, rep] += 1
    seen.add((group, rep, name))
    data = json.loads(path.read_text())
    plan = plans[group + "/" + name]
    if any(data["methods"][m]["status"] != "passed" for m in data["methods"]):
        print("Timing warning", path.relative_to(run), file=sys.stderr)
    total += sum(len(m.get("samples_ms", [])) for m in data["methods"].values())
    seconds += data["elapsed_s"]
    scout += plan["selected_protocol_estimate_s"]
for group in ("resident-forward", "host-forward", "resident-backward", "resident-training", "host-training"):
    print(group, *(counts[group, f"rep{rep}"] for rep in range(3)))
print("sample_count", total, "of 158280")
for capture in ("memory", "kernel"):
    print(capture, len(list((root / capture).glob("*-*/*.json"))), "of 160")
if scout > 0:
    remaining = sum(plan["selected_protocol_estimate_s"] for key, plan in plans.items()
                    for rep in range(3) if (key.split("/")[0], f"rep{rep}", key.split("/")[1]) not in seen)
    print("elapsed_case_s", round(seconds, 1), "H100_scout_relative_ratio", round(seconds/scout, 3),
          "rough_remaining_timing_min", round((seconds/scout) * remaining / 60, 1))
