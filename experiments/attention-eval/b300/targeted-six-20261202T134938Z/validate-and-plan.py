"""Check the pilot prerequisites and apply the H100 plan when it fits."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

run, h100 = map(Path, sys.argv[1:])
def read(path):
    return json.loads(path.read_text())

manifest = read(run / "input-manifest.json")
assert manifest == read(h100 / "input-manifest.json") and len(manifest) == 5
checks = dispatch = 0
ops = ("forward", "backward", "training")
for item in manifest:
    shape = item["case"]["name"]
    case = read(run / "correctness" / f"{shape}.json")
    original = read(h100 / "correctness" / f"{shape}.json")
    assert case["case"] == original["case"] == item["case"]
    assert case["inputs_sha256"] == item["inputs_sha256"]
    assert set(case["methods"]) == set(original["methods"])
    for method, records in case["methods"].items():
        for op in ops:
            assert records[op]["passed"], (shape, method, op, records[op])
            checks += 1
            if method in ("math", "efficient"):
                assert records["dispatch"][op]["passed"]
                assert records["dispatch"][op] == original["methods"][method]["dispatch"][op]
                dispatch += 1
assert (checks, dispatch) == (90, 30)
assert read(run / "memory-calibration-pilot.json")["passed"]

adaptive_path = run / "sample-plan-b300-adaptive.json"
if not adaptive_path.exists():
    shutil.copyfile(run / "sample-plan.json", adaptive_path)
adaptive = read(adaptive_path)
original_plan = read(h100 / "sample-plan.json")
shutil.copyfile(h100 / "sample-plan.json", run / "sample-plan-h100.json")
comparison = []
for shape, operations in adaptive["cells"].items():
    for op, cell in operations.items():
        hcount = original_plan["cells"][shape][op]["samples_per_method_rep"]
        bcount = cell["samples_per_method_rep"]
        comparison.append(dict(shape=shape, operation=op, h100_count=hcount, b300_adaptive_count=bcount,
                               b300_p80_round_s=cell["p80_round_s"],
                               h100_count_projected_b300_s=3 * hcount * cell["p80_round_s"]))
assert len(comparison) == 15
projected = sum(cell["h100_count_projected_b300_s"] for cell in comparison)
# The H100 harness targets 6900 s of recorded rounds within the roughly
# two-hour budget. The difference accommodates worker setup and warmup.
reuse = projected <= adaptive["target_s"]
selected = "h100" if reuse else "b300-adaptive"
shutil.copyfile(run / f"sample-plan-{selected}.json", run / "sample-plan.json")
for cell in comparison:
    cell["selected_b300_count"] = cell["h100_count" if reuse else "b300_adaptive_count"]
with (run / "sample-plan-comparison.csv").open("w", newline="") as output:
    writer = csv.DictWriter(output, fieldnames=list(comparison[0]))
    writer.writeheader()
    writer.writerows(comparison)
decision = dict(selected=selected, reference_plan_projected_b300_round_s=projected,
                selected_projected_round_s=projected if reuse else adaptive["projected_s"],
                timing_target_s=adaptive["target_s"], planned_samples=18 * sum(
                    cell["selected_b300_count"] for cell in comparison),
                correctness_passed=checks, backend_dispatch_passed=dispatch, matched_input_cases=len(manifest))
(run / "plan-decision.json").write_text(json.dumps(decision, indent=2) + "\n")
print(f"- {datetime.now(timezone.utc).isoformat()} — Verified five H100 input fingerprints, "
      f"90 correctness checks, 30 forced dispatch checks and pilot allocation calibration. "
      f"Plan decision recorded in {run}/plan-decision.json. {decision}", flush=True)
