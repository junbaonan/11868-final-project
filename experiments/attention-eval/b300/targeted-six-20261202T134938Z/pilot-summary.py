"""Summarize the excluded pilot samples using the active and reference plans."""
import csv
import json
from pathlib import Path
import statistics
import sys
from collections import defaultdict

run = Path(sys.argv[1])
def read(path):
    return json.loads(path.read_text())["cells"]

adaptive = read(run / "sample-plan-b300-adaptive.json")
selected = read(run / "sample-plan.json")
rows = []
for path in sorted((run / "pilot").glob("*.jsonl")):
    _, batch, sequence, operation = path.stem.split("-")
    shape = f"{batch}-{sequence}"
    rounds = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rounds) == 12
    samples = defaultdict(list)
    for record in rounds:
        for call in record["calls"]:
            samples[call["method"]].append(call["ms"])
    assert len(samples) == 6 and all(len(values) == 12 for values in samples.values())
    for method, values in sorted(samples.items()):
        rows.append(dict(shape=shape, operation=operation, method=method,
                         pilot_samples=len(values), pilot_median_ms=statistics.median(values),
                         pilot_p80_round_s=adaptive[shape][operation]["p80_round_s"],
                         full_samples_per_method_rep=selected[shape][operation]["samples_per_method_rep"]))
assert len(rows) == 90
with (run / "pilot-summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
