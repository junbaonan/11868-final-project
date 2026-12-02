#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "$0")" && pwd)
. "$r/run-environment.sh"
project=/root/11868-final-project
h="$project/experiments/attention-eval/h100-nvl/targeted-six-20261202T014235Z"
test -s "$r/campaign-end.txt"
python "$r/pilot-summary.py" "$r"
python "$r/compare-results.py" "$r" "$h" "$p/source"
regen=$(mktemp -d "$p/regenerated.XXXXXX")
cd "$r"
for input in sample-plan.json input-manifest.json correctness memory timing \
    memory-calibration-{pilot,before,after}.json *.done; do
    for path in "$r"/$input; do
        [[ -e "$path" ]] && ln -s "$path" "$regen/"
    done
done
python "$p/source/benchmark_attention_targeted/summarize.py" "$regen"
for file in summary.csv speedups.csv summary.md artifact-verification.json; do
    cmp "$r/$file" "$regen/$file"
done
python "$r/report-results.py" "$r"
python - "$r" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
path = run / "timing-verification.json"
info = json.loads(path.read_text())
info["summary_regeneration"] = "byte_identical"
path.write_text(json.dumps(info, indent=2) + "\n")
PY
# Exact manual review list. Keep compiled binaries, archives and detailed logs local.
(cd "$project" && find "${r#"$project/"}" -type f \
    ! -path '*/build/*' ! -name '*.log' ! -name '*.tar.gz' -print | LC_ALL=C sort) \
    > "$r/github-files.txt"
