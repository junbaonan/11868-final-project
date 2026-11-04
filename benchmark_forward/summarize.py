#!/usr/bin/env python3
"""Summarize saved runs without averaging different devices or timing scopes."""
import argparse
import csv
import json
from pathlib import Path


def summarize(result_root):
    rows = []
    for path in sorted(result_root.glob('*/results.json')):
        report = json.loads(path.read_text())
        for case in report['cases']:
            for method in report['methods']:
                timing = case.get('timing', {}).get(method, {})
                rows.append(dict(run=path.parent.name, run_status=report['status'],
                    seed=report['seed'], gpu=report.get('environment', {}).get('gpu', ''),
                    case=case['name'], shape='x'.join(map(str, case['shape'])),
                    case_status=case['status'], method=method,
                    peak_gpu_allocation_mib=case.get('memory', {}).get(method, {}).get('peak_live_mib', ''),
                    **{key: timing.get(key, '') for key in
                       ('median_ms', 'mean_ms', 'stddev_ms', 'min_ms', 'max_ms', 'sample_count')}))
    fields = ['run', 'run_status', 'seed', 'gpu', 'case', 'shape', 'case_status',
              'method', 'peak_gpu_allocation_mib', 'median_ms', 'mean_ms', 'stddev_ms', 'min_ms', 'max_ms', 'sample_count']
    with (result_root / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Saved forward benchmark runs', '',
        'CPU-to-CPU forward timings include allocation and transfers. Rows remain separate by run; no pooled speedup is claimed.', '',
        '| Run | Run status | Case | Method | Median ms | Mean ms | Stddev ms | Peak GPU allocation MiB |',
        '|---|---|---|---|---:|---:|---:|---:|']
    for path in sorted(result_root.glob('*/workflow.json')):
        state = json.loads(path.read_text())
        if not (path.parent / 'results.json').exists():
            lines.append(f"| {path.parent.name} | {state['status']} | no measurements | — | — | — | — | — |")
    for row in rows:
        values = [row[key] for key in ('run', 'run_status', 'case', 'method', 'median_ms', 'mean_ms', 'stddev_ms', 'peak_gpu_allocation_mib')]
        lines.append('| ' + ' | '.join(f'{x:.6f}' if isinstance(x, float) else str(x) for x in values) + ' |')
    (result_root / 'summary.md').write_text('\n'.join(lines) + '\n')
    return len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, default=Path(__file__).resolve().parent / 'result')
    args = parser.parse_args()
    args.result_dir.mkdir(parents=True, exist_ok=True)
    print(f'Summarized {summarize(args.result_dir)} method rows in {args.result_dir}')
