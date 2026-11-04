#!/usr/bin/env python3
"""Generate temporary inputs, benchmark three attention methods, clean up and summarize."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile

from summarize import summarize

HERE = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=HERE.parent if (HERE.parent / 'minitorch').is_dir() else HERE.parent / '11868-final-project')
    parser.add_argument('--lengths', type=int, nargs='+', default=[39, 64, 128, 256, 512, 1024])
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=54)
    parser.add_argument('--seed', type=int, help='Replay the seed recorded in a previous run')
    args = parser.parse_args(argv)
    if (not args.lengths or len(set(args.lengths)) != len(args.lengths)
            or any(n < 1 or n > 1024 for n in args.lengths)
            or args.warmup < 1 or args.repeats < 2 or (args.seed is not None and args.seed < 0)):
        parser.error('Use unique lengths 1..1024, warmup >=1, repeats >=2, and seed >=0')
    project = args.project_root.resolve()
    if not (project / 'minitorch').is_dir():
        parser.error('project-root must contain minitorch/')
    seed = secrets.randbits(64) if args.seed is None else args.seed
    root = HERE / 'result'
    root.mkdir(exist_ok=True)
    run = root / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + secrets.token_hex(3))
    run.mkdir()
    data_root = HERE / 'data'
    data_root.mkdir(exist_ok=True)
    data = Path(tempfile.mkdtemp(prefix=run.name + '-', dir=data_root))
    inputs = data / 'inputs'
    state = dict(status='preparing', seed=seed, lengths=args.lengths, warmup=args.warmup,
                 repeats=args.repeats, project_root=str(project), inputs_cleaned=False,
                 started_at_utc=datetime.now(timezone.utc).isoformat())
    code = 1
    child = None
    old_handler = signal.getsignal(signal.SIGTERM)

    def terminate(signum, frame):
        raise KeyboardInterrupt('Termination requested')

    signal.signal(signal.SIGTERM, terminate)
    try:
        with (run / 'run.log').open('w') as log:
            def execute(command):
                nonlocal child
                log.write('$ ' + repr(command) + '\n')
                log.flush()
                child = subprocess.Popen(command, cwd=project, env={**os.environ,
                    'ATTENTION_PROJECT_ROOT': str(project), 'PYTHONDONTWRITEBYTECODE': '1'},
                    stdout=log, stderr=subprocess.STDOUT)
                status = child.wait()
                child = None
                if status:
                    raise subprocess.CalledProcessError(status, command)

            print(f'Run: {run}\nSeed: {seed}', flush=True)
            execute([sys.executable, '-B', str(HERE / 'generate_data.py'), '--output', str(inputs),
                     '--seed', str(seed), '--lengths', *map(str, args.lengths)])
            shutil.copy2(inputs / 'manifest.json', run / 'input_manifest.json')
            # Preserve the exact workflow used for this run, without input arrays.
            source = run / 'source'
            source.mkdir()
            for path in list(HERE.glob('*.py')) + list(HERE.glob('*.cpp')):
                shutil.copy2(path, source / path.name)
            state['workflow_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in source.iterdir()}
            state['status'] = 'running'
            (run / 'workflow.json').write_text(json.dumps(state, indent=2) + '\n')
            execute([sys.executable, '-B', str(HERE / 'benchmark_attention_forward.py'),
                '--suite', 'sweep', '--lengths', *map(str, args.lengths), '--warmup', str(args.warmup),
                '--repeats', str(args.repeats), '--seed', str(seed), '--input-dir', str(inputs),
                '--output-dir', str(run / 'measurement')])
            print('Latency pass complete; starting separate GPU memory pass.', flush=True)
            execute([sys.executable, '-B', str(HERE / 'memory_profile.py'),
                     '--input-dir', str(inputs), '--output', str(run / 'memory.json')])
            state['status'], code = 'passed', 0
    except KeyboardInterrupt:
        state['status'], state['error'], code = 'interrupted', 'Interrupted by signal or keyboard', 130
    except Exception as exc:
        state['status'], state['error'] = 'failed', f'{type(exc).__name__}: {exc}'
        print(state['error'], file=sys.stderr)
    finally:
        # Stop the worker before removing arrays it may still be reading.
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        try:
            shutil.rmtree(data)
            state['inputs_cleaned'] = True
        except OSError as exc:
            state.update(status='failed', cleanup_error=str(exc))
            code = 1
        state['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        (run / 'workflow.json').write_text(json.dumps(state, indent=2) + '\n')
        # Keep measurement reports at the run root for convenient summaries.
        measurement = run / 'measurement'
        if (measurement / 'results.json').exists() and (run / 'memory.json').exists():
            from benchmark_attention_forward import write_reports
            report = json.loads((measurement / 'results.json').read_text())
            memory = json.loads((run / 'memory.json').read_text())
            report['memory_measurement'] = memory
            by_name = {case['name']: case for case in memory['cases']}
            for case in report['cases']:
                case['memory'] = by_name.get(case['name'], {}).get('methods', {})
            if memory['status'] != 'passed':
                report['status'] = 'failed'
            write_reports(report, measurement)
        for name in ('results.json', 'results.csv', 'results.md'):
            if (measurement / name).exists():
                shutil.copy2(measurement / name, run / name)
        summarize(root)
        signal.signal(signal.SIGTERM, old_handler)
    print(f"{state['status'].upper()}; inputs cleaned: {state['inputs_cleaned']}; results: {run}")
    return code


if __name__ == '__main__':
    raise SystemExit(main())
