"""CPU-only lifecycle checks; never launches a CUDA benchmark."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import generate_data
import run_benchmark as workflow


class WorkflowChecks(unittest.TestCase):
    def exercise(self, mode):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / 'project'
            (project / 'minitorch').mkdir(parents=True)
            prepared = []

            class Worker:
                def __init__(self, command, **kwargs):
                    if command[2].endswith('generate_data.py'):
                        with mock.patch.object(sys, 'argv', command[2:]):
                            generate_data.main()
                        data = Path(command[command.index('--output') + 1])
                        prepared.append(data)
                        self.status = 0
                    elif command[2].endswith('memory_profile.py'):
                        output = Path(command[command.index('--output') + 1])
                        output.write_text(json.dumps({'status': 'failed' if mode == 'memory_fail' else 'passed', 'cases': []}))
                        self.status = 1 if mode == 'memory_fail' else 0
                    else:
                        assert prepared[0].joinpath('length_3.npz').is_file()
                        if mode == 'interrupt':
                            raise KeyboardInterrupt()
                        output = Path(command[command.index('--output-dir') + 1])
                        output.mkdir()
                        report = {'status': 'passed' if mode in ('pass', 'memory_fail') else 'failed',
                                  'seed': 7, 'cases': [], 'methods': ['unfused', 'fused', 'flash']}
                        (output / 'results.json').write_text(json.dumps(report))
                        self.status = 0 if mode in ('pass', 'memory_fail') else 1

                def wait(self):
                    return self.status

            with mock.patch.object(workflow, 'HERE', root), \
                    mock.patch.object(workflow.subprocess, 'Popen', Worker), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = workflow.main(['--project-root', str(project), '--lengths', '3', '--seed', '7'])
            self.assertEqual(code, {'pass': 0, 'fail': 1, 'memory_fail': 1, 'interrupt': 130}[mode])
            self.assertEqual(list((root / 'data').iterdir()), [])
            run = next(p for p in (root / 'result').iterdir() if p.is_dir())
            state = json.loads((run / 'workflow.json').read_text())
            self.assertTrue(state['inputs_cleaned'])
            self.assertEqual(state['status'], {'pass': 'passed', 'fail': 'failed', 'memory_fail': 'failed', 'interrupt': 'interrupted'}[mode])
            self.assertTrue((run / 'input_manifest.json').is_file())
            self.assertTrue((root / 'result' / 'summary.csv').is_file())
            self.assertFalse(list((run / 'source').glob('*.npz')))
            if mode != 'interrupt':
                self.assertTrue((run / 'results.json').is_file())

    def test_success_cleanup_and_saved_results(self):
        self.exercise('pass')

    def test_failure_cleanup_and_saved_results(self):
        self.exercise('fail')

    def test_memory_failure_cleans_inputs_and_preserves_failed_report(self):
        self.exercise('memory_fail')

    def test_interrupt_cleanup_and_saved_metadata(self):
        self.exercise('interrupt')


if __name__ == '__main__':
    unittest.main()
