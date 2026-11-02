#!/usr/bin/env python3
"""CPU-only checks of benchmark bookkeeping, not CUDA correctness or speed."""

import builtins
import contextlib
import copy
import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).with_name("benchmark_attention_forward.py")


def load_benchmark():
    spec = importlib.util.spec_from_file_location("attention_benchmark_check_target", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


benchmark = load_benchmark()


class ProtocolRuntime:
    """Exercise control flow without arrays, CUDA, or measured performance."""

    environment = {"protocol_test_only": True}

    def __init__(self, fail_validation=None, return_failed_validation=None):
        self.prepared = []
        self.validation_count = 0
        self.fail_validation = fail_validation
        self.return_failed_validation = return_failed_validation

    def prepare(self, case, seed):
        self.prepared.append((case["name"], seed))
        calls = {}
        for method in ("unfused", "flash"):
            def call(method=method):
                return method
            call.method = method
            calls[method] = call

        def validate(outputs):
            if outputs != {"unfused": "unfused", "flash": "flash"}:
                raise AssertionError("The pair is incomplete")
            self.validation_count += 1
            if self.validation_count == self.fail_validation:
                raise AssertionError("Injected output mismatch")
            status = ("failed" if self.validation_count == self.return_failed_validation
                      else "passed")
            return {"status": status, "max_abs_error": 0.0, "max_tolerance_ratio": 0.0}

        return calls, validate, lambda: None


def synthetic_measure(call, synchronize):
    return call(), 4.0 if call.method == "unfused" else 2.0


class BenchmarkProtocolChecks(unittest.TestCase):
    def run_main(self, directory, runtime=None, measure=synthetic_measure, suite="all", factory=None):
        runtime = runtime or ProtocolRuntime()
        arguments = ["--suite", suite, "--output-dir", str(directory),
                     "--warmup", "1", "--repeats", "2"]
        with mock.patch.object(benchmark, "measure_call", side_effect=measure), \
                mock.patch.object(benchmark, "command_output", return_value="protocol-test"), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = benchmark.main(arguments, runtime_factory=factory or (lambda library: runtime))
        report = json.loads((directory / "results.json").read_text())
        return code, report

    def assert_failed(self, code, report):
        self.assertNotEqual(code, 0)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["passed_cases"], 0)
        for case in report["cases"]:
            self.assertNotEqual(case["status"], "passed")
            self.assertNotIn("timing", case)
            self.assertNotIn("speedup_unfused_over_flash", case)

    def test_import_does_not_load_gpu_dependencies(self):
        original = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.split(".")[0] in {"numpy", "torch", "minitorch", "pycuda"}:
                raise AssertionError("A GPU dependency loaded during module import")
            return original(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=guarded_import):
            load_benchmark()

    def test_suites_have_independent_expected_shapes(self):
        train = benchmark.suite_cases("train")
        sweep = benchmark.suite_cases("sweep")
        all_cases = benchmark.suite_cases("all")
        self.assertEqual([case["shape"] for case in train], [[128, 8, 39, 32]])
        self.assertEqual([case["shape"] for case in sweep],
                         [[1, 8, n, 32] for n in (39, 64, 128, 256, 512, 1024)])
        self.assertEqual(all_cases, train + sweep)
        self.assertEqual(len({case["name"] for case in all_cases}), 7)
        self.assertTrue(all(case["causal"] is True for case in all_cases))
        with self.assertRaises(ValueError):
            benchmark.suite_cases("unknown")

    def test_batch_128_sweep_preserves_expected_lengths(self):
        cases = benchmark.suite_cases("sweep", sweep_batch_size=128)
        lengths = (39, 64, 128, 256, 512, 1024)
        self.assertEqual([case["shape"] for case in cases],
                         [[128, 8, n, 32] for n in lengths])
        self.assertEqual([case["name"] for case in cases],
                         [f"batch_128_length_{n}" for n in lengths])

    def test_custom_lengths_keep_order_and_do_not_change_training_shape(self):
        sweep = benchmark.suite_cases("sweep", sweep_batch_size=128, lengths=[65, 31])
        self.assertEqual([case["shape"] for case in sweep], [[128, 8, 65, 32], [128, 8, 31, 32]])
        train = benchmark.suite_cases("train", sweep_batch_size=2, lengths=[65, 31])
        self.assertEqual([case["shape"] for case in train], [[128, 8, 39, 32]])
        self.assertEqual(train[0]["name"], "train_shape")

    def test_custom_sweep_cli_lists_selected_shapes_without_runtime(self):
        factory = mock.Mock(side_effect=AssertionError("Runtime should not load"))
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "unused"
            output = io.StringIO()
            arguments = ["--suite", "sweep", "--sweep-batch-size", "128", "--lengths", "65", "31",
                         "--list-cases", "--output-dir", str(directory)]
            with contextlib.redirect_stdout(output):
                code = benchmark.main(arguments, factory)
            self.assertEqual(code, 0)
            self.assertEqual([case["shape"] for case in json.loads(output.getvalue())],
                             [[128, 8, 65, 32], [128, 8, 31, 32]])
            self.assertFalse(directory.exists())
            factory.assert_not_called()

    def test_invalid_sweep_dimensions_fail_before_runtime_or_output(self):
        invalid = [[flag, str(value)] for flag in ("--sweep-batch-size", "--lengths")
                   for value in (0, -1, 2**31)]
        invalid.append(["--lengths"])
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "unused"
            for options in invalid:
                factory = mock.Mock(side_effect=AssertionError("Invalid shapes must not load runtime"))
                with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        benchmark.main(["--suite", "sweep", "--output-dir", str(directory), *options], factory)
                    self.assertEqual(caught.exception.code, 2)
                self.assertFalse(directory.exists())
                factory.assert_not_called()

    def test_list_mode_neither_initializes_runtime_nor_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "unused"
            factory = mock.Mock(side_effect=AssertionError("Runtime should not load"))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = benchmark.main(["--list-cases", "--output-dir", str(directory)], factory)
            self.assertEqual(code, 0)
            self.assertEqual(len(json.loads(output.getvalue())), 7)
            self.assertFalse(directory.exists())
            factory.assert_not_called()

    def test_order_alternates(self):
        expected = [("unfused", "flash"), ("flash", "unfused")] * 3
        self.assertEqual([benchmark.method_order(i) for i in range(6)], expected)

    def test_timer_includes_call_and_ending_sync(self):
        events = []

        def clock():
            events.append("clock")
            return 1000000 if events.count("clock") == 1 else 3500000

        def call():
            events.append("call")
            return "output"

        with mock.patch.object(benchmark.time, "perf_counter_ns", side_effect=clock):
            output, elapsed = benchmark.measure_call(call, lambda: events.append("sync"))
        self.assertEqual(events, ["sync", "clock", "call", "sync", "clock"])
        self.assertEqual((output, elapsed), ("output", 2.5))

    def test_timing_summary_rejects_bad_or_incomplete_samples(self):
        invalid = [([], 1), ([1.0], 2), ([1.0, 2.0], 1), ([1.0], 0)]
        invalid.extend(([value], 1) for value in
                       (0, -1, float("nan"), float("inf"), -float("inf"), True, "1"))
        for samples, count in invalid:
            with self.subTest(samples=samples, count=count), self.assertRaises(ValueError):
                benchmark.timing_summary(samples, count)
        summary = benchmark.timing_summary([8.0, 2.0, 4.0], 3)
        self.assertEqual(summary, {"median_ms": 4.0, "min_ms": 2.0,
                                   "max_ms": 8.0, "sample_count": 3})

    def test_finalization_rejects_failed_correctness_and_partial_pairs(self):
        valid = {"status": "running", "correctness": {"status": "passed"},
                 "samples_ms": {"unfused": [4.0, 6.0], "flash": [2.0, 3.0]}}
        invalid_cases = []
        failed = copy.deepcopy(valid)
        failed["correctness"]["status"] = "failed"
        invalid_cases.append(failed)
        partial = copy.deepcopy(valid)
        partial["samples_ms"]["flash"].pop()
        invalid_cases.append(partial)
        bad = copy.deepcopy(valid)
        bad["samples_ms"]["flash"][1] = float("nan")
        invalid_cases.append(bad)
        for case in invalid_cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                benchmark.finalize_case(case, 2)
            self.assertNotEqual(case["status"], "passed")
            self.assertNotIn("timing", case)
            self.assertNotIn("speedup_unfused_over_flash", case)
        benchmark.finalize_case(valid, 2)
        self.assertEqual(valid["status"], "passed")
        self.assertEqual(valid["speedup_unfused_over_flash"], 2.0)

    def test_successful_protocol_has_equal_samples_and_consistent_reports(self):
        measured = []

        def measure(call, synchronize):
            measured.append(call.method)
            return synthetic_measure(call, synchronize)

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "run"
            code, report = self.run_main(directory, measure=measure)
            self.assertEqual(code, 0)
            self.assertEqual((report["status"], report["passed_cases"]), ("passed", 7))
            self.assertEqual(measured, ["unfused", "flash", "flash", "unfused"] * 7)
            for case in report["cases"]:
                self.assertEqual(case["measurement_order"], [["unfused", "flash"], ["flash", "unfused"]])
                self.assertEqual(case["correctness_checks"], 3)
                self.assertEqual(case["samples_ms"], {"unfused": [4.0, 4.0], "flash": [2.0, 2.0]})
            with (directory / "results.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["status"] for row in rows], ["passed"] * 7)
            self.assertIn("Status: passed", (directory / "results.md").read_text())

    def test_output_directory_is_never_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "existing"
            directory.mkdir()
            sentinel = directory / "results.json"
            original = b'{"old_result":true}\n'
            sentinel.write_bytes(original)
            factory = mock.Mock(side_effect=AssertionError("Must reject before runtime"))
            with contextlib.redirect_stderr(io.StringIO()):
                code = benchmark.main(["--output-dir", str(directory)], factory)
            self.assertEqual(code, 2)
            self.assertEqual(sentinel.read_bytes(), original)
            self.assertEqual(list(directory.iterdir()), [sentinel])
            factory.assert_not_called()

    def test_runtime_failure_is_reported_without_passed_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            factory = mock.Mock(side_effect=RuntimeError("Injected missing GPU"))
            code, report = self.run_main(Path(temporary) / "run", factory=factory)
            self.assert_failed(code, report)
            self.assertTrue(all(case["status"] == "not_run" for case in report["cases"]))

    def test_correctness_failure_prevents_measurement(self):
        measure = mock.Mock(side_effect=AssertionError("Timing must not start"))
        with tempfile.TemporaryDirectory() as temporary:
            code, report = self.run_main(Path(temporary) / "run",
                                         ProtocolRuntime(fail_validation=1), measure=measure)
            self.assert_failed(code, report)
            self.assertEqual(report["cases"][0]["status"], "failed")
            measure.assert_not_called()

    def test_measurement_exception_does_not_publish_partial_speedup(self):
        counter = 0

        def measure(call, synchronize):
            nonlocal counter
            counter += 1
            if counter == 2:
                raise RuntimeError("Injected CUDA failure")
            return synthetic_measure(call, synchronize)

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "run"
            code, report = self.run_main(directory, measure=measure)
            self.assert_failed(code, report)
            with (directory / "results.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(row["speedup_unfused_over_flash"] == "" for row in rows))

    def test_invalid_measurements_still_leave_valid_failure_json(self):
        for elapsed in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(elapsed=elapsed), tempfile.TemporaryDirectory() as temporary:
                def measure(call, synchronize):
                    return call(), elapsed
                code, report = self.run_main(Path(temporary) / "run", measure=measure)
                self.assert_failed(code, report)
                self.assertEqual(report["cases"][0]["samples_ms"], {"unfused": [], "flash": []})

    def test_repeated_output_failure_cannot_pass(self):
        for returned_status in (False, True):
            runtime = (ProtocolRuntime(return_failed_validation=2) if returned_status
                       else ProtocolRuntime(fail_validation=2))
            with self.subTest(returned_status=returned_status), tempfile.TemporaryDirectory() as temporary:
                code, report = self.run_main(Path(temporary) / "run", runtime)
                self.assert_failed(code, report)

    def test_later_failure_preserves_completed_case_without_passing_suite(self):
        with tempfile.TemporaryDirectory() as temporary:
            code, report = self.run_main(Path(temporary) / "run", ProtocolRuntime(fail_validation=4))
            self.assertNotEqual(code, 0)
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["passed_cases"], 1)
            self.assertEqual([case["status"] for case in report["cases"]],
                             ["passed", "failed"] + ["not_run"] * 5)
            self.assertIn("speedup_unfused_over_flash", report["cases"][0])
            self.assertNotIn("speedup_unfused_over_flash", report["cases"][1])

    def test_interruption_is_recorded_without_passing(self):
        measure = mock.Mock(side_effect=KeyboardInterrupt())
        with tempfile.TemporaryDirectory() as temporary:
            code, report = self.run_main(Path(temporary) / "run", measure=measure)
            self.assertEqual(code, 130)
            self.assertEqual(report["status"], "interrupted")
            self.assertEqual(report["passed_cases"], 0)
            self.assertEqual(report["cases"][0]["status"], "failed")
            self.assertNotIn("speedup_unfused_over_flash", report["cases"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
