#!/usr/bin/env python3
"""CPU-only checks of benchmark bookkeeping, not CUDA correctness or speed."""

import builtins
import contextlib
import copy
import csv
import ctypes
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


SCRIPT = Path(__file__).with_name("benchmark_attention_forward.py")
METHODS = ("unfused", "fused", "flash")
RATIOS = {
    "speedup_unfused_over_fused": 2.0,
    "speedup_unfused_over_flash": 4.0,
    "speedup_fused_over_flash": 2.0,
}
ORDERS = [
    ("unfused", "fused", "flash"),
    ("fused", "flash", "unfused"),
    ("flash", "unfused", "fused"),
    ("flash", "fused", "unfused"),
    ("fused", "unfused", "flash"),
    ("unfused", "flash", "fused"),
]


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
        self.close_count = 0

    def prepare(self, case, seed):
        self.prepared.append((case["name"], seed))
        calls = {}
        for method in METHODS:
            def call(method=method):
                return method
            call.method = method
            calls[method] = call

        def validate(outputs):
            if outputs != {method: method for method in METHODS}:
                raise AssertionError("The three-way comparison is incomplete")
            self.validation_count += 1
            if self.validation_count == self.fail_validation:
                raise AssertionError("Injected output mismatch")
            status = ("failed" if self.validation_count == self.return_failed_validation
                      else "passed")
            metric = {"status": status, "max_abs_error": 0.0, "max_tolerance_ratio": 0.0,
                      "atol": 2e-4, "rtol": 2e-4}
            return {**metric, "comparisons": {
                "fused_vs_unfused": dict(metric), "flash_vs_unfused": dict(metric)}}

        return calls, validate, lambda: None

    def close(self):
        self.close_count += 1


def synthetic_measure(call, synchronize):
    return call(), {"unfused": 12.0, "fused": 6.0, "flash": 3.0}[call.method]


class FakeContextInterop:
    """Model context ownership without loading CUDA or PyTorch."""

    def __init__(self):
        self.events = []
        self.original_handle, self.primary_handle = 0x101, 0x202
        self.current_handle = self.original_handle
        self.stream_owner = self.primary_handle
        self.ordinal, self.selected_device = 2, None
        self.init_failure = self.sync_failure = self.switch_on_init = False
        self.primary = SimpleNamespace(push=self.push, detach=lambda: self.events.append("detach"))
        device = SimpleNamespace(retain_primary_context=self.retain)
        original = SimpleNamespace(get_device=lambda: device)
        self.cuda = SimpleNamespace(Context=SimpleNamespace(
            get_current=lambda: original, synchronize=self.synchronize, pop=self.pop))
        self.torch = SimpleNamespace(cuda=SimpleNamespace(
            set_device=self.set_device, init=self.initialize,
            current_device=lambda: self.selected_device, current_stream=self.current_stream))
        self.driver = SimpleNamespace(
            cuCtxGetDevice=mock.Mock(side_effect=self.get_device),
            cuCtxGetCurrent=mock.Mock(side_effect=self.get_current),
            cuStreamGetCtx=mock.Mock(side_effect=self.get_stream_context))

    def retain(self):
        self.events.append("retain")
        return self.primary

    def push(self):
        self.events.append("push")
        self.current_handle = self.primary_handle

    def pop(self):
        self.events.append("pop")
        self.current_handle = self.original_handle

    def synchronize(self):
        self.events.append("synchronize")
        if self.sync_failure:
            raise RuntimeError("Injected synchronization failure")

    def set_device(self, ordinal):
        self.events.append("set_device")
        self.selected_device = ordinal

    def initialize(self):
        self.events.append("init")
        if self.init_failure:
            raise RuntimeError("Injected initialization failure")
        if self.switch_on_init:
            self.current_handle = 0x404

    def current_stream(self):
        self.events.append("current_stream")
        return SimpleNamespace(cuda_stream=0x303)

    def get_device(self, result):
        ctypes.cast(result, ctypes.POINTER(ctypes.c_int))[0] = self.ordinal
        return 0

    def get_current(self, result):
        ctypes.cast(result, ctypes.POINTER(ctypes.c_void_p))[0] = self.current_handle
        return 0

    def get_stream_context(self, stream, result):
        self.events.append("stream_context")
        if stream.value != 0x303:
            raise AssertionError("The actual fused stream must be checked")
        ctypes.cast(result, ctypes.POINTER(ctypes.c_void_p))[0] = self.stream_owner
        return 0


class BenchmarkProtocolChecks(unittest.TestCase):
    def run_main(self, directory, runtime=None, measure=synthetic_measure, suite="all",
                 factory=None, repeats=6, seed=None):
        runtime = runtime or ProtocolRuntime()
        arguments = ["--suite", suite, "--output-dir", str(directory),
                     "--warmup", "1"]
        if repeats is not None:
            arguments.extend(["--repeats", str(repeats)])
        if seed is not None:
            arguments.extend(["--seed", str(seed)])
        with mock.patch.object(benchmark, "measure_call", side_effect=measure), \
                mock.patch.object(benchmark, "command_output", return_value="protocol-test"), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = benchmark.main(arguments, runtime_factory=factory or (lambda library: runtime))
        report = json.loads((directory / "results.json").read_text())
        return code, report

    def test_random_seed_is_saved_and_explicit_seed_replays_case_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = ProtocolRuntime()
            with mock.patch.object(benchmark.secrets, "randbits", return_value=123456789):
                code, report = self.run_main(root / "first", runtime=original)
            self.assertEqual(code, 0)
            self.assertEqual(report["seed"], 123456789)
            replay = ProtocolRuntime()
            with mock.patch.object(benchmark.secrets, "randbits") as random_seed:
                code, replay_report = self.run_main(root / "replay", runtime=replay,
                                                    seed=report["seed"])
            random_seed.assert_not_called()
            self.assertEqual(code, 0)
            self.assertEqual(original.prepared, replay.prepared)
            self.assertEqual([case["seed"] for case in report["cases"]],
                             [case["seed"] for case in replay_report["cases"]])
            with mock.patch.object(benchmark.secrets, "randbits", return_value=987654321):
                _, fresh_report = self.run_main(root / "fresh")
            self.assertNotEqual(report["seed"], fresh_report["seed"])

    def assert_failed(self, code, report):
        self.assertNotEqual(code, 0)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["passed_cases"], 0)
        for case in report["cases"]:
            self.assertNotEqual(case["status"], "passed")
            self.assertNotIn("timing", case)
            for field in RATIOS:
                self.assertNotIn(field, case)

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
        lengths = (39, 64, 128, 256, 512)
        cases = benchmark.suite_cases("sweep", sweep_batch_size=128, lengths=lengths)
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

    def test_fused_shape_limits_apply_to_selected_cases_only(self):
        self.assertEqual(benchmark.suite_cases("sweep", lengths=[1024])[0]["shape"],
                         [1, 8, 1024, 32])
        for batch, lengths in ((1, [1025]), (128, [1024]), (64, [1024]),
                               (65536, [1]), (8192, [1])):
            with self.subTest(batch=batch, lengths=lengths), self.assertRaises(ValueError):
                benchmark.suite_cases("sweep", sweep_batch_size=batch, lengths=lengths)
        train = benchmark.suite_cases("train", sweep_batch_size=128, lengths=[1024])
        self.assertEqual([case["shape"] for case in train], [[128, 8, 39, 32]])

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
        invalid.extend([["--lengths", "1025"],
                        ["--sweep-batch-size", "128", "--lengths", "1024"],
                        ["--sweep-batch-size", "65536", "--lengths", "1"],
                        ["--sweep-batch-size", "8192", "--lengths", "1"],
                        ["--lengths", "64", "64"]])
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

    def test_order_balances_positions_and_pair_precedence(self):
        self.assertEqual(benchmark.METHODS, METHODS)
        actual = [benchmark.method_order(i) for i in range(12)]
        self.assertEqual(actual, ORDERS * 2)
        for method in METHODS:
            for position in range(3):
                self.assertEqual(sum(order[position] == method for order in actual), 4)
        for first, second in (("unfused", "fused"), ("unfused", "flash"), ("fused", "flash")):
            self.assertEqual(sum(order.index(first) < order.index(second) for order in actual), 6)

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
                                   "max_ms": 8.0, "sample_count": 3,
                                   "mean_ms": 14 / 3, "stddev_ms": (28 / 3) ** 0.5})

    def test_finalization_rejects_failed_correctness_and_partial_methods(self):
        valid = {"status": "running", "correctness": {"status": "passed", "comparisons": {
                    "fused_vs_unfused": {"status": "passed"},
                    "flash_vs_unfused": {"status": "passed"}}},
                 "samples_ms": {"unfused": [4.0, 6.0], "fused": [2.0, 3.0], "flash": [1.0, 1.5]}}
        invalid_cases = []
        failed = copy.deepcopy(valid)
        failed["correctness"]["status"] = "failed"
        invalid_cases.append(failed)
        for comparison in ("fused_vs_unfused", "flash_vs_unfused"):
            failed = copy.deepcopy(valid)
            failed["correctness"]["comparisons"][comparison]["status"] = "failed"
            invalid_cases.append(failed)
            missing = copy.deepcopy(valid)
            del missing["correctness"]["comparisons"][comparison]
            invalid_cases.append(missing)
        for method in METHODS:
            partial = copy.deepcopy(valid)
            partial["samples_ms"][method].pop()
            invalid_cases.append(partial)
            bad = copy.deepcopy(valid)
            bad["samples_ms"][method][1] = float("nan")
            invalid_cases.append(bad)
        for case in invalid_cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                benchmark.finalize_case(case, 2)
            self.assertNotEqual(case["status"], "passed")
            self.assertNotIn("timing", case)
            for field in RATIOS:
                self.assertNotIn(field, case)
        benchmark.finalize_case(valid, 2)
        self.assertEqual(valid["status"], "passed")
        for field, expected in RATIOS.items():
            self.assertEqual(valid[field], expected)

    def test_finalization_rejects_missing_fused_samples(self):
        case = {"status": "running", "correctness": {"status": "passed", "comparisons": {
                    "fused_vs_unfused": {"status": "passed"},
                    "flash_vs_unfused": {"status": "passed"}}},
                "samples_ms": {"unfused": [4.0, 6.0], "flash": [1.0, 1.5]}}
        with self.assertRaises((KeyError, ValueError)):
            benchmark.finalize_case(case, 2)
        self.assertNotIn("timing", case)
        for field in RATIOS:
            self.assertNotIn(field, case)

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
            self.assertEqual(report["methods"], list(METHODS))
            self.assertEqual(measured, [method for order in ORDERS for method in order] * 7)
            for case in report["cases"]:
                self.assertEqual(case["measurement_order"], [list(order) for order in ORDERS])
                self.assertEqual(case["correctness_checks"], 7)
                self.assertEqual(case["samples_ms"],
                                 {"unfused": [12.0] * 6, "fused": [6.0] * 6, "flash": [3.0] * 6})
                self.assertEqual(set(case["correctness"]["comparisons"]),
                                 {"fused_vs_unfused", "flash_vs_unfused"})
                for field, expected in RATIOS.items():
                    self.assertEqual(case[field], expected)
            with (directory / "results.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["status"] for row in rows], ["passed"] * 7)
            for row, case in zip(rows, report["cases"]):
                for method in METHODS:
                    for metric in ("median_ms", "min_ms", "max_ms"):
                        self.assertEqual(float(row[f"{method}_{metric}"]), case["timing"][method][metric])
                for field, expected in RATIOS.items():
                    self.assertEqual(float(row[field]), expected)
            markdown = (directory / "results.md").read_text()
            self.assertIn("Status: passed", markdown)
            self.assertIn("Fused ms", markdown)
            self.assertIn("Unfused / Fused", markdown)
            self.assertIn("Fused / Flash", markdown)

    def test_default_and_custom_repeat_counts_report_order_balance(self):
        for repeats, expected_count, balanced in ((None, 12, True), (6, 6, True), (10, 10, False)):
            with self.subTest(repeats=repeats), tempfile.TemporaryDirectory() as temporary:
                code, report = self.run_main(Path(temporary) / "run", suite="train", repeats=repeats)
                self.assertEqual(code, 0)
                self.assertEqual(report["repeats_per_method"], expected_count)
                self.assertIs(report["ordering_balanced"], balanced)
                for method in METHODS:
                    self.assertEqual(len(report["cases"][0]["samples_ms"][method]), expected_count)

    def test_report_preserves_worst_error_for_each_comparison(self):
        class VaryingErrorsRuntime(ProtocolRuntime):
            def prepare(self, case, seed):
                calls, validate, synchronize = super().prepare(case, seed)

                def check(outputs):
                    metrics = validate(outputs)
                    errors = {"fused_vs_unfused": (8 - self.validation_count) * 1e-7,
                              "flash_vs_unfused": self.validation_count * 1e-8}
                    for name, error in errors.items():
                        metrics["comparisons"][name].update(
                            max_abs_error=error, max_tolerance_ratio=error / 2e-4)
                    metrics.update(max_abs_error=max(errors.values()),
                                   max_tolerance_ratio=max(errors.values()) / 2e-4)
                    return metrics

                return calls, check, synchronize

        with tempfile.TemporaryDirectory() as temporary:
            code, report = self.run_main(Path(temporary) / "run", VaryingErrorsRuntime(), suite="train")
            self.assertEqual(code, 0)
            metrics = report["cases"][0]["correctness"]
            self.assertAlmostEqual(metrics["max_abs_error"], 7e-7, delta=1e-15)
            for name, expected in (("fused_vs_unfused", 7e-7), ("flash_vs_unfused", 7e-8)):
                self.assertAlmostEqual(metrics["comparisons"][name]["max_abs_error"], expected, delta=1e-15)
                self.assertAlmostEqual(metrics["comparisons"][name]["max_tolerance_ratio"], expected / 2e-4,
                                       delta=1e-15)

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

    def test_second_or_third_method_failure_never_publishes_partial_speedup(self):
        for failing_method in ("fused", "flash"):
            def measure(call, synchronize):
                if call.method == failing_method:
                    raise RuntimeError("Injected CUDA failure")
                return synthetic_measure(call, synchronize)

            with self.subTest(method=failing_method), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary) / "run"
                code, report = self.run_main(directory, measure=measure)
                self.assert_failed(code, report)
                with (directory / "results.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                for field in RATIOS:
                    self.assertTrue(all(row[field] == "" for row in rows))

    def test_invalid_measurements_still_leave_valid_failure_json(self):
        for elapsed in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(elapsed=elapsed), tempfile.TemporaryDirectory() as temporary:
                def measure(call, synchronize):
                    return call(), elapsed
                code, report = self.run_main(Path(temporary) / "run", measure=measure)
                self.assert_failed(code, report)
                self.assertEqual(report["cases"][0]["samples_ms"], {method: [] for method in METHODS})

    def test_repeated_output_failure_cannot_pass(self):
        for returned_status in (False, True):
            runtime = (ProtocolRuntime(return_failed_validation=2) if returned_status
                       else ProtocolRuntime(fail_validation=2))
            with self.subTest(returned_status=returned_status), tempfile.TemporaryDirectory() as temporary:
                code, report = self.run_main(Path(temporary) / "run", runtime)
                self.assert_failed(code, report)

    def test_later_failure_preserves_completed_case_without_passing_suite(self):
        with tempfile.TemporaryDirectory() as temporary:
            code, report = self.run_main(Path(temporary) / "run", ProtocolRuntime(fail_validation=8))
            self.assertNotEqual(code, 0)
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["passed_cases"], 1)
            self.assertEqual([case["status"] for case in report["cases"]],
                             ["passed", "failed"] + ["not_run"] * 5)
            for field in RATIOS:
                self.assertIn(field, report["cases"][0])
                self.assertNotIn(field, report["cases"][1])

    def test_interruption_is_recorded_without_passing(self):
        measure = mock.Mock(side_effect=KeyboardInterrupt())
        with tempfile.TemporaryDirectory() as temporary:
            code, report = self.run_main(Path(temporary) / "run", measure=measure)
            self.assertEqual(code, 130)
            self.assertEqual(report["status"], "interrupted")
            self.assertEqual(report["passed_cases"], 0)
            self.assertEqual(report["cases"][0]["status"], "failed")
            for field in RATIOS:
                self.assertNotIn(field, report["cases"][0])

    def test_runtime_closes_after_success_failure_and_interruption(self):
        for mode in ("success", "validation_failure", "interruption"):
            runtime = ProtocolRuntime(fail_validation=1 if mode == "validation_failure" else None)
            measure = mock.Mock(side_effect=KeyboardInterrupt()) if mode == "interruption" else synthetic_measure
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                self.run_main(Path(temporary) / "run", runtime, measure, suite="train")
                self.assertEqual(runtime.close_count, 1)

    def test_cleanup_failure_prevents_passed_report(self):
        for fail_validation in (None, 1):
            runtime = ProtocolRuntime(fail_validation=fail_validation)
            runtime.close = mock.Mock(side_effect=RuntimeError("Injected cleanup failure"))
            with self.subTest(fail_validation=fail_validation), tempfile.TemporaryDirectory() as temporary:
                code, report = self.run_main(Path(temporary) / "run", runtime, suite="train")
                self.assertNotEqual(code, 0)
                self.assertEqual(report["status"], "failed")
                self.assertIn("cleanup", report["cleanup_error"].lower())
                expected = "mismatch" if fail_validation else "cleanup"
                self.assertIn(expected, report["error"].lower())
                runtime.close.assert_called_once()

    def test_shared_context_uses_selected_device_and_closes_once(self):
        fake = FakeContextInterop()
        with mock.patch.object(benchmark.ctypes, "CDLL", return_value=fake.driver) as load:
            context = benchmark.SharedPrimaryContext(fake.cuda, fake.torch)
            load.assert_called_once_with("libcuda.so.1")
            self.assertEqual(context.handle, fake.primary_handle)
            self.assertEqual((context.device_ordinal, fake.selected_device), (2, 2))
            self.assertEqual(fake.events,
                             ["retain", "push", "set_device", "init", "current_stream", "stream_context"])
            context.close()
            context.close()
        self.assertEqual(fake.current_handle, fake.original_handle)
        self.assertEqual(fake.events[-3:], ["synchronize", "pop", "detach"])
        self.assertEqual(fake.events.count("pop"), 1)
        self.assertEqual(fake.events.count("detach"), 1)

    def test_shared_context_constructor_failure_restores_previous_context(self):
        for failure, message in (("init_failure", "initialization"), ("switch_on_init", "context changed")):
            fake = FakeContextInterop()
            setattr(fake, failure, True)
            with self.subTest(failure=failure), \
                    mock.patch.object(benchmark.ctypes, "CDLL", return_value=fake.driver):
                with self.assertRaisesRegex(RuntimeError, message):
                    benchmark.SharedPrimaryContext(fake.cuda, fake.torch)
            self.assertEqual(fake.current_handle, fake.original_handle)
            self.assertEqual(fake.events.count("pop"), 1)
            self.assertEqual(fake.events.count("detach"), 1)

    def test_shared_context_rejects_stream_owned_by_another_context(self):
        for during_initialization in (True, False):
            fake = FakeContextInterop()
            with self.subTest(during_initialization=during_initialization), \
                    mock.patch.object(benchmark.ctypes, "CDLL", return_value=fake.driver):
                if during_initialization:
                    fake.stream_owner = fake.original_handle
                    with self.assertRaisesRegex(RuntimeError, "stream does not share"):
                        benchmark.SharedPrimaryContext(fake.cuda, fake.torch)
                else:
                    context = benchmark.SharedPrimaryContext(fake.cuda, fake.torch)
                    fake.stream_owner = fake.original_handle
                    with self.assertRaisesRegex(RuntimeError, "stream does not share"):
                        context.check()
                    context.close()
            self.assertEqual(fake.current_handle, fake.original_handle)
            self.assertEqual(fake.events.count("pop"), 1)
            self.assertEqual(fake.events.count("detach"), 1)

    def test_shared_context_synchronization_failure_still_releases_ownership(self):
        fake = FakeContextInterop()
        with mock.patch.object(benchmark.ctypes, "CDLL", return_value=fake.driver):
            context = benchmark.SharedPrimaryContext(fake.cuda, fake.torch)
            fake.sync_failure = True
            with self.assertRaisesRegex(RuntimeError, "synchronization"):
                context.close()
            context.close()
        self.assertEqual(fake.current_handle, fake.original_handle)
        self.assertEqual(fake.events.count("synchronize"), 1)
        self.assertEqual(fake.events.count("pop"), 1)
        self.assertEqual(fake.events.count("detach"), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
