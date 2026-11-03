#!/usr/bin/env python3
"""Check the experiment protocol on CPU; this does not execute CUDA kernels."""

import builtins
import collections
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


SCRIPT = Path(__file__).with_name("benchmark_attention_resident.py")
METHODS = ("unfused", "fused", "flash")


def load_benchmark():
    spec = importlib.util.spec_from_file_location("resident_protocol_target", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


benchmark = load_benchmark()


class FakePlan:
    """Keep a call log instead of allocating device buffers."""

    workspace_bytes = 1024

    def __init__(self, runtime):
        self.runtime = runtime
        self.output = None
        self.close_count = 0

    def prepare_output(self):
        self.runtime.events.append("prepare_output")
        self.output = None

    def forward(self, method):
        self.runtime.events.append(("forward", method))
        self.output = method

    def synchronize(self):
        self.runtime.events.append("synchronize")

    def capture(self):
        self.runtime.events.append("capture")
        return self.output

    def check_inputs(self):
        self.runtime.events.append("check_inputs")
        if self.runtime.fail_inputs:
            raise AssertionError("Injected input mutation")

    def close(self):
        self.close_count += 1
        self.runtime.events.append("close")
        if self.runtime.fail_close:
            raise RuntimeError("Injected cleanup failure")


class FakeRuntime:
    def __init__(self, fail_compare=None, fail_measure=None, fail_inputs=False,
                 fail_close=False):
        self.events = []
        self.plan = None
        self.compare_count = 0
        self.measure_count = 0
        self.fail_compare = fail_compare
        self.fail_measure = fail_measure
        self.fail_inputs = fail_inputs
        self.fail_close = fail_close

    def inputs(self, case, seed):
        self.events.append("inputs")
        return ["q", "k", "v"]

    def reference(self, arrays, causal):
        if arrays != ["q", "k", "v"]:
            raise AssertionError("Missing input buffers")
        self.events.append("reference")
        return "reference"

    def create_plan(self, arrays, causal):
        if arrays != ["q", "k", "v"]:
            raise AssertionError("Missing input buffers")
        self.events.append("create_plan")
        self.plan = FakePlan(self)
        return self.plan

    def compare(self, actual, expected, atol, rtol):
        self.compare_count += 1
        self.events.append(("compare", actual))
        if actual not in METHODS or expected != "reference":
            raise AssertionError("Incomplete output validation")
        if self.compare_count == self.fail_compare:
            raise AssertionError("Injected output mismatch")
        return {"max_abs_error": 1e-7 * self.compare_count,
                "max_tolerance_ratio": 1e-3 * self.compare_count}

    def measure(self, plan, method):
        self.measure_count += 1
        self.events.append(("measure", method))
        if self.measure_count == self.fail_measure:
            raise RuntimeError("Injected launch failure")
        plan.forward(method)
        return {"gpu_ms": {"unfused": 12.0, "fused": 6.0, "flash": 3.0}[method],
                "host_ms": {"unfused": 13.0, "fused": 7.0, "flash": 4.0}[method]}

    def environment(self):
        return {"protocol_test_only": True}

    def check_rejections(self):
        return {"status": "passed", "checks": []}


class ResidentProtocolChecks(unittest.TestCase):
    def make_case(self):
        return copy.deepcopy(benchmark.suite_cases("train")[0])

    def run_case(self, runtime=None, repeats=6):
        runtime = runtime or FakeRuntime()
        case = self.make_case()
        benchmark.run_case(runtime, case, warmup=1, repeats=repeats, seed=11111)
        return case, runtime

    def run_main(self, directory, runtime=None, suite="train", edges=None):
        runtime = runtime or FakeRuntime()
        with mock.patch.object(benchmark, "Runtime", return_value=runtime), \
                mock.patch.object(benchmark, "fingerprint", return_value="protocol-hash"), \
                mock.patch.object(benchmark, "command_output", return_value={"output": "protocol-test"}), \
                mock.patch.object(benchmark, "edge_cases", return_value=[] if edges is None else edges), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = benchmark.main(["--suite", suite, "--warmup", "1", "--repeats", "6",
                                   "--output-dir", str(directory)])
        return code, json.loads((directory / "results.json").read_text())

    def test_import_does_not_load_gpu_dependencies(self):
        original = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in {"numpy", "torch", "minitorch", "pycuda"}:
                raise AssertionError("GPU dependency imported in CPU mode")
            return original(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=guarded):
            load_benchmark()

    def test_default_shapes_match_both_previous_sweeps(self):
        cases = benchmark.suite_cases("all")
        expected = [[1, 8, n, 32] for n in (39, 64, 128, 256, 512, 1024)]
        expected += [[128, 8, n, 32] for n in (39, 64, 128, 256, 512)]
        self.assertEqual([case["shape"] for case in cases], expected)
        self.assertEqual(len({case["name"] for case in cases}), 11)
        self.assertTrue(all(case["causal"] is True for case in cases))
        self.assertEqual([case["shape"] for case in benchmark.suite_cases("train")],
                         [[128, 8, 39, 32]])

    def test_custom_sweep_preserves_requested_order(self):
        cases = benchmark.suite_cases("sweep", batch_size=2, lengths=[65, 31])
        self.assertEqual([case["shape"] for case in cases], [[2, 8, 65, 32], [2, 8, 31, 32]])
        with self.assertRaises(ValueError):
            benchmark.suite_cases("unknown")

    def test_shape_limits_reject_unsafe_indices_and_dimensions(self):
        bad = ([1, 1, 0, 32], [0, 1, 32, 32], [1, 0, 32, 32],
               [1, 1, 32, 0], [1, 1, 1025, 32], [1, 1, 32, 129],
               [65536, 1, 1, 1], [8192, 8, 1, 1], [2048, 1, 1024, 32],
               [1, 1, 1], [1, 1, 1, 1, 1], [True, 1, 1, 1], [1.0, 1, 1, 1])
        for shape in bad:
            with self.subTest(shape=shape), self.assertRaises((ValueError, TypeError)):
                benchmark.validate_shape(shape)

    def test_valid_boundaries_use_element_limit_not_old_byte_limit(self):
        for shape in ([1, 1, 1, 1], [1, 1, 1024, 128], [128, 8, 512, 32],
                      [128, 8, 1024, 32], [65535, 1, 1, 1]):
            with self.subTest(shape=shape):
                benchmark.validate_shape(shape)

    def test_orders_balance_positions_and_pair_precedence(self):
        orders = [tuple(benchmark.method_order(i)) for i in range(12)]
        self.assertEqual(benchmark.METHODS, METHODS)
        self.assertEqual(len(set(orders)), 6)
        self.assertEqual(set(collections.Counter(orders).values()), {2})
        for method in METHODS:
            for position in range(3):
                self.assertEqual(sum(order[position] == method for order in orders), 4)
        for first, second in (("unfused", "fused"), ("unfused", "flash"), ("fused", "flash")):
            self.assertEqual(sum(order.index(first) < order.index(second) for order in orders), 6)

    def test_event_timing_contains_only_forward_and_sync(self):
        events = []

        class Stream:
            def synchronize(self):
                events.append("stream_sync")

        class Event:
            def __init__(self, name):
                self.name = name

            def record(self, stream):
                self.assert_stream = stream
                events.append(self.name + "_record")

            def synchronize(self):
                events.append(self.name + "_sync")

            def elapsed_time(self, end):
                if end.name != "end":
                    raise AssertionError("Wrong ending event")
                events.append("elapsed_time")
                return 1.5

        ticks = iter((1000000, 3500000))

        def clock():
            events.append("clock")
            return next(ticks)

        stream, start, end = Stream(), Event("start"), Event("end")
        result = benchmark.measure_forward(lambda: events.append("forward"), stream,
                                           start, end, clock=clock)
        self.assertEqual(events, ["stream_sync", "clock", "start_record", "forward",
                                  "end_record", "end_sync", "clock", "elapsed_time"])
        self.assertIs(start.assert_stream, stream)
        self.assertIs(end.assert_stream, stream)
        self.assertEqual(result, {"gpu_ms": 1.5, "host_ms": 2.5})

    def test_timing_summary_rejects_invalid_or_partial_samples(self):
        invalid = [([], 1), ([1.0], 2), ([1.0, 2.0], 1), ([1.0], 0)]
        invalid += [([value], 1) for value in (0, -1, float("nan"), float("inf"),
                                               -float("inf"), True, "1")]
        for samples, count in invalid:
            with self.subTest(samples=samples, count=count), self.assertRaises(ValueError):
                benchmark.timing_summary(samples, count)
        self.assertEqual(benchmark.timing_summary([8.0, 2.0, 4.0], 3),
                         {"median_ms": 4.0, "min_ms": 2.0, "max_ms": 8.0, "sample_count": 3})

    def test_success_measures_balanced_calls_and_checks_each_output(self):
        case, runtime = self.run_case()
        self.assertEqual(case["status"], "passed")
        measured = [event[1] for event in runtime.events
                    if isinstance(event, tuple) and event[0] == "measure"]
        expected = [method for i in range(6) for method in benchmark.method_order(i)]
        self.assertEqual(measured, expected)
        self.assertEqual(runtime.compare_count, 3 + 6 * 3)
        self.assertEqual(runtime.plan.close_count, 1)
        for method in METHODS:
            self.assertEqual(len(case["raw_samples"][method]), 6)

    def test_setup_and_reference_are_outside_measurement(self):
        case, runtime = self.run_case()
        first_measure = next(i for i, value in enumerate(runtime.events)
                             if isinstance(value, tuple) and value[0] == "measure")
        for event in ("inputs", "reference", "create_plan"):
            self.assertEqual(runtime.events.count(event), 1)
            self.assertLess(runtime.events.index(event), first_measure)
        self.assertEqual(runtime.events[-1], "close")

    def test_initial_correctness_failure_prevents_any_timing(self):
        runtime, case = FakeRuntime(fail_compare=1), self.make_case()
        with self.assertRaisesRegex(AssertionError, "output mismatch"):
            benchmark.run_case(runtime, case, warmup=1, repeats=6, seed=1)
        self.assertEqual(case["status"], "failed")
        self.assertEqual(runtime.measure_count, 0)
        self.assertEqual(runtime.plan.close_count, 1)
        self.assertNotIn("timing", case)
        self.assertNotIn("speedups", case)

    def test_later_correctness_failure_keeps_samples_without_speedups(self):
        runtime, case = FakeRuntime(fail_compare=5), self.make_case()
        with self.assertRaisesRegex(AssertionError, "output mismatch"):
            benchmark.run_case(runtime, case, warmup=1, repeats=6, seed=1)
        self.assertEqual(case["status"], "failed")
        self.assertGreater(sum(map(len, case["raw_samples"].values())), 0)
        self.assertIn("mismatch", case["error"].lower())
        self.assertEqual(runtime.plan.close_count, 1)
        self.assertNotIn("timing", case)
        self.assertNotIn("speedups", case)

    def test_launch_failure_keeps_prior_samples_and_releases_plan(self):
        runtime, case = FakeRuntime(fail_measure=2), self.make_case()
        with self.assertRaisesRegex(RuntimeError, "launch failure"):
            benchmark.run_case(runtime, case, warmup=1, repeats=6, seed=1)
        self.assertEqual(case["status"], "failed")
        self.assertEqual(sum(map(len, case["raw_samples"].values())), 1)
        self.assertEqual(runtime.plan.close_count, 1)
        self.assertNotIn("speedups", case)

    def test_input_mutation_cannot_pass(self):
        runtime, case = FakeRuntime(fail_inputs=True), self.make_case()
        with self.assertRaisesRegex(AssertionError, "input mutation"):
            benchmark.run_case(runtime, case, warmup=1, repeats=6, seed=1)
        self.assertEqual(case["status"], "failed")
        self.assertEqual(runtime.plan.close_count, 1)
        self.assertNotIn("speedups", case)

    def test_existing_output_directory_is_never_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "existing"
            directory.mkdir()
            sentinel = directory / "results.json"
            original = b'{"old_result":true}\n'
            sentinel.write_bytes(original)
            with self.assertRaises((ValueError, FileExistsError)):
                benchmark.claim_output_dir(directory)
            self.assertEqual(sentinel.read_bytes(), original)
            self.assertEqual(list(directory.iterdir()), [sentinel])

    def test_finalization_rejects_failed_checks_and_partial_samples(self):
        case, _ = self.run_case(repeats=6)
        failures = []
        for method in METHODS:
            failed = copy.deepcopy(case)
            failed["status"] = "running"
            failed["correctness"][method]["status"] = "failed"
            failures.append(failed)
            missing = copy.deepcopy(case)
            missing["status"] = "running"
            del missing["correctness"][method]
            failures.append(missing)
            partial = copy.deepcopy(case)
            partial["status"] = "running"
            partial["raw_samples"][method].pop()
            failures.append(partial)
            bad = copy.deepcopy(case)
            bad["status"] = "running"
            bad["raw_samples"][method][0]["host_ms"] = float("nan")
            failures.append(bad)
        for failed in failures:
            with self.subTest(case=failed), self.assertRaises((KeyError, ValueError)):
                benchmark.finalize_case(failed, 6)
            self.assertNotIn("timing", failed)
            self.assertNotIn("speedups", failed)
            self.assertNotEqual(failed["status"], "passed")

    def test_gpu_and_host_ratios_use_their_own_medians(self):
        case, _ = self.run_case()
        self.assertEqual(case["speedups"]["gpu"],
                         {"unfused_over_fused": 2.0, "unfused_over_flash": 4.0,
                          "fused_over_flash": 2.0})
        self.assertEqual(case["speedups"]["host"],
                         {"unfused_over_fused": 13 / 7, "unfused_over_flash": 13 / 4,
                          "fused_over_flash": 7 / 4})

    def test_every_method_keeps_its_worst_error(self):
        case, _ = self.run_case()
        for method in METHODS:
            actual_checks = [i + 1 for i, m in enumerate(
                list(METHODS) + [m for i in range(6) for m in benchmark.method_order(i)]) if m == method]
            stats = case["correctness"][method]
            self.assertEqual(stats["checks"], 7)
            self.assertAlmostEqual(stats["max_abs_error"], max(actual_checks) * 1e-7)
            self.assertAlmostEqual(stats["max_tolerance_ratio"], max(actual_checks) * 1e-3)

    def test_cleanup_failure_cannot_leave_passed_case_or_ratios(self):
        runtime, case = FakeRuntime(fail_close=True), self.make_case()
        with self.assertRaisesRegex(RuntimeError, "cleanup failure"):
            benchmark.run_case(runtime, case, warmup=1, repeats=6, seed=1)
        self.assertEqual(case["status"], "failed")
        self.assertIn("cleanup failure", case["cleanup_error"])
        self.assertNotIn("timing", case)
        self.assertNotIn("speedups", case)
        self.assertEqual(runtime.plan.close_count, 1)

    def test_edge_cleanup_failure_does_not_mark_correctness_passed(self):
        runtime, case = FakeRuntime(fail_close=True), self.make_case()
        with self.assertRaisesRegex(RuntimeError, "cleanup failure"):
            benchmark.run_edge_case(runtime, case, seed=1)
        self.assertEqual(case["status"], "failed")
        self.assertIn("cleanup failure", case["cleanup_error"])
        self.assertEqual(runtime.plan.close_count, 1)

    def test_correctness_failure_marks_the_failing_method(self):
        runtime, case = FakeRuntime(fail_compare=5), self.make_case()
        with self.assertRaises(AssertionError):
            benchmark.run_case(runtime, case, warmup=1, repeats=6, seed=1)
        self.assertEqual(case["correctness"]["fused"]["status"], "failed")

    def test_interruption_still_releases_plan_and_preserves_partial_samples(self):
        runtime, case = FakeRuntime(), self.make_case()
        original = runtime.measure

        def interrupt(plan, method):
            if runtime.measure_count == 1:
                raise KeyboardInterrupt()
            return original(plan, method)

        runtime.measure = interrupt
        with self.assertRaises(KeyboardInterrupt):
            benchmark.run_case(runtime, case, warmup=1, repeats=6, seed=1)
        self.assertEqual(case["status"], "failed")
        self.assertEqual(sum(map(len, case["raw_samples"].values())), 1)
        self.assertEqual(runtime.plan.close_count, 1)
        self.assertNotIn("speedups", case)

    def test_help_and_list_cases_do_not_initialize_cuda_or_write_files(self):
        with mock.patch.object(benchmark, "Runtime", side_effect=AssertionError("CUDA loaded")) as factory:
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as caught:
                benchmark.main(["--help"])
            self.assertEqual(caught.exception.code, 0)
            with tempfile.TemporaryDirectory() as temporary:
                output, directory = io.StringIO(), Path(temporary) / "unused"
                with contextlib.redirect_stdout(output):
                    code = benchmark.main(["--list-cases", "--output-dir", str(directory)])
                self.assertEqual(code, 0)
                self.assertEqual(len(json.loads(output.getvalue())), 11)
                self.assertFalse(directory.exists())
            factory.assert_not_called()

    def test_invalid_cli_rejects_unbalanced_timing_before_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "unused"
            for arguments in (["--repeats", "5"], ["--repeats", "10"], ["--warmup", "0"],
                              ["--device", "-1"], ["--seed", "-1"],
                              ["--lengths", "64"], ["--batch-size", "2"]):
                with self.subTest(arguments=arguments), \
                        mock.patch.object(benchmark, "Runtime") as factory, \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    benchmark.main(["--output-dir", str(directory), *arguments])
                self.assertEqual(caught.exception.code, 2)
                self.assertFalse(directory.exists())
                factory.assert_not_called()

    def test_successful_reports_agree_on_all_three_methods_and_scopes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "run"
            code, report = self.run_main(directory, suite="all")
            self.assertEqual(code, 0)
            self.assertEqual((report["status"], report["passed_cases"]), ("passed", 11))
            self.assertEqual(report["methods"], list(METHODS))
            with (directory / "results.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 11)
            for row, case in zip(rows, report["cases"]):
                self.assertEqual(row["status"], "passed")
                for scope in ("gpu", "host"):
                    for method in METHODS:
                        for metric in ("median_ms", "min_ms", "max_ms", "sample_count"):
                            self.assertEqual(float(row[f"{scope}_{method}_{metric}"]),
                                             case["timing"][scope][method][metric])
                    for name, value in case["speedups"][scope].items():
                        self.assertEqual(float(row[f"{scope}_{name}"]), value)
            markdown = (directory / "results.md").read_text()
            self.assertIn("Status: passed", markdown)
            self.assertIn("Unfused GPU ms", markdown)
            self.assertIn("launch gaps", markdown)

    def test_failed_reports_keep_raw_samples_and_blank_ratio_columns(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "run"
            code, report = self.run_main(directory, FakeRuntime(fail_compare=5), suite="all")
            self.assertNotEqual(code, 0)
            self.assertEqual((report["status"], report["passed_cases"]), ("failed", 0))
            self.assertEqual([case["status"] for case in report["cases"]],
                             ["failed"] + ["not_run"] * 10)
            failed = report["cases"][0]
            self.assertGreater(sum(map(len, failed["raw_samples"].values())), 0)
            self.assertIn("mismatch", failed["error"].lower())
            self.assertNotIn("speedups", failed)
            with (directory / "results.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(row[f"{scope}_unfused_over_flash"] == ""
                                for row in rows for scope in ("gpu", "host")))

    def test_later_failure_keeps_completed_case_without_passing_suite(self):
        with tempfile.TemporaryDirectory() as temporary:
            code, report = self.run_main(Path(temporary) / "run",
                                         FakeRuntime(fail_compare=22), suite="all")
            self.assertNotEqual(code, 0)
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["passed_cases"], 1)
            self.assertEqual([case["status"] for case in report["cases"]],
                             ["passed", "failed"] + ["not_run"] * 9)
            self.assertIn("speedups", report["cases"][0])
            self.assertNotIn("speedups", report["cases"][1])

    def test_bad_measurements_leave_valid_failure_json(self):
        for value in (0.0, -1.0, float("nan"), float("inf")):
            runtime = FakeRuntime()
            original = runtime.measure

            def invalid(plan, method):
                result = original(plan, method)
                result["gpu_ms"] = value
                return result

            runtime.measure = invalid
            with self.subTest(value=value), tempfile.TemporaryDirectory() as temporary:
                code, report = self.run_main(Path(temporary) / "run", runtime)
                self.assertNotEqual(code, 0)
                self.assertEqual(report["status"], "failed")
                self.assertNotIn("speedups", report["cases"][0])

    def test_cleanup_failure_preserves_the_original_calculation_error(self):
        for edge in (False, True):
            runtime, case = FakeRuntime(fail_compare=1, fail_close=True), self.make_case()
            with self.subTest(edge=edge), self.assertRaisesRegex(AssertionError, "output mismatch"):
                if edge:
                    benchmark.run_edge_case(runtime, case, seed=1)
                else:
                    benchmark.run_case(runtime, case, warmup=1, repeats=6, seed=1)
            self.assertEqual(case["status"], "failed")
            self.assertIn("output mismatch", case["error"])
            self.assertIn("cleanup failure", case["cleanup_error"])
            self.assertEqual(runtime.plan.close_count, 1)

    def test_python_plan_destroys_its_native_handle_only_once(self):
        plan = benchmark.Plan.__new__(benchmark.Plan)
        plan.handle = ctypes.c_void_p(0x1234)
        destroy = mock.Mock(return_value=0)
        check = mock.Mock()
        plan.runtime = SimpleNamespace(lib=SimpleNamespace(ar_destroy=destroy), check=check)
        plan.close()
        plan.close()
        destroy.assert_called_once()
        self.assertEqual(destroy.call_args.args[0].value, 0x1234)
        self.assertIsNone(plan.handle.value)
        check.assert_called_once_with(0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
