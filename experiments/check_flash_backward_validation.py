"""CPU checks for the reference, comparison rules and validation harness."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import validate_flash_attention_backward as checks
import minitorch as mt
from minitorch.tensor_ops import SimpleOps


class ReferenceOps(SimpleOps):
    """Test the real graph with CPU math in place of CUDA calls."""

    @staticmethod
    def matrix_multiply(a, b):
        return mt.tensor_from_numpy(np.matmul(a.to_numpy(), b.to_numpy()), backend=a.backend)

    @staticmethod
    def flash_attention_fw(q, k, v, causal):
        arrays = [torch.tensor(x.to_numpy(), dtype=torch.float64) for x in (q, k, v)]
        out = checks.attention(*arrays, causal).numpy().astype(np.float32)
        return (mt.tensor_from_numpy(out, backend=q.backend),
                q.zeros(q.shape[:-1]), q.zeros(q.shape[:-1]))

    @staticmethod
    def flash_attention_bw(q, k, v, out, m, l, out_grad, causal):
        reference = checks.reference(q.to_numpy(), k.to_numpy(), v.to_numpy(),
                                     out_grad.to_numpy(), causal)
        return tuple(mt.tensor_from_numpy(reference[name].astype(np.float32), backend=q.backend)
                     for name in ("dQ", "dK", "dV"))


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_single_key_identity(self):
        for case in checks.cases()[:2]:
            q, k, v, upstream = checks.inputs(case)
            result = checks.reference(q, k, v, upstream, case["causal"])
            np.testing.assert_array_equal(result["O"], v)
            np.testing.assert_array_equal(result["dQ"], 0)
            np.testing.assert_array_equal(result["dK"], 0)
            np.testing.assert_array_equal(result["dV"], upstream)

    def test_uniform_attention_has_known_value_gradient(self):
        case = next(c for c in checks.cases() if c["kind"] == "uniform_scores" and not c["causal"])
        q, k, v, upstream = checks.inputs(case)
        result = checks.reference(q, k, v, upstream, False)
        expected = np.broadcast_to(upstream.astype(np.float64).sum(axis=-2, keepdims=True) / q.shape[-2], q.shape)
        np.testing.assert_allclose(result["dV"], expected, atol=1e-14)

    def test_mask_blocks_future_gradients(self):
        case = checks.cases()[-1]
        q, k, v, upstream = checks.inputs(case)
        result = checks.reference(q, k, v, upstream, True)
        np.testing.assert_array_equal(result["dQ"], 0)
        np.testing.assert_array_equal(result["dK"], 0)
        np.testing.assert_array_equal(result["dV"], upstream)

    def test_zero_upstream_gives_zero_gradients(self):
        case = next(c for c in checks.cases() if c["kind"] == "zero_upstream")
        result = checks.reference(*checks.inputs(case), case["causal"])
        for name in checks.QUANTITIES[1:]:
            np.testing.assert_array_equal(result[name], 0)

    def test_reference_gradients_match_finite_differences(self):
        rng = np.random.default_rng(5)
        arrays = [rng.normal(0, 0.5, (1, 1, 3, 2)) for _ in range(4)]
        epsilon = 1e-5
        for causal in (False, True):
            reference = checks.reference(*arrays, causal)
            for index, name in enumerate(checks.QUANTITIES[1:]):
                plus, minus = [a.copy() for a in arrays], [a.copy() for a in arrays]
                position = (0, 0, 1, 1)
                plus[index][position] += epsilon
                minus[index][position] -= epsilon
                def loss(values):
                    out = checks.attention(*(torch.tensor(a, dtype=torch.float64) for a in values[:3]), causal)
                    return float((out * torch.tensor(values[3])).sum())
                numerical = (loss(plus) - loss(minus)) / (2 * epsilon)
                self.assertAlmostEqual(reference[name][position], numerical, places=8)

    def test_comparison_rejects_bad_outputs(self):
        expected = np.array([0.0, 2.0])
        for actual in (np.array([np.nan, 2]), np.array([np.inf, 2]),
                       np.zeros((1, 2)), np.array([0.01, 2])):
            self.assertFalse(checks.compare(actual, expected, 1e-4, 1e-4)["passed"])
        self.assertTrue(checks.compare(expected.copy(), expected, 1e-4, 1e-4)["passed"])

    def test_tolerance_boundary_is_elementwise(self):
        expected = np.array([0.0, 100.0])
        self.assertTrue(checks.compare(np.array([0.0001, 100.01]), expected, 0.0002, 0.0002)["passed"])
        self.assertFalse(checks.compare(np.array([0.001, 100.01]), expected, 0.0002, 0.0002)["passed"])

    def test_case_inputs_are_reproducible_and_fp32(self):
        cases = checks.cases()
        self.assertEqual(len(cases), 27)
        self.assertEqual(len({c["name"] for c in cases}), len(cases))
        for case in cases:
            for first, second in zip(checks.inputs(case), checks.inputs(case)):
                np.testing.assert_array_equal(first, second)
                self.assertEqual(first.dtype, np.float32)
                self.assertTrue(first.flags.c_contiguous)

    def test_tensor_harness_with_cpu_reference_backend(self):
        case = dict(checks.cases()[0], shape=[1, 2, 3, 4], causal=True)
        arrays = checks.inputs(case)
        expected = checks.reference(*arrays, case["causal"])
        actual = checks.tensor_path(mt, mt.TensorBackend(ReferenceOps), arrays, case["causal"])
        self.assertEqual(checks.compare_outputs(actual, expected, case)["status"], "passed")

    def test_view_backward_preserves_permuted_gradient_order(self):
        x = mt.tensor_from_numpy(np.arange(24, dtype=np.float32).reshape(2, 3, 4),
                                  requires_grad=True)
        upstream = np.arange(24, dtype=np.float32).reshape(2, 6, 2)
        x.view(2, 2, 6).permute(0, 2, 1).backward(mt.tensor_from_numpy(upstream))
        expected = upstream.transpose(0, 2, 1).reshape(x.shape)
        np.testing.assert_array_equal(x.grad.to_numpy(), expected)

    def test_module_harness_with_cpu_reference_backend(self):
        for causal in (False, True):
            actual, expected = checks.module_path(mt, mt.TensorBackend(ReferenceOps), causal)
            self.assertEqual(len(expected), 10)
            self.assertEqual(checks.compare_outputs(actual, expected, {"atol": 2e-4, "rtol": 2e-3})["status"], "passed")

    def test_missing_gpu_is_not_reported_as_passed(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(torch.cuda, "is_available", return_value=False):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    code = checks.run(Path(directory))
            report = json.loads((Path(directory) / "results.json").read_text())
            self.assertEqual(code, 1)
            self.assertEqual(report["status"], "failed")
            self.assertTrue(all(c["native"]["status"] == "not_run" for c in report["cases"]))

    def test_reference_only_never_claims_gpu_validation(self):
        subset = checks.cases()[:1]
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(checks, "cases", return_value=subset), \
                 patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA queried")):
                with contextlib.redirect_stdout(io.StringIO()):
                    code = checks.run(Path(directory), reference_only=True)
            report = json.loads((Path(directory) / "results.json").read_text())
            self.assertEqual(code, 0)
            self.assertEqual(report["status"], "reference_ready_gpu_not_run")
            self.assertEqual(report["cases"][0]["native"]["status"], "not_run")
            self.assertEqual(report["cases"][0]["minitorch"]["status"], "not_run")
            self.assertTrue(all(c["status"] == "not_run" for c in report["modules"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
