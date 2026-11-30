"""CPU checks for autograd wiring; these do not execute the CUDA kernel."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import minitorch
from minitorch.tensor_ops import SimpleOps


class WiringOps(SimpleOps):
    """Use a simple affine stand-in to check gradient routing."""

    calls = []

    @staticmethod
    def flash_attention_fw(q, k, v, causal):
        out = q + 2.0 * k + 3.0 * v
        return out, q.zeros(q.shape[:-1]), q.zeros(q.shape[:-1])

    @staticmethod
    def flash_attention_bw(q, k, v, out, m, l, out_grad, causal):
        WiringOps.calls.append((q, k, v, out, m, l, out_grad, causal))
        return out_grad, 2.0 * out_grad, 3.0 * out_grad


class BackwardWiringTests(unittest.TestCase):
    def setUp(self):
        self.backend = minitorch.TensorBackend(WiringOps)
        WiringOps.calls.clear()

    def tensor(self, values, requires_grad=False):
        return minitorch.tensor_from_numpy(
            np.ascontiguousarray(values, dtype=np.float32),
            backend=self.backend, requires_grad=requires_grad,
        )

    def test_gradients_reach_leaves_through_views(self):
        base = np.arange(24, dtype=np.float32).reshape(1, 3, 2, 4) / 24
        leaves = [self.tensor(base + i, True) for i in range(3)]
        q, k, v = [x.permute(0, 2, 1, 3) for x in leaves]
        upstream = self.tensor(base + 1).permute(0, 2, 1, 3)
        q.flash_attention(k, v, causal=True).backward(upstream)
        for multiplier, leaf in enumerate(leaves, 1):
            np.testing.assert_allclose(leaf.grad.to_numpy(), multiplier * (base + 1))
        self.assertEqual(len(WiringOps.calls), 1)
        *saved, causal = WiringOps.calls[0]
        self.assertTrue(causal)
        self.assertTrue(all(x._tensor.is_contiguous() for x in saved))
        self.assertEqual(saved[4].shape, (1, 2, 3))
        np.testing.assert_allclose(saved[3].to_numpy(),
                                   (6 * base + 8).transpose(0, 2, 1, 3))

    def test_shared_input_accumulates_all_three_gradients(self):
        q = self.tensor(np.ones((1, 1, 2, 3)), True)
        q.flash_attention(q, q).sum().backward()
        np.testing.assert_allclose(q.grad.to_numpy(), 6.0)
        self.assertFalse(WiringOps.calls[0][-1])

    def test_inference_does_not_build_a_graph(self):
        q = self.tensor(np.ones((1, 1, 2, 3)))
        self.assertFalse(q.flash_attention(q, q).requires_grad())
        self.assertEqual(WiringOps.calls, [])

    def test_invalid_shapes_fail_before_native_call(self):
        for shape in [(1, 2, 3), (1, 1, 2, 65), (1, 1, 0, 3)]:
            with self.subTest(shape=shape):
                q = self.tensor(np.ones(shape))
                with self.assertRaises(ValueError):
                    q.flash_attention(q, q)
        q = self.tensor(np.ones((1, 1, 2, 3)))
        k = self.tensor(np.ones((1, 1, 3, 3)))
        with self.assertRaises(ValueError):
            q.flash_attention(k, q)


if __name__ == "__main__":
    unittest.main(verbosity=2)
