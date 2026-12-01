"""FP64 edge-case and FP32 per-shape validation, outside timed regions."""

import hashlib
import math

import numpy as np
import torch

from experiments.validate_flash_attention_backward import compare, inputs, reference
from adapters import METHODS, Operation, UnsupportedBackend, as_numpy

NAMES = ("O", "dQ", "dK", "dV")


def fingerprints(arrays):
    return {name: hashlib.sha256(memoryview(array).cast("B")).hexdigest()
            for name, array in zip(("Q", "K", "V", "dO"), arrays)}


def statistics_reference(arrays, causal):
    q, k = (torch.from_numpy(x).double() for x in arrays[:2])
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if causal:
        scores.masked_fill_(torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1), -torch.inf)
    maximum = scores.amax(dim=-1)
    denominator = (scores - maximum.unsqueeze(-1)).exp().sum(dim=-1)
    return {"m": maximum.numpy(), "l": denominator.numpy(),
            "LSE": (maximum + denominator.log()).numpy()}


def run_once(native, method, case, arrays, scope, phase="training"):
    operation = Operation(native, method, arrays, case["causal"], scope, phase)
    with operation.policy():
        operation.check_eligibility()
        state, gradients = operation.run()
        torch.cuda.synchronize()
        values = {name: as_numpy(x) for name, x in zip(NAMES, (state[0], *gradients))}
        if operation.project:
            maximum, denominator = (as_numpy(x) for x in state[1:])
            with np.errstate(divide="ignore", invalid="ignore"):
                lse = maximum + np.log(denominator)
            values.update(m=maximum, l=denominator, LSE=lse)
        if scope == "resident":
            before = (operation.inputs if operation.upstream is None
                      else (*operation.inputs, operation.upstream))
            if any(not np.array_equal(as_numpy(tensor), array)
                   for tensor, array in zip(before, arrays)):
                raise RuntimeError("Operation modified a GPU input")
        return values


def validate(native, case, fp64, gate, arrays=None):
    arrays = inputs(case) if arrays is None else arrays
    hashes = fingerprints(arrays)
    result = {"case": case, "inputs_sha256": hashes, "reference": "CPU FP64" if fp64 else "resident FP32 SDPA Math",
              "paths": {}}
    if fp64:
        expected = reference(*arrays, case["causal"])
        expected.update(statistics_reference(arrays, case["causal"]))
    else:
        try:
            expected = run_once(native, "math", case, arrays, "resident")
        except (RuntimeError, ValueError) as error:
            result["reference_error"] = str(error)
            return result

    for scope in ("resident", "host"):
        for method in METHODS:
            key = f"{scope}/{method}"
            if gate.get(key) == "unsupported":
                result["paths"][key] = {"status": "unsupported", "reason": "Backend ineligible in FP64-reference validation"}
                continue
            try:
                actual = run_once(native, method, case, arrays, scope)
                metrics = {name: compare(actual[name], expected[name], case["atol"], case["rtol"])
                           for name in expected if name in actual}
                normalization_ok = "l" not in actual or bool(np.isfinite(actual["LSE"]).all() and (actual["l"] > 0).all())
                forward_ok = normalization_ok and all(metrics[name]["passed"]
                    for name in ("O", "m", "l", "LSE") if name in metrics)
                gradient_ok = forward_ok and all(metrics[name]["passed"] for name in NAMES[1:])
                # Efficient's inference path may dispatch different kernels from training.
                inference = run_once(native, method, case, arrays, scope, "forward")
                metrics["inference_O"] = compare(inference["O"], expected["O"], case["atol"], case["rtol"])
                forward_ok = forward_ok and metrics["inference_O"]["passed"]
                result["paths"][key] = {
                    "status": "passed" if forward_ok and gradient_ok else "failed",
                    "forward": "passed" if forward_ok else "failed",
                    "training": "passed" if gradient_ok else "failed",
                    "metrics": metrics, "normalization_positive_finite": normalization_ok,
                }
            except UnsupportedBackend as error:
                result["paths"][key] = {"status": "unsupported", "reason": str(error)}
            except (RuntimeError, ValueError) as error:
                result["paths"][key] = {"status": "failed", "reason": str(error)}
            torch.cuda.empty_cache()
    if fingerprints(arrays) != hashes:
        raise RuntimeError("Validation modified a CPU input")
    return result
