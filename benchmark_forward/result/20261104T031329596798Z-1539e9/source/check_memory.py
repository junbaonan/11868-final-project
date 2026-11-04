"""CPU accounting checks; pass --gpu to verify known driver/runtime allocations."""
import ctypes
import sys
import unittest
from memory_profile import Event, peak_from_events, Tracker


def event(time, address, size, op):
    return Event(time, address, size, 1, 0, op)


class AccountingChecks(unittest.TestCase):
    def test_peak_tracks_overlap_not_total_churn(self):
        result = peak_from_events([event(1, 1, 10, 1), event(2, 2, 20, 1),
                                  event(3, 1, 10, 2), event(4, 2, 20, 2),
                                  event(5, 1, 15, 1), event(6, 1, 15, 2)])
        self.assertEqual(result['peak_live_bytes'], 30)
        self.assertEqual(result['total_allocated_bytes'], 45)
        self.assertEqual(result['retained_bytes'], 0)

    def test_preexisting_release_does_not_reduce_new_usage(self):
        result = peak_from_events([event(1, 9, 1000, 2), event(2, 1, 15, 1)])
        self.assertEqual(result['peak_live_bytes'], 15)
        self.assertEqual(result['retained_bytes'], 15)

    def test_empty_and_duplicate_events_fail(self):
        for events in ([], [event(1, 1, 10, 1), event(2, 1, 10, 1)]):
            with self.assertRaises(RuntimeError):
                peak_from_events(events)


def gpu_check():
    from benchmark_attention_forward import CudaRuntime, ROOT
    runtime = CudaRuntime(ROOT / 'minitorch/cuda_kernels/flash_attention.so')
    try:
        tracker = Tracker()
        cudart = ctypes.CDLL('/usr/local/cuda/lib64/libcudart.so')
        cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        cudart.cudaFree.argtypes = [ctypes.c_void_p]
        def allocate():
            driver_allocation = runtime.cuda.mem_alloc(2**20)
            pointer = ctypes.c_void_p()
            assert cudart.cudaMalloc(ctypes.byref(pointer), 2 * 2**20) == 0
            assert cudart.cudaFree(pointer) == 0
            driver_allocation.free()
        _, metrics = tracker.measure(allocate, runtime.cuda.Context.synchronize)
        assert metrics['peak_live_bytes'] == 3 * 2**20, metrics
        assert metrics['allocation_count'] == 2, metrics
        assert metrics['retained_bytes'] == 0, metrics
        print('PASS: mixed driver/runtime known allocation peak = 3 MiB, including multiple-context filtering')
    finally:
        runtime.close()


if __name__ == '__main__':
    if '--gpu' in sys.argv:
        gpu_check()
    else:
        unittest.main()
