"""CUPTI peak live device allocations; run separately from latency timing."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def build_tracker():
    cuda = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda'))
    include = Path(os.environ.get('BENCH_CUPTI_INCLUDE', cuda / 'include'))
    libdir = Path(os.environ.get('BENCH_CUPTI_LIBRARY', cuda / 'lib64'))
    header = include / 'cupti.h'
    library = libdir / 'libcupti.so'
    if not header.exists() or not library.exists():
        raise RuntimeError('CUPTI headers/library missing; install CUDA toolkit with CUPTI or set CUDA_HOME')
    target = HERE / '.build' / 'memory_trace.so'
    source = HERE / 'memory_trace.cpp'
    target.parent.mkdir(exist_ok=True)
    if not target.exists() or target.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(['g++', '-std=c++17', '-O2', '-shared', '-fPIC', '-pthread',
            str(source), '-I' + str(include), '-I' + str(cuda / 'include'), '-L' + str(libdir),
            '-Wl,-rpath,' + str(libdir), '-lcupti', '-o', str(target)], check=True)
    return target


class Event(ctypes.Structure):
    _fields_ = [('time', ctypes.c_uint64), ('address', ctypes.c_uint64),
                ('bytes', ctypes.c_uint64), ('context', ctypes.c_uint32),
                ('device', ctypes.c_uint32), ('operation', ctypes.c_uint32)]


def peak_from_events(events):
    live = {}
    current = peak = allocated = count = 0
    for event in events:
        key = (event.device, event.context, event.address)
        if event.operation == 1:  # CUPTI_ACTIVITY_MEMORY_OPERATION_TYPE_ALLOCATION
            if not event.time or not event.bytes or key in live:
                raise RuntimeError('Invalid or duplicate allocation event')
            live[key] = event.bytes
            current += event.bytes
            allocated += event.bytes
            count += 1
            peak = max(peak, current)
        elif event.operation == 2:
            # A release of memory allocated before the capture is not incremental usage.
            current -= live.pop(key, 0)
    if not count:
        raise RuntimeError('No device allocation events captured; refusing to report zero memory')
    return dict(peak_live_bytes=peak, peak_live_mib=peak / 2**20,
                total_allocated_bytes=allocated, allocation_count=count,
                retained_bytes=current, captured_event_count=len(events))


class Tracker:
    def __init__(self):
        self.lib = ctypes.CDLL(str(build_tracker()), mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
        for name in ('trace_start', 'trace_stop'):
            getattr(self.lib, name).restype = ctypes.c_int
        for name in ('trace_count', 'trace_dropped'):
            getattr(self.lib, name).restype = ctypes.c_uint64
        self.lib.trace_events.restype = ctypes.POINTER(Event)
        self.lib.trace_error.argtypes = [ctypes.c_int]
        self.lib.trace_error.restype = ctypes.c_char_p

    def check(self, status):
        if status:
            raise RuntimeError(self.lib.trace_error(status).decode())

    def measure(self, call, synchronize):
        synchronize()
        driver = ctypes.CDLL('libcuda.so.1')
        handle = ctypes.c_void_p()
        if driver.cuCtxGetCurrent(ctypes.byref(handle)) or not handle.value:
            raise RuntimeError('No active CUDA context for memory profiling')
        context_id = ctypes.c_uint32()
        self.lib.cuptiGetContextId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        self.check(self.lib.cuptiGetContextId(handle, ctypes.byref(context_id)))
        self.check(self.lib.trace_start())
        try:
            output = call()
            synchronize()
        finally:
            self.check(self.lib.trace_stop())
        if self.lib.trace_dropped():
            raise RuntimeError('CUPTI dropped events; memory measurement is incomplete')
        count = self.lib.trace_count()
        events = self.lib.trace_events()[:count]
        # CUPTI may emit aliases for other active contexts; only count the
        # context actually executing the measured call.
        metrics = peak_from_events([event for event in events if event.context == context_id.value])
        metrics['context_id'] = context_id.value
        metrics['other_context_events_excluded'] = count - metrics['captured_event_count']
        return output, metrics


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = {'status': 'running', 'scope': 'peak live bytes of device allocations created during one forward call; excludes pre-existing allocations, context, modules, host RAM and other processes',
              'measurement': 'CUPTI MEMORY2 allocation/release events; separate process from latency; one untimed warmed call per method/shape; torch cache emptied before each capture',
              'cases': []}
    runtime = None
    code = 1
    try:
        from benchmark_attention_forward import CudaRuntime, ROOT, METHODS
        import torch
        tracker = Tracker()
        manifest = json.loads((args.input_dir / 'manifest.json').read_text())
        runtime = CudaRuntime(ROOT / 'minitorch/cuda_kernels/flash_attention.so')
        runtime.input_dir = args.input_dir
        report['environment'] = runtime.environment
        for case in manifest['cases']:
            calls, validate, synchronize = runtime.prepare(case, case['seed'])
            entry = {'name': case['name'], 'shape': case['shape'], 'methods': {}}
            report['cases'].append(entry)
            for method in METHODS:
                runtime.check_context()
                warm = calls[method]()
                synchronize()
                del warm
                torch.cuda.empty_cache()
                output, metrics = tracker.measure(calls[method], synchronize)
                runtime.check_context()
                # Compare this profiled output with outputs of all three paths.
                outputs = {name: output if name == method else calls[name]() for name in METHODS}
                synchronize()
                correctness = validate(outputs)
                if correctness['status'] != 'passed':
                    raise RuntimeError('Memory pass correctness failed')
                entry['methods'][method] = dict(status='passed', **metrics)
                del output, outputs
                print(f"MEMORY {case['name']} {method}: {metrics['peak_live_mib']:.4f} MiB", flush=True)
        report['status'], code = 'passed', 0
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        print(report['error'], file=sys.stderr)
    finally:
        if runtime is not None:
            try:
                runtime.close()
            except Exception as exc:
                report.update(status='failed', cleanup_error=str(exc))
                code = 1
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
