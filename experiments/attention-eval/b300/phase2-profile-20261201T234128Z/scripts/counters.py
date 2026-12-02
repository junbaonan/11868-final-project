"""Probe supported Nsight Compute counters, then replay the approved diagnostic cases if granted."""

import argparse
import json
from pathlib import Path
import re
import subprocess

from capture import RUN, SOURCE, execute, stamp, write_json

SECTIONS = ("LaunchStats", "Occupancy", "SpeedOfLight", "ComputeWorkloadAnalysis",
            "MemoryWorkloadAnalysis", "SchedulerStats", "WarpStateStats",
            "SpeedOfLight_HierarchicalSingleRooflineChart")
SHAPES = ((1, 2048), (128, 39), (32, 2048))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("ncu", type=Path)
    args = p.parse_args()
    private = args.private / "counters"
    private.mkdir(exist_ok=True)
    env = {"HOME": str(args.private / "home"), "TMPDIR": str(args.private / "tmp"),
           "PATH": "/usr/local/bin:/usr/bin:/bin", "LC_ALL": "C.UTF-8", "CUDA_VISIBLE_DEVICES": "0"}
    version = subprocess.check_output([args.ncu, "--version"], env=env, text=True).strip()
    common = ["taskset", "-c", "64", args.ncu, "--profile-from-start", "off", "--clock-control", "none"]

    def workload(b, n, method, phase):
        return [args.private / "venv/bin/python", "-B", SOURCE / "profile_case.py",
                "--build-dir", args.private / "build", "--input-manifest", args.archive / "input-manifest.json",
                "--warmups", "3", "--batch", str(b), "--length", str(n), "--method", method,
                "--scope", "resident", "--phase", phase, "--metadata", private / f"b{b}-n{n}-{method}-{phase}.json"]

    probe_log = private / "probe.log"
    command = [*common, "--metrics", "sm__cycles_elapsed.avg", "--launch-count", "1",
               "--cache-control", "none", "--export", private / "probe", *workload(1, 39, "v1", "forward")]
    try:
        execute(command, probe_log, env)
        status = 0
    except subprocess.CalledProcessError as error:
        status = error.returncode
    log = probe_log.read_text(errors="replace")
    permission = re.search(r"^.*(?:ERR_NVGPUCTRPERM|CUPTI_ERROR_INSUFFICIENT_PRIVILEGES).*$", log, re.M)
    other_error = [line.strip() for line in log.splitlines() if re.search(r"(?:ERR_NVGPU|^==ERROR==)", line)]
    probe = {"time_utc": stamp(), "version": version, "metric": "sm__cycles_elapsed.avg",
             "exit_status": status, "hardware_counters": "denied" if permission else "unavailable",
             "diagnostic": permission.group(0).strip() if permission else other_error,
             "driver_admin_only": next((line for line in Path("/proc/driver/nvidia/params").read_text().splitlines()
                                        if "RmProfilingAdminOnly" in line), None),
             "effective_capabilities": next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                                            if line.startswith("CapEff:"))}
    if not permission and status == 0 and (private / "probe.ncu-rep").is_file():
        execute([args.ncu, "--import", private / "probe.ncu-rep", "--page", "raw", "--csv"],
                private / "probe.csv", env)
        if re.search(r"sm__cycles_elapsed\.avg[^\n]*,[\d.,\"]+\s*$", (private / "probe.csv").read_text(), re.M):
            probe["hardware_counters"] = "available"
    write_json(RUN / "metadata/counter-probe.json", probe)
    print(probe, flush=True)
    if probe["hardware_counters"] != "available":
        return
    exports = RUN / "analysis/counters"
    exports.mkdir(exist_ok=True)
    outcomes = {}
    for b, n in SHAPES:
        for phase, methods in (("forward", ("v1", "v2", "math", "efficient")),
                               ("backward", ("v2", "math", "efficient"))):
            for method in methods:
                tag = f"b{b}-n{n}-{method}-{phase}"
                report = private / f"{tag}.ncu-rep"
                options = ["--replay-mode", "kernel", "--cache-control", "all"]
                for section in SECTIONS:
                    options += ["--section", section]
                try:
                    if not report.exists():
                        execute([*common, *options, "--export", private / tag, *workload(b, n, method, phase)],
                                private / f"{tag}.log", env, timeout=600)
                    assert report.stat().st_size > 0
                    execute([args.ncu, "--import", report, "--page", "raw", "--csv"],
                            private / f"{tag}.csv", env)
                    # Only CSV records are public. Nsight's banners and command lines stay private.
                    lines = (private / f"{tag}.csv").read_text().splitlines()
                    csv_rows = [line for line in lines if line.startswith('"')]
                    assert len(csv_rows) > 1
                    (exports / f"{tag}.csv").write_text("\n".join(csv_rows) + "\n")
                    outcomes[tag] = "passed"
                except (subprocess.SubprocessError, AssertionError, OSError) as error:
                    outcomes[tag] = type(error).__name__
                write_json(RUN / "metadata/counter-coverage.json", outcomes)
    if any(status != "passed" for status in outcomes.values()):
        raise SystemExit("One or more counter cases failed; see counter-coverage.json and the private logs")


if __name__ == "__main__":
    main()
