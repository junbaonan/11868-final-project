"""Run or resume the validated pilot and full attention benchmark."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from bench import GROUPS, GRID, PILOT, ROOT, case_config, digest, read, save
from summarize import summarize

HERE = Path(__file__).resolve().parent
FORWARD = [f"{scope}-{phase}" for scope, phase in GROUPS if phase == "forward"]
TRAINING = [f"{scope}-{phase}" for scope, phase in GROUPS if phase != "forward"]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Execution:
    def __init__(self, args):
        self.output = args.output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.seed = args.seed
        self.deadline = args.deadline_epoch or time.time() + args.budget_seconds
        self.target_seconds = args.target_seconds
        self.commands = self.output / "execution.log"
        self.progress_log = args.progress_log
        self.pilot_only = args.pilot_only
        self.pilot_verified = args.pilot_verified

    def record(self, message):
        print(now(), message, flush=True)
        with self.commands.open("a") as file:
            print(now(), message, file=file)
        with self.progress_log.open("a") as file:
            print(f"- {now()} · {message} Artifacts in `{self.output.relative_to(ROOT) if self.output.is_relative_to(ROOT) else self.output}`.",
                  file=file)

    def worker(self, name, *arguments):
        if time.time() >= self.deadline:
            return False
        command = [sys.executable, "-B", str(HERE / "bench.py"), *arguments,
                   "--output", str(self.output), "--seed", str(self.seed),
                   "--deadline", str(self.deadline), "--target-seconds", str(self.target_seconds)]
        with (self.output / f"{name}.log").open("a") as file:
            print(f"\n{now()} $ {shlex.join(command)}", file=file, flush=True)
            result = subprocess.run(command, cwd=ROOT, stdout=file, stderr=subprocess.STDOUT)
            print(f"{now()} exit_code={result.returncode}", file=file, flush=True)
        self.record(f"`{name}` exited {result.returncode}.")
        if result.returncode == 75:
            return False
        result.check_returncode()
        return True

    def archive(self):
        manifest = self.output / "execution.json"
        metadata = {"seed": self.seed, "pilot": PILOT, "grid": GRID, "groups": GROUPS,
                    "full_default": {"warmup": 20, "iterations": 100, "repetitions": 3},
                    "full_target_s_per_case_group_rep": self.target_seconds,
                    "pilot_protocol": {"warmup": 6, "iterations": 12, "repetitions": 3}}
        metadata = json.loads(json.dumps(metadata))
        if manifest.exists() and metadata != read(manifest):
            raise ValueError("Resume requires the original seed and measurement protocol")
        if not manifest.exists():
            save(manifest, metadata)
        path = self.output / "environment.json"
        if not path.exists():
            return self.worker("environment", "environment")
        evidence = read(path)
        for name, expected in evidence["source_sha256"].items():
            if digest(ROOT / name) != expected:
                raise ValueError(f"Source changed since this run started: {name}")
        arch = "sm_" + "".join(map(str, evidence["compute_capability"]))
        for name, expected in evidence["library_sha256"].items():
            if digest(HERE / "build" / arch / name) != expected:
                raise ValueError(f"Library changed since this run started: {name}")
        return True

    def pilot(self):
        if not self.worker("validation-pilot", "validate", "--stage", "pilot"):
            return False
        for rep in range(3):
            if not self.worker(f"pilot-time-rep{rep}", "time", "--stage", "pilot",
                               "--warmup", "6", "--iterations", "12", "--rep", str(rep)):
                return False
        for kind in ("memory", "kernel"):
            if not self.worker(f"pilot-{kind}", kind, "--stage", "pilot"):
                return False
        summarize(self.output, self.seed)
        coverage = read(self.output / "summary-pilot.json")["coverage"]
        expected = len(GROUPS) * len(PILOT) * 4
        if any(coverage[field] != {"passed": expected}
               for field in ("status", "kernel_status", "memory_status")):
            raise RuntimeError(f"Pilot requires {expected} passing rows in each category: {coverage}")
        self.record(f"Pilot qualified. Coverage {coverage}.")
        return True

    def run(self):
        self.record(f"Execution started or resumed with deadline {datetime.fromtimestamp(self.deadline, timezone.utc).isoformat()}.")
        if not self.archive():
            return False
        if self.pilot_only or not self.pilot_verified:
            if not self.pilot():
                return False
        else:
            verification = read(self.output / "pilot-verification.json")
            if verification["status"] != "passed":
                raise RuntimeError("Pilot verification did not pass")
        if self.pilot_only:
            return True
        if not self.worker("validation-full", "validate", "--stage", "full"):
            return False
        for label, groups in (("forward", FORWARD), ("training", TRAINING)):
            for rep in range(3):
                if not self.worker(f"full-{label}-rep{rep}", "time", "--rep", str(rep),
                                   "--groups", *groups):
                    return False
                summarize(self.output, self.seed)
        for name in ("memory", "kernel"):
            if not self.worker(f"full-{name}", name):
                return False
            summarize(self.output, self.seed)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=int, default=7200)
    parser.add_argument("--deadline-epoch", type=float)
    parser.add_argument("--target-seconds", type=float, default=18.0)
    parser.add_argument("--seed", type=int, default=11111)
    parser.add_argument("--progress-log", type=Path, required=True)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--pilot-only", action="store_true")
    stage.add_argument("--pilot-verified", action="store_true")
    args = parser.parse_args()
    if args.budget_seconds <= 0 or args.target_seconds <= 0:
        parser.error("Time budgets must be positive")
    execution = Execution(args)
    started = time.monotonic()
    status = "failed"
    try:
        status = "completed" if execution.run() else "budget_reached"
    finally:
        summarize(execution.output, execution.seed)
        execution.record(f"Execution {status} after {time.monotonic() - started:.1f} s in this invocation.")
    return 0 if status == "completed" else 75


if __name__ == "__main__":
    sys.exit(main())
