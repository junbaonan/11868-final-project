"""Replay every warmed allocation capture and verify allocator reuse."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
def read(path):
    return json.loads(path.read_text())

def verify(record):
    events = record["events"]
    if record["status"] == "verified_torch_allocator_reuse":
        assert record["peak_live_bytes"] == record["allocation_count"] == 0
        assert all(event["operation"] != 1 for event in events)
        assert record["torch_base_reserved_bytes"] > 0
        assert record["torch_peak_reserved_delta_bytes"] == 0
        assert record["torch_peak_active_delta_bytes"] > 0
        return
    assert record["status"] == "device_allocations_observed", record
    assert len(events) == record["captured_event_count"]
    live = {}
    current = peak = allocated = count = 0
    for event in sorted(events, key=lambda event: event["time"]):
        assert event["context"] == record["context_id"]
        address = event["address"]
        if event["operation"] == 1:
            assert address not in live
            live[address] = event["bytes"]
            current += event["bytes"]
            allocated += event["bytes"]
            count += 1
            peak = max(peak, current)
        else:
            assert event["operation"] == 2
            current -= live.pop(address, 0)
    assert (peak, allocated, count, current) == (
        record["peak_live_bytes"], record["total_allocated_bytes"],
        record["allocation_count"], record["retained_bytes"])

calibration = {}
for stage in ("pilot", "before", "after"):
    payload = read(run / f"memory-calibration-{stage}.json")
    assert payload["passed"]
    verify(payload["metrics"])
    calibration[stage] = payload["metrics"]["peak_live_bytes"]
statuses = Counter()
for item in read(run / "input-manifest.json"):
    shape = item["case"]["name"]
    memory = read(run / "memory" / f"{shape}.json")
    assert set(memory) == {"unfused", "hw4", "v1", "v2", "math", "efficient"}
    for method, operations in memory.items():
        assert set(operations) == {"forward", "backward", "training"}
        for record in operations.values():
            verify(record)
            if record["status"] == "verified_torch_allocator_reuse":
                assert method in ("math", "efficient")
            statuses[record["status"]] += 1
assert sum(statuses.values()) == 90
(run / "memory-verification.json").write_text(json.dumps(
    dict(status="passed", counts=statuses, calibration_peak_bytes=calibration), indent=2) + "\n")
print(f"- {datetime.now(timezone.utc).isoformat()} — All 90 warmed memory captures passed "
      f"event replay or verified Torch allocator reuse. Counts {dict(statuses)}. Calibration {calibration}.")
