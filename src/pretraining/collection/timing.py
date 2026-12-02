"""Actual phase timings for the persistent worker; no inferred legacy baseline."""

from datetime import datetime, timedelta, timezone
from functools import lru_cache
import json
from pathlib import Path
import time
import uuid


@lru_cache(maxsize=1)
def _eastern_zone():
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo("America/New_York")
    except (ImportError, KeyError):
        # Windows commonly lacks the IANA database. Cache its actual Eastern
        # offset once for this worker, without installing a timezone package.
        import subprocess
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             "[TimeZoneInfo]::FindSystemTimeZoneById('Eastern Standard Time').GetUtcOffset([DateTimeOffset]::UtcNow).TotalSeconds"],
            capture_output=True, text=True, check=True)
        return timezone(timedelta(seconds=float(result.stdout.strip())), "America/New_York")


class PhaseTimer:
    def __init__(self, output_path: Path, worker_instance_id: str):
        self.output_path = Path(output_path)
        self.worker_instance_id = worker_instance_id
        self._active = {}
        self._eastern = _eastern_zone()

    def start(self, phase, *, example_id=None, attempt_id=None, controller_id=None, request_id=None):
        identifier = uuid.uuid4().hex
        now = datetime.now(timezone.utc)
        self._active[identifier] = {
            "schema_version": 1, "timing_id": identifier, "instance_id": self.worker_instance_id,
            "phase": phase, "example_id": example_id, "attempt_id": attempt_id,
            "controller_id": controller_id, "request_id": request_id,
            "started_at_utc": now.isoformat(), "started_at_eastern": now.astimezone(self._eastern).isoformat(),
            "_started_monotonic": time.perf_counter(),
        }
        return identifier

    def finish(self, id, *, status, details=None):
        record = self._active.pop(id)
        elapsed = time.perf_counter() - record.pop("_started_monotonic")
        now = datetime.now(timezone.utc)
        record.update(finished_at_utc=now.isoformat(), finished_at_eastern=now.astimezone(self._eastern).isoformat(),
                      elapsed_seconds=elapsed, status=status, details=details or {},
                      historical_baseline={"available": False, "reason": "Earlier phase elapsed times were not recorded; file modification times are not a speed baseline."})
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
        return record
