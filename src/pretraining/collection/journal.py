"""One worker writes generated progress and managed journal blocks after phases."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
import uuid

from .timing import _eastern_zone


_BEGIN = "<!-- dataset-worker-progress:start -->"
_END = "<!-- dataset-worker-progress:end -->"


def _atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 4:
                raise
            # Retry only this derived-file replacement, never a model/tool call.
            time.sleep(0.025 * (attempt + 1))


def _managed_block(path, body):
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    block = _BEGIN + "\n" + body.rstrip() + "\n" + _END
    if original.count(_BEGIN) != original.count(_END) or original.count(_BEGIN) > 1:
        raise ValueError("Journal managed block is malformed: " + str(path))
    if _BEGIN in original:
        start = original.index(_BEGIN)
        end = original.index(_END, start) + len(_END)
        updated = original[:start] + block + original[end:]
    else:
        first, separator, rest = original.partition("\n")
        updated = first + "\n\n" + block + "\n" + (separator + rest if separator else "") if first.startswith("# ") else block + "\n\n" + original
    _atomic_text(path, updated)


class JournalWriter:
    def __init__(self, project_root: Path, milestone_dir: Path, worker_instance_id: str):
        self.project_root = Path(project_root).resolve()
        self.milestone_dir = Path(milestone_dir).resolve()
        if not self.milestone_dir.is_relative_to(self.project_root / "milestones"):
            raise ValueError("Runtime milestone directory must be inside this project's milestones")
        self.worker_instance_id = worker_instance_id
        self._eastern = _eastern_zone()

    def record_phase(self, phase: dict):
        now = datetime.now(timezone.utc)
        local = now.astimezone(self._eastern)
        phase_name = str(phase["phase"])
        status = str(phase["status"])
        self.milestone_dir.mkdir(parents=True, exist_ok=True)
        progress_path = self.milestone_dir / "progress.json"
        progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {
            "schema_version": 1, "phase_count": 0, "phases": {}, "history_receipts": []}
        slug = re.sub(r"[^a-z0-9]+", "-", phase_name.lower()).strip("-")[:64] or "phase"
        history_name = local.strftime("%Y-%m-%d_%H-%M-%S-%f") + "-worker-" + slug + "-" + uuid.uuid4().hex[:8] + ".md"
        history_path = self.project_root / "milestones/history" / history_name
        receipt_ref = "history/" + history_name
        compact = {**phase, "instance_id": self.worker_instance_id, "recorded_at_utc": now.isoformat(),
                   "recorded_at_eastern": local.isoformat(), "history_receipt": str(history_path)}
        details = json.dumps(phase.get("details", {}), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        identity = ", ".join(f"{key}={phase[key]}" for key in ("example_id", "attempt_id", "controller_id", "request_id") if phase.get(key) is not None) or "worker-level phase"
        template_path = self.project_root / "docs/templates/history-entry.md"
        template = template_path.read_text(encoding="utf-8")
        replacements = {
            "# Pass title": "# Runtime collection phase: " + phase_name,
            "- Local timestamp / acting role / milestone:": f"- Local timestamp / acting role / milestone: {local.isoformat()} America/New_York / persistent Python worker {self.worker_instance_id} / {self.milestone_dir.name}.",
            "- Requested scope:": "- Requested scope: record the actual completed collection phase under the worker's saved batch/configuration; no added examples or movement authority.",
            "- Starting repository state:": f"- Starting repository state: previous runtime progress preserved; {identity}.",
            "- Work performed / changed files:": "- Work performed / changed files: generated milestone progress, machine-managed blocks in milestones/milestone.md and milestones/to-do.md, and this new immutable receipt. Human guides and AGENTS.md are unchanged.",
            "- Decisions:": "- Decisions: preserve raw records and selected outcomes; runtime progress changes do not rewrite human instructions or extend the batch budget.",
            "- Checks and evidence:": "- Checks and evidence: " + details,
            "- Resulting state / acceptance:": f"- Resulting state / acceptance: phase={phase_name}; status={status}; {identity}.",
            "- Remaining work and handoff:": "- Remaining work and handoff: continue only within the worker's checked remaining budget and role ownership. Failed phases remain visible in generated progress; earlier elapsed-time baseline is unavailable.",
        }
        history = template
        for old, new in replacements.items():
            if old not in history:
                raise ValueError("History template field is missing: " + old)
            history = history.replace(old, new, 1)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(history)
        key = ":".join(str(phase.get(field) or "") for field in ("phase", "example_id", "attempt_id", "controller_id"))
        progress["phase_count"] += 1
        progress["instance_id"] = self.worker_instance_id
        progress["latest"] = compact
        progress["phases"][key] = compact
        progress["history_receipts"].append(receipt_ref)
        _atomic_text(progress_path, json.dumps(progress, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        views = self.refresh_views(progress)
        paths = [progress_path, *[Path(path) for path in views["written_paths"]], history_path]
        return {"written_paths": [str(path) for path in paths], "history_receipt": str(history_path),
                "progress_path": str(progress_path), "phase_count": progress["phase_count"]}

    def refresh_views(self, progress: dict):
        """Rebuild derived views from saved progress without recording another phase."""
        latest = progress["latest"]
        phase_name, status = str(latest["phase"]), str(latest["status"])
        instance_id = latest["instance_id"]
        if instance_id != self.worker_instance_id or progress["instance_id"] != instance_id:
            raise ValueError("Saved progress belongs to another worker instance")
        history_path = Path(latest["history_receipt"]).resolve()
        history_root = self.project_root / "milestones/history"
        if history_path.parent != history_root.resolve() or not history_path.is_file():
            raise ValueError("Saved progress must refer to an existing project history receipt")
        history_name = history_path.name
        receipt_ref = "history/" + history_name
        if receipt_ref not in progress["history_receipts"]:
            raise ValueError("Saved progress does not retain its latest history receipt")
        identity = ", ".join(f"{key}={latest[key]}" for key in ("example_id", "attempt_id", "controller_id", "request_id")
                             if latest.get(key) is not None) or "worker-level phase"
        progress_md = self.milestone_dir / "progress.md"
        relative_receipt = "../history/" + history_name
        rows = ["# Generated collection progress", "", f"Latest phase: {phase_name}. Status: {status}.", "",
                f"Worker: `{instance_id}`. Recorded: {latest['recorded_at_eastern']}.", "",
                f"Completed phase records: {progress['phase_count']}. [Latest evidence]({relative_receipt}).", "",
                "| Phase | Example | Attempt | Status |", "| --- | --- | --- | --- |"]
        for item in progress["phases"].values():
            cells = [str(item.get(field) or "—").replace("|", "\\|").replace("\n", " ") for field in ("phase", "example_id", "attempt_id", "status")]
            rows.append("| " + " | ".join(cells) + " |")
        _atomic_text(progress_md, "\n".join(rows) + "\n")
        progress_ref = progress_md.relative_to(self.project_root / "milestones").as_posix()
        milestone_body = ("## Generated worker progress\n\n" + f"Latest phase: {phase_name}; status: {status}; {identity}.\n\n"
                          + f"[Generated progress]({progress_ref}) · [Latest immutable receipt]({receipt_ref}).\n\n"
                          + "Runtime updates only this marked block. Human instructions and earlier milestone text remain below.")
        _managed_block(self.project_root / "milestones/milestone.md", milestone_body)
        todo_rows = ["## Generated worker phase status", ""]
        for item in progress["phases"].values():
            done = item["status"] in {"ok", "success", "successful", "complete", "completed", "pass", "passed", "ready", "accepted"}
            label = str(item["phase"]).replace("\n", " ")
            if item.get("example_id"):
                label += " / " + str(item["example_id"])
            todo_rows.append(f"- [{'x' if done else ' '}] {label}: {item['status']}.")
        todo_rows.extend(["", f"[Generated progress]({progress_ref}) · [Latest receipt]({receipt_ref})."])
        _managed_block(self.project_root / "milestones/to-do.md", "\n".join(todo_rows))
        return {"written_paths": [str(path) for path in (progress_md, self.project_root / "milestones/milestone.md",
                                                          self.project_root / "milestones/to-do.md")],
                "phase_count": progress["phase_count"], "history_receipt": str(history_path)}
