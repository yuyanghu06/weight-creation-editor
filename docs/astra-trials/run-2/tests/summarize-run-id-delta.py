"""Link the final narrow run-ID fix to the preserved full 91-case evidence."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
RUN2 = HERE.parent
parser = argparse.ArgumentParser()
parser.add_argument("delta", type=Path)
args = parser.parse_args()
full_path = HERE / "shared-process-final-20261118T193132303083Z.json"
delta = json.loads(args.delta.read_bytes())
full = json.loads(full_path.read_bytes())
log = RUN2 / delta["log"]
cases = re.findall(r"^test\S+ \(([^)]+)\) \.\.\. ok$", log.read_text(encoding="utf-8"), re.MULTILINE)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(path):
    return {"path": Path(path).resolve().relative_to(RUN2).as_posix(), "sha256": digest(path)}


changes = {name: {"full_91_sha256": previous, "current_sha256": delta["source_hashes_before"][name]}
           for name, previous in full["source_hashes_after"].items()
           if delta["source_hashes_before"][name] != previous}
assert set(changes) == {"runtime/edit_runner.py", "tests/test_shared_process.py"}
assert delta["passed"] and delta["tests_run"] == len(cases) == len(set(cases)) == 12
assert delta["source_unchanged_during_run"] and not delta["cuda_initialized"]
assert full["passed"] and full["tests_run"] == 91
assert digest(full_path) == "a3659193a2bff7d548c77d0a781d6181c8ac5f713b661b27480b970952a56bc6"
assert digest(HERE / "shared-process-final-summary.json") == "2cf49ad23f6194b4e8e7d381b70c5c38e36c69a8596c90f6c7c699455859f867"
assert digest(HERE / "shared-process-final-report.md") == "980367ae581bec3e73e68311f8fe7f74b34e0b588cf455cd34aa9ca79ee1b53f"
assert delta["source_hashes_after"]["runtime/edit_runner.py"] == "bd973a6a291ea76a005f64ceaeba8659c5a74f9c27fd732a6a3550147c12a7a4"
assert all(digest(RUN2 / name) == value for name, value in delta["source_hashes_after"].items())
syntax_path = HERE / "shared-process-powershell-syntax-20261118T1927464114475Z.json"
syntax = json.loads(syntax_path.read_text(encoding="utf-8-sig"))
assert syntax["passed"] and all(digest(item["path"]) == item["sha256"] for item in syntax["scripts"])
summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "role": "Independent Tester",
    "decision": "PASS_FOR_NARROW_ADMITTED_RUN_ID_FIX", "full_previous_cases_passed": 91,
    "current_targeted_cases_passed": 12, "current_failures": 0, "current_errors": 0, "current_skipped": 0,
    "exact_current_successful_case_ids": cases, "changes_since_full_run": changes,
    "full_previous_result": ref(full_path), "current_delta_result": ref(args.delta), "current_delta_log": ref(log),
    "current_source_hashes": delta["source_hashes_after"], "source_unchanged_during_delta": True,
    "cuda_initialized": False, "historical_full_91_preserved": True,
    "previous_script_syntax_still_bound_to_current_bytes": ref(syntax_path),
    "verified_behavior": [
        "A trial admitted then interrupted before creating its trial folder keeps its run ID reserved.",
        "Repeating its original request ID returns the original saved receipt without another charge.",
        "A different request ID with that admitted run ID is rejected before work, without another model-test charge, thread or completion record.",
        "All12 shared-process/deadline/helper/CLI tests pass against the final edit_runner hash."],
    "scope_statement": "The full91 passed before the narrow fix;12 affected checks were rerun after it. No claim that all91 were rerun after the final fix.",
    "remaining_limits": ["CPU fixtures only; actual checkpoint, GPU fit and Isaac/model behavior remain unmeasured.",
        "Cooperative deadlines cannot interrupt a currently running GPU kernel or simulator operation.",
        "No new batch restart/recovery capability; no live experiment or real layer selection was performed."]}
target = HERE / "shared-process-run-id-delta-summary.json"
with target.open("x", encoding="utf-8") as stream:
    stream.write(json.dumps(summary, indent=2) + "\n")
print(json.dumps({"decision": summary["decision"], "full_previous": 91, "targeted_current": 12,
    "changes": list(changes), "evidence": ref(target)}, indent=2))
