"""Seal the actual Run2 test outcomes without changing any production input."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
RUN2 = HERE.parent
ROOT = RUN2.parents[2]
report_path = HERE / "final-integrated-20261118T184043821320Z.json"
syntax_path = HERE / "powershell-syntax-20261118T184033169138Z.json"
report = json.loads(report_path.read_bytes())
syntax = json.loads(syntax_path.read_bytes())
log_path = RUN2 / report["log"]
case_ids = re.findall(r"^test\S+ \(([^)]+)\) \.\.\. ok$", log_path.read_text(encoding="utf-8"), flags=re.MULTILINE)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def reference(path):
    return {"path": path.relative_to(RUN2).as_posix(), "sha256": digest(path)}

prior = ROOT / "milestones/astra-reasoning-runner-integration-20261118/tests/independent-final-evidence.json"
previous_shared = json.loads(prior.read_bytes())["production_source_hashes"]
shared_unchanged = {name: {"accepted_previous_sha256": expected, "current_sha256": digest(ROOT / name),
                           "unchanged": digest(ROOT / name) == expected} for name, expected in previous_shared.items()}
config = json.loads(Path(report["config"]).read_bytes())
prepared = {}
for label, owner, key in (("official_source", "benchmark", "source_manifest_ref"),
                           ("official_assets", "benchmark", "asset_manifest_ref"),
                           ("isaaclab_source", "simulator", "isaaclab_source_manifest_ref")):
    ref = config[owner][key]
    value = json.loads(Path(ref["path"]).read_bytes())
    prepared[label] = {"manifest_ref": ref, "verified_file_count": len(value["files"]),
                      "commit": value.get("commit"), "release": value.get("release")}
summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "role": "Independent Tester",
    "decision": "PASS_FOR_RUN2_SOFTWARE_PREPARATION", "tests_run": report["tests_run"],
    "failures": report["failures"], "errors": report["errors"], "skipped": report["skipped"],
    "exact_successful_case_ids": case_ids,
    "groups": {name: sum(case.startswith(name + ".") for case in case_ids) for name in (
        "test_benchmark_contract", "test_checkpoint_loader", "test_client_preflight", "test_edit_allowance",
        "test_prepared_inputs", "test_qwen_edit_runner", "test_worker")},
    "test_evidence": reference(report_path), "full_log": reference(log_path),
    "powershell_syntax_evidence": reference(syntax_path), "powershell_scripts_checked": len(syntax["scripts"]),
    "powershell_scripts_executed": syntax["scripts_executed"],
    "source_unchanged_during_run": report["source_unchanged_during_run"],
    "source_hashes": report["source_hashes_after"], "shared_main_runner_files": shared_unchanged,
    "prepared_inputs_verified": prepared,
    "cuda_initialized": report["cuda_initialized"], "trained_model_loaded": False, "simulator_started": False,
    "existing_training_changed": False,
    "resolved_findings": [
        "Stdio send/flush failures now mark uncertain delivery and block following commands.",
        "Runtime readiness requires the mandatory packages and distinguishes IsaacLab releasev2.3.2 from distribution0.54.2.",
        "Persistent startup resolves relative checkpoint paths from project_root rather than its launch CWD.",
        "A reset that mutates then fails is unknown, is not replayed and blocks the persistent runner's next trial."],
    "earlier_evidence_preserved": [path.name for path in sorted(HERE.glob("*.json"))
        if path.name not in ("independent-final-summary.json", report_path.name, syntax_path.name)],
    "practical_limits": ["CPU fixtures and metadata/hash verification do not establish actual Isaac import/render/physics behavior.",
        "The delivered real Qwen checkpoint, its actual unique parameter count/allowance and real load/reload remain future checks.",
        "Combined GPU fit and movement/reasoning quality remain untested; no training process or live simulator was changed.",
        "The asset license remains separately unresolved; the source code license is not assigned to assets."]}
assert report["passed"] and report["tests_run"] == 64 and len(case_ids) == 64 and len(set(case_ids)) == 64
assert report["source_unchanged_during_run"] and not report["cuda_initialized"] and syntax["passed"]
assert all(value["unchanged"] for value in shared_unchanged.values())
path = HERE / "independent-final-summary.json"
path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"decision": summary["decision"], "tests": len(case_ids), "groups": summary["groups"],
    "powershell_scripts_checked": len(syntax["scripts"]), "shared_main_runner_unchanged": True,
    "evidence": reference(path)}, indent=2))
