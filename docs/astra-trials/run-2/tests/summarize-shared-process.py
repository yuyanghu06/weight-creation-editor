"""Record the current shared-batch checks without replacing earlier evidence."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
RUN2 = HERE.parent
ROOT = RUN2.parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("report", type=Path)
parser.add_argument("syntax", type=Path)
args = parser.parse_args()
report = json.loads(args.report.read_bytes())
syntax = json.loads(args.syntax.read_text(encoding="utf-8-sig"))
log = RUN2 / report["log"]
case_ids = re.findall(r"^test\S+ \(([^)]+)\) \.\.\. ok$", log.read_text(encoding="utf-8"), flags=re.MULTILINE)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(path):
    return {"path": Path(path).resolve().relative_to(RUN2).as_posix(), "sha256": digest(path)}


historical = {
    "final-integrated-20261118T184043821320Z.json": "72b5899d231cb08f72f0ab616d7a8ae5521698fb93bf45149cfd6b24769156d7",
    "independent-final-summary.json": "40f86463ebbd1853902772836babea95e8b6e39938d4b318465a3cfcd3dcffed",
    "independent-final-report.md": "fc58d65c851a2cd4184f7bb42ada0c58621f8e7c0bb0668bd4c942e41c7a6265",
    "layer-selection-final-20261118T190512885821Z.json": "439afa1f5a9080d565dadd9818a533f7d191ad74d96cabadce0ff878b7674199",
    "layer-selection-final-summary.json": "dda64e143c167061b5f3d258080a3e5716c980264ae5ac83175164d0fcbf36ad",
    "layer-selection-final-report.md": "d8bc09921a948180790de64855f68d32855169d4d3c6a0988438973f7bb747bf",
}
prior = {name: {"expected_sha256": expected, "current_sha256": digest(HERE / name),
                "unchanged": digest(HERE / name) == expected} for name, expected in historical.items()}
old = json.loads((HERE / "independent-final-summary.json").read_bytes())
shared = {name: {"accepted_sha256": item["accepted_previous_sha256"], "current_sha256": digest(ROOT / name),
                "unchanged": digest(ROOT / name) == item["accepted_previous_sha256"]}
          for name, item in old["shared_main_runner_files"].items()}
groups = {name: sum(case.startswith(name + ".") for case in case_ids) for name in (
    "test_benchmark_contract", "test_checkpoint_loader", "test_client_preflight", "test_edit_allowance",
    "test_layer_selection", "test_prepared_inputs", "test_qwen_edit_runner", "test_shared_process", "test_worker")}
assert report["passed"] and report["tests_run"] == 91 and len(case_ids) == len(set(case_ids)) == 91
assert report["source_unchanged_during_run"] and not report["cuda_initialized"] and syntax["passed"]
assert all(item["unchanged"] for item in prior.values()) and all(item["unchanged"] for item in shared.values())
assert all(digest(RUN2 / name) == sha for name, sha in report["source_hashes_after"].items())
assert all(digest(item["path"]) == item["sha256"] for item in syntax["scripts"])
config = json.loads(Path(report["config"]).read_bytes())
assert config["experiment_limits"] == {"python_executions": 300, "model_tests": 50, "wall_seconds": 3600}
assert digest(RUN2 / "runtime/edit_allowance.py") == "ac5f1cab201da02c6a5632047dbaa22faa7c3038bad54e02e858d8836a06da6f"
summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "role": "Independent Tester",
    "decision": "PASS_FOR_RUN2_SHARED_BATCH_SOFTWARE_PREPARATION", "tests_run": report["tests_run"],
    "failures": report["failures"], "errors": report["errors"], "skipped": report["skipped"],
    "exact_successful_case_ids": case_ids, "groups": groups, "experiment_limits": config["experiment_limits"],
    "test_evidence": reference(args.report), "full_log": reference(log),
    "powershell_syntax_evidence": reference(args.syntax), "powershell_scripts_checked": len(syntax["scripts"]),
    "powershell_scripts_executed": False, "source_unchanged_during_run": True,
    "source_hashes": report["source_hashes_after"], "shared_main_runner_files": shared,
    "historical_64_and_79_evidence_preserved": prior, "approved_layer_guard_unchanged": True,
    "cuda_initialized": False, "trained_model_loaded": False, "simulator_started": False,
    "real_baseline_trials_run": False, "real_layer_pair_selected": False,
    "fixture_adaptations": [
        "Persistent service fixture now completes all five original diagnostics before seal and runs all five corrections/handoffs and final comparisons before finish.",
        "Oversize-candidate fixture enters correction through its own five baseline records rather than externally sealing before runner startup.",
        "Old arbitrary analysis rejection now checks an unknown unrestricted_exec operation; authorized counted CPU analysis is independently exercised.",
        "Startup fixture supplies the exact approved limits and proves a second directory cannot bypass the store's batch binding.",
        "Preflight null inference fixture expects actual model capacity selection, with experiment limits and allowance still unbound.",
        "Initial long-movement fixture skipped decision registration and caused one KeyError; it now uses actual start_decision/finish_decision. Initial failed evidence remains unchanged."],
    "software_checks": [
        "Five B0 trials consume zero Python and one model test in each task's own allowance.",
        "Analysis charges task11 during cross-task investigation; retention tests charge the currently assigned correction task.",
        "The real counter accepts call300/call50 and refuses the next; exceptions, interruption and invalid/failed helper starts remain charged; exact duplicate IDs do not repeat work.",
        "All five handoffs keep the same model allocation, original B0, selected pair, cumulative values and used counters; finish_task keeps the runner open.",
        "Final five comparisons charge remaining task102 calls with locked weights and no extra budget.",
        "Fresh CPU helper retains more than100KB output plus errors, reads copies, exposes no live model, has CUDA hidden and emits a native candidate accepted through the same guard.",
        "3600-second fake-clock deadlines include reset, token generation and mailbox waits; no later command or scoring snapshot is sent, and unknown outcomes remain unknown.",
        "An unclipped0.5-radian first move reaches the fake backend;257 movements and258 recorded decisions complete without old count restrictions.",
        "Standalone trial CLI attaches to the actual persistent counter path rather than loading another model.",
        "Original manual text remains unchanged and model-visible; appended Run2 native movement rules override historical challenge limits."],
    "practical_limits": [
        "All model/environment objects are disposable CPU fixtures; no real benchmark experiment or layer-quality conclusion was produced.",
        "Counter boundary fixtures prime existing counts near the approved300/50 limits; they do not lower configured limits.",
        "Deadlines are cooperative; a currently running GPU kernel or simulator operation returns before a later command can be suppressed.",
        "Actual trained checkpoint load/reload, unique parameter allowance, combinedGPU fit, Isaac import/render/physics and reasoning/movement quality remain unmeasured.",
        "Batch process restart/recovery is not added; the shared store binding prevents restarting with refilled counters.",
        "Asset terms remain separate and unresolved. No existing training, model service or simulator was started or modified."]}
target = HERE / "shared-process-final-summary.json"
with target.open("x", encoding="utf-8") as stream:
    stream.write(json.dumps(summary, indent=2) + "\n")
print(json.dumps({"decision": summary["decision"], "tests": len(case_ids), "groups": groups,
    "source_unchanged": True, "historical_evidence_unchanged": True, "evidence": reference(target)}, indent=2))
