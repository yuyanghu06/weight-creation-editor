"""Seal the expanded two-layer workflow checks without replacing prior evidence."""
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


prior_paths = {
    "final-integrated-20261118T184043821320Z.json": "72b5899d231cb08f72f0ab616d7a8ae5521698fb93bf45149cfd6b24769156d7",
    "independent-final-summary.json": "40f86463ebbd1853902772836babea95e8b6e39938d4b318465a3cfcd3dcffed",
    "independent-final-report.md": "fc58d65c851a2cd4184f7bb42ada0c58621f8e7c0bb0668bd4c942e41c7a6265",
}
prior = {name: {"expected_sha256": expected, "current_sha256": digest(HERE / name),
                "unchanged": digest(HERE / name) == expected} for name, expected in prior_paths.items()}
old_summary = json.loads((HERE / "independent-final-summary.json").read_bytes())
shared = {name: {"accepted_sha256": item["accepted_previous_sha256"], "current_sha256": digest(ROOT / name),
                "unchanged": digest(ROOT / name) == item["accepted_previous_sha256"]}
          for name, item in old_summary["shared_main_runner_files"].items()}
groups = {name: sum(case.startswith(name + ".") for case in case_ids) for name in (
    "test_benchmark_contract", "test_checkpoint_loader", "test_client_preflight", "test_edit_allowance",
    "test_layer_selection", "test_prepared_inputs", "test_qwen_edit_runner", "test_worker")}
config = json.loads(Path(report["config"]).read_bytes())
prepared = {}
for label, owner, key in (("official_source", "benchmark", "source_manifest_ref"),
                          ("official_assets", "benchmark", "asset_manifest_ref"),
                          ("isaaclab_source", "simulator", "isaaclab_source_manifest_ref")):
    ref = config[owner][key]
    value = json.loads(Path(ref["path"]).read_bytes())
    prepared[label] = {"manifest_ref": ref, "verified_file_count": len(value["files"]),
                       "commit": value.get("commit"), "release": value.get("release")}
assert report["passed"] and report["tests_run"] == 79 and len(case_ids) == len(set(case_ids)) == 79
assert report["source_unchanged_during_run"] and not report["cuda_initialized"] and syntax["passed"]
assert all(item["unchanged"] for item in prior.values()) and all(item["unchanged"] for item in shared.values())
assert all(digest(path) == sha for path, sha in (
    (RUN2 / name, sha) for name, sha in report["source_hashes_after"].items()))
assert all(digest(item["path"]) == item["sha256"] for item in syntax["scripts"])
summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "role": "Independent Tester",
    "decision": "PASS_FOR_RUN2_TWO_LAYER_SOFTWARE_PREPARATION", "tests_run": report["tests_run"],
    "failures": report["failures"], "errors": report["errors"], "skipped": report["skipped"],
    "exact_successful_case_ids": case_ids, "groups": groups,
    "test_evidence": reference(args.report), "full_log": reference(log),
    "powershell_syntax_evidence": reference(args.syntax), "powershell_scripts_checked": len(syntax["scripts"]),
    "powershell_scripts_executed": False, "source_unchanged_during_run": True,
    "source_hashes": report["source_hashes_after"], "shared_main_runner_files": shared,
    "historical_64_evidence_preserved": prior, "prepared_inputs_verified": prepared,
    "cuda_initialized": False, "trained_model_loaded": False, "simulator_started": False,
    "real_baseline_trials_run": False, "real_layer_pair_selected": False,
    "software_fixture_workflow": [
        "One persistent CPU model produced all five fixed scored unedited trial records through the actual service/bridge/worker.",
        "Before selection, the service exposed saved finite layer outputs for all 24 fixture blocks on each baseline; array hashes verified.",
        "The typed operation sealed one pair, duplicate IDs returned the same receipt, reselection and active-trial sealing were refused.",
        "The same allocation then applied one native scalar edit, ran a trial, restored B0, ran again and retained the pair/shared allowance.",
        "Five actual malformed-format fixture failures preserved their reasons and received real fake-backend official diagnostics without movement/head calls; explicit uncertainty analysis could seal.",
        "Actual EOS failure scored; cancellation/operator/unknown/invented reasons could not be relabeled as completed model failures.",
        "Actual official-backend scoring methods used confirmation rather than object count and did not advance physics."],
    "practical_limits": [
        "All model and environment objects were disposable CPU fixtures; no real diagnostic experiment or learned-layer conclusion was produced.",
        "Real checkpoint loading/reloading, actual unique parameter count/allowance, GPU fit, Isaac import/render/physics and real model quality remain unmeasured.",
        "Analysis is human-authored evidence; software verifies its existence/hash and baseline identity, not the scientific strength of a chosen pair.",
        "Source/assets were read and hashed. Asset license terms remain separate and unresolved; no existing training process was controlled."]}
target = HERE / "layer-selection-final-summary.json"
with target.open("x", encoding="utf-8") as stream:
    stream.write(json.dumps(summary, indent=2) + "\n")
print(json.dumps({"decision": summary["decision"], "tests": len(case_ids), "groups": groups,
    "source_unchanged": True, "historical_64_unchanged": True, "evidence": reference(target)}, indent=2))
