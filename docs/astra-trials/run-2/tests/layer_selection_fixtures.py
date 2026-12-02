"""Explicit disposable B0 evidence for tests of the mandatory selection gate.

These files are software fixtures, never real benchmark results. End-to-end
service tests separately create all five results through the actual Qwen bridge.
"""
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from test_benchmark_contract import EXPECTED_IDS, EXPECTED_QWEN, runtime


def write_baselines(allowance, directory):
    contract = runtime("benchmark_contract")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    audit = allowance.audit_current()
    if audit["current_changed_scalars"] != 0 or not audit["protected_components_unchanged"]:
        raise AssertionError("Baseline fixtures must use the actual unedited guard audit")
    refs = []
    for index, trial in enumerate(EXPECTED_IDS, 1):
        folder = directory / str(trial)
        folder.mkdir()
        image_refs = []
        for camera, source in (("front", "overhead"), ("wrist", "wrist")):
            path = folder / (source + ".png")
            Image.fromarray(np.full((480, 640, 3), index, dtype=np.uint8)).save(path)
            image_refs.append({**contract.reference(path), "camera": camera, "source_camera": source})
        observation = {"status": "confirmed", "turn_id": index,
            "state": {"joint_order": list(EXPECTED_QWEN), "units": "raw_USD_radians", "joints": [
                {"name": name, "position": 0., "velocity": 0., "lower": -1., "upper": 1., "units": "radians"}
                for name in EXPECTED_QWEN]}, "image_refs": image_refs,
            "camera_mapping": {"front": "overhead", "wrist": "wrist"}, "frame_timing": "current_explicit_step"}
        identity = {"checkpoint": deepcopy(allowance.original_checkpoint)}
        decision = {"run_id": "fixture-B0-" + str(trial), "decision_id": "decision-000001", "version_id": "baseline",
            "model_identity": identity, "turn_id": index, "stop_reason": "action_marker",
            "raw_head": {"motors": [0.] * 6, "stop_logits": [-1., 1.], "return_logit": 1.},
            "generated_text": "Disposable CPU fixture stop.<|robot_action|>", "activations": [],
            "fixture": True}
        decision_ref = contract.write_record(folder / "decision.json", decision)
        result = {"trial_id": trial, "run_id": decision["run_id"], "version_id": "baseline", "checkpoint": identity,
            "end_source": "qwen_stop", "decisions": 1, "movement_dispatches": 0, "final_answer_generated": False,
            "decision_refs": [decision_ref], "starting_edit_allowance_audit": deepcopy(audit),
            "ending_edit_allowance_audit": deepcopy(audit), "evaluator": {"trial_id": trial,
                "official_success": False, "objects_in_bin": 0, "object_count": 4,
                "score_source": "current_official_diagnostics", "end_source": "qwen_stop"},
            "last_available_observation": observation, "limits_inherited_from_run1": False,
            "fixture": True, "provenance": "Disposable CPU software verification, not a real benchmark attempt"}
        refs.append(contract.write_record(folder / "result.json", result))
    analysis = directory / "analysis.md"
    analysis.write_text(
        "Disposable CPU software fixture analysis. These five fake B0 results are clean failures. "
        "No causal or model-quality claim is made. The selected actual pair is used only to verify "
        "the immutable gate; all activity comparisons and uncertainty remain the teacher's responsibility.\n",
        encoding="utf-8")
    return refs, contract.reference(analysis)


def seal_fixture(allowance, directory, pair=(0, 1)):
    refs, analysis = write_baselines(allowance, directory)
    return allowance.seal_layers(list(pair), refs, analysis)
