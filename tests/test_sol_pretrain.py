import json

import pytest
import torch

from src.astra_loop import sol_pretrain
from src.astra_loop.model.controller_network import OUTPUT_NAMES
from src.astra_loop.model.controller_store import ControllerStore
from src.astra_loop.records import read_json, reference, write_record


def _sealed_demonstration(directory):
    state = {"joints": [{"name": name, "position": 0, "lower": -1, "upper": 1}
                        for name in OUTPUT_NAMES[:6]]}
    manifest_ref = write_record(directory / "manifest.json", {"instruction": "Place it in the bin.", "trial_id": 11})
    refs = []
    for index, (completion, target, stop, steps) in enumerate((
        ("reached", .2, -1, 3), ("explicit_hold", .4, -1, 1), ("sol_stop", 0, 1, 0),
    ), start=1):
        refs.append(write_record(directory / "decisions" / f"{index:06d}.json", {
            "observation": {"status": "confirmed", "state": state, "image_refs": []},
            "output_order": OUTPUT_NAMES, "action": [target] * 6 + [-1, stop],
            "confirmed_native_steps": steps, "completion": completion,
            "measured_trajectory": [{"joint_positions": [0.3 if completion == "explicit_hold" else target] * 6}] * steps,
        }))
    write_record(directory / "result.json", {"manifest_ref": manifest_ref, "simulator_state_unknown": False,
                                              "end_source": "sol_stop", "decision_refs": refs})


def test_cli_fits_sealed_examples_and_preserves_the_exact_base(tmp_path, monkeypatch, capsys):
    directory = tmp_path / "demo"
    _sealed_demonstration(directory)
    store = ControllerStore(tmp_path / "controllers")
    spec = sol_pretrain.SHOE_249_ARCHITECTURE
    tensors = {name: torch.zeros(shape) for name, shape in store.layout(spec).items()}
    base = store._save("sol-authored", spec, tensors, {"kind": "test_fixture"})
    config = tmp_path / "config.json"
    write_record(config, {"schema_version": 1, "project_root": str(tmp_path),
                          "controller": {"encoder_snapshot": "fake"}})

    class FakeEmbeddings:
        identity = {"kind": "fixture"}

        def __init__(self, snapshot, device):
            assert (snapshot, device) == (tmp_path / "fake", "cpu")

        @torch.inference_mode()
        def encode_text(self, instruction):
            assert instruction == "Place it in the bin."
            return torch.ones((1, 1024), dtype=torch.bfloat16)

        @torch.inference_mode()
        def encode_images(self, image_refs):
            return torch.ones((1, 1024), dtype=torch.bfloat16), torch.ones((1, 1024), dtype=torch.bfloat16)

    monkeypatch.setattr(sol_pretrain, "RetainedEmbeddings", FakeEmbeddings)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        code = sol_pretrain.main(["--config", str(config), "--store-directory", str(store.directory),
                                  "--base-version-id", "sol-authored", "--version-id", "fit",
                                  "--demonstration", str(directory), "--epochs", "2", "--learning-rate", ".01",
                                  "--device", "cpu"])
    finally:
        torch.set_num_threads(threads)
    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["controller_parameter_count"] == 1_387_016
    assert summary["optimizer_steps"] == 4
    assert summary["held_rows_excluded"] == 1
    assert summary["measured_native_vectors"] == 4
    assert summary["joint_rmse_radians_after"] < summary["joint_rmse_radians_before"]
    fitted = store.describe("fit")
    assert fitted["architecture"] == spec
    assert fitted["origin"]["base_ref"] == base["manifest_ref"]
    assert store.describe("sol-authored") == base
    assert fitted["weights_ref"]["sha256"] != base["weights_ref"]["sha256"]
    assert len(fitted["origin"]["fit"]["after"]["predictions"]) == 2


def test_reads_only_verified_demonstration_files(tmp_path):
    _sealed_demonstration(tmp_path)
    rows, sources = sol_pretrain.read_demonstrations([tmp_path], include_held_actions=True)
    assert len(rows) == 3
    assert sources[0]["held_rows_excluded"] == 0
    assert sources[0]["measured_native_vectors_from_selected_decisions"] == 4
    held_decision = rows[1][2]
    assert sol_pretrain._action_target(held_decision) == [0.3] * 6 + [-1, -1]
    assert held_decision["action"] == [0.4] * 6 + [-1, -1]
    stall_decision = {**held_decision, "completion": "confirmed_stall"}
    assert sol_pretrain._action_target(stall_decision) == stall_decision["action"]
    manifest_path = tmp_path / "manifest.json"
    modified = read_json(manifest_path)
    modified["instruction"] = "Different instruction."
    manifest_path.write_text(json.dumps(modified), encoding="utf-8")
    assert reference(manifest_path) != sources[0]["manifest_ref"]
    with pytest.raises(ValueError, match="differs from its recorded identity"):
        sol_pretrain.read_demonstrations([tmp_path], include_held_actions=True)
