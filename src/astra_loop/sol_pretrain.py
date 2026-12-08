"""Fit a Sol-authored controller to confirmed SO-101 demonstration commands."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import torch

from .configuration import load_config
from .model.controller_inputs import RetainedEmbeddings
from .model.controller_network import OUTPUT_NAMES
from .model.controller_store import ControllerStore
from .records import canonical, checked_reference, identifier, read_json, reference, resolve
from .simulator.joint_targets import checked_absolute_targets
from .trials.controller_trial import _positions


SHOE_249_ARCHITECTURE = {
    "hidden_width": 128,
    "layer_count": 5,
    "head_count": 8,
    "head_width": 16,
    "feedforward_width": 256,
    "feedforward_layer_count": 2,
}


@dataclass(frozen=True)
class Example:
    decision_ref: dict
    text_tokens: torch.Tensor
    visual_tokens: tuple[torch.Tensor, ...]
    joints: torch.Tensor
    action: torch.Tensor
    moves: bool


def _decision(path):
    decision = read_json(path)
    action = decision["action"]
    if (not isinstance(action, list) or len(action) != len(OUTPUT_NAMES)
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in action)):
        raise ValueError(f"Use eight finite action values in the runner's order: {path}")
    observation = decision["observation"]
    if observation["status"] != "confirmed":
        raise ValueError(f"A demonstration example needs a confirmed observation: {path}")
    if tuple(decision["output_order"]) != OUTPUT_NAMES:
        raise ValueError(f"The demonstration action order differs from the runner: {path}")
    completion = decision["completion"]
    steps = decision["confirmed_native_steps"]
    if steps != len(decision["measured_trajectory"]):
        raise ValueError(f"The recorded native-step count differs from the measurement trace: {path}")
    if completion in {"reached", "explicit_hold", "confirmed_stall", "benchmark_end"}:
        if type(steps) is not int or steps <= 0 or action[6:] != [-1, -1]:
            raise ValueError(f"A movement example needs confirmed steps and both stop flags off: {path}")
        checked_absolute_targets(observation["state"], action[:6])
    elif completion == "sol_stop":
        if type(steps) is not int or steps != 0 or action[6:] != [-1, 1]:
            raise ValueError(f"The Sol stop example needs a confirmed stop and no motion: {path}")
    else:
        raise ValueError(f"Unknown demonstration decision completion {completion!r}: {path}")
    return decision


def read_demonstrations(directories, *, include_held_actions):
    """Read sealed traces only and retain each included decision's original identity."""
    training_rows, sources = [], []
    seen = set()
    for directory in directories:
        directory = Path(directory).resolve()
        if directory in seen:
            raise ValueError(f"The same demonstration was supplied twice: {directory}")
        seen.add(directory)
        manifest_path = directory / "manifest.json"
        result_path = directory / "result.json"
        result = read_json(result_path)
        manifest_ref = result["manifest_ref"]
        if checked_reference(manifest_ref) != manifest_path:
            raise ValueError(f"The sealed demonstration refers to a different manifest: {result_path}")
        manifest = read_json(manifest_path)
        instruction = manifest["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"A demonstration needs the exact nonempty trial instruction: {manifest_path}")
        if (result["simulator_state_unknown"] is not False
                or result["end_source"] not in {"official_evaluator", "sol_stop"}):
            raise ValueError(f"Use a demonstration with a confirmed terminal result: {result_path}")
        added, held = 0, 0
        confirmed_steps, measured_vectors, selected_measured_vectors = 0, 0, 0
        for index, decision_ref in enumerate(result["decision_refs"], start=1):
            path = checked_reference(decision_ref)
            if path != directory / "decisions" / f"{index:06d}.json":
                raise ValueError(f"Unexpected decision order or location: {path}")
            decision = _decision(path)
            row_vectors = sum(point["joint_positions"] is not None for point in decision["measured_trajectory"])
            confirmed_steps += decision["confirmed_native_steps"]
            measured_vectors += row_vectors
            if decision["completion"] == "explicit_hold" and not include_held_actions:
                held += 1
                continue
            training_rows.append((instruction, decision_ref, decision))
            added += 1
            selected_measured_vectors += row_vectors
        sources.append({"manifest_ref": manifest_ref, "result_ref": reference(result_path),
                        "trial_id": manifest["trial_id"], "training_rows": added,
                        "held_rows_excluded": held, "confirmed_native_steps": confirmed_steps,
                        "measured_native_vectors": measured_vectors,
                        "measured_native_vectors_from_selected_decisions": selected_measured_vectors})
    if not any(decision["confirmed_native_steps"] > 0 for _, _, decision in training_rows):
        raise ValueError("The selected demonstration rows contain no confirmed movement")
    return training_rows, sources


def _encode(rows, embeddings):
    examples, text_cache = [], {}
    for instruction, decision_ref, decision in rows:
        if instruction not in text_cache:
            text_cache[instruction] = embeddings.encode_text(instruction).to("cpu", copy=True)
        observation = decision["observation"]
        streams = tuple(tokens.to("cpu", copy=True) for tokens in embeddings.encode_images(observation["image_refs"]))
        examples.append(Example(decision_ref, text_cache[instruction], streams,
                                torch.tensor(_positions(observation["state"]), dtype=torch.float32),
                                torch.tensor(_action_target(decision), dtype=torch.float32),
                                decision["confirmed_native_steps"] > 0))
    return examples


def _action_target(decision):
    action = decision["action"]
    if decision["completion"] != "explicit_hold":
        return action
    measured = next((point["joint_positions"] for point in reversed(decision["measured_trajectory"])
                     if point["joint_positions"] is not None), None)
    if measured is None:
        raise ValueError("An early-ended hold needs a measured endpoint for fitting")
    state = decision["observation"]["state"]
    bounds = {joint["name"]: (joint["lower"], joint["upper"]) for joint in state["joints"]}
    reached = [min(max(position, bounds[name][0]), bounds[name][1])
               for name, position in zip(OUTPUT_NAMES[:6], measured, strict=True)]
    return [*checked_absolute_targets(state, reached), *action[6:]]


def _errors(model, example):
    output = model(example.text_tokens, example.visual_tokens, example.joints)
    expected = example.action.to(output.device)
    squared_errors = (output - expected).square()
    joint_loss = squared_errors[:6].mean() if example.moves else output.new_zeros(())
    return output, joint_loss, squared_errors[6:].mean()


@torch.no_grad()
def _measure(model, examples):
    moves, radian_mse, control_mse, correct_flags, predictions = 0, 0.0, 0.0, 0, []
    for example in examples:
        outputs, position_error, flag_error = _errors(model, example)
        if not (torch.isfinite(outputs).all() and torch.isfinite(position_error) and torch.isfinite(flag_error)):
            raise ValueError("The controller produced a nonfinite prediction or loss")
        moves += int(example.moves)
        radian_mse += position_error.item()
        control_mse += flag_error.item()
        observed = outputs.cpu()
        correct_flags += ((observed[6:] >= 0) == (example.action[6:] >= 0)).sum().item()
        predictions.append({"decision_ref": example.decision_ref, "expected": example.action.tolist(),
                            "predicted": observed.tolist()})
    return {"joint_rmse_radians": math.sqrt(radian_mse / moves),
            "stop_signal_mse": control_mse / len(examples),
            "correct_stop_signs": correct_flags, "total_stop_signs": 2 * len(examples),
            "predictions": predictions}


def fit_controller(*, store, base_version_id, version_id, examples, device, epochs, learning_rate, seed):
    """Fit only the supplied small controller and return tensors and fit evidence."""
    if type(epochs) is not int or epochs <= 0 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Supply positive epoch and learning-rate values")
    base = store.describe(base_version_id)
    if base["architecture"] != SHOE_249_ARCHITECTURE:
        raise ValueError("The Sol study uses the exact uploaded 249-step controller architecture")
    if (store.directory / identifier(version_id)).exists():
        raise ValueError("Choose a fresh immutable controller version ID")
    model = store.materialize(base, device=device).requires_grad_(True)
    before = _measure(model, examples)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    steps = 0
    for _ in range(epochs):
        for index in torch.randperm(len(examples), generator=generator).tolist():
            optimizer.zero_grad(set_to_none=True)
            _, joint_loss, control_loss = _errors(model, examples[index])
            loss = joint_loss + control_loss
            if not torch.isfinite(loss):
                raise ValueError(f"The fit diverged after {steps} optimizer steps")
            loss.backward()
            optimizer.step()
            steps += 1
    after = _measure(model.eval(), examples)
    tensors = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}
    return base, tensors, {"before": before, "after": after, "optimizer": "Adam", "optimizer_steps": steps,
                           "epochs": epochs, "learning_rate": learning_rate, "shuffle_seed": seed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--store-directory", required=True, help="Controller versions directory")
    parser.add_argument("--base-version-id", required=True, help="Fresh Sol-authored version to fit")
    parser.add_argument("--version-id", required=True, help="New ID to save after fitting")
    parser.add_argument("--demonstration", required=True, action="append", help="Directory of a sealed Sol run")
    parser.add_argument("--include-held-actions", action="store_true",
                        help="Fit early-ended holds to their last confirmed measured pose")
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--learning-rate", required=True, type=float)
    parser.add_argument("--device", required=True)
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args(argv)

    store = ControllerStore(args.store_directory)
    if store.describe(args.base_version_id)["architecture"] != SHOE_249_ARCHITECTURE:
        raise ValueError("The Sol study uses the exact uploaded 249-step controller architecture")
    if (store.directory / identifier(args.version_id)).exists():
        raise ValueError("Choose a fresh immutable controller version ID")
    rows, sources = read_demonstrations(args.demonstration, include_held_actions=args.include_held_actions)
    config = load_config(args.config)
    snapshot = resolve(config["project_root"], config["controller"]["encoder_snapshot"])
    print(f"Encoding {len(rows)} confirmed decisions from {len(sources)} sealed demonstrations.",
          file=sys.stderr, flush=True)
    embeddings = RetainedEmbeddings(snapshot, device=args.device)
    examples = _encode(rows, embeddings)
    print(f"Fitting {args.base_version_id} for {args.epochs} epochs on {args.device}.",
          file=sys.stderr, flush=True)
    base, tensors, fit = fit_controller(store=store, base_version_id=args.base_version_id,
                                        version_id=args.version_id, examples=examples, device=args.device,
                                        epochs=args.epochs, learning_rate=args.learning_rate, seed=args.seed)
    dataset = {"sources": sources, "use_held_actions": args.include_held_actions,
               "held_action_target": "last_confirmed_measured_pose" if args.include_held_actions else None,
               "decision_refs": [example.decision_ref for example in examples], "action_order": OUTPUT_NAMES}
    dataset_sha256 = sha256(canonical(dataset).encode("utf-8")).hexdigest()
    origin = {"kind": "sol_demonstration_pretrain", "base_ref": base["manifest_ref"],
              "dataset": dataset, "dataset_sha256": dataset_sha256, "encoder_identity": embeddings.identity,
              "fit": fit}
    saved = store._save(args.version_id, base["architecture"], tensors, origin)
    before, after = fit["before"], fit["after"]
    print(json.dumps({"manifest_ref": saved["manifest_ref"], "weights_ref": saved["weights_ref"],
                      "controller_parameter_count": saved["controller_parameter_count"],
                      "dataset_sha256": dataset_sha256, "demonstration_rows": len(examples),
                      "held_rows_excluded": sum(source["held_rows_excluded"] for source in sources),
                      "measured_native_vectors": sum(source["measured_native_vectors"] for source in sources),
                      "optimizer_steps": fit["optimizer_steps"],
                      "joint_rmse_radians_before": before["joint_rmse_radians"],
                      "joint_rmse_radians_after": after["joint_rmse_radians"],
                      "correct_stop_signs_before": before["correct_stop_signs"],
                      "correct_stop_signs_after": after["correct_stop_signs"],
                      "total_stop_signs": after["total_stop_signs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
