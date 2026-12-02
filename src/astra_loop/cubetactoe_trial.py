"""Run the published CubeTacToe policy in the matched Scene 11 trial."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import runpy
import time

from src.pretraining.control import native_creation

from .configuration import load_config
from .records import checked_reference, durable_record, identifier, read_json, reference, resolve, write_record
from .simulator.isaac.client import attached_simulator, controller_client
from .simulator.joint_targets import QWEN_JOINTS, checked_absolute_targets
from .simulator.observations import CAMERA_MAPPING
from .simulator.scenes import load_scenes
from .trials.controller_trial import _positions, run_controller_trial


MODEL_REPO = "ryans1m/CubeTacToe-MTD-Checkpoint-v2"
MODEL_REVISION = "c3fdf7def31c672f9a8b7929383397e7e00e4875"
MODEL_SHA = "a7a1e94877fc023bffb1d8d15da7a04f5b1fd40e7f40d297708c5bc80ebc747b"
CLIP_REPO = "openai/clip-vit-base-patch16"
CLIP_REVISION = "57c216476eefef5ab752ec549e440a49ae4ae5f3"
CLIP_SHA = "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0"
STATS_SHA = "c3e7aea1e36727ab9e77bc52e72db651ae7115721f7605cc648e3a19aa8df7c3"
PREPROCESSOR = "policy_preprocessor.json"
POSTPROCESSOR = "policy_postprocessor.json"
STATS_NAMES = (
    "policy_preprocessor_step_4_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)
CLIP_FILES = ("config.json", "merges.txt", "special_tokens_map.json", "tokenizer.json",
              "tokenizer_config.json", "vocab.json")
INSTRUCTION = "Place each object in the plastic bin"
SCENE_ID = 11
ARRIVAL_RADIANS = 0.01
DISABLED_STOP = -1.0
CAMERA_KEYS = ("observation.images.top", "observation.images.wrist")
CALIBRATION_SOURCE = "source/so101_bench/so101_bench/utils/lerobot_calibration.py"


def _pinned_file(path, expected_digest):
    saved = reference(path)
    if saved["sha256"] != expected_digest:
        raise ValueError(f"The local file differs from the pinned release: {path}")
    return saved


def _joint_calibration(config):
    benchmark = config["benchmark"]
    source_ref = benchmark["source_manifest_ref"]
    source_manifest = read_json(checked_reference({
        **source_ref, "path": str(resolve(config["project_root"], source_ref["path"]))
    }))
    repository = Path(benchmark["repository_root"]).resolve()
    if Path(source_manifest["root"]).resolve() != repository:
        raise ValueError("The calibration manifest belongs to another benchmark checkout")
    source = _pinned_file(repository / CALIBRATION_SOURCE, source_manifest["files"][CALIBRATION_SOURCE])
    official = runpy.run_path(source["path"])
    if tuple(official["LEROBOT_JOINT_ORDER"]) != QWEN_JOINTS:
        raise ValueError("The benchmark calibration order differs from the simulator's six-joint order")

    # Express the benchmark's map as offset + scale * policy value. The official
    # convenience converters also clamp. Leave bounds enforcement to Isaac's
    # measured joint check so an out-of-bounds prediction is never changed into a move.
    offsets, scales = [], []
    for joint in QWEN_JOINTS:
        if joint == "gripper":
            lo, hi = official["USD_SIM_JOINT_LIMITS_DEG"][joint]
            offset, scale = math.radians(lo), math.radians(hi - lo) / 100
        else:
            motor = official["REAL_SO101_CALIBRATION"][joint]
            midpoint = (motor.range_min + motor.range_max) / 2
            offset = math.radians(official["motor_position_to_sim_degrees"](midpoint))
            scale = math.radians(official["STS3215_DEGREES_PER_TICK"]) * (motor.range_max - motor.range_min) / 200
            if motor.drive_mode:
                scale = -scale
        interior = 40.0
        known = official["lerobot_position_to_sim_radians"](joint, interior)
        if not math.isclose(known, offset + scale * interior, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"The action conversion for {joint} differs from the benchmark calibration")
        offsets.append(offset)
        scales.append(scale)
    return source, offsets, scales


class CubeTacToePolicy:
    """Connect native LeRobot inference to the stock matched controller loop."""

    def __init__(self, checkpoint, clip, config, *, device, seed, evidence_directory):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.multi_task_dit.modeling_multi_task_dit import MultiTaskDiTPolicy
        from lerobot.processor import PolicyProcessorPipeline
        from lerobot.processor.converters import (
            batch_to_transition, policy_action_to_transition, transition_to_batch, transition_to_policy_action,
        )
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
        from safetensors.torch import load_file

        self.torch = torch
        self.language_tokens = OBS_LANGUAGE_TOKENS
        self.language_mask = OBS_LANGUAGE_ATTENTION_MASK
        self.instruction = None
        self.evidence_directory = evidence_directory
        self.decisions = 0
        self.last_decision = None
        self.image_refs = None
        self.device = torch.device(device)
        self.seed = seed

        weights = _pinned_file(checkpoint / "model.safetensors", MODEL_SHA)
        stats = {name: _pinned_file(checkpoint / name, STATS_SHA) for name in STATS_NAMES}
        clip_weights = _pinned_file(clip / "pytorch_model.bin", CLIP_SHA)
        calibration, self.offsets, self.scales = _joint_calibration(config)
        training_stats = load_file(checkpoint / STATS_NAMES[0])
        state_and_action_ranges = {
            name: {bound: training_stats[f"{name}.{bound}"].flatten().tolist() for bound in ("min", "max")}
            for name in ("observation.state", "action")
        }

        native = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
        if (set(native.image_features) != set(CAMERA_KEYS) or native.robot_state_feature.shape != (6,)
                or native.action_feature.shape != (6,)):
            raise ValueError("The policy must match the two camera views and six arm values")
        original_action_steps = native.n_action_steps
        native.vision_encoder_name = str(clip)
        native.text_encoder_name = str(clip)
        native.device = str(self.device)
        native.n_action_steps = 1
        self.policy = MultiTaskDiTPolicy.from_pretrained(checkpoint, config=native, strict=True, local_files_only=True)
        self.policy.eval().requires_grad_(False)
        self.policy.reset()
        self.preprocess = PolicyProcessorPipeline.from_pretrained(
            checkpoint, config_filename=PREPROCESSOR,
            overrides={"tokenizer_processor": {"tokenizer_name": str(clip)},
                       "device_processor": {"device": str(self.device)}},
            to_transition=batch_to_transition, to_output=transition_to_batch,
        )
        from lerobot.processor import TokenizerProcessorStep
        from lerobot.processor.converters import create_transition

        self.tokenizer = next(step for step in self.preprocess.steps if isinstance(step, TokenizerProcessorStep))
        self.create_transition = create_transition
        self.transition_to_batch = transition_to_batch
        self.postprocess = PolicyProcessorPipeline.from_pretrained(
            checkpoint, config_filename=POSTPROCESSOR,
            to_transition=policy_action_to_transition, to_output=transition_to_policy_action,
        )

        self.identity = {
            "tokenizer_model_id": CLIP_REPO,
            "clip_revision": CLIP_REVISION,
            "clip_initialization_weights": clip_weights,
            "clip_files": {name: reference(clip / name) for name in CLIP_FILES},
            "preprocessor": reference(checkpoint / PREPROCESSOR),
            "camera_mapping": {"observation.images.top": "overhead", "observation.images.wrist": "wrist"},
            "stock_evidence_visual_tensors": "raw RGB bytes in channel, row, column order",
            "stock_evidence_text_tokens": "native CLIP token IDs",
        }
        self.model_identity = {
            "model_id": MODEL_REPO,
            "revision": MODEL_REVISION,
            "weights_ref": weights,
            "checkpoint_config_ref": reference(checkpoint / "config.json"),
            "training_config_ref": reference(checkpoint / "train_config.json"),
            "postprocessor_ref": reference(checkpoint / POSTPROCESSOR),
            "training_normalization_files": stats,
            "total_system_parameter_count": sum(parameter.numel() for parameter in self.policy.parameters()),
            "joint_order": list(QWEN_JOINTS),
            "policy_action_units": "calibrated LeRobot position values, not radians",
            "training_state_and_action_ranges_in_policy_units": state_and_action_ranges,
            "benchmark_calibration_source": calibration,
            "joint_conversion_radian_offsets": self.offsets,
            "joint_conversion_radians_per_policy_unit": self.scales,
            "joint_conversion": "use benchmark SO-101 calibration without clipping; training-arm calibration is unavailable",
            "checkpoint_action_steps": original_action_steps,
            "dispatched_targets_per_observation": native.n_action_steps,
            "native_prediction_horizon": native.horizon,
            "native_observation_history": native.n_obs_steps,
            "native_num_train_timesteps": native.num_train_timesteps,
            "native_num_inference_steps": native.num_inference_steps,
            "adapter_added_stop_values": {"stop_turn": DISABLED_STOP, "stop_movement": DISABLED_STOP},
            "diffusion_noise_seed": seed,
            "device": str(self.device),
            "software": {name: version(name) for name in ("lerobot", "torch", "transformers", "diffusers")},
        }

    def encode_text(self, instruction):
        if instruction != INSTRUCTION:
            raise ValueError("Use the exact instruction from the prior Scene 11 trial")
        self.instruction = instruction
        transition = self.create_transition(observation={}, complementary_data={"task": instruction})
        tokens = self.transition_to_batch(self.tokenizer(transition))[self.language_tokens]
        return tokens.to(self.device)

    def encode_images(self, image_refs):
        import numpy as np
        from PIL import Image

        by_camera = {item["camera"]: item for item in image_refs}
        if (len(image_refs) != len(CAMERA_MAPPING) or set(by_camera) != set(CAMERA_MAPPING)
                or any(by_camera[camera]["source_camera"] != source for camera, source in CAMERA_MAPPING.items())):
            raise ValueError("Use the confirmed overhead and wrist views from the benchmark")
        images = []
        for camera, key in zip(CAMERA_MAPPING, CAMERA_KEYS, strict=True):
            with Image.open(checked_reference(by_camera[camera])) as image:
                rgb = np.array(image.convert("RGB"), dtype=np.uint8)
            tensor = self.torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
            if tensor.shape != self.policy.config.image_features[key].shape:
                raise ValueError(f"Confirmed {camera} frame does not match the checkpoint image dimensions")
            images.append(tensor)
        self.image_refs = image_refs
        return tuple(images)

    def __call__(self, text_tokens, visual_tokens, joint_angles):
        torch = self.torch
        angles = joint_angles.detach().cpu().tolist()
        policy_positions = [(angle - offset) / scale for angle, offset, scale in
                            zip(angles, self.offsets, self.scales, strict=True)]
        observation = {
            "task": self.instruction,
            "observation.state": torch.tensor(policy_positions, dtype=torch.float32),
            **{key: pixels.to(dtype=torch.float32).div(255) for key, pixels in
               zip(CAMERA_KEYS, visual_tokens, strict=True)},
        }
        batch = self.preprocess(observation)
        if not torch.equal(text_tokens, batch[self.language_tokens]):
            raise ValueError("The model instruction tokens differ from the recorded instruction tokens")
        normalized_action = self.policy.select_action(batch)
        action = self.postprocess(normalized_action)
        if action.shape != (1, 6) or not bool(torch.isfinite(action).all()):
            raise ValueError("The native policy must return six finite joint positions")
        model_targets = action[0].detach().cpu().tolist()
        converted = [offset + scale * value for offset, scale, value in
                     zip(self.offsets, self.scales, model_targets, strict=True)]
        result = torch.tensor([*converted, DISABLED_STOP, DISABLED_STOP], dtype=torch.float32)
        self.decisions += 1
        self.last_decision = {
            "decision": self.decisions,
            "image_refs": self.image_refs,
            "joint_angles_radians": angles,
            "policy_positions": policy_positions,
            "normalized_positions": batch["observation.state"][0].detach().cpu().tolist(),
            "language_attention_mask": batch[self.language_mask][0].detach().cpu().tolist(),
            "model_normalized_action": normalized_action[0].detach().cpu().tolist(),
            "model_targets_lerobot_positions": model_targets,
            "runner_targets_radians": result[:6].tolist(),
        }
        if self.evidence_directory is not None:
            write_record(self.evidence_directory / f"{self.decisions:06d}.json", self.last_decision)
        return result


def _archived_reset(path, scene):
    saved = read_json(path)
    reply = saved["reply"]
    if (saved.get("method") != "load_scene" or reply["reset_identity"]["scene_ref"] != scene["scene_ref"]
            or reply["reset_identity"]["episode"]["instruction"] != INSTRUCTION
            or reply["observation"]["status"] != "confirmed"):
        raise ValueError("The reference must be the confirmed reset from the earlier Scene 11 trial")
    return reply["observation"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--clip", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--prior-reply", required=True, type=Path, help="Earlier Scene 11 load_scene reply")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true", help="Predict from the archived reset without Isaac")
    mode.add_argument("--session-directory", type=Path, help="Attach to the fresh, verified Isaac worker")
    parser.add_argument("--run-directory", type=Path, help="Fresh path for this trial's evidence")
    parser.add_argument("--preview-record", type=Path, help="Optional file for the offline result")
    parser.add_argument("--wait-for-start", action="store_true", help="Wait for Astra's start.json after verifying readiness")
    args = parser.parse_args(argv)
    if not args.preview and args.run_directory is None:
        parser.error("--run-directory is required for a live trial")
    if args.preview and args.wait_for_start:
        parser.error("--wait-for-start is only available for a live trial")

    config = load_config(args.config)
    scenes = load_scenes(config)
    scene = scenes[SCENE_ID]
    prior = _archived_reset(args.prior_reply, scene)
    directory = args.run_directory.resolve() if not args.preview else None
    evidence = directory / "native_decisions" if directory is not None else None
    policy = CubeTacToePolicy(args.checkpoint.resolve(strict=True), args.clip.resolve(strict=True), config,
                               device=args.device, seed=args.seed, evidence_directory=evidence)
    policy.torch.manual_seed(args.seed)
    inputs = {
        "trial_id": SCENE_ID,
        "instruction": INSTRUCTION,
        "scene_ref": scene["scene_ref"],
        "prior_reset_reply_ref": reference(args.prior_reply),
        "arrival_tolerance_radians": ARRIVAL_RADIANS,
        "config_ref": reference(args.config),
        "adapter_ref": reference(__file__),
        "model_identity": policy.model_identity,
        "encoder_identity": policy.identity,
    }
    if args.preview:
        with policy.torch.inference_mode():
            tokens = policy.encode_text(INSTRUCTION)
            images = policy.encode_images(prior["image_refs"])
            joints = policy.torch.tensor(_positions(prior["state"]), dtype=policy.torch.float32, device=tokens.device)
            output = policy(tokens, images, joints)
        targets = checked_absolute_targets(prior["state"], output[:6].tolist())
        result = {**inputs, "native_decision": policy.last_decision, "verified_targets_radians": targets}
        if args.preview_record:
            result["record_ref"] = write_record(args.preview_record, result)
        print(json.dumps(result, allow_nan=False))
        return 0

    run_id = identifier(directory.name)
    directory.mkdir(parents=True, exist_ok=False)
    with controller_client(args.session_directory) as client:
        simulator, fresh = attached_simulator(client, config, scenes)
        info = client.ready["info"]
        if (not fresh or not info.get("controller_half_speed_supported")
                or not info.get("camera_recording_supported")):
            raise ValueError("Use a fresh verified simulator with half-speed motion and both recordings")
        admission = write_record(directory / "admission.json", {**inputs, "run_id": run_id, "simulator": simulator})
        ready_path = directory / "ready.json"
        pid = os.getpid()
        durable_record(ready_path, {
            "protocol": "astra-cubetactoe-scene11-v1", "run_id": run_id, "pid": pid,
            "native_creation": native_creation(pid), "admission_ref": admission,
            "simulator": simulator, "model_identity": policy.model_identity,
        })
        print(json.dumps({"ready_ref": reference(ready_path)}), flush=True)
        if args.wait_for_start:
            marker = directory / "start.json"
            while not marker.is_file():
                time.sleep(0.1)
            if read_json(marker) != {"run_id": run_id}:
                raise ValueError("Astra's start.json must identify this run")
            verified, still_fresh = attached_simulator(client, config, scenes)
            if verified != simulator or not still_fresh:
                raise ValueError("The admitted simulator changed before trial startup")
        result = run_controller_trial(
            policy, policy, client, scene, INSTRUCTION, directory / "execution",
            arrival_tolerance=ARRIVAL_RADIANS, take_interventions=lambda: (),
            model_identity=policy.model_identity, run_id=run_id,
        )
    print(json.dumps({"end_source": result["end_source"], "result_ref": result["result_ref"],
                      "evaluator": result["evaluator"]}, allow_nan=False))
    return 0 if result["end_source"] == "official_evaluator" else 1


if __name__ == "__main__":
    raise SystemExit(main())
