"""Explicit-step stdio worker using the pinned official SO-101 Bench environment.

Reset/object-pool construction follows the Apache-2.0 official LeRobot server
at commit 470e09e2b66658049e1248378f20ce39bd134ad6. That server is not imported:
its top-level code launches Isaac and normalized/clamped command transport.
"""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict, is_dataclass
import inspect
import json
import math
from pathlib import Path
import sys
import os
import time
import uuid

from src.pretraining.control import native_creation

from ...configuration import load_config
from ...model.reasoning import KNOWN_MODEL_STOP_REASONS
from ...records import canonical, read_json, reference, write_record
from ..joint_targets import QWEN_JOINTS, USD_JOINTS, checked_absolute_targets, measured_state
from ..observations import CAMERA_MAPPING
from ..scenes import load_scene, load_scenes
from .client import MAILBOX_PROTOCOL, PROTOCOL_TAG
from .direct import serve_direct
from .recording import CameraRecording, configure_camera_recorder


CONTROLLER_HALF_SPEED = "controller_half_speed"


def serializable(value):
    if is_dataclass(value):
        result = {key: serializable(item) for key, item in asdict(value).items()}
        if hasattr(value, "bin_progress"):
            result["bin_progress"] = serializable(value.bin_progress)
        return result
    if isinstance(value, dict):
        return {str(key): serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    if hasattr(value, "detach"):
        return serializable(value.detach().cpu().tolist())
    if hasattr(value, "tolist"):
        return serializable(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    return value


def _cached_current_step_score(env, object_count):
    """Read the official bin score only for the confirmed native step."""
    if type(object_count) is not int or object_count <= 0 or getattr(env, "_so101_pm_tracker_available", False) is not True:
        return None
    try:
        episode_step = serializable(env.episode_length_buf[0])
        tracked_step = serializable(env._so101_pm_last_episode_step[0])
        success_step = serializable(env._so101_success_confirmation_last_episode_step[0])
        common_step = serializable(env.common_step_counter)
        success = serializable(env._so101_success_confirmed_current[0])
        if (any(type(step) is not int or step < 0 for step in (episode_step, tracked_step, success_step, common_step))
                or tracked_step != episode_step or success_step != episode_step or common_step < episode_step
                or type(success) is not bool):
            return None

        diagnostics = getattr(env, "_so101_postmortem_failure_diagnostics", None)
        progress = diagnostics[0].bin_progress if diagnostics and diagnostics[0] is not None else None
        metrics = getattr(env, "_so101_postmortem_goal_metrics", None)
        metric = metrics[0] if metrics else None
        if metric:
            if metric["name"] != "objects_inside_bin":
                return None
            counts = (metric["value"], metric["threshold"])
            # The official goal tracker stores counts as integer-valued floats.
            if any(type(value) not in (int, float)
                   or (type(value) is float and not value.is_integer()) for value in counts):
                return None
            if progress is not None and tuple(progress) != counts:
                return None
            progress = tuple(map(int, counts))
        if progress is None:
            return None
        inside, total = progress
        if type(inside) is not int or type(total) is not int or total != object_count or not 0 <= inside <= total:
            return None
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError):
        return None
    return {"episode_step": episode_step, "common_step_counter": common_step,
            "official_success": success, "objects_in_bin": inside, "object_count": total}


class BenchmarkWorker:
    """Protocol and evidence around an injected official or disposable backend."""
    def __init__(self, backend, output_directory, scenes):
        self.backend, self.directory = backend, Path(output_directory).resolve()
        self.scene_refs = {str(trial_id): deepcopy(scene["scene_ref"]) for trial_id, scene in scenes.items()}
        self.scenes_by_path = {ref["path"]: ref for ref in self.scene_refs.values()}
        self.directory.mkdir(parents=True, exist_ok=True)
        self.sequence, self.turn_id, self.trial_id, self.reset_turn_id = 0, 0, None, None
        self.ledger, self.active, self.last = {}, False, None
        self.camera_recording = self.camera_recording_error = None

    def _start_camera_recording(self, ref, raw):
        self.camera_recording = self.camera_recording_error = None
        set_recording = getattr(self.backend, "set_camera_recording", None)
        control_dt = getattr(self.backend, "control_dt", None)
        if not callable(set_recording) or control_dt is None:
            return
        directory = self.directory / "recordings" / uuid.uuid4().hex
        try:
            recording = CameraRecording(directory, trial_id=self.trial_id, scene_ref=ref, control_dt=control_dt)
        except (OSError, TypeError, ValueError) as error:
            self.camera_recording_error = {"type": type(error).__name__, "message": str(error)}
            return
        recording.capture(lambda: raw["images"])
        self.camera_recording = recording
        set_recording(recording)

    def _seal_camera_recording(self, end_reason, **coverage):
        if self.camera_recording is None or self.camera_recording.finished is not None:
            return
        self.backend.set_camera_recording(None)
        self.camera_recording.seal(end_reason, **coverage)

    def _attach_camera_recording(self, reply):
        if self.camera_recording is not None:
            reply["camera_recording"] = self.camera_recording.summary()
        if self.camera_recording_error is not None:
            reply["camera_recording_error"] = deepcopy(self.camera_recording_error)

    def _save_observation(self, raw, score, *, recorded_step=None):
        import numpy as np
        from PIL import Image
        self.turn_id += 1
        directory = self.directory / "observations" / f"{self.turn_id:06d}"
        directory.mkdir(parents=True, exist_ok=False)
        refs = []
        for exposed, camera in CAMERA_MAPPING.items():
            frame = np.asarray(raw["images"][camera])
            if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                raise ValueError("Official camera frames must be HWC RGB uint8")
            path = directory / f"{camera}.png"
            ref = (self.camera_recording.link_observation(recorded_step, camera, frame, path)
                   if recorded_step is not None and self.camera_recording is not None else None)
            if ref is None:
                with path.open("xb") as stream:
                    Image.fromarray(frame).save(stream, format="PNG")
                ref = reference(path)
            refs.append({**ref, "camera": exposed, "source_camera": camera})
        observation = {"status": "confirmed", "turn_id": self.turn_id, "state": deepcopy(raw["state"]),
                       "image_refs": refs, "camera_mapping": deepcopy(CAMERA_MAPPING),
                       "frame_timing": raw.get("frame_timing", "current_explicit_step")}
        if score is not None:
            observation.update(episode_step=score["episode_step"], common_step_counter=score["common_step_counter"])
        write_record(directory / "observation.json", observation)
        return observation

    def _reply(self, raw, tool, arguments, *, recorded_step=None):
        score = None
        terminal = raw.get("terminated") or raw.get("truncated")
        if (tool in {"load_scene", "observe", "move_joints"} and self.active
                and not terminal and raw.get("frame_timing") == "current_explicit_step"):
            read_score = getattr(self.backend, "current_step_score", None)
            if read_score is not None:
                score = read_score()
        if terminal or raw.get("frame_timing", "current_explicit_step") != "current_explicit_step":
            recorded_step = None
        observation = self._save_observation(raw, score, recorded_step=recorded_step)
        reply = {"observation": observation,
                 "feedback": {"tool": tool, "arguments": deepcopy(arguments), "status": "issued"},
                 "terminated": bool(raw.get("terminated", False)), "truncated": bool(raw.get("truncated", False)),
                 "evaluator": serializable(raw.get("evaluator", {}))}
        if "terminal_state" in raw:
            reply["terminal_state"] = {"state": deepcopy(raw["terminal_state"]), "frame_timing": "terminal_pre_reset"}
        if tool == "load_scene":
            self.reset_turn_id = observation["turn_id"]
        if score is not None:
            reply["current_step_score"] = {**score, "trial_id": self.trial_id,
                "scene_ref": deepcopy(self.scene_refs[str(self.trial_id)]), "reset_turn_id": self.reset_turn_id,
                "observation_turn_id": observation["turn_id"], "score_source": "cached_current_step_bin_progress"}
        self._attach_camera_recording(reply)
        self.last = deepcopy(reply)
        return reply

    def info(self):
        return {**self.backend.info(), "scene_refs": deepcopy(self.scene_refs)}

    def dispatch(self, request):
        request_id = request.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("Each protocol request needs an explicit nonempty request_id")
        fingerprint = canonical(request)
        if request_id in self.ledger:
            previous, reply = self.ledger[request_id]
            if previous != fingerprint:
                raise ValueError("A request ID cannot be reused for a different operation")
            return deepcopy(reply)
        self.sequence += 1
        directory = self.directory / "requests" / f"{self.sequence:06d}"
        write_record(directory / "request.json", request)
        method, arguments = request.get("method"), request.get("arguments", {})
        mutation_started = False
        try:
            if method == "info":
                result = self.info()
            elif method == "load_scene":
                motion_profile = arguments.get("motion_profile")
                if (set(arguments) != {"scene_ref"}
                        and (set(arguments) != {"scene_ref", "motion_profile"}
                             or motion_profile != CONTROLLER_HALF_SPEED)):
                    raise ValueError("Loading a scene requires its saved reference and an optional controller half-speed profile")
                if motion_profile is not None and self.backend.info().get("controller_half_speed_supported") is not True:
                    raise ValueError("This Isaac backend does not support the controller half-speed motion profile")
                ref = arguments["scene_ref"]
                if self.scenes_by_path.get(ref["path"]) != ref:
                    raise ValueError("Select a saved scene registered when this simulator started")
                scene = load_scene(ref)
                trial = scene["episode"]["trial_id"]
                if self.scene_refs.get(str(trial)) != ref:
                    raise ValueError("The saved scene does not match the configured trial")
                self._seal_camera_recording("scene_reloaded")
                self.camera_recording = self.camera_recording_error = None
                mutation_started = True
                raw = (self.backend.load_scene(scene, motion_profile=motion_profile) if motion_profile is not None
                       else self.backend.load_scene(scene))
                self.trial_id, self.active = trial, not (raw.get("terminated") or raw.get("truncated"))
                if self.active:
                    self._start_camera_recording(ref, raw)
                result = self._reply(raw, "load_scene", {"trial_id": trial}, recorded_step=0)
                result.update(scene_ref=ref, reset_identity=scene)
                if motion_profile is not None:
                    result["motion_profile"] = motion_profile
                    if "joint_velocity_caps" in raw:
                        result["joint_velocity_caps"] = deepcopy(raw["joint_velocity_caps"])
            elif method == "observe":
                if self.trial_id is None:
                    raise ValueError("Load a saved scene before observing")
                if not self.active:
                    result = deepcopy(self.last)
                    result.pop("current_step_score", None)
                    self._attach_camera_recording(result)
                else:
                    result = self._reply(self.backend.observe(), "observe", {})
            elif method == "step_absolute":
                if not self.active:
                    raise ValueError("Load a scene before issuing movement targets")
                if set(arguments) != {"targets"}:
                    raise ValueError("A movement request contains only six absolute targets")
                state = self.backend.observe()["state"]
                targets = checked_absolute_targets(state, arguments["targets"])
                mutation_started = True
                recording = self.camera_recording
                recorded_step = recording.expected_frame_count if recording is not None else None
                raw = self.backend.step_absolute(targets)
                if (recording is not None and (self.camera_recording is not recording
                        or recording.expected_frame_count != recorded_step + 1)):
                    recorded_step = None
                if raw.get("terminated") or raw.get("truncated"):
                    end_reason = raw.get("evaluator", {}).get("end_reason", "official_evaluator")
                    self._seal_camera_recording(end_reason, reached_end=True, expect_terminal_frame=True)
                result = self._reply(raw, "move_joints", {"absolute_targets_radians": targets,
                    "joint_order": list(QWEN_JOINTS), "usd_joint_order": list(USD_JOINTS)},
                    recorded_step=recorded_step)
                self.active = not (result["terminated"] or result["truncated"])
            elif method == "stop_snapshot":
                if not self.active:
                    raise ValueError("An active episode is required for a scored stop")
                end_source = arguments.get("end_source", "qwen_stop")
                if end_source not in {"qwen_stop", "controller_stop", "model_no_action"}:
                    raise ValueError("A score snapshot must name an explicit stop or a known model failure")
                if end_source == "model_no_action":
                    model_stop_reason = arguments.get("model_stop_reason")
                    if model_stop_reason not in KNOWN_MODEL_STOP_REASONS:
                        raise ValueError("Only an actual known clean model stop reason can request failure scoring")
                    raw = self.backend.stop_snapshot(end_source=end_source, model_stop_reason=model_stop_reason)
                    self._seal_camera_recording(end_source, reached_end=True)
                    result = self._reply(raw, "model_failure_snapshot", {"model_stop_reason": model_stop_reason})
                else:
                    raw = (self.backend.stop_snapshot(end_source=end_source) if end_source == "controller_stop"
                           else self.backend.stop_snapshot())
                    self._seal_camera_recording(end_source, reached_end=True)
                    result = self._reply(raw, "stop_movement", {})
                self.active = False
            elif method == "finalize_camera_recording":
                if (set(arguments) != {"end_reason", "recording_start_ref"}
                        or not isinstance(arguments["end_reason"], str) or not arguments["end_reason"].strip()):
                    raise ValueError("Recording finalization requires its saved start reference and end reason")
                recording = self.camera_recording
                if recording is None or arguments["recording_start_ref"] != recording.start_ref:
                    raise ValueError("Recording start reference does not match the current scene recording")
                self._seal_camera_recording(arguments["end_reason"])
                result = recording.finish(arguments["end_reason"])
            elif method == "close":
                self._seal_camera_recording("worker_closed")
                self.backend.close()
                self.active = False
                result = {"closed": True}
                self._attach_camera_recording(result)
            else:
                raise ValueError("Unknown Isaac worker operation")
            reply = {"request_id": request_id, "ok": True, "result": result}
        except Exception as error:
            if mutation_started:
                self.active = False
                self._seal_camera_recording("worker_error")
            reply = {"request_id": request_id, "ok": False, "error": {"type": type(error).__name__,
                "message": str(error), "execution_may_be_unknown": mutation_started}}
        write_record(directory / "reply.json", serializable(reply))
        self.ledger[request_id] = (fingerprint, deepcopy(reply))
        return reply


def reset_parameters(episode, layout, pool, asset_names):
    """Official local-slot to pre-spawned object-pool translation."""
    index = {name: i for i, name in enumerate(pool)}
    payload = episode.reset_payload()
    local_to_pool = [index[name] for name in episode.objects]
    payload["active_object_ids"] = local_to_pool
    payload["target_object_id"] = local_to_pool[episode.target_object_id]
    payload["referent_object_ids"] = [local_to_pool[i] for i in episode.referent_object_ids]
    pool_layout = deepcopy(layout)
    pool_layout["objects"] = []
    for original in layout["objects"]:
        entry = deepcopy(original)
        slot = index[str(entry.get("name") or episode.objects[int(entry["slot"])])]
        entry["slot"], entry["asset_name"] = slot, f"object_{slot + 1}"
        pool_layout["objects"].append(entry)
    return {"object_asset_names": asset_names, "object_labels": pool, "task_family": episode.task_family,
        "object_count_range": (len(episode.objects), len(episode.objects)), "active_object_selection": "fixed",
        "fixed_active_object_ids": tuple(payload["active_object_ids"]), "shuffle_object_labels": False,
        "force_bin_all_objects_instruction": False, "episode_spec": payload, "episode_layout": pool_layout}


class OfficialBackend:
    """Construct only after AppLauncher; import-safe modules never start Isaac."""
    def __init__(self, config, scenes, *, env_factory=None, parse_cfg=None):
        import gymnasium as gym
        import isaaclab_tasks  # registers official task dependencies
        import so101_bench.tasks
        from isaaclab_tasks.utils import parse_env_cfg
        from so101_bench.benchmark import episode_is_executable, episode_spec_from_json
        from so101_bench.layouts import normalize_layout_object_slots
        from so101_bench.tasks.direct.so101_bench.so101_bench_env_cfg import configure_env_cfg_for_object_pool
        from so101_bench.utils.lerobot_calibration import LEROBOT_INITIAL_JOINT_POS, lerobot_pose_to_sim_joint_pos
        self.episode_spec, self.normalize_layout = episode_spec_from_json, normalize_layout_object_slots
        self.episode_is_executable = episode_is_executable
        self.default_start = lerobot_pose_to_sim_joint_pos(LEROBOT_INITIAL_JOINT_POS)
        self.benchmark_commit = config["benchmark"]["commit"]
        episodes = {trial: self._scene_parts(scene) for trial, scene in scenes.items()}
        self.pool = list(dict.fromkeys(name for episode, _, _ in episodes.values() for name in episode.objects))
        task = "So101Bench-Bin-v0"
        cfg = (parse_cfg or parse_env_cfg)(task, device=config["simulator"]["device"], num_envs=1)
        episode, layout, initial = next(iter(episodes.values()))
        cfg.scene.robot.init_state.joint_pos = dict(initial)
        self.asset_names = configure_env_cfg_for_object_pool(cfg, self.pool)
        cfg.terminations.failure.params["enforce_max_grasp_attempts"] = False
        cfg.events.reset_benchmark_scene.params.update(reset_parameters(
            episode, layout, self.pool, self.asset_names))
        self._camera_recording = None
        self._native_joint_velocity_caps = None
        self._motion_profile = None
        self._controller_terminal_state = None
        configure_camera_recorder(cfg, self._record_camera_step)
        self.env = (env_factory or gym.make)(task, cfg=cfg)
        self.unwrapped, self.trial_id = self.env.unwrapped, None
        self.object_count = None
        self.control_dt = float(self.unwrapped.step_dt)
        if not math.isclose(self.control_dt, 1 / 30) or not math.isclose(float(cfg.sim.dt), 1 / 240):
            raise ValueError("Pinned official 30Hz control/240Hz physics settings changed")
        self.hold_steps = math.ceil(1.5 / self.control_dt)
        self.joint_ids = [self.unwrapped.scene["robot"].joint_names.index(name) for name in USD_JOINTS]
        self.obs, self.done, self.last = None, True, None

    def info(self):
        return {"benchmark_commit": self.benchmark_commit, "control_hz": 30, "physics_hz": 240,
            "initial_hold_simulated_seconds": 1.5, "four_object_episode_simulated_seconds": 75,
            "wall_wait_advances_physics": False, "max_grasp_attempts_enforced": False,
            "jaw_error_limiter_enabled": False, "target_delta_clamp": None,
            "joint_mapping": dict(zip(QWEN_JOINTS, USD_JOINTS)), "camera_mapping": CAMERA_MAPPING,
            "camera_recording_supported": True, "controller_half_speed_supported": True}

    def set_camera_recording(self, recording):
        self._camera_recording = recording

    def _record_camera_step(self, env):
        recording = getattr(self, "_camera_recording", None)
        is_controller = getattr(self, "_motion_profile", None) == CONTROLLER_HALF_SPEED
        if recording is None and not is_controller:
            return
        terminal = bool(env.reset_buf[0])
        if recording is not None:
            recording.capture(lambda: self._camera_images(env.obs_buf), terminal=terminal)
        if is_controller and terminal:
            try:
                self._controller_terminal_state = self._measured_joints()
            except ValueError:
                # A failed physics state may be unreadable; preserve the official score and camera evidence.
                pass

    def _scene_parts(self, scene):
        trial_id = scene["episode"]["trial_id"]
        episode = self.episode_spec(scene["episode"], source=f"saved scene {trial_id}")
        layout = self.normalize_layout(deepcopy(scene["layout"]), episode.objects)
        if not self.episode_is_executable(episode) or episode.task_family != layout["task_family"]:
            raise ValueError("The saved layout does not match an executable official episode")
        return episode, layout, scene.get("robot_start_radians") or self.default_start

    def _apply_motion_profile(self, robot, motion_profile):
        import torch

        native = getattr(self, "_native_joint_velocity_caps", None)
        if motion_profile is None and native is None:
            return None
        if native is None:
            native = robot.data.joint_vel_limits[:, self.joint_ids].clone()
            if not bool(torch.isfinite(native).all()) or not bool((native > 0).all()):
                raise ValueError("Isaac must provide finite positive native velocity caps for all commanded joints")
            self._native_joint_velocity_caps = native
        caps = native if motion_profile is None else native * 0.5
        robot.write_joint_velocity_limit_to_sim(caps, joint_ids=self.joint_ids)
        applied = robot.data.joint_vel_limits[:, self.joint_ids]
        if not torch.equal(applied, caps):
            raise RuntimeError("Isaac did not apply the requested joint velocity caps")
        if motion_profile is not None:
            return {
                name: {"native_radians_per_second": original, "applied_radians_per_second": effective}
                for name, original, effective in zip(QWEN_JOINTS, native[0].tolist(), applied[0].tolist())
            }
        return None

    def load_scene(self, scene, *, motion_profile=None):
        import torch
        from so101_bench.mdp import mark_benchmark_robot_start
        if motion_profile not in (None, CONTROLLER_HALF_SPEED):
            raise ValueError("Unknown Isaac motion profile")
        self._motion_profile, self._controller_terminal_state = None, None
        episode, layout, initial = self._scene_parts(scene)
        env = self.unwrapped
        start = checked_absolute_targets(self._measured_joints(), [initial[name] for name in USD_JOINTS])
        hold = torch.tensor(start, dtype=torch.float32, device=env.device)
        params = reset_parameters(episode, layout, self.pool, self.asset_names)
        env.cfg.events.reset_benchmark_scene.params.update(params)
        env.event_manager.get_term_cfg("reset_benchmark_scene").params.update(params)
        with torch.inference_mode(False):
            self.env.reset()
            robot, joint_pos = env.scene["robot"], hold.unsqueeze(0)
            velocity_caps = self._apply_motion_profile(robot, motion_profile)
            robot.data.default_joint_pos[:, self.joint_ids] = joint_pos
            robot.data.default_joint_vel[:, self.joint_ids] = torch.zeros_like(joint_pos)
            robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), joint_ids=self.joint_ids)
            robot.set_joint_position_target(joint_pos, joint_ids=self.joint_ids)
            robot.write_data_to_sim()
            env.scene.write_data_to_sim()
            env.sim.forward()
            if env.sim.has_rtx_sensors():
                for _ in range(getattr(env.cfg, "num_rerenders_on_reset", 0)):
                    env.sim.render()
            self.obs = env.observation_manager.compute(update_history=True)
            env.obs_buf = self.obs
        for _ in range(self.hold_steps):
            self.obs, _, terminated, truncated, _ = self.env.step(hold.unsqueeze(0))
            if bool(terminated.any()) or bool(truncated.any()):
                raise RuntimeError("Official reset hold terminated before control start")
        mark_benchmark_robot_start(env, object_asset_names=self.asset_names, bin_name="plastic_bin",
                                   force_robot_start_time=True)
        self.trial_id, self.done = scene["episode"]["trial_id"], False
        self.object_count = len(episode.objects) if episode.task_family == "bin" else None
        self._motion_profile = motion_profile
        raw = self.observe()
        if velocity_caps is not None:
            raw["joint_velocity_caps"] = velocity_caps
        return raw

    @staticmethod
    def _camera_images(observation):
        import numpy as np
        import torch

        images = {}
        for name in ("overhead", "wrist"):
            image = observation["visual"]["rgb_" + name][0]
            if image.dtype != torch.uint8:
                image = (image.clamp(0, 1) * 255 if image.max() <= 1 else image.clamp(0, 255)).to(torch.uint8)
            images[name] = np.ascontiguousarray(image[..., :3].detach().cpu().numpy())
        return images

    def observe(self):
        if self.done and self.last is not None:
            return deepcopy(self.last)
        if self.obs is None:
            raise ValueError("Reset an episode before observing")
        return {"state": self._measured_joints(), "images": self._camera_images(self.obs),
                "frame_timing": "current_explicit_step",
                "terminated": False, "truncated": False, "evaluator": {"trial_id": self.trial_id}}

    def current_step_score(self):
        return _cached_current_step_score(self.unwrapped, self.object_count)

    def _measured_joints(self):
        robot = self.unwrapped.scene["robot"]
        limits = robot.data.joint_pos_limits[0]
        velocity_limits = robot.data.joint_vel_limits[0]
        return measured_state(robot.joint_names, robot.data.joint_pos[0].detach().cpu().tolist(),
            robot.data.joint_vel[0].detach().cpu().tolist(), limits.detach().cpu().tolist(),
            velocity_limits.detach().cpu().tolist())

    def step_absolute(self, targets):
        import torch
        if self.done:
            raise ValueError("Episode is already ended; reset explicitly")
        pre_step = self.observe()
        targets = checked_absolute_targets(pre_step["state"], targets)
        recording = getattr(self, "_camera_recording", None)
        expected_frames = recording.expected_frame_count if recording is not None else None
        obs, reward, terminated, truncated, info = self.env.step(torch.tensor(
            targets, dtype=torch.float32, device=self.unwrapped.device).unsqueeze(0))
        terminated, truncated = bool(terminated.any()), bool(truncated.any())
        if recording is not None and recording.expected_frame_count == expected_frames:
            recording.missing_frame("Isaac did not call the native post-step camera hook",
                                    terminal=terminated or truncated)
        if not (terminated or truncated):
            self.obs = obs
            return self.observe()
        # Do not read current scene tensors: env.step has already auto-reset.
        diagnostics = getattr(self.unwrapped, "_so101_postmortem_failure_diagnostics", None)
        diagnostic = diagnostics[0] if diagnostics else None
        progress = diagnostic.bin_progress if diagnostic is not None else None
        if progress is None:
            raise RuntimeError("Official cached terminal bin_progress is unavailable; score is unknown")
        is_success = bool(info.get("log", {}).get("Episode_Termination/success", 0.) > 0)
        reasons = getattr(self.unwrapped, "_so101_failure_reasons", None) or ["none"]
        pre_step.update(frame_timing="pre_terminal_step", terminated=terminated, truncated=truncated,
            evaluator={"trial_id": self.trial_id, "end_source": "official_evaluator",
                "official_success": is_success, "objects_in_bin": int(progress[0]), "object_count": int(progress[1]),
                "score_source": "cached_pre_autoreset_bin_progress", "terminal_frames_available": False,
                "end_reason": "success" if is_success else reasons[0] if reasons[0] != "none" else "time_out" if truncated else "failure",
                "postmortem": serializable(diagnostic), "termination_log": serializable(info.get("log", {}))})
        terminal_state = getattr(self, "_controller_terminal_state", None)
        if terminal_state is not None:
            pre_step["terminal_state"] = terminal_state
        self.done, self.last = True, deepcopy(pre_step)
        return pre_step

    def stop_snapshot(self, *, end_source="qwen_stop", model_stop_reason=None):
        if end_source == "model_no_action" and model_stop_reason not in KNOWN_MODEL_STOP_REASONS:
            raise ValueError("Only an actual known clean model stop reason can request failure scoring")
        from so101_bench.mdp.terminations import task_condition_diagnostics, benchmark_postmortem_failure_diagnostics
        raw = self.observe()
        env = self.unwrapped
        failure = env.termination_manager.get_term_cfg("failure").params
        success = env.termination_manager.get_term_cfg("success").params
        kwargs = {key: value for key, value in failure.items()
                  if key in inspect.signature(task_condition_diagnostics).parameters}
        kwargs.update(object_asset_names=self.asset_names, bin_name="plastic_bin",
            enforce_max_grasp_attempts=False, success_min_episode_time_s=success.get("min_episode_time_s", 5.),
            failure_min_episode_time_s=failure.get("min_episode_time_s", 5.),
            confirm_time_s=success["confirm_time_s"])
        conditions = task_condition_diagnostics(env, **kwargs)
        postmortem = benchmark_postmortem_failure_diagnostics(env, self.asset_names,
                                                             confirm_time_s=success["confirm_time_s"])
        progress = postmortem[0].bin_progress if postmortem else None
        if progress is None:
            raise RuntimeError("Current official bin metric is unavailable; score is unknown")
        confirmed = any(condition.kind == "success" and condition.met for condition in conditions[0].conditions)
        raw["evaluator"] = {"trial_id": self.trial_id, "end_source": end_source, "official_success": confirmed,
            "objects_in_bin": int(progress[0]), "object_count": int(progress[1]), "score_source": "current_official_diagnostics",
            "conditions": serializable(conditions), "postmortem": serializable(postmortem),
            "diagnostic_arguments": serializable(kwargs)}
        if model_stop_reason is not None:
            raw["evaluator"]["model_stop_reason"] = model_stop_reason
        self.done, self.last = True, deepcopy(raw)
        return raw

    def close(self):
        self.env.close()


def serve(worker, reader, writer):
    for line in reader:
        if not line.strip():
            continue
        request = json.loads(line.removeprefix(PROTOCOL_TAG))
        with redirect_stdout(sys.stderr):
            reply = worker.dispatch(request)
        writer.write(PROTOCOL_TAG + canonical(serializable(reply)) + "\n")
        writer.flush()
        if request.get("method") == "close" and reply["ok"]:
            break


def serve_mailbox(worker, session_directory, *, is_running=lambda: True):
    directory = Path(session_directory).resolve()
    requests, replies = directory / "requests", directory / "replies"
    requests.mkdir()
    replies.mkdir()
    write_record(directory / "ready.json", {"protocol": MAILBOX_PROTOCOL, "pid": os.getpid(),
        "native_creation": native_creation(os.getpid()),
        "session_id": uuid.uuid4().hex, "worker_records": str(worker.directory), "info": worker.info()})
    while is_running():
        pending = [path for path in requests.glob("*.json") if not (replies / path.name).exists()]
        if not pending:
            time.sleep(.05)
            continue
        for path in sorted(pending):
            request = read_json(path)
            with redirect_stdout(sys.stderr):
                reply = worker.dispatch(request)
            target = replies / path.name
            temporary = target.with_suffix(".tmp")
            write_record(temporary, serializable(reply))
            temporary.rename(target)
            if request.get("method") == "close" and reply["ok"]:
                return


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--mailbox", help="Fresh directory for a file-based simulator session")
    transport.add_argument("--direct-session", help="Fresh directory for a direct local simulator session")
    known, _ = parser.parse_known_args(argv)
    config = load_config(known.config)
    from .preflight import inspect_config
    preparation = inspect_config(config, gpu_probe=lambda: {"combined_fit_tested": False})
    selected_python = config["simulator"].get("python_executable")
    if (not selected_python or Path(sys.executable).resolve() != Path(selected_python).resolve()
            or not preparation["scene_preparation_ready"]):
        raise ValueError("Verify the saved scenes, benchmark source and assets, and use the configured Isaac environment")
    source = Path(config["benchmark"]["repository_root"]) / "source" / "so101_bench"
    sys.path.insert(0, str(source))
    if "controller" in config:
        # The reused simulator Python may have editable links to the old project.
        # Import the IsaacLab source selected and verified by this study's config.
        lab_source = Path(config["simulator"]["isaaclab_root"]) / "source"
        packages = ("isaaclab", "isaaclab_assets", "isaaclab_tasks")
        sys.path[:0] = [str(lab_source / package) for package in packages]
    protocol_writer = sys.stdout
    scenes = load_scenes(config)
    with redirect_stdout(sys.stderr):
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args(argv)
        args.enable_cameras = True
        args.headless, args.device = config["simulator"]["headless"], config["simulator"]["device"]
        if args.headless and not getattr(args, "experience", ""):
            args.experience = "isaaclab.python.rendering.kit"
        session_path = args.direct_session or args.mailbox
        session_directory = (Path(session_path).resolve() if session_path else
                             Path(config["output_directory"]) / ("simulator-" + uuid.uuid4().hex))
        session_directory.mkdir(parents=True, exist_ok=False)
        app = AppLauncher(args).app
    worker = None
    try:
        with redirect_stdout(sys.stderr):
            worker = BenchmarkWorker(OfficialBackend(config, scenes), session_directory / "worker-records", scenes)
        if args.direct_session:
            serve_direct(worker, session_directory, is_running=app.is_running, serialize=serializable)
        elif args.mailbox:
            serve_mailbox(worker, session_directory, is_running=app.is_running)
        else:
            serve(worker, sys.stdin, protocol_writer)
    finally:
        with redirect_stdout(sys.stderr):
            try:
                if worker is not None:
                    worker._seal_camera_recording("worker_exited")
            finally:
                app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
