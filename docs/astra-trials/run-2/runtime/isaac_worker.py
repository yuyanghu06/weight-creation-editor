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

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from runtime.benchmark_contract import *
else:
    from .benchmark_contract import *

from src.pretraining.control import native_creation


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


class BenchmarkWorker:
    """Protocol and evidence around an injected official or disposable backend."""
    def __init__(self, backend, output_directory, trials):
        self.backend, self.directory, self.trials = backend, Path(output_directory).resolve(), trials
        self.directory.mkdir(parents=True, exist_ok=True)
        self.sequence, self.turn_id, self.trial_id = 0, 0, None
        self.ledger, self.active, self.last = {}, False, None

    def _save_observation(self, raw):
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
            Image.fromarray(frame).save(path)
            refs.append({**reference(path), "camera": exposed, "source_camera": camera})
        observation = {"status": "confirmed", "turn_id": self.turn_id, "state": deepcopy(raw["state"]),
                       "image_refs": refs, "camera_mapping": deepcopy(CAMERA_MAPPING),
                       "frame_timing": raw.get("frame_timing", "current_explicit_step")}
        write_record(directory / "observation.json", observation)
        return observation

    def _reply(self, raw, tool, arguments):
        reply = {"observation": self._save_observation(raw),
                 "feedback": {"tool": tool, "arguments": deepcopy(arguments), "status": "issued"},
                 "terminated": bool(raw.get("terminated", False)), "truncated": bool(raw.get("truncated", False)),
                 "evaluator": serializable(raw.get("evaluator", {}))}
        self.last = deepcopy(reply)
        return reply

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
        try:
            if method == "info":
                result = self.backend.info()
            elif method == "reset":
                trial = arguments["trial_id"]
                if type(trial) is not int or trial not in self.trials:
                    raise ValueError("Reset must select one of the five fixed official trials")
                raw = self.backend.reset(trial)
                self.trial_id, self.active = trial, not (raw.get("terminated") or raw.get("truncated"))
                result = self._reply(raw, "reset", {"trial_id": trial})
                result["reset_identity"] = deepcopy(self.trials[trial])
            elif method == "observe":
                if self.trial_id is None:
                    raise ValueError("Reset an assigned trial before observing")
                if not self.active:
                    result = deepcopy(self.last)
                else:
                    result = self._reply(self.backend.observe(), "observe", {})
            elif method == "step_absolute":
                if not self.active:
                    raise ValueError("An active, explicitly reset episode is required")
                state = self.backend.observe()["state"]
                targets = checked_absolute_targets(state, arguments["targets"])
                raw = self.backend.step_absolute(targets)
                result = self._reply(raw, "move_joints", {"absolute_targets_radians": targets,
                    "joint_order": list(QWEN_JOINTS), "usd_joint_order": list(USD_JOINTS)})
                self.active = not (result["terminated"] or result["truncated"])
            elif method == "stop_snapshot":
                if not self.active:
                    raise ValueError("An active episode is required for Qwen's own stop")
                end_source = arguments.get("end_source", "qwen_stop")
                if end_source not in {"qwen_stop", "model_no_action"}:
                    raise ValueError("A score snapshot must name Qwen's explicit stop or a known model failure")
                if end_source == "model_no_action":
                    model_stop_reason = arguments.get("model_stop_reason")
                    if model_stop_reason not in KNOWN_MODEL_STOP_REASONS:
                        raise ValueError("Only an actual known clean model stop reason can request failure scoring")
                    raw = self.backend.stop_snapshot(end_source=end_source, model_stop_reason=model_stop_reason)
                    result = self._reply(raw, "model_failure_snapshot", {"model_stop_reason": model_stop_reason})
                else:
                    result = self._reply(self.backend.stop_snapshot(), "stop_movement", {})
                self.active = False
            elif method == "close":
                self.backend.close()
                self.active = False
                result = {"closed": True}
            else:
                raise ValueError("Unknown Run 2 protocol method")
            reply = {"request_id": request_id, "ok": True, "result": result}
        except Exception as error:
            if method in {"step_absolute", "reset"}:
                self.active = False
            reply = {"request_id": request_id, "ok": False, "error": {"type": type(error).__name__,
                "message": str(error), "execution_may_be_unknown": method in {"step_absolute", "reset"}}}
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
    def __init__(self, config, trials, *, env_factory=None, parse_cfg=None):
        import torch
        import gymnasium as gym
        import isaaclab_tasks  # registers official task dependencies
        import so101_bench.tasks
        from isaaclab_tasks.utils import parse_env_cfg
        from so101_bench.benchmark import load_episode_jsonl, episode_is_executable
        from so101_bench.layouts import normalize_layout_object_slots
        from so101_bench.tasks.direct.so101_bench.so101_bench_env_cfg import configure_env_cfg_for_object_pool
        from so101_bench.utils.lerobot_calibration import LEROBOT_INITIAL_JOINT_POS, lerobot_pose_to_sim_joint_pos
        episodes = {episode.metadata["trial_id"]: episode for episode in
                    load_episode_jsonl(config["benchmark"]["episodes_jsonl"]) if episode_is_executable(episode)}
        self.episodes = {trial: episodes[trial] for trial in TRIAL_IDS}
        self.layouts = {trial: normalize_layout_object_slots(deepcopy(trials[trial]["layout"]), episode.objects)
                        for trial, episode in self.episodes.items()}
        self.pool = list(dict.fromkeys(name for episode in self.episodes.values() for name in episode.objects))
        task = "So101Bench-Bin-v0"
        cfg = (parse_cfg or parse_env_cfg)(task, device=config["simulator"]["device"], num_envs=1)
        initial = lerobot_pose_to_sim_joint_pos(LEROBOT_INITIAL_JOINT_POS)
        cfg.scene.robot.init_state.joint_pos = dict(initial)
        self.asset_names = configure_env_cfg_for_object_pool(cfg, self.pool)
        cfg.terminations.failure.params["enforce_max_grasp_attempts"] = False
        first = TRIAL_IDS[0]
        cfg.events.reset_benchmark_scene.params.update(reset_parameters(
            self.episodes[first], self.layouts[first], self.pool, self.asset_names))
        self.env = (env_factory or gym.make)(task, cfg=cfg)
        self.unwrapped, self.trial_id = self.env.unwrapped, None
        self.control_dt = float(self.unwrapped.step_dt)
        if not math.isclose(self.control_dt, 1 / 30) or not math.isclose(float(cfg.sim.dt), 1 / 240):
            raise ValueError("Pinned official 30Hz control/240Hz physics settings changed")
        self.hold = torch.tensor([initial[name] for name in USD_JOINTS], dtype=torch.float32, device=self.unwrapped.device)
        self.hold_steps = math.ceil(1.5 / self.control_dt)
        self.joint_ids = [self.unwrapped.scene["robot"].joint_names.index(name) for name in USD_JOINTS]
        self.obs, self.done, self.last = None, True, None

    def info(self):
        return {"benchmark_commit": COMMIT, "trials": list(TRIAL_IDS), "control_hz": 30, "physics_hz": 240,
            "initial_hold_simulated_seconds": 1.5, "four_object_episode_simulated_seconds": 75,
            "wall_wait_advances_physics": False, "max_grasp_attempts_enforced": False,
            "jaw_error_limiter_enabled": False, "target_delta_clamp": None,
            "joint_mapping": dict(zip(QWEN_JOINTS, USD_JOINTS)), "camera_mapping": CAMERA_MAPPING}

    def reset(self, trial_id):
        import torch
        from so101_bench.mdp import mark_benchmark_robot_start
        env, episode = self.unwrapped, self.episodes[trial_id]
        params = reset_parameters(episode, self.layouts[trial_id], self.pool, self.asset_names)
        env.cfg.events.reset_benchmark_scene.params.update(params)
        env.event_manager.get_term_cfg("reset_benchmark_scene").params.update(params)
        with torch.inference_mode(False):
            self.env.reset()
            robot, joint_pos = env.scene["robot"], self.hold.unsqueeze(0)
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
            self.obs, _, terminated, truncated, _ = self.env.step(self.hold.unsqueeze(0))
            if bool(terminated.any()) or bool(truncated.any()):
                raise RuntimeError("Official reset hold terminated before control start")
        mark_benchmark_robot_start(env, object_asset_names=self.asset_names, bin_name="plastic_bin",
                                   force_robot_start_time=True)
        self.trial_id, self.done = trial_id, False
        return self.observe()

    def observe(self):
        import numpy as np
        import torch
        if self.done and self.last is not None:
            return deepcopy(self.last)
        if self.obs is None:
            raise ValueError("Reset an episode before observing")
        robot = self.unwrapped.scene["robot"]
        limits = robot.data.joint_pos_limits[0]
        velocity_limits = robot.data.joint_vel_limits[0]
        state = measured_state(robot.joint_names, robot.data.joint_pos[0].detach().cpu().tolist(),
            robot.data.joint_vel[0].detach().cpu().tolist(), limits.detach().cpu().tolist(),
            velocity_limits.detach().cpu().tolist())
        images = {}
        for name in ("overhead", "wrist"):
            image = self.obs["visual"]["rgb_" + name][0]
            if image.dtype != torch.uint8:
                image = (image.clamp(0, 1) * 255 if image.max() <= 1 else image.clamp(0, 255)).to(torch.uint8)
            images[name] = np.ascontiguousarray(image[..., :3].detach().cpu().numpy())
        return {"state": state, "images": images, "frame_timing": "current_explicit_step",
                "terminated": False, "truncated": False, "evaluator": {"trial_id": self.trial_id}}

    def step_absolute(self, targets):
        import torch
        if self.done:
            raise ValueError("Episode is already ended; reset explicitly")
        pre_step = self.observe()
        targets = checked_absolute_targets(pre_step["state"], targets)
        obs, reward, terminated, truncated, info = self.env.step(torch.tensor(
            targets, dtype=torch.float32, device=self.unwrapped.device).unsqueeze(0))
        terminated, truncated = bool(terminated.any()), bool(truncated.any())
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
    write_record(directory / "ready.json", {"protocol": "run2-mailbox-v1", "pid": os.getpid(),
        "native_creation": native_creation(os.getpid()),
        "session_id": uuid.uuid4().hex, "worker_records": str(worker.directory), "info": worker.backend.info()})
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
    parser.add_argument("--mailbox", help="Fresh Run 2 session directory owned by Root; never reuse it")
    known, _ = parser.parse_known_args(argv)
    config = load_config(known.config)
    if __package__ in (None, ""):
        from runtime.preflight import inspect_config
    else:
        from .preflight import inspect_config
    preparation = inspect_config(config, gpu_probe=lambda: {"combined_fit_tested": False})
    selected_python = config["simulator"].get("python_executable")
    if (not selected_python or Path(sys.executable).resolve() != Path(selected_python).resolve()
            or not preparation["scene_preparation_ready"]):
        raise ValueError("Verify source/assets/trials and use the explicitly selected Isaac Sim 5.1 / Isaac Lab 2.3 Python 3.11 environment")
    source = Path(config["benchmark"]["repository_root"]) / "source" / "so101_bench"
    sys.path.insert(0, str(source))
    protocol_writer = sys.stdout
    with redirect_stdout(sys.stderr):
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args(argv)
        args.enable_cameras = True
        args.headless, args.device = config["simulator"]["headless"], config["simulator"]["device"]
        if args.headless and not getattr(args, "experience", ""):
            args.experience = "isaaclab.python.rendering.kit"
        app = AppLauncher(args).app
        trials = load_trials(config["benchmark"]["episodes_jsonl"], config["benchmark"]["layouts_jsonl"])
        session_directory = Path(args.mailbox).resolve() if args.mailbox else Path(config["output_directory"]) / ("simulator-" + uuid.uuid4().hex)
        run2 = Path(__file__).resolve().parents[1]
        if not session_directory.is_relative_to(run2):
            raise ValueError("Simulator session must stay under Run 2")
        session_directory.mkdir(parents=True, exist_ok=False)
        worker = BenchmarkWorker(OfficialBackend(config, trials), session_directory / "worker-records", trials)
    try:
        if args.mailbox:
            serve_mailbox(worker, session_directory, is_running=app.is_running)
        else:
            serve(worker, sys.stdin, protocol_writer)
    finally:
        with redirect_stdout(sys.stderr):
            app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
