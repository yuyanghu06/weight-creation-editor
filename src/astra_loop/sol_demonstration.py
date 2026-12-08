"""Drive a saved SO-101 Bench scene through Isaac's direct local connection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import uuid

from src.pretraining.checkpoint import durable_json

from .configuration import load_config
from .records import checked_reference, durable_record, read_json, reference
from .simulator.isaac.client import attached_simulator
from .simulator.isaac.direct import DirectClient
from .simulator.isaac.worker import CONTROLLER_HALF_SPEED
from .simulator.joint_targets import QWEN_JOINTS, checked_absolute_targets
from .simulator.scenes import load_scenes
from .trials.controller_trial import _positions, checked_stall_tolerance, stationary_joint_changes


ARRIVAL_TOLERANCE = 0.01  # Approved for the matched controller experiment.
OUTPUT_ORDER = (*QWEN_JOINTS, "stop_turn", "stop_movement")


def _ended(reply):
    return reply.get("terminated") or reply.get("truncated")


class Demonstration:
    def __init__(self, client, directory):
        self.client = client
        self.directory = Path(directory).resolve()
        self.owner = client.directory / "sol-demonstration-active.json"
        self.manifest_path = self.directory / "manifest.json"
        self.latest_path = self.directory / "latest.json"
        self.pending_path = self.directory / "in-flight.json"
        self.result_path = self.directory / "result.json"
        self.identity = {"directory": str(self.directory), "session_id": client.ready["session_id"]}

    def _load_active(self):
        if self.result_path.is_file():
            raise ValueError("This demonstration has already ended; inspect status or start a fresh recording")
        if not self.owner.is_file() or read_json(self.owner) != self.identity:
            raise ValueError("This directory does not own the active direct Isaac demonstration")
        if self.pending_path.exists():
            raise RuntimeError("The last demonstration operation is incomplete; inspect the Isaac receipts before moving")
        return read_json(self.manifest_path), read_json(self.latest_path)

    def _confirmed_observation(self, reply, previous_turn=None):
        observation = reply.get("observation") or {}
        turn = observation.get("turn_id")
        if (observation.get("status") != "confirmed" or type(turn) is not int
                or previous_turn is not None and turn <= previous_turn):
            raise ValueError("Isaac did not confirm a fresh observation for the demonstration")
        return observation

    def _summary(self, reply, **extra):
        observation = self._confirmed_observation(reply)
        for image in observation["image_refs"]:
            checked_reference(image)
        measured = reply.get("terminal_state", observation)["state"]
        score = reply.get("current_step_score", reply.get("evaluator", {}))
        return {"directory": str(self.directory), "transport": self.client.ready["protocol"],
                "turn_id": observation["turn_id"], "joint_order": OUTPUT_ORDER[:6],
                "joint_positions": _positions(measured), "joint_bounds": {
                    item["name"]: [item["lower"], item["upper"]] for item in measured["joints"]},
                "image_refs": observation["image_refs"], "frame_timing": observation["frame_timing"],
                "joint_frame_timing": reply.get("terminal_state", observation)["frame_timing"],
                "score": {key: score[key] for key in ("official_success", "objects_in_bin", "object_count", "end_reason")
                          if key in score}, **extra}

    def status(self):
        live = {"directory": str(self.directory), "transport": self.client.ready["protocol"],
                "worker_session_id": self.identity["session_id"],
                "active": self.owner.is_file() and read_json(self.owner) == self.identity,
                "in_flight": self.pending_path.is_file()}
        if self.result_path.is_file():
            live["result_ref"] = reference(self.result_path)
        if self.latest_path.is_file():
            return self._summary(read_json(self.latest_path), **live)
        return live

    def start(self, config_path, trial_id, instruction):
        config = load_config(config_path)
        scenes = load_scenes(config)
        if trial_id not in scenes:
            raise ValueError("Select a saved scene in the verified worker configuration")
        scene = scenes[trial_id]
        instruction = scene["episode"]["instruction"] if instruction is None else instruction
        if not instruction.strip():
            raise ValueError("Supply a nonempty task instruction")
        simulator, _ = attached_simulator(self.client, config, scenes)
        info = self.client.ready["info"]
        if not (info.get("controller_half_speed_supported") and info.get("camera_recording_supported")):
            raise ValueError("Use the direct Isaac worker with half speed and both camera recordings")
        if self.owner.exists():
            raise ValueError("A demonstration already owns this Isaac session")
        self.directory.mkdir(parents=True, exist_ok=False)
        durable_record(self.owner, self.identity)
        durable_record(self.manifest_path, {"schema_version": 1, "trial_id": trial_id, "instruction": instruction,
                       "scene_ref": scene["scene_ref"], "simulator": simulator, "demonstrator": "gpt-6.2-sol",
                       "arrival_tolerance_radians": ARRIVAL_TOLERANCE, "motion_profile": CONTROLLER_HALF_SPEED,
                       "output_order": OUTPUT_ORDER})
        arguments = {"scene_ref": scene["scene_ref"], "motion_profile": CONTROLLER_HALF_SPEED}
        durable_record(self.pending_path, {"method": "load_scene", "arguments": arguments})
        reply = self.client.request("load_scene", arguments)
        if any(reply.get(key) != value for key, value in arguments.items()):
            raise ValueError("Isaac did not confirm the requested saved scene and half-speed profile")
        self._confirmed_observation(reply)
        if _ended(reply):
            return self._complete(reply, "official_evaluator")
        durable_json(self.latest_path, reply)
        self.pending_path.unlink()
        return self._summary(reply, trial_id=trial_id, instruction=instruction, completion="loaded")

    def observe(self):
        _, last_reply = self._load_active()
        durable_record(self.pending_path, {"method": "observe"})
        reply = self.client.request("observe")
        self._confirmed_observation(reply, last_reply["observation"]["turn_id"])
        reply["sol_demonstration_decisions"] = last_reply.get("sol_demonstration_decisions", 0)
        durable_json(self.latest_path, reply)
        self.pending_path.unlink()
        return self._summary(reply, completion="observed")

    def _decision_paths(self):
        return sorted((self.directory / "decisions").glob("*.json"))

    def _save_decision(self, last_reply, after, action, trajectory, completion, *, stall_evidence=None):
        index = last_reply.get("sol_demonstration_decisions", 0) + 1
        path = self.directory / "decisions" / f"{index:06d}.json"
        before = last_reply["observation"]
        durable_record(path, {"observation": before, "after_observation": after["observation"],
                       "action": action, "output_order": OUTPUT_ORDER, "confirmed_native_steps": len(trajectory),
                       "measured_trajectory": trajectory, "completion": completion, **(stall_evidence or {})})
        after["sol_demonstration_decisions"] = index
        return reference(path)

    def move(self, targets, steps, turn_id=None, *, stop_on_arrival=False, stop_on_stall=False,
             stall_tolerance_radians=0.0):
        stall_tolerance_radians = checked_stall_tolerance(stall_tolerance_radians)
        if stall_tolerance_radians and not stop_on_stall:
            raise ValueError("--stall-tolerance-radians requires --stop-on-stall")
        _, last_reply = self._load_active()
        before = last_reply["observation"]
        if turn_id is not None and turn_id != before["turn_id"]:
            raise ValueError("Movement was based on an older observation; read the latest turn first")
        if steps is not None and steps < 1:
            raise ValueError("Use a positive number of native steps")
        if (stop_on_arrival or stop_on_stall) and steps is None:
            raise ValueError("Supply a step count when requesting an arrival or stall check within a window")
        wait_for_arrival = steps is None or stop_on_arrival or stop_on_stall
        targets = checked_absolute_targets(before["state"], targets)
        arguments = {"targets": targets}
        durable_record(self.pending_path, {"method": "step_absolute", "arguments": arguments, "steps": steps,
                       "stop_on_arrival": wait_for_arrival, "stop_on_stall": stop_on_stall,
                       "stall_tolerance_radians": stall_tolerance_radians,
                       "from_observation_turn": before["turn_id"]})
        trajectory = []
        turn = before["turn_id"]
        first_arrival_step = None
        while True:
            request_id = uuid.uuid4().hex
            reply = self.client.request("step_absolute", arguments, request_id=request_id)
            after = self._confirmed_observation(reply, turn)
            turn = after["turn_id"]
            terminal = _ended(reply)
            measured = reply.get("terminal_state") if terminal else after
            positions = _positions(measured["state"]) if measured is not None else None
            trajectory.append({"turn_id": turn, "request_id": request_id, "joint_positions": positions,
                               "frame_timing": measured.get("frame_timing") if measured else None})
            reached = positions is not None and all(abs(a - b) <= ARRIVAL_TOLERANCE for a, b in zip(positions, targets))
            if reached and first_arrival_step is None:
                first_arrival_step = len(trajectory)
            changes = (stationary_joint_changes(trajectory[-2]["joint_positions"], positions, stall_tolerance_radians)
                       if stop_on_stall and not terminal and not reached and len(trajectory) >= 2 else None)
            if terminal or (wait_for_arrival and reached) or changes is not None or len(trajectory) == steps:
                break
        if terminal:
            completion = "benchmark_end"
        elif changes is not None:
            completion = "confirmed_stall"
        else:
            completion = "reached" if first_arrival_step == len(trajectory) else "explicit_hold"
        stall_evidence = ({"stall_tolerance_radians": stall_tolerance_radians, "absolute_joint_changes_radians": changes}
                          if changes is not None else {})
        decision = self._save_decision(last_reply, reply, [*targets, -1.0, -1.0], trajectory, completion,
                                       stall_evidence=stall_evidence)
        if terminal:
            return self._complete(reply, "official_evaluator", decision_ref=decision,
                                  completion=completion, confirmed_native_steps=len(trajectory))
        durable_json(self.latest_path, reply)
        self.pending_path.unlink()
        return self._summary(reply, completion=completion, decision_ref=decision,
                             confirmed_native_steps=len(trajectory),
                             target_error_radians=[target - position for target, position in zip(targets, positions)],
                             **stall_evidence)

    def finish(self):
        _, last_reply = self._load_active()
        before = last_reply["observation"]
        arguments = {"end_source": "controller_stop"}
        durable_record(self.pending_path, {"method": "stop_snapshot", "arguments": arguments})
        reply = self.client.request("stop_snapshot", arguments)
        self._confirmed_observation(reply, before["turn_id"])
        stop_action = [*_positions(before["state"]), -1.0, 1.0]
        decision = self._save_decision(last_reply, reply, stop_action, [], "sol_stop")
        return self._complete(reply, "sol_stop", decision_ref=decision, completion="sol_stop")

    def _complete(self, reply, end_source, **extra):
        recording = reply.get("camera_recording")
        error = reply.get("camera_recording_error")
        if recording and (not recording.get("completion_ref") or recording.get("media_status") == "pending"):
            try:
                recording = self.client.request("finalize_camera_recording", {
                    "end_reason": end_source, "recording_start_ref": recording["start_ref"],
                })
            except (OSError, RuntimeError, ValueError) as exc:
                error = str(exc)
        durable_json(self.latest_path, reply)
        result = {"manifest_ref": reference(self.manifest_path), "end_source": end_source,
                  "evaluator": reply["evaluator"], "decision_refs": [reference(path) for path in self._decision_paths()],
                  "simulator_state_unknown": self.client.uncertain, "camera_recording": recording,
                  "camera_recording_error": error, "terminal_state": reply.get("terminal_state"),
                  "last_available_observation": reply["observation"]}
        durable_record(self.result_path, result)
        self.pending_path.unlink()
        self.owner.unlink()
        return self._summary(reply, end_source=end_source, result_ref=reference(self.result_path), **extra)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-directory", required=True)
    parser.add_argument("--directory", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("observe")
    commands.add_parser("finish")
    start = commands.add_parser("start")
    start.add_argument("--config", required=True)
    start.add_argument("--trial-id", type=int, required=True)
    start.add_argument("--instruction")
    move = commands.add_parser("move")
    move.add_argument("--targets", type=float, nargs=len(QWEN_JOINTS), required=True)
    move.add_argument("--steps", type=int, required=True,
                      help="Maximum native steps to wait for confirmed arrival")
    move_mode = move.add_mutually_exclusive_group()
    move_mode.add_argument("--hold-exactly", action="store_true",
                           help="Hold for all requested steps even if the target is reached earlier")
    move_mode.add_argument("--stop-on-stall", action="store_true",
                           help="Also return after two confirmed steps show no joint change above the stall tolerance")
    move.add_argument("--stall-tolerance-radians", type=float,
                      help="Maximum measured per-joint change for --stop-on-stall (default: exactly zero)")
    move.add_argument("--turn", type=int, help="The observation turn used to choose these targets")
    args = parser.parse_args(argv)
    if args.command == "move" and args.steps < 1:
        move.error("--steps must be positive")
    if args.command == "move" and args.stall_tolerance_radians is not None:
        try:
            checked_stall_tolerance(args.stall_tolerance_radians)
        except ValueError as exc:
            move.error(str(exc))
        if not args.stop_on_stall:
            move.error("--stall-tolerance-radians requires --stop-on-stall")
    try:
        with DirectClient(args.session_directory) as client:
            demo = Demonstration(client, args.directory)
            if args.command == "start":
                result = demo.start(args.config, args.trial_id, args.instruction)
            elif args.command == "move":
                result = demo.move(args.targets, args.steps, args.turn,
                                   stop_on_arrival=not args.hold_exactly, stop_on_stall=args.stop_on_stall,
                                   stall_tolerance_radians=args.stall_tolerance_radians or 0.0)
            elif args.command == "status":
                result = demo.status()
            elif args.command == "observe":
                result = demo.observe()
            else:
                result = demo.finish()
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"error": str(exc), "type": type(exc).__name__}), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
