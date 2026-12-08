"""Run one fixed, weight-authored controller against the official Isaac worker."""

from __future__ import annotations

from copy import deepcopy
import math
import os
from pathlib import Path

from ..records import durable_record, identifier, reference, write_record
from ..simulator.isaac.client import mailbox_request_id
from ..simulator.isaac.worker import CONTROLLER_HALF_SPEED
from ..simulator.joint_targets import QWEN_JOINTS, checked_absolute_targets


def checked_arrival_tolerance(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("Supply the chosen positive target-arrival tolerance in radians")
    return value


def checked_stall_tolerance(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("stall_tolerance_radians must be a finite nonnegative number")
    return value


def stationary_joint_changes(previous, current, tolerance):
    """Return measured changes only when every joint is within the stall tolerance."""
    if previous is None:
        return None
    changes = [abs(after - before) for before, after in zip(previous, current, strict=True)]
    return changes if max(changes) <= tolerance else None


def _positions(state):
    positions = {joint["name"]: joint["position"] for joint in state["joints"]}
    values = [positions[name] for name in QWEN_JOINTS]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Isaac did not supply finite measured joint angles")
    return values


def _save_tensors(path, tensors):
    from safetensors.torch import save

    data = save({name: value.detach().cpu().contiguous() for name, value in tensors.items()})
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return reference(path)


def run_controller_trial(model, embeddings, client, scene, instruction, directory, *,
                         arrival_tolerance, take_interventions, model_identity, run_id=None,
                         allow_stall_recovery=False, stall_tolerance_radians=0.0):
    """Encode at decision boundaries and advance only through native simulator steps.

    A queued stop takes effect at the next confirmed simulator boundary. A skip
    applies to the next model turn that has not yet dispatched a movement.
    An opted-in stall hands the current observation back to the policy.
    """
    import torch

    arrival_tolerance = checked_arrival_tolerance(arrival_tolerance)
    if type(allow_stall_recovery) is not bool:
        raise ValueError("allow_stall_recovery must be a boolean")
    stall_tolerance_radians = checked_stall_tolerance(stall_tolerance_radians)
    if stall_tolerance_radians and not allow_stall_recovery:
        raise ValueError("stall_tolerance_radians requires allow_stall_recovery")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Supply the exact nonempty controller task instruction")
    directory = Path(directory).resolve()
    run_id = identifier(directory.name if run_id is None else run_id)
    directory.mkdir(parents=True, exist_ok=True)
    trial = {"run_id": run_id, "trial_id": scene["episode"]["trial_id"],
             "scene_ref": deepcopy(scene["scene_ref"]), "instruction": instruction,
             "model_identity": deepcopy(model_identity), "encoder_identity": deepcopy(embeddings.identity),
             "arrival_tolerance_radians": arrival_tolerance, "motion_profile": CONTROLLER_HALF_SPEED,
             "allow_stall_recovery": allow_stall_recovery, "stall_tolerance_radians": stall_tolerance_radians}
    trial_ref = write_record(directory / "trial.json", trial)
    last_reply, last_reply_ref, camera_recording, camera_error = {}, None, None, None
    decision_refs, interventions, pending = [], [], []
    stall_events = []
    accepted_requests = set()
    observation_turn, request_count, native_steps = None, 0, 0
    text_ref, failure, playback_error, velocity_caps = None, None, None, None

    def request(method, arguments=None):
        nonlocal last_reply, last_reply_ref, camera_recording, camera_error, request_count, observation_turn
        last_reply = client.request(method, arguments) if arguments is not None else client.request(method)
        if last_reply.get("camera_recording"):
            camera_recording = last_reply["camera_recording"]
        if last_reply.get("camera_recording_error"):
            camera_error = last_reply["camera_recording_error"]
        request_count += 1
        last_reply_ref = write_record(directory / "simulator" / f"{request_count:06d}.json",
                                     {"method": method, "arguments": arguments or {}, "reply": last_reply})
        if method in {"load_scene", "observe", "step_absolute"} and not official_end():
            observation = last_reply["observation"]
            turn = observation["turn_id"]
            if (observation.get("status") != "confirmed" or type(turn) is not int
                    or (observation_turn is not None and turn <= observation_turn)):
                raise ValueError("Isaac did not confirm a fresh observation for the controller")
            observation_turn = turn
        return last_reply

    def collect_interventions():
        for item in take_interventions() or ():
            request_id = mailbox_request_id(item["request_id"])
            if item["action"] not in ("stop", "skip") or not isinstance(item["issuer"], str) or not item["issuer"].strip():
                raise ValueError("A controller intervention requires a stop or skip action and an issuer")
            if request_id not in accepted_requests:
                pending.append(deepcopy(item))
                accepted_requests.add(request_id)

    def take_intervention(action):
        for index, item in enumerate(pending):
            if item["action"] == action:
                return pending.pop(index)
        return None

    def record_intervention(item, outcome):
        receipt = {**item, "outcome": outcome, "after_native_steps": native_steps,
                   "simulator_reply_ref": last_reply_ref}
        receipt["ref"] = write_record(directory / "interventions" / f"{len(interventions) + 1:06d}.json", receipt)
        interventions.append(receipt)

    def stop_if_requested(*, scene_started=True):
        item = take_intervention("stop")
        if item is None:
            return False
        if not scene_started:
            record_intervention(item, "stopped_before_scene")
            return True
        try:
            request("stop_snapshot", {"end_source": "controller_stop"})
        except Exception:
            record_intervention(item, "stop_unconfirmed")
            raise
        record_intervention(item, "stopped_and_scored")
        return True

    def skip_after_observation(item=None):
        try:
            request("observe")
        except Exception:
            if item is not None:
                record_intervention(item, "skip_observation_unconfirmed")
            raise
        if item is not None:
            record_intervention(item, "skipped_and_observed")

    def official_end():
        return last_reply.get("terminated", False) or last_reply.get("truncated", False)

    def execute():
        nonlocal text_ref, native_steps, velocity_caps
        collect_interventions()
        if stop_if_requested(scene_started=False):
            return "astra_stop"
        with torch.inference_mode():
            text_tokens = embeddings.encode_text(instruction)
        text_ref = _save_tensors(directory / "instruction.safetensors", {"text_tokens": text_tokens})
        collect_interventions()
        if stop_if_requested(scene_started=False):
            return "astra_stop"
        reset = request("load_scene", {"scene_ref": scene["scene_ref"], "motion_profile": CONTROLLER_HALF_SPEED})
        if (reset.get("reset_identity", {}).get("scene_ref") != scene["scene_ref"]
                or reset.get("motion_profile") != CONTROLLER_HALF_SPEED):
            raise ValueError("Isaac did not confirm the saved scene and controller half-speed profile")
        velocity_caps = reset.get("joint_velocity_caps")
        while not official_end():
            collect_interventions()
            if stop_if_requested():
                return "astra_stop"
            skip = take_intervention("skip")
            if skip is not None:
                skip_after_observation(skip)
                continue

            observation = last_reply["observation"]
            joint_angles = torch.tensor(_positions(observation["state"]), dtype=torch.float32, device=text_tokens.device)
            with torch.inference_mode():
                visual_tokens = tuple(embeddings.encode_images(observation["image_refs"]))
                output = model(text_tokens, visual_tokens, joint_angles)
            decision = len(decision_refs) + 1
            folder = directory / "decisions" / f"{decision:06d}"
            folder.mkdir(parents=True, exist_ok=False)
            input_ref = _save_tensors(folder / "input.safetensors", {
                "joint_angles": joint_angles, **{f"visual_{i}": value for i, value in enumerate(visual_tokens)},
            })
            output_ref = _save_tensors(folder / "output.safetensors", {"output": output})
            valid = output.shape == (8,) and bool(torch.isfinite(output).all())
            values = output.detach().cpu().tolist() if valid else None
            decision_refs.append(write_record(folder / "decision.json", {
                "model_identity": model_identity, "decision": decision, "observation_turn": observation_turn,
                "simulator_reply_ref": last_reply_ref, "text_ref": text_ref, "input_ref": input_ref,
                "output_ref": output_ref, "output_order": [*QWEN_JOINTS, "stop_turn", "stop_movement"],
                "output": values,
            }))
            if not valid:
                raise ValueError("The controller must return exactly eight finite numerical outputs")
            collect_interventions()
            if stop_if_requested():
                return "astra_stop"
            if values[7] >= 0:
                request("stop_snapshot", {"end_source": "controller_stop"})
                return "controller_stop"
            skip = take_intervention("skip")
            if skip is not None or values[6] >= 0:
                skip_after_observation(skip)
                continue

            try:
                targets = checked_absolute_targets(observation["state"], values[:6])
            except ValueError as error:
                write_record(folder / "rejection.json", {"reason": str(error), "absolute_targets_radians": values[:6]})
                raise

            previous_positions, previous_reply_ref = None, None
            while True:
                collect_interventions()
                if stop_if_requested():
                    return "astra_stop"
                request("step_absolute", {"targets": targets})
                native_steps += 1
                if official_end():
                    return "official_evaluator"
                positions = _positions(last_reply["observation"]["state"])
                errors = [abs(position - target) for position, target in zip(positions, targets)]
                if all(error <= arrival_tolerance for error in errors):
                    break
                changes = (stationary_joint_changes(previous_positions, positions, stall_tolerance_radians)
                           if allow_stall_recovery else None)
                if changes is not None:
                    event = {"decision": decision, "after_native_steps": native_steps,
                             "simulator_reply_refs": [previous_reply_ref, last_reply_ref],
                             "joint_order": QWEN_JOINTS, "measured_joint_angles_radians": positions,
                             "previous_measured_joint_angles_radians": previous_positions,
                             "stall_tolerance_radians": stall_tolerance_radians,
                             "absolute_joint_changes_radians": changes,
                             "absolute_targets_radians": targets, "absolute_joint_errors_radians": errors}
                    event_path = directory / "stall-events" / f"{decision:06d}.json"
                    durable_record(event_path, event)
                    stall_events.append({**event, "ref": reference(event_path)})
                    break
                previous_positions, previous_reply_ref = positions, last_reply_ref
        return "official_evaluator"

    try:
        end_source = execute()
    except Exception as error:
        end_source = "runner_error"
        failure = {"type": type(error).__name__, "message": str(error)}

    if (camera_recording and
            (not camera_recording.get("completion_ref") or camera_recording.get("media_status") == "pending") and
            not getattr(client, "uncertain", False)):
        try:
            camera_recording = client.request("finalize_camera_recording", {
                "end_reason": end_source, "recording_start_ref": camera_recording["start_ref"],
            })
        except (OSError, RuntimeError, ValueError) as error:
            playback_error = str(error)
    collect_interventions()
    for item in pending:
        record_intervention(item, "not_applied_after_trial_end")

    result = {**trial, "trial_ref": trial_ref, "text_ref": text_ref, "end_source": end_source,
              "decisions": len(decision_refs), "decision_refs": decision_refs, "native_control_steps": native_steps,
              "simulator_state_unknown": bool(getattr(client, "uncertain", False)), "evaluator": last_reply.get("evaluator", {}),
              "last_available_observation": last_reply.get("observation"), "last_simulator_reply_ref": last_reply_ref,
              "interventions": interventions, "stall_events": stall_events}
    if velocity_caps is not None:
        result["joint_velocity_caps"] = velocity_caps
    if "terminal_state" in last_reply:
        result["terminal_state"] = last_reply["terminal_state"]
    if camera_recording:
        result["camera_recording"] = camera_recording
    if camera_error:
        result["camera_recording_error"] = camera_error
    if playback_error:
        result["camera_recording_finalize_error"] = playback_error
    if failure is not None:
        result["error"] = failure
    result["result_ref"] = write_record(directory / "result.json", result)
    return result
