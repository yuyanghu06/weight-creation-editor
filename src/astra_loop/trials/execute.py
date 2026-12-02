"""Connect Qwen decisions to one-step Isaac commands and save the evidence."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import threading
import time

from ..model.reasoning import KNOWN_MODEL_STOP_REASONS
from ..records import checked_reference, identifier, read_json, reference, write_record
from ..records.decision import DecisionLog
from ..simulator.joint_targets import absolute_targets
from ..simulator.observations import model_projection
from .limits import DeadlineStop, TrialTimeout


def _current_observation(reply):
    if reply.get("terminated") is not False or reply.get("truncated") is not False:
        return None
    observation = reply.get("observation")
    if (isinstance(observation, dict) and observation.get("status") == "confirmed"
            and observation.get("frame_timing") == "current_explicit_step"
            and type(observation.get("turn_id")) is int and observation["turn_id"] > 0):
        return observation
    return None


def _timeout_score(reset, last, native, trial_id, scene_ref, movements):
    """Use only the worker score bound to the final confirmed observation and control step."""
    initial, current = _current_observation(reset), _current_observation(last)
    anchor = _current_observation(native)
    score = last.get("current_step_score")
    feedback, native_feedback = last.get("feedback", {}), native.get("feedback", {})
    observation_only = feedback.get("tool") in {"stop_turn", "local_proposal_rejection"}
    native_tool = "move_joints" if movements else "load_scene"
    expected_status = "rejected" if feedback.get("tool") == "local_proposal_rejection" else "issued"
    if (initial is None or current is None or anchor is None or not isinstance(score, dict)
            or type(movements) is not int or movements < 0
            or reset.get("scene_ref") != scene_ref
            or reset.get("reset_identity", {}).get("scene_ref") != scene_ref
            or reset.get("feedback", {}).get("tool") != "load_scene"
            or reset["feedback"].get("status") != "issued"
            or reset["feedback"].get("arguments", {}).get("trial_id") != trial_id
            or native_feedback.get("tool") != native_tool or native_feedback.get("status") != "issued"
            or feedback.get("status") != expected_status
            or (movements and anchor["turn_id"] <= initial["turn_id"])
            or (not movements and native != reset)
            or (observation_only and current["turn_id"] <= anchor["turn_id"])
            or (not observation_only and last != native)
            or type(score.get("trial_id")) is not type(trial_id) or score["trial_id"] != trial_id
            or score.get("scene_ref") != scene_ref or score.get("score_source") != "cached_current_step_bin_progress"
            or type(score.get("reset_turn_id")) is not int or score["reset_turn_id"] != initial["turn_id"]
            or type(score.get("observation_turn_id")) is not int or score["observation_turn_id"] != current["turn_id"]):
        return None
    for key in ("episode_step", "common_step_counter"):
        value, start = score.get(key), initial.get(key)
        if (type(value) is not int or value < 0 or type(current.get(key)) is not int or current[key] != value
                or (observation_only and (type(anchor.get(key)) is not int or anchor[key] != value))
                or (type(start) is int and value != start + movements)):
            return None
    objects = reset["reset_identity"].get("episode", {}).get("objects")
    inside, count = score.get("objects_in_bin"), score.get("object_count")
    if (not isinstance(objects, list) or not objects or type(count) is not int or count != len(objects)
            or type(inside) is not int or not 0 <= inside <= count or type(score.get("official_success")) is not bool):
        return None
    return {**deepcopy(score), "end_source": "wall_timeout"}


def verified_wall_timeout(result, result_path):
    """Check the referenced timeout, reset and final reply before using a cutoff as evidence."""
    try:
        directory = result_path.parent
        timeout_path = checked_reference(result["timeout_ref"])
        if timeout_path != directory / "timeout.json":
            return False
        detail = read_json(timeout_path)
        seconds, elapsed = detail["timeout_seconds"], detail["elapsed_seconds"]
        if (result.get("end_source") != "wall_timeout" or result.get("simulator_state_unknown", False) is not False
                or detail["simulator_state_unknown"] is not False
                or detail["natural_qwen_stop"] is not False or seconds != result.get("wall_timeout_seconds")
                or type(seconds) not in (int, float) or type(elapsed) not in (int, float)
                or not math.isfinite(seconds) or not math.isfinite(elapsed) or not 0 < seconds <= elapsed
                or any(detail[key] != result[key] for key in ("run_id", "trial_id", "scene_ref", "movement_dispatches"))):
            return False
        reset_path = checked_reference(detail["reset_reply_ref"])
        last_path = checked_reference(detail["last_confirmed_reply_ref"])
        native_path = checked_reference(detail["last_native_reply_ref"])
        if reset_path != directory / "reset-reply.json":
            return False
        for reply_path in (last_path, native_path):
            if (reply_path != reset_path and (reply_path.parent.parent != directory
                    or not reply_path.parent.name.startswith("decision-") or reply_path.name != "simulator-reply.json")):
                return False
        checked_reference(result["scene_ref"])
        reset, last = read_json(reset_path), read_json(last_path)
        native = read_json(native_path)
        if last != detail["last_confirmed_reply"] or last.get("observation") != result.get("last_available_observation"):
            return False
        metric = _timeout_score(reset, last, native, result["trial_id"], result["scene_ref"], result["movement_dispatches"])
        return metric is not None and result.get("evaluator") == metric
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return False


def run_trial(runtime, client, scene, trial_id, manual_refs, directory, *, stop_event=None, run_id=None,
              timeout_seconds=None, clock=time.monotonic, allowance=None):
    """Reset the selected saved scene, then execute exactly one trial."""
    stop_event = stop_event or threading.Event()
    deadline = DeadlineStop(stop_event, timeout_seconds, clock)
    directory = Path(directory).resolve()
    run_id = run_id or directory.name
    identifier(run_id)
    version_id = runtime.version_id
    starting_audit = allowance.audit_current() if allowance is not None else None
    log = DecisionLog(directory, run_id, runtime.identity, version_id)
    decision_count, dispatches, end_reason, model_stop_reason = 0, 0, None, None
    reset = final_reply = last_native_reply = {}
    reset_ref = last_reply_ref = last_native_reply_ref = timeout_ref = timeout_metric = None
    camera_recording = camera_start_error = None
    previous_client_stop = getattr(client, "stop_event", None)
    client.stop_event = deadline

    def camera_evidence():
        evidence = {}
        if camera_recording:
            evidence["camera_recording"] = camera_recording
        if camera_start_error:
            evidence["camera_recording_error"] = camera_start_error
        return evidence

    def request(method, arguments=None):
        nonlocal camera_recording, camera_start_error
        deadline.check()
        if stop_event.is_set():
            raise InterruptedError("The trial was cooperatively stopped before another simulator request")
        reply = client.request(method, arguments) if arguments is not None else client.request(method)
        if reply.get("camera_recording"):
            camera_recording = reply["camera_recording"]
        if reply.get("camera_recording_error"):
            camera_start_error = reply["camera_recording_error"]
        # Preserve the last confirmed reply even if the wall deadline elapsed
        # while the simulator was executing this request.
        return reply

    try:
        deadline.check()
        release_cache = getattr(runtime, "release_unused_cuda_cache", None)
        if release_cache is not None and not stop_event.is_set():
            memory = release_cache()
            if memory is not None:
                write_record(directory / "pre-scene-cuda-memory.json", memory)
        reset = request("load_scene", {"scene_ref": scene["scene_ref"]})
        final_reply = last_native_reply = reset
        reset_ref = last_reply_ref = last_native_reply_ref = write_record(directory / "reset-reply.json", reset)
        if reset.get("reset_identity", {}).get("scene_ref") != scene["scene_ref"]:
            raise ValueError("Isaac did not confirm the selected saved scene")
        deadline.check()
        observation = model_projection(reset)["observation"]
        runtime.start_session(manual_refs, scene["episode"]["instruction"], observation, directory, run_id)
        while True:
            deadline.check()
            if stop_event.is_set():
                end_reason = "operator_stopped"
                break
            if runtime.version_id != version_id:
                raise ValueError("Weights changed inside one fixed-version rollout")
            decision_count += 1
            decision_id = f"decision-{decision_count:06d}"
            decision = runtime.decide(runtime.prepare_session_input(log), log, decision_id, stop_event=deadline)
            deadline.check()
            if decision["stop_reason"] != "action_marker":
                end_reason = decision["stop_reason"]
                if (end_reason in KNOWN_MODEL_STOP_REASONS and not stop_event.is_set()
                        and not getattr(client, "uncertain", False)
                        and not final_reply.get("terminated") and not final_reply.get("truncated")):
                    model_stop_reason = end_reason
                    final_reply = request("stop_snapshot", {"end_source": "model_no_action",
                        "model_stop_reason": model_stop_reason})
                    last_reply_ref = write_record(directory / decision_id / "failure-scoring-reply.json", final_reply)
                    deadline.check()
                    end_reason = "model_no_action"
                break
            if stop_event.is_set():
                end_reason = "operator_stopped"
                break
            raw = decision["raw_head"]
            values = [*raw["motors"], *raw["stop_logits"], raw["return_logit"]]
            if len(raw["motors"]) != 6 or len(raw["stop_logits"]) != 2 or not all(math.isfinite(value) for value in values):
                raise ValueError("All nine raw head values must be finite before control")
            moved = False
            if raw["stop_logits"][1] >= 0:
                final_reply = request("stop_snapshot")
            elif raw["stop_logits"][0] >= 0:
                final_reply = request("observe")
                final_reply["feedback"] = {"tool": "stop_turn", "arguments": {}, "status": "issued"}
            else:
                try:
                    targets = absolute_targets(observation["state"], raw["motors"])
                except ValueError as error:
                    final_reply = request("observe")
                    final_reply["feedback"] = {"tool": "local_proposal_rejection", "arguments": {},
                                               "status": "rejected", "reason": str(error)}
                    write_record(directory / decision_id / "rejection.json", {"reason": str(error), "raw_head": raw})
                else:
                    final_reply = request("step_absolute", {"targets": targets})
                    dispatches += 1
                    moved = True
            last_reply_ref = write_record(directory / decision_id / "simulator-reply.json", final_reply)
            if moved:
                last_native_reply, last_native_reply_ref = final_reply, last_reply_ref
            deadline.check()
            projected = model_projection(final_reply)
            feedback = projected["feedback"]
            feedback_ref = log.record_feedback(decision_id, feedback)
            if raw["stop_logits"][1] >= 0:
                runtime.record_session_feedback(feedback, feedback_ref=feedback_ref)
                end_reason = "qwen_stop"
                break
            if final_reply.get("terminated") or final_reply.get("truncated"):
                end_reason = "official_evaluator"
                break
            observation = projected["observation"]
            runtime.record_session_feedback(feedback, observation, observation_root=directory, feedback_ref=feedback_ref)
    except TrialTimeout:
        end_reason = "wall_timeout"
        unknown = bool(getattr(client, "uncertain", False))
        if (deadline.expired() and not unknown and not stop_event.is_set()
                and reset_ref is not None and last_reply_ref is not None):
            timeout_metric = _timeout_score(reset, final_reply, last_native_reply, trial_id, scene["scene_ref"], dispatches)
        saved_timeout = write_record(directory / "timeout.json", {"timeout_seconds": timeout_seconds, "elapsed_seconds": deadline.elapsed(),
            "current_gpu_operation_interruptible": False, "last_confirmed_reply": final_reply,
            "simulator_state_unknown": unknown, "natural_qwen_stop": False, "run_id": run_id, "trial_id": trial_id,
            "scene_ref": scene["scene_ref"], "movement_dispatches": dispatches,
            "reset_reply_ref": reset_ref, "last_confirmed_reply_ref": last_reply_ref,
            "last_native_reply_ref": last_native_reply_ref,
            **camera_evidence()})
        if timeout_metric is not None:
            timeout_ref = saved_timeout
    except InterruptedError:
        end_reason = "operator_stopped"
    except BaseException as error:
        write_record(directory / "interrupted.json", {"type": type(error).__name__, "message": str(error),
            "last_confirmed_reply": final_reply, "automatic_command_replay": False,
            "wall_timeout_elapsed": deadline.expired(), "elapsed_wall_seconds": deadline.elapsed(),
            "simulator_state_unknown": bool(getattr(client, "uncertain", False)),
            **camera_evidence()})
        raise
    finally:
        client.stop_event = previous_client_stop

    trial_elapsed = deadline.elapsed()
    camera_recording_error = None
    if (camera_recording and
            (not camera_recording.get("completion_ref") or camera_recording.get("media_status") == "pending") and
            not getattr(client, "uncertain", False)):
        # Finalize already captured frames after the trial, without requesting
        # another observation, evaluator result, or simulator step.
        client.stop_event = stop_event
        try:
            camera_recording = client.request("finalize_camera_recording", {
                "end_reason": end_reason, "recording_start_ref": camera_recording.get("start_ref"),
            })
        except (OSError, RuntimeError, ValueError) as error:
            camera_recording_error = str(error)
        finally:
            client.stop_event = previous_client_stop
    result = {"trial_id": trial_id, "run_id": run_id, "version_id": version_id,
        "checkpoint": deepcopy(runtime.identity), "scene_ref": scene["scene_ref"], "end_source": end_reason, "decisions": decision_count,
        "model_stop_reason": model_stop_reason,
        "movement_dispatches": dispatches, "final_answer_generated": False,
        "decision_refs": [reference(path) for path in sorted(directory.glob("decision-*/decision.json"))],
        "starting_edit_allowance_audit": starting_audit,
        "ending_edit_allowance_audit": allowance.audit_current() if allowance is not None else None,
        "evaluator": (timeout_metric or {}) if end_reason == "wall_timeout" else deepcopy(final_reply.get("evaluator", {})),
        "last_available_observation": final_reply.get("observation"),
        "wall_timeout_seconds": timeout_seconds, "elapsed_wall_seconds": trial_elapsed}
    if timeout_ref is not None:
        result["timeout_ref"] = timeout_ref
    result.update(camera_evidence())
    if camera_recording_error:
        result["camera_recording_finalize_error"] = camera_recording_error
    result["result_ref"] = write_record(directory / "result.json", result)
    return result
