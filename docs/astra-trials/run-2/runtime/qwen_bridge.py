"""One independent Qwen rollout on Root's existing official benchmark worker."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import re
import sys
import threading
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.benchmark_contract import (QWEN_JOINTS, TRIAL_IDS, KNOWN_MODEL_STOP_REASONS, absolute_targets, digest, load_config,
    load_trials, model_projection, reference, write_record)
from runtime.checkpoint_loader import load_checkpoint, attach_allowance, require_allowance
from runtime.simulator_client import MailboxClient
from runtime.trial_limits import DeadlineStop, TrialTimeout

RUN2_MOVEMENT_RULE = """Run 2 benchmark movement rule: You may request any finite motor target within the current measured joint ranges, using any or all six joints. The simulator governs native motor speeds and timing. The original manuals' old control-challenge step-size and speed bounds are historical for this benchmark; they do not limit your valid Run 2 movement requests."""


def runtime_class():
    """Delay model-library imports until a caller actually asks for a model."""
    from src.astra_loop.reasoning_weight_runtime import ReasoningWeightRuntime, CONTRACT
    from src.astra_loop.reasoning_runtime import ReasoningRuntime

    class Run2WeightRuntime(ReasoningWeightRuntime):
        def __init__(self, model, processor, identity, version_id="baseline", *, max_new_tokens=None, context_limit=None):
            super().__init__(model, processor, identity, version_id)
            self.run2_max_new_tokens, self.run2_context_limit = max_new_tokens, context_limit

        def start_session(self, manual_refs, task, observation, observation_root, run_id, **unused):
            manuals, parts = [], []
            for supplied in manual_refs:
                path = Path(supplied["path"]).resolve()
                if digest(path) != supplied["sha256"]:
                    raise ValueError("An original training manual changed")
                manuals.append(reference(path))
                parts.append("Original manual: " + path.name + "\n" + path.read_text(encoding="utf-8"))
            if not manuals:
                raise ValueError("Original training manuals must be bound before a Qwen rollout")
            text_config = getattr(self.base.config, "text_config", self.base.config)
            native = getattr(text_config, "max_position_embeddings", None)
            context = self.run2_context_limit
            allowance = self.run2_max_new_tokens if self.run2_max_new_tokens is not None else context if context is not None else native
            if allowance is None:
                raise ValueError("Model context capacity is unavailable; explicitly bind generation settings")
            # None selects only the model's actual software capacity. The
            # session fits generation into remaining space without truncation.
            self.session = ReasoningRuntime(self.model, self.processor, max_new_tokens=allowance, context_limit=context)
            self.session.start(CONTRACT + "\n\n".join(parts) + "\n\n" + RUN2_MOVEMENT_RULE,
                               task, observation, observation_root=observation_root)
            self.session_run_id, self.session_version_id = run_id, self.version_id
            self.session_manuals, self.session_images, self.session_history = manuals, {}, []
            self.session_policy = {}
            self.task_hash = hashlib.sha256(task.encode()).hexdigest()
            self._register_images(observation, observation_root)

    return Run2WeightRuntime


def run_trial(runtime, client, trials, trial_id, manual_refs, directory, *, stop_event=None, run_id=None,
              timeout_seconds=3600, clock=time.monotonic):
    """One cooperative whole-trial deadline; no movement/count/token caps."""
    from src.astra_loop.robot_runtime import _DecisionLog
    stop_event = stop_event or threading.Event()
    deadline = DeadlineStop(stop_event, timeout_seconds, clock)
    if trial_id not in TRIAL_IDS:
        raise ValueError("Run only one of the five fixed assigned trials")
    directory = Path(directory).resolve()
    run_id = run_id or directory.name
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError("Choose a simple new run identifier")
    version_id = runtime.version_id
    allowance = require_allowance(runtime)
    starting_audit = allowance.audit_current()
    log = _DecisionLog(directory, run_id, runtime.identity, version_id)
    decision_count, dispatches, end_reason, model_stop_reason = 0, 0, None, None
    final_reply = {}
    previous_client_stop = getattr(client, "stop_event", None)
    client.stop_event = deadline

    def request(method, arguments=None):
        deadline.check()
        if stop_event.is_set():
            raise InterruptedError("The trial was cooperatively stopped before another simulator request")
        reply = client.request(method, arguments) if arguments is not None else client.request(method)
        # Preserve the last confirmed reply even if the wall deadline elapsed
        # while the simulator was executing this request.
        return reply

    try:
        deadline.check()
        reset = request("reset", {"trial_id": trial_id})
        final_reply = reset
        write_record(directory / "reset-reply.json", reset)
        deadline.check()
        observation = model_projection(reset)["observation"]
        runtime.start_session(manual_refs, trials[trial_id]["episode"]["instruction"], observation, directory, run_id)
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
                    write_record(directory / decision_id / "failure-scoring-reply.json", final_reply)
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
            write_record(directory / decision_id / "simulator-reply.json", final_reply)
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
        write_record(directory / "timeout.json", {"timeout_seconds": timeout_seconds, "elapsed_seconds": deadline.elapsed(),
            "current_gpu_operation_interruptible": False, "last_confirmed_reply": final_reply,
            "simulator_state_unknown": bool(getattr(client, "uncertain", False)), "natural_qwen_stop": False})
    except InterruptedError:
        end_reason = "operator_stopped"
    except BaseException as error:
        write_record(directory / "interrupted.json", {"type": type(error).__name__, "message": str(error),
            "last_confirmed_reply": final_reply, "automatic_command_replay": False,
            "wall_timeout_elapsed": deadline.expired(), "elapsed_wall_seconds": deadline.elapsed(),
            "simulator_state_unknown": bool(getattr(client, "uncertain", False))})
        raise
    finally:
        client.stop_event = previous_client_stop
    result = {"trial_id": trial_id, "run_id": run_id, "version_id": version_id,
        "checkpoint": deepcopy(runtime.identity), "end_source": end_reason, "decisions": decision_count,
        "model_stop_reason": model_stop_reason,
        "movement_dispatches": dispatches, "final_answer_generated": False,
        "decision_refs": [reference(path) for path in sorted(directory.glob("decision-*/decision.json"))],
        "starting_edit_allowance_audit": starting_audit, "ending_edit_allowance_audit": allowance.audit_current(),
        "evaluator": deepcopy(final_reply.get("evaluator", {})),
        "last_available_observation": final_reply.get("observation"), "limits_inherited_from_run1": False,
        "wall_timeout_seconds": timeout_seconds, "elapsed_wall_seconds": deadline.elapsed(),
        "movement_count_limit": None, "movement_size_limit": None, "decision_count_limit": None}
    result["result_ref"] = write_record(directory / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner-directory", required=True)
    parser.add_argument("--trial-id", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--request-id")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        raise ValueError("Choose a simple new run identifier")
    if args.trial_id not in TRIAL_IDS:
        raise ValueError("Use one of the five assigned Run 2 tasks")
    # This CLI can no longer allocate a separate model or bypass the persistent
    # runner's per-task call ledgers.
    with MailboxClient(args.runner_directory, protocol="run2-edit-mailbox-v1") as client:
        result = client.request("run_trial", {"trial_id": args.trial_id, "run_id": args.run_id},
                                request_id=args.request_id or "run-" + args.run_id)
    import json
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
