"""Pure checks for the separately authorized, bounded Phase 2 goal contract."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import math
import time

MODE = "astra_goal"
TIMER_RULE = "controller_phase_start"
FAMILIES = ("lift_hold", "push_target", "bucket_sort", "block_stack")
POLICY_KEYS = {"mode", "max_motor_dispatches", "max_elapsed_seconds", "timer_rule"}


class Phase2PolicyError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _positive_integer(value, maximum, name):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise Phase2PolicyError("INVALID_GOAL_POLICY", f"{name} must be an integer between 1 and {maximum}")


def goal_policy(request, *, required=False):
    """Legacy requests remain legacy; a new goal request must be explicit."""
    value = request.get("execution_policy")
    if value is None and not required:
        return None
    if not isinstance(value, dict) or set(value) != POLICY_KEYS or value.get("mode") != MODE:
        raise Phase2PolicyError("INVALID_GOAL_POLICY", "A goal requires the explicit astra_goal policy")
    if request.get("phase") != "phase_2" or "steps" in request:
        raise Phase2PolicyError("INVALID_GOAL_POLICY", "Goal policies belong only to Phase 2 and cannot freeze future motor steps")
    _positive_integer(value.get("max_motor_dispatches"), 100, "max_motor_dispatches")
    _positive_integer(value.get("max_elapsed_seconds"), 1200, "max_elapsed_seconds")
    if value.get("timer_rule") != TIMER_RULE:
        raise Phase2PolicyError("INVALID_GOAL_POLICY", "The goal timer must start before native controller launch")
    if request.get("task_family") not in FAMILIES:
        raise Phase2PolicyError("INVALID_GOAL_POLICY", "The goal must name one of the four approved task families")
    count = request.get("object_count")
    family = request["task_family"]
    bounds = (2, 3) if family == "block_stack" else (1, 3) if family == "bucket_sort" else (1, 1)
    if isinstance(count, bool) or not isinstance(count, int) or not bounds[0] <= count <= bounds[1]:
        raise Phase2PolicyError("INVALID_GOAL_POLICY", "The assigned object count is outside its approved task bounds")
    if (not isinstance(request.get("instruction"), str) or not request["instruction"].strip()
            or not request.get("criteria") or not isinstance(request.get("start_configuration"), dict)
            or not request["start_configuration"]):
        raise Phase2PolicyError("INVALID_GOAL_POLICY", "Freeze the goal, whole-task criteria and explicit start configuration")
    return deepcopy(value)


def validate_goal_budget(config):
    if config.get("phase2_execution_mode") != MODE:
        raise Phase2PolicyError("GOAL_MODE_NOT_ENABLED", "This worker is not configured for bounded Astra goal selection")
    budget = config["budget"]
    _positive_integer(budget.get("max_examples"), 100, "max_examples")
    _positive_integer(budget.get("max_motor_dispatches"), 10000, "max_motor_dispatches")
    if (isinstance(budget.get("max_attempts_per_example"), bool)
            or budget.get("max_attempts_per_example") != 1):
        raise Phase2PolicyError("INVALID_GOAL_POLICY", "Phase 2 permits one captured attempt per example")
    _positive_integer(budget.get("max_judgments_per_example"), 3, "max_judgments_per_example")


def validate_goal_item(item, request):
    policy = goal_policy(request, required=True)
    if "steps" in item or any(item.get(key) != request.get(key) for key in (
            "execution_policy", "task_family", "object_count")):
        raise Phase2PolicyError("INVALID_GOAL_POLICY", "Manifest goal, count and allowance must match the exact frozen request")
    return policy


def new_clock(example_id, attempt_id, instance_id, policy, *, wall_time=None, monotonic_time=None):
    """Return a clock record to save once before starting the native teacher."""
    wall = time.time() if wall_time is None else wall_time
    mono = time.monotonic() if monotonic_time is None else monotonic_time
    return {"schema_version": 1, "example_id": example_id, "attempt_id": attempt_id,
            "instance_id": instance_id, "timer_rule": TIMER_RULE,
            "max_elapsed_seconds": policy["max_elapsed_seconds"],
            "started_at_utc": datetime.fromtimestamp(wall, timezone.utc).isoformat(),
            "deadline_at_utc": datetime.fromtimestamp(wall + policy["max_elapsed_seconds"], timezone.utc).isoformat(),
            "started_wall_seconds": wall, "started_monotonic_seconds": mono}


def clock_allowance(clock, policy, *, instance_id=None, wall_time=None, monotonic_time=None):
    """Both clocks can shorten allowance; neither can replenish it."""
    if (clock.get("timer_rule") != TIMER_RULE
            or clock.get("max_elapsed_seconds") != policy["max_elapsed_seconds"]
            or (instance_id is not None and clock.get("instance_id") != instance_id)):
        raise Phase2PolicyError("GOAL_CLOCK_MISMATCH", "The saved goal clock belongs to another policy or worker")
    wall = time.time() if wall_time is None else wall_time
    mono = time.monotonic() if monotonic_time is None else monotonic_time
    values = [clock.get("started_wall_seconds"), clock.get("started_monotonic_seconds"), wall, mono]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
        raise Phase2PolicyError("GOAL_CLOCK_MISMATCH", "The goal clock must retain actual finite clock readings")
    if mono < clock["started_monotonic_seconds"]:
        raise Phase2PolicyError("GOAL_CLOCK_INTERRUPTED", "The saved monotonic clock cannot be resumed after a clock reset")
    expected_start = datetime.fromtimestamp(clock["started_wall_seconds"], timezone.utc).isoformat()
    expected_deadline = datetime.fromtimestamp(clock["started_wall_seconds"] + policy["max_elapsed_seconds"], timezone.utc).isoformat()
    if clock.get("started_at_utc") != expected_start or clock.get("deadline_at_utc") != expected_deadline:
        raise Phase2PolicyError("GOAL_CLOCK_MISMATCH", "The persisted deadline differs from its original clock readings")
    elapsed = max(0.0, wall - clock["started_wall_seconds"], mono - clock["started_monotonic_seconds"])
    return {"timer_rule": TIMER_RULE, "started_at_utc": clock["started_at_utc"],
            "deadline_at_utc": clock["deadline_at_utc"], "elapsed_seconds": elapsed,
            "remaining_seconds": max(0.0, policy["max_elapsed_seconds"] - elapsed)}


def require_motor_allowance(policy, consumed, clock, *, instance_id, duration_seconds):
    _positive_integer(policy["max_motor_dispatches"], 100, "max_motor_dispatches")
    if consumed >= policy["max_motor_dispatches"]:
        raise Phase2PolicyError("BUDGET_EXHAUSTED", "This whole-task attempt has consumed its approved motor commands")
    allowance = clock_allowance(clock, policy, instance_id=instance_id)
    if allowance["remaining_seconds"] <= 0:
        raise Phase2PolicyError("TIME_EXHAUSTED", "The whole-task time allowance has ended; close the run without another motor command")
    if (isinstance(duration_seconds, (int, float)) and not isinstance(duration_seconds, bool)
            and duration_seconds > allowance["remaining_seconds"]):
        raise Phase2PolicyError("TIME_EXHAUSTED", "The proposed movement duration exceeds the remaining whole-task allowance")
    return allowance
