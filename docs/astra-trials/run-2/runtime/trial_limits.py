"""Approved Run 2 call allowances and cooperative wall-clock deadline."""
from __future__ import annotations
import time

APPROVED_LIMITS = {"python_executions": 300, "model_tests": 50, "wall_seconds": 3600}


def checked_limits(value):
    if value != APPROVED_LIMITS or any(type(value.get(key)) is not int for key in APPROVED_LIMITS):
        raise ValueError("Run 2 requires the approved 300 Python / 50 model-test / 3600-second settings")
    return dict(value)


class TrialTimeout(RuntimeError):
    pass


class DeadlineStop:
    """Event-compatible cancellation; a running GPU kernel still returns first."""
    def __init__(self, event, timeout_seconds=3600, clock=time.monotonic):
        self.event, self.clock = event, clock
        self.started = clock()
        self.deadline = self.started + timeout_seconds

    def expired(self):
        return self.clock() >= self.deadline

    def is_set(self):
        return self.event.is_set() or self.expired()

    def check(self):
        if self.expired():
            raise TrialTimeout("The approved whole-trial wall-clock timeout elapsed")

    def elapsed(self):
        return self.clock() - self.started
