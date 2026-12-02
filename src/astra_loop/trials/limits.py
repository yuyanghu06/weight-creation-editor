"""Validate optional experiment limits and enforce the supplied trial deadline."""
import time


LIMIT_KEYS = ("python_executions", "model_tests", "wall_seconds")


def checked_limits(values):
    if values is None:
        return {}
    if not isinstance(values, dict) or set(values) - set(LIMIT_KEYS):
        raise ValueError("Use named Python, model-test and trial wall-clock limits")
    if any(limit is not None and (type(limit) is not int or limit <= 0) for limit in values.values()):
        raise ValueError("Supplied trial and call limits must be positive integers or null")
    return {key: limit for key, limit in values.items() if limit is not None}


class TrialTimeout(RuntimeError):
    pass


class DeadlineStop:
    """Event-compatible cancellation; a running GPU kernel still returns first."""
    def __init__(self, event, timeout_seconds=None, clock=time.monotonic):
        self.event, self.clock = event, clock
        self.started = clock()
        self.deadline = None if timeout_seconds is None else self.started + timeout_seconds

    def expired(self):
        return self.deadline is not None and self.clock() >= self.deadline

    def is_set(self):
        return self.event.is_set() or self.expired()

    def check(self):
        if self.expired():
            raise TrialTimeout("The approved whole-trial wall-clock timeout elapsed")

    def elapsed(self):
        return self.clock() - self.started
