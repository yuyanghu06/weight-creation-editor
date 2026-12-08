# Trial execution

`execute.py` loads the selected saved scene through the Isaac client and
gives Qwen a fresh decision history. It turns relative Qwen output into six
absolute joint targets using the shared joint code, records the observations
and feedback, and stops when Qwen or Isaac ends the attempt. `limits.py`
enforces the approved timeout when one is configured.

Before a trial loads a new scene, Qwen releases unused CUDA allocator memory
for Isaac. The model stays loaded. A trial on CUDA records the allocated and
reserved bytes around this step in `pre-scene-cuda-memory.json`.

At the wall-clock cutoff, Isaac receives no further movement or scoring request. If the last
confirmed reply includes an official bin score for that same scene and step,
the attempt records it as a timeout score with links to the saved replies.
A new camera observation after a rejected action can use the score if its
native step counters match the last confirmed movement or reset.
An uncertain result or a missing or stale score leaves the cutoff unscored.

With a recording-capable worker, the trial result includes camera evidence
under camera_recording. The start record locates the saved frame pairs.
The final record links completed overhead and wrist videos when available.
The runner requests video finalization after trial timing ends and without
advancing or scoring the episode. Interrupted records retain references to
the last confirmed capture so recorded frames remain discoverable.

## Astra-written controller trials

[controller_trial.py](controller_trial.py) runs one saved controller version
and injects the task instruction once. It sends each set of six validated
absolute angles repeatedly at native Isaac control steps until every joint
is within the trial's provided arrival tolerance. It then encodes fresh
overhead and wrist observations. The controller's stop_turn skips a move
and requests an observation. Its stop_movement requests the official score
and ends the trial.

An Astra stop takes effect at the next confirmed simulator boundary. An Astra
skip applies before the next undispatched movement. Each intervention records
its issuer, request and outcome. The runner saves exact inputs and outputs,
the simulated state and requested targets, official scoring and the paired
camera recording. An invalid target ends the trial with a recorded error
before any movement from that target.

### Confirmed stalls in the Sol study

With `allow_stall_recovery` enabled, the runner compares joint readings
from two confirmed native steps for the same target. A stall means all six
changes are within `stall_tolerance_radians` while the target is still
outside arrival tolerance. The controller gets the latest observation for
its next decision. The result lists the saved evidence in `stall_events`,
with both movement replies and the measured differences. A missing or
unconfirmed simulator reply cannot produce a recovery decision.
