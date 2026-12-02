# SO101 control primitives and Astra → Jev handoff

The [mandatory agent workflow](agent-workflow.md) applies to every primitive
and handoff below. `planner` selects the subgoal; `jev_executor` writes Jev
skills; `coding` implements and tests runtime code; `robotic_control` alone
executes authorized gateway operations; `evaluator` independently interprets MCP
results. “Astra” means that delegated team. The root agent coordinates only.

The Mac client now implements five primitive interfaces for the existing Isaac
controller. This is a software port, not measured robot calibration. The observed
`robots/so101/body-manual.v0.1.json` remains unverified with zero executable
policies; these commands refuse to use it for movement or Jev task authoring.
No Windows service, simulator scene, MCP configuration or motor was changed.

| Primitive | Request parameters beyond common fields | Additional requirement |
| --- | --- | --- |
| `move_to_joints` | `joint_targets_radians`: native-name → absolute-radian target | Verified bounded joint policy |
| `nudge_joint` | `joint`, `delta_radians` | Resolves one absolute target from measured state |
| `set_gripper_angle` | `target_radians` | Independently verified gripper mapping/range |
| `home` | None | Version-matched verified `named_poses.home` with evidence |
| `rest` | None | Version-matched verified `named_poses.rest` with evidence |

Every request has exactly the common fields `primitive`, `manual_version`,
`control_skill_id`, `duration_seconds`, `expected_observation`, `stop_condition`,
plus its row's parameters. Duration is 0.1–10 simulation seconds. Numeric limits,
per-action delta and smoothstep speed bounds come from the verified manual policy
and actual state. Extra fields, degree/servo commands and Cartesian requests fail.

The `home` and `rest` entries in `manual.named_poses` must each contain
`status: verified`, the matching `manual_version`, a nonempty `evidence` list of
provenance paths and `joint_targets_radians`. They still must fit a single bounded
command from the current pose. The legacy `home_pose_radians` field alone is
insufficient. No preset values or poses were added to the observed manual.
The gripper helper requires `manual.gripper.status: verified` and its native
`joint_name`, alongside a verified control policy for that joint. Reaching a
finger angle does not establish contact or grasp.

Run from the checkout root:

```sh
# Offline catalog, including the actual manual's calibration status:
uv run --frozen astrabot list-primitives --manual robots/so101/body-manual.v0.1.json
# Offline authoring from approved manual + saved measured state:
uv run --frozen astrabot prepare-primitive --manual <manual.json> --state <state.json> --request <primitive.json> --output <new-proposal.json>
# Only for a separately authorized, calibrated action; this DOES move the simulator:
uv run --frozen astrabot primitive --manual <manual.json> --request <primitive.json> --camera front
```

Offline commands never connect to a model or gateway and refuse to overwrite an
output file. Connected primitive execution measures state, compiles one proposal,
then uses the existing controller's recording gate, lease, fresh state/camera
checks, validation, one motor submission, measured feedback and cleanup. Changed
state invalidates the proposal; a nudge is not silently rebased or replayed.
Scoped deterministic calibration-probe profiles remain separate from model use.

## Explicit Astra → Jev switch

Invoke `$so101-astra-to-jev` only when switching the decision role to Jev. Its
`agents/openai.yaml` disables implicit invocation. The existing Isaac scene and
one orchestrator remain in place; the handoff creates a local task artifact.

Astra reads the actual calibrated body manual, verified policy and evidence,
chooses one ported primitive and writes the request specified in the skill's
[authoring contract](../skills/so101-astra-to-jev/references/authoring-contract.md).
It supplies explicit `control_mode: jev`, a concrete subgoal, per-joint nudge
sizes, measured tolerance, evaluated decision thresholds, ordered cameras and
finite action/wall-clock budgets. There is no universal confidence threshold.
The whole goal must fit one bounded proposal; a larger plan needs separately
reviewed subgoals.

```sh
# Offline only:
uv run --frozen astrabot make-jev-skill --manual <manual.json> --state <state.json> --request <handoff.json> --output <new-jev-task.json>
# Only at an authorized run with an actually calibrated manual:
uv run --frozen astrabot run-skill --manual <manual.json> --skill <new-jev-task.json>
```

The builder emits the existing `joint_goal` format and binds it to the manual's
version and canonical JSON SHA-256. A manual edit invalidates it before model or
gateway calls. Calibration-probe and observation-only manuals are rejected.
Legacy task JSON without a hash remains readable for compatibility; new handoffs
always carry it.

At runtime Jev receives the active task, body manual, measured motor state,
labeled camera snapshots, progress and recent outcomes. It selects one validated
candidate ID, `observe` or `stop`. It cannot author arbitrary motor targets,
rewrite the manual, call gateway tools or own a competing lease. The orchestrator
executes one original candidate, evaluates feedback and refreshes observations
before another decision. Wall budgets are checked between operations and are not
preemptive deadlines. Videos and actual end-to-end timings still need live trials.

## Provenance and scope of the port

The published `move_to_joints`, `home` and `rest` interface concepts came from
[so101-control at the inspected revision](https://github.com/vi-vi-3482/so101-control/blob/7461e9ed741bdc607818b3f819a8ce8e75f869f5/src/so101_control/control.py).
`nudge_joint` and `set_gripper_angle` are gateway-specific helpers. These are
original adapters; upstream code and fixed preset tables were not copied or
translated. Exact revision, source hash and GPL-3.0 declaration are recorded in
[integrations/so101-control-port.json](../integrations/so101-control-port.json).

The port excludes serial/Feetech drivers, degrees, servo counts, normalized
finger presets, client interpolation/streaming loops, Placo/`go_to_ee`, training,
dataset capture, multi-arm control and full Gym task setup. The existing deferred
LeIsaac IK source and historical research remain intact for future work; they are
not part of the active joint-control instructions. No pick/place task is enabled
merely by implementing these primitive interfaces.
