# Astra weight-editing runner

Start the runner with `python -m src.astra_loop.runner serve`. Give it a
study config, an existing verified Isaac session, a run folder, and a
checkpoint path through `--model-path` or the config. Astra uses the runner's
typed requests to choose the next trial, inspect results, edit the model, or
save a version. The runner keeps one model loaded and enforces the study's
configured limits.

| Code | What it does |
| --- | --- |
| `runner.py` | Accepts requests, keeps trial and edit accounting, and publishes restart progress |
| [model/](model/info.md) | Loads explicitly selected compatible Qwen weights and runs the model and movement head |
| [tools/](tools/info.md) | Reads weights and activations, runs counted analysis, and checks and applies edits |
| [simulator/](simulator/info.md) | Loads saved scenes into Isaac and validates six absolute joint targets in radians |
| [trials/](trials/info.md) | Runs one caller-selected attempt and records output and movement feedback |
| [records/](records/info.md) | Saves request, model-input, observation and result evidence |
| [recovery/](recovery/info.md) | Verifies `resume.json`, restores exact model weights and recovers progress |

Study count, order and comparison instructions belong in the study's skill or
goal. Scene files are data selected by a tool; Isaac owns speed and timing.
See the [Run 2 commands](../../docs/astra-trials/run-2/scripts/info.md) for an
example, and the [Run 1 source archive](../../docs/astra-trials/run-1/source/info.md)
for the old timed runner and experiment-specific recovery scripts.

## Astra startup

Astra starts both processes during the study startup. The startup command
uses the verified study config, a fresh Isaac session directory, and a fresh
controller runner directory. It waits for headless Isaac to be ready, then
starts the controller runner and checks its connection to the same worker.
New controller sessions send step commands over a direct local connection.
The startup receipt records both ready files and log locations. The runner
waits for a separate trial request.

    python -B -m src.astra_loop.controller_startup --config config/controller-study.local.json --session-directory STUDY_ISAAC --runner-directory STUDY_RUNNER --device cuda:0

Run this with the Python environment that has the Qwen runner dependencies.
Use --runner-site-packages if those packages are outside its normal import path.
Follow the [README](../../README.md#install-the-qwen-inputs) to install the
Qwen encoder files used by this mode.
Use --reuse-isaac with a compatible existing session if the study calls for
reuse.

## Astra-written controller mode

The controller study uses the existing runner command with the
[controller service](controller_runner.py). Start it after the simulator
Python, Isaac installation and input snapshot are available and the user
has authorized the run.

1. Run the [config preparer](controller_setup.py) with the verified runtime
   paths. It writes a new config and companion pins using the copied
   benchmark and scene files.
2. Run the [worker preflight](simulator/isaac/preflight.py) on that config.
   Check scene_preparation_ready. The legacy checkpoint and edit allowance
   reported by preflight are outside this controller study.
3. Follow the [Isaac worker guide](simulator/isaac/info.md) to start or reuse
   the matching worker. Confirm the ready record and controller half-speed
   capability. Use separate study and Isaac session directories.

    python -m src.astra_loop.controller_setup --output STUDY.json --simulator-python ISAAC_PYTHON --isaac-sim-root ISAAC_ROOT --encoder-snapshot QWEN_SNAPSHOT
    python -m src.astra_loop.simulator.isaac.preflight --config STUDY.json
    python -m src.astra_loop.runner serve-controller --config STUDY.json --session-directory SIM_SESSION --runner-directory STUDY_RECORDS --device DEVICE

The ordinary request command reads arguments from a JSON object file. Use a
distinct request ID for new work. The service saves a receipt and returns the
same answer for a replay of the same request.

    python -m src.astra_loop.runner request --runner-directory STUDY_RECORDS --method status

| Method | Arguments or outcome |
| --- | --- |
| status, list_scenes, list_controllers | Available operations, five saved cases and saved versions. |
| architecture | An architecture object with hidden_width, layer_count, head_count, head_width and feedforward_width. Returns every float32 tensor name and shape. |
| create_controller | version_id, architecture, and either a checked weights_ref or inline weights mapped by tensor name. All declared values are required. |
| inspect_controller, select_controller | version_id. Returns the immutable manifest, weight file and parameter counts. Selecting makes this the version used when a subsequent operation omits version_id. |
| edit_controller | base_version_id and fresh version_id. Supply entries with tensor, index and value, or replacement tensors through weights or weights_ref. Include the trial evidence in evidence as appropriate. |
| read_weights | version_id or current selection. Optional locations with tensor and index return exact stored values. Always returns the full weight file reference. |
| preview_controller | instruction, the saved front and wrist image_refs, and six joint_angles. Returns eight outputs without moving the simulator. |
| run_trial | run_id, trial_id, instruction, arrival_tolerance_radians, and version_id or current selection. Immediately acknowledges the trial and saves the pinned version. |
| stop_trial, skip_turn | Active run_id and issuer. Return a durable intervention request receipt. |
| read_result | run_id. Returns the outcome, exact weight version, recorded inputs and outputs, official score when available, and recording references. |
| close | Close an idle controller service. |

A weight reference has path and sha256 fields. Architecture candidates use
full attention over the supplied text and camera tokens, with independently
specified head count and width. `layer_count` counts complete attention and
feed-forward blocks. A candidate can also supply
`feedforward_layer_count` to set the hidden layers per feed-forward block.
Initial weights and dimensions are supplied by Astra. The numerical arrival
tolerance comes from the trial handoff.

A stop can end a trial after any confirmed movement step. A skip applies
before the next undispatched move. Repeated observation-only turns keep the
simulator paused and remain eligible for Astra's stop. The official evaluator
can end the trial while a target is pending. See the
[trial guide](trials/info.md) for saved evidence and stop behavior.

Use serve-controller with --resume and the same config, encoder snapshot and
runner directory to recover saved versions and trial records. An unconfirmed
motion or an interrupted trial without a result requires a different verified
Isaac session before movement. The old serve command runs the earlier Qwen
study.

## CubeTacToe Scene 11 comparison

[The one-shot CubeTacToe command](cubetactoe_trial.py) runs the published 335M
Multi-Task DiT checkpoint on the pinned Scene 11 benchmark using the existing
arrival-gated trial loop. It reads the same scene instruction, overhead and
wrist images and six measured joint positions. The model's saved processors
prepare these inputs. The runner converts the six predicted positions into
Isaac radians using the benchmark calibration. It executes one target per
fresh decision so the stock arrival, movement speed and score apply.

Run `python -B -m src.astra_loop.cubetactoe_trial --help` for the local pinned
checkpoint and CLIP paths, archived-reset preview and fresh-worker options.
`--wait-for-start` writes a ready record before Astra starts the trial. See
[the Scene 11 milestone](../../milestones/cubetactoe-scene11-20261201/info.md)
for the working software versions and exact evidence.
