# Isaac worker and connection

The worker registers the scenes supplied by the study config so it can prepare their assets. `load_scene` takes the saved scene's path and file hash, reads the matching scene, and returns the confirmed starting observation. A movement request carries six absolute targets in radians. Isaac checks its live joint limits, advances one official control step, and returns the observation. The worker keeps the official reset, timing, image mapping and scoring rules.

For a confirmed bin observation, the worker records the official cached object count when both evaluator step stamps match that observation's native step and the total matches the saved scene. Reading the cached score does not advance Isaac or run another evaluator check. It is saved alongside the simulator reply for experiment review. Qwen receives its normal camera, joints and command feedback.

`client.py` checks the worker's process identity and registered scenes. In the controller study, `direct.py` sends each command over a persistent local connection and waits for its matching reply. Isaac records each request before execution and records its reply before sending it back. New commands reach the worker without a folder scan. An outstanding motion with no definitive reply blocks further commands and attachment to that session. `preflight.py` checks the configured inputs and installed simulator without starting Isaac or loading Qwen.

## Starting the worker

Astra uses the [study startup command](../../info.md#astra-startup) in the
new controller study. It checks for a matching live worker before starting
one. The underlying command uses the configured Isaac Python from the project root to run
python -m src.astra_loop.simulator.isaac.worker with --config pointing at
the verified study config and --direct-session pointing at the new session folder.
The worker launches Isaac with cameras enabled and writes ready.json when
it can accept requests. The runner attaches to that session and loads the
saved scene for each trial.

The earlier Qwen runner can still start a file-based session with --mailbox.

## Trial camera recordings

A new local worker records the overhead scene and wrist cameras as paired
frames from the first controllable observation through each official native
control step. The pinned benchmark runs at 30 control steps per simulated
second. An Isaac recorder callback reads both frames before automatic reset,
so the terminal frame belongs to the trial that just ended. Camera capture
adds no physics steps. The existing decision observations retain their
original timing and format.

Each scene load gets a separate folder in worker-records/recordings. Its
start.json identifies the scene and the capture clock. Numbered frame
folders contain paired scene.png and wrist.png files and timing records.
The completion record reports coverage and any missing frames. After trial
timing ends, the runner asks the worker to create scene.mp4 and wrist.mp4
with FFmpeg when available. The frame pairs remain available if playback
encoding fails or the trial is interrupted. Follow camera_recording in the
saved trial result or last confirmed reply to find the files.

When a new native recording and a controller observation have identical
RGB pixels for the same camera and step, the worker can save one PNG under
both filenames. Observation paths and playback paths keep their usual
names. Each saved reference includes the file hash at its path. The worker
keeps separate image files if the pixels or step differ, at terminal steps,
or if the filesystem cannot share the file.

An unchanged camera view can also reuse the previous capture's PNG.
Every capture still has its own numbered filename and frame record.
This applies only to consecutive captures from the same camera with
identical RGB pixels. Terminal frames are saved separately.

## Controller motion profile

A controller trial requests controller_half_speed at scene load. The worker
reads each commanded joint's configured native velocity limit, applies half
that value, and reports the original and effective caps. Switching to the
legacy profile restores the configured limits. The controller runner
continues to send one native absolute-position command at a time, so it can
honor a stop between confirmed steps.
