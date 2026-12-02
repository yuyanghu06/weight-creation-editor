# Official SO-101 Bench research for Run 2

Research completed November 18, 2026. Read-only investigation: no package installation, simulator/model launch, robot operation or training change. The code pin is `470e09e2b66658049e1248378f20ce39bd134ad6`.

## Recommended implementation

Use the benchmark's own Isaac Lab environment, official reset/layout functions and official scoring. Build a small Run 2 control process around them, keeping Qwen in its separate Python process. Do not rebuild the twenty selected objects as simplified shapes or substitute the project's older push scene. The official repository already provides a separate-process simulator implementation that is a useful starting design. [Official simulator server](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/integrations/lerobot/lerobot_env_so101_bench/sim_server.py).

The stock policy HTTP client is less suitable for this Qwen loop: it expects chunks of absolute actions and cannot express Qwen's separate stop controls. The direct simulator interface already offers explicit information, trial reset and one-step commands. A Run 2 wrapper can expose measured USD radians and named limits, accept checked absolute targets derived from Qwen's relative radians, and keep score-only data out of Qwen's feedback. This is a recommendation based on inspected source, not a measured working integration.

## Runtime requirements and version ambiguity

The pinned benchmark README requires Isaac Sim 5.1, Python 3.11 and an RTX GPU; its parenthetical Isaac Lab version is `0.54`. The pinned LeRobot integration instead names Isaac Lab 2.3. Preparation resolved this numbering difference: official release `v2.3.2`, commit `37ddf626871758333d6ed89cf64ad702aef127d0`, declares Python distribution `isaaclab==0.54.2`. Both labels therefore fit that release. Actual import/scene/render compatibility remains a separate check. [Benchmark README](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/README.md), [integration README](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/integrations/lerobot/README.md), [release package metadata](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/config/extension.toml).

NVIDIA documents Isaac Lab 2.3 installation for Windows and Linux, with Python 3.11 for Isaac Sim 5.X. The Windows launcher is `isaaclab.bat`; Linux uses its shell counterpart. A side-by-side 5.1/2.3 environment is a defensible preparation target, but must pass an actual benchmark import/scene/render check before being called tested. The locally reported Isaac Sim 6.2 installation is not evidence that the pinned 5.1 benchmark works unchanged on it. [NVIDIA installation documentation](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/binaries_installation.html).

The existing Qwen training process and occupied GPU must remain untouched. CPU preparation can fetch/verify source and assets while that training runs; actual scene rendering and combined Qwen/simulator memory fit remain later checks. No benchmark test was run in this investigation.

## Source and assets to pin

The official asset download script retrieves a public approximately 2 GB archive and checks SHA256 `672a19e7de218579af50c99c8e53c9fe4757bb927008e2b5cf8c806e198773b3`. Its output contains the robot, plastic bin, objects, room scans and backgrounds. Verify actual extracted USD dependencies for the selected trials rather than trusting the download marker alone. [Official downloader](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/scripts/download_assets.py).

Observed source file SHA256 identities:

| File | SHA256 |
| --- | --- |
| `tasks/val_set.jsonl` | `e2433371ee13063e36f5e7386a49f1ff3d7635e16c27a95903ecd09338e4b5c1` |
| `tasks/layouts/val_set_layouts.jsonl` | `1e03d708b73e221470f6d94f9d9463870f52790023df02b4470c31038ec81505` |
| `scripts/download_assets.py` | `61a8fbb8b782c73dd8d8d92026e593eb552dbeface499d6aeca948c874fa4a41` |

The Hugging Face asset repository API reported revision `eddc24fdf05531da17bbefda3916f0469bb8b156`, last modified November 3. Its card has a robotics category but no explicit license field. The source code is Apache-2.0, with retained BSD headers on template-derived files; the source README explicitly treats asset/dataset/model terms separately. Do not label the assets Apache solely because the code is. [Asset repository](https://huggingface.co/datasets/5hadytru/so101_bench_assets), [code license](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/LICENSE).

## The five fixed scenes

The pinned public task/layout files contain the plan's exact IDs 11, 12, 57, 59 and 102. All have four objects and the same single-bin instruction. The two canonical profiles are 11/57; 12/59/102 specify exact background indices and robot colours. Retain the full original JSON rows, including footprint metadata and bin/object poses, and match layouts by trial ID. Never regenerate placements from a seed when those official rows are available. The official normalization/reset code remaps local object slots into its pre-spawned object pool. [Public tasks](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/tasks/val_set.jsonl), [layouts](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/tasks/layouts/val_set_layouts.jsonl).

## Observations and action conversion

The official scene has overhead and wrist RGB views; the ordinary policy input is 640×480. Do not silently call the overhead view the same physical camera as Qwen's training front view. Record the camera-name mapping and expose its actual view. The benchmark's robot joints correspond in order to Qwen's shoulder pan, shoulder lift, elbow, wrist flex, wrist roll and gripper, but the USD names differ. [Scene and action configuration](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/source/so101_bench/so101_bench/tasks/direct/so101_bench/so101_bench_env_cfg.py).

The actual environment action term consumes absolute USD joint positions in radians with no default-pose offset. The official external interfaces expose calibrated LeRobot positions instead: five body values use a normalized range and the gripper uses a different normalized range. Their conversion includes motor calibration and a special jaw mapping. Therefore raw network values cannot be treated as radians or merely multiplied by a common factor. Prefer measured raw USD radians in a Run 2 wrapper, then form each target as measured position plus Qwen's relative value. If retaining normalized transport, use the official mapper in both directions and log its boundary effects. [Calibration](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/source/so101_bench/so101_bench/utils/lerobot_calibration.py), [policy mapper/client](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/source/so101_bench/so101_bench/utils/molmoact2.py).

## Official settings versus chosen restrictions

The pinned scene advances physics at 240 Hz and control at 30 Hz. The public evaluator starts with a 1.5-second pose hold; four-object bin episodes have a 75-second simulated-time budget. Success/failure conditions include confirmation periods; timeout can extend during a pending confirmation. These are benchmark protocol settings, not hardware necessities or user-selected Run 2 limits. Its robot actuator velocity limits are joint-specific (about 2.9–4.2 rad/s), unlike Run 1's separate 0.1-rad/s policy. Do not carry Run 1's policy into the benchmark silently. [Task constants](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/source/so101_bench/so101_bench/benchmark.py), [robot configuration](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/source/so101_bench/so101_bench/assets/so101.py).

The public client adds a configurable 15-degree maximum target change per control tick and a 120-second HTTP timeout. Its mappers also bound targets near USD limits. Those are software choices that can alter commands/end runs; record them and require an explicit batch choice instead of silently inheriting them. Action-horizon defaults differ by policy and the HTTP example's number is not approval of a Qwen chunk length. With one Qwen decision at a time, use the environment's stepping interface rather than inventing a chunk size. The optional jaw drive-error limiter is present in code but disabled in the pinned action configuration.

The pinned environment also explicitly disables grasp-attempt-cap termination while retaining attempt counts as diagnostics. A generic constant of three attempts exists elsewhere; it must not be mistaken for an active cap or restored into Run 2.

## Reset, termination and scores

Official reset reapplies object/bin layouts and appearance, restores robot pose/zero velocities, refreshes rendering and holds the initial pose before marking robot-control start. Reuse those steps. The environment automatically resets inside a terminal step. The stock direct server deliberately returns its pre-step observation on terminal output; it is not a true terminal camera/state capture.

Use the benchmark's cached terminal diagnostic snapshot for the final objects-in-bin count and failure information. The evaluator reads `bin_progress` from that snapshot because post-step scene tensors may already refer to the next reset. For early Qwen stop, capture a current benchmark metric/observation before ending, distinguish Qwen stop from official success, and do not claim the official five-second success confirmation occurred if it did not. Scene-only scoring details must stay outside Qwen's ordinary observation/result text. [Termination implementation](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/source/so101_bench/so101_bench/mdp/terminations.py), [official evaluator terminal handling](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/scripts/molmoact2_eval.py).

## Maintenance and known issue

GitHub API reported the repository last pushed November 4 and one open issue. Issue 2 concerns older evaluation data and missing object/background assets; it does not establish that these five public trials fail with the pinned public-v2 bundle. It does justify explicit dependency checks before launch. Do not apply its suggested substitute background, which changes the benchmark. [Open issue](https://github.com/5hadytru/so101_bench/issues/2).

## Minimal preparation handoff

Prepare a pinned source/assets package; exact five task/layout rows; a separate simulator process using official scene/reset/scoring; a raw-radian Qwen command bridge; and tests for reset identity, action mapping, stop handling, terminal snapshots and leakage-free observations. Provide a launch/preflight script that reports actual runtime/dependency/GPU readiness without starting a model or modifying existing training. Qwen checkpoint loading/edit restoration must be tested once its delivered path/format is known. The weights path is not presently the only external requirement: the matching Isaac runtime, assets and available GPU still need actual verification.
