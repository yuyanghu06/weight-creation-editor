# Astra Run 2 preparation

The Run 2 software uses the pinned public SO-101 Bench scenes for trials **11, 12, 57, 59 and 102**. Its source, full official asset bundle, exact task/layout rows and separate simulator dependencies are prepared here. No benchmark experiment or real Qwen inference has started.

## Approved sequence and edit rules

Every edit starts with an observed failure, evidence pointing to the proposed weight change, and a prediction for the next matched test. If the evidence points to editing another layer, Astra pauses and shows the user why. Astra may propose a higher weight cap if the change needs one. The user decides whether to approve either change.

Keep one Qwen model loaded throughout the batch. First run the five original baseline trials with the same unedited checkpoint and fresh reset/history. Record performance, observations, reasoning, actions and failures. Astra compares layer activity around successful and failed actions, explains the evidence and uncertainty, then selects **two language layers** for the entire Run 2 batch. Selection is not predetermined as layers 15/19 and correlation is not treated as proof of cause. Editing stays locked until the five baseline records and analysis support a sealed pair. Astra then works through the five tasks in order, carrying selected cumulative weights forward and preserving each task's incoming and selected versions.

Each task has 300 Python executions and 50 model-test calls. Its original baseline uses one test. Editing and retesting charge the current task. A test has a one-hour wall-clock timeout. Qwen can request any finite target within actual motor bounds, and the official simulator controls native speeds and the simulated episode clock.

Only ordinary native weights inside that pair may change. Attention, FFN and internal normalization remain eligible; adapters/LoRA, movement head, vision, embeddings/output, token adapter and outer final normalization remain fixed. FFN output weights are an investigation priority rather than a separate hard matrix restriction.

The shared allowance is **0.02% of all unique loaded model scalar parameters**, rounded down. Count current native-value differences from the original checkpoint across every experiment. Restoring values frees positions. Incoming cumulative edits do not reset the reference, selected pair or allowance. The actual number remains unbound until the delivered model is loaded and counted. [Approved policy](preparation/approved-edit-policy.json), [plan](so-101-four-object-bin-plan.md), [research](research/sparse-weight-edit-limit-research.md).

## Current state

- Official benchmark source: commit `470e09e2b66658049e1248378f20ce39bd134ad6`, 548 pinned files.
- Official public-v2 assets: archive SHA256 `672a19e7de218579af50c99c8e53c9fe4757bb927008e2b5cf8c806e198773b3`, 926 extracted files. All 20 selected object USD paths are present.
- Isaac Lab release `v2.3.2` / Python package `0.54.2`: 1,986 source files pinned. A separate Python 3.11 / Isaac Sim 5.1 environment is installed. Its documented FastAPI/Starlette metadata conflict remains; `pip check` is not clean. Existing training and its environment stay intact.
- Scene worker, checkpoint loader, reasoning bridge, shared edit allowance, counted Python analysis and cumulative task handoffs are implemented. The shared-batch software passed 91 independent CPU checks and four PowerShell syntax checks. After a fix to prevent reuse of an admitted trial ID, all 12 focused checks passed again. Independent review accepted the updated runner and instructions.
- Actual scene initialization/rendering, delivered checkpoint loading and combined simulator/Qwen GPU fit remain unverified. The training job occupied the GPU at the last resource check.

## Active runner

The active implementation is [src/astra_loop](../../../src/astra_loop/info.md).
The [launch scripts](scripts/info.md) now start it and the active Isaac worker.
Saved scene files belong to the study config. The [study skill](../../../.agents/skills/start-astra-experiment/SKILL.md)
gives Astra the five-trial order and comparison plan. To start with a specific
checkpoint, pass its path with `-ModelPath`, or bind it in the study config.

## Restart a saved runner

The runner writes `resume.json` in its run folder. The shared loader uses it to verify the original checkpoint, load the exact saved weights, and restore the experiment's used counts and history. Use `-Resume` with the same runner directory. Astra reads the restored status and chooses the next request. [Restart commands](scripts/info.md) · [Shared loader](../../../src/astra_loop/recovery/info.md).

## Files and commands

- [Configuration](config/run2.json), [exact selected public rows](config/selected-public-trials.json), [configuration guide](config/info.md).
- [Earlier runtime record](runtime/info.md), [launch scripts](scripts/info.md), [91-check report](tests/shared-process-final-report.md), [retry fix report](tests/shared-process-run-id-delta-report.md).
- [Preparation guide](preparation/info.md), [official benchmark research](research/official-benchmark-research.md), [dependency compatibility research](research/runtime-dependency-compatibility.md).

Run the read-only `scripts/preflight.ps1` before a future launch. It reports prepared files, selected runtime/dependencies, checkpoint and GPU readiness separately. Root owns the official simulator process; one persistent Qwen runner covers all five baselines and subsequent editing experiments. Run 2 study inputs and launch scripts live here. New saved runner directories can live under `data/astra_runs/`. Project-wide milestone journals link here.
