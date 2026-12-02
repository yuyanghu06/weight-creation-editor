## New Phase2 reasoning and movement entrypoint — November17

Use `python -m src.pretraining.reasoning_train` for the newly requested reasoning-and-movement training format, with no separate final written answer. It provides prepare/inspect/train/resume commands and preserves recorded groups and return choices. [Usage](../../docs/pretraining/reasoning-runners.md), [verification](../../milestones/phase2-reasoning-runners-20261117/info.md). No real training run has started. Earlier completed-run instructions below are historical.

## Current Phase2 continuation entrypoint

`stage2_extend10.py` continues the accepted current25-update Stage2 state through ten total epochs maximum. It restores model weights, optimizer and random states, removes only the old cap flags from a copied cursor, inherits the best validation score, and stops on non-improvement or failed validation. Old five-pass source/configuration and all earlier checkpoints remain unchanged. It keeps old and new checkpoint checks separate and acknowledges sealed latest training state after selected-model Phase1 validation. Source/CPU checks passed40 new cases. The actual bounded continuation completed three new passes, stopping at eight total when validation worsened; best pass seven and latest pass eight are saved separately. Actual restoration/first26/epochs6–8/99 terminal checks and independent final review passed. No further learner is active. See [current guide](../../milestones/pretraining-stage2-extend10-20261116/info.md). Earlier pilot descriptions below are historical.

# Current Phase2 training

The new Stage2 worker is running from the accepted495-updatePhase1weights. Actual initialization and firstupdate passed independent review. Sourceed7b/confige427/Readyb693/cert98cc stay frozen; maximumfivepasses with validationstopping. Validation, selected-model originalPhase1retention and finalcompletion remain pending. [Current guide](../../milestones/pretraining-stage2-five-20261115/info.md). Earlier descriptions below are historical where superseded.

# Next Phase2 training: code and CPU checks accepted

The new stage2_five.py entrypoint and 46 independent CPU tests are accepted. It will start from the best validated Phase1 weights after the current Phase1 learner saves, exits and passes final checks. The existing Stage2 modules/configuration/cache and old checkpoints remain unchanged. The new configuration and launch receipt are deliberately unbound until then. No Phase2 learner or extra GPU rehearsal has started. [Current guide](../../milestones/pretraining-stage2-five-20261115/info.md). Phase1 is still running; earlier statuses below are historical where superseded.

# Current: Phase1 continuation running with validation stopping

finish_phase1.py is the new bounded entrypoint for accepted198 continuation. It uses the unchanged original five-epoch configuration and strict validation stopping, saving before another epoch or terminal exit. It restores exact weights/optimizer/randomstate and reports degrees. Sameactualworker is running; do not relaunch or hot-edit any source. [Current work](../../milestones/pretraining-phase1-finish5-20261115/info.md). Earlier statuses below are historical.

# Current: second Phase1 epoch complete and saved (2026-11-15)

The new resume_phase1_epoch.py completed the requested 788-example pass from 99 to198 updates, evaluated the same 114 examples/510 actions, saved and exited normally before a third pass. Movement error improved 22.24° to 12.98° on recorded validation. All 33 independent CPU tests and final execution/preservation review passed. Existing learner code/configuration/data/checkpoints remain unchanged. [Result](../../milestones/pretraining-phase1-epoch2-20261115/report.md). No further run is scheduled; earlier states below are historical.

# Current: preparing one additional Phase1 epoch (2026-11-15)

The user requested one more pass from the saved 99-update state. The new `resume_phase1_epoch.py` entrypoint passed 33 independent CPU tests; final source/setup review and launch checks are underway. It preserves existing learner files and settings, trains exactly 788 examples through update 198, checks the same 114 validation examples, then saves and stops before a third pass. Progress reports use average movement prediction error in degrees. [Current work](../../milestones/pretraining-phase1-epoch2-20261115/info.md). No learner has started yet. Earlier completed/running descriptions below are historical.

# Current: Phase1 first pass saved and stopped (2026-11-15)

The new resume_phase1_tail.py entrypoint completed the exact 85-state continuation through the first pass and original validation, then saved and exited normally at 99 updates. Reports now lead with movement prediction error in degrees. Validation changed 22.32° to 22.24°, essentially unchanged. 29 independent CPU tests and final execution/preservation review passed. Existing eleven learner modules/configuration/data/checkpoints remain preserved. [Result](../../milestones/pretraining-phase1-resume-20261115/report.md). Earlier statuses below are historical.

# Current Stage2 result (2026-11-14)

The saved-demonstration Stage2 runner completed its bounded3epochs/15updates with automatic validation and preserved checkpoints. The implementation is tested, but motor quality remains weak and earlier Phase1 marker/stops worsened. See [the final report](../../milestones/pretraining-stage2/report.md). No learner is running.

Current user stop: the full fresh learner never launched. The completed GPU-check checkpoint and earlier weights are saved; current sources/configuration remain unchanged. Do not run old READY or start another stage without new explicit user instruction. [Saved state](../../milestones/pretraining-large-fresh/user-stop-hold.json).

Actuallarge-dataGPUsmoke now independentlyACCEPTED: longestTRAIN43,357tokens/11targets,finiteupdate/377changedtasktensors,exactownreload0. Newfulllearner mustrebuildoriginalbaseagain; onlyexistingCoderONEpinnedREADYlaunch isauthorized. Model/loss/rates/fullinputs/fiveepochs/testisolationremainfixed. [Currenthandoff](../../milestones/pretraining-large-fresh/fresh-training-ready.json).

dataset.py now supports the pinned complete phase1-large-v1 release while preserving legacy preparation. train.py enforces original local base/fresh task layers and optimizer, forbids old-state inputs, records actual empty initialization before forward and requires exact-zero fresh-smoke reload. CPU checks pass; independent review and real GPU proof still precede training. [Current checks](../../milestones/pretraining-large-fresh/cpu-verification.json).

# Initial preparation code

Training is STOPPED at the user’s latest instruction. The real cooperative save-stop preserved86updates/48newbackwards/8pendinggradients; all15files verified and exactlearner44532 exited. MonitorPAUSED. No datasetortrainingcodechanges were made duringstop; datasetredo belongsanotheragent. [Stopreport](../../milestones/pretraining-multi-only/report.md). EarlierRUNNING/resumeinstructions are historical.

Training is running on the selected394examples in stage1-selected394-20261112-01(PID44532). Actual377weights/Adam/randomstate restored at81updates; oldfivependinggradients cleared; first8selectedtraces and update82 independently verified. Keep309train/49validation/36test separate; testunused. Freeze11sources/config/membership/transitionwhilealive. Cooperative save-stop remainsenabled. [Currentreport](../../milestones/pretraining-multi-only/report.md). Earlier stopped/pending-choice text is historical.

The filtered Phase1 runner passed52/52 independent CPU checks and common-code Evaluator ACCEPT. It preserves saved81-update weights/Adam/random state, clears the old mixed five-example unfinished batch, and saves selected queues with checkpoints. Training remains stopped pending exact retained membership and setup pins. The latest literal count is394 turn-or-multi-motor examples. [Current report](../../milestones/pretraining-multi-only/report.md). Earlier running/hold statements below are historical where superseded.

The user now requested excluding simple Phase1 examples and continuing the saved81-update weights. Training remains stopped while the exact retained definition is clarified. The common runner change is being implemented and will receive independent CPU tests and review before one filtered continuation starts. Original data, saved weights, splits, learning settings and the five-total-epoch bound remain protected. [Current plan](../../milestones/pretraining-multi-only/plan.md). Earlier no-resume statements below are historical where superseded.

Training is STOPPED at the user's request. Learner23424 saved81 updates/653 examples/five pending examples and exited. The separate174-example evaluation is now complete: seen and validation losses are close, but numerical motor predictions are poor on both. All learned parameters, both checkpoints and ten learner modules/configuration remain unchanged; evaluator42104 exited and the lock is free. No training resumes or motor-code changes occur without explicit instruction. [Results and proposed next checks](../../milestones/pretraining-evaluation/report.md). Earlier running/preparation statements below are historical.

[evaluate.py](evaluate.py) is implemented and independently checked. Its completed81-update run loaded no optimizer, pending gradients or training random state, froze parameters, and scored87 validation plus87 matched applied-training examples. It records individual predictions, component losses, motor errors and controls. The existing ten learner modules stay unchanged. No autonomous robot or Phase2 task was evaluated.

Training is currently stopped with verified partial weights saved. The user requested speed diagnosis and code changes, then clarified that other agents use RAM/GPU. Continue only CPU checks; do not resume the learner or launch further GPU benchmarks. [Current speed work](../../milestones/pretraining-speed/info.md).

[performance.py](performance.py) is a separate bounded diagnostic, with fresh adapters and synthetic inputs. It records loading, transfer, forward/backward timing and memory. It performs no optimizer update and does not load saved learned weights. [runtime.py](runtime.py) reports the attention implementation actually selected. Model CPU storage is opt-in with `activation_offload_cpu`; its CUDA performance is unmeasured. `require_fast_gdn` rejects the slow fallback when explicitly selected. Neither option changes the original config. The isolated speed environment is experimental; no full-example result or new training authorization follows from the small kernel test.

The Stage1 learner is now implemented and undergoing independent tests and GPU verification. [dataset.py](dataset.py) reads the original Phase1 export and builds full, causal demonstrations with grouped splits. [encoding.py](encoding.py) supplies the full manuals and saved images without truncating targets. [model.py](model.py) adds the eight-entry numerical output and separate return signal while adapting the language path for the action marker. [train.py](train.py) owns inspection, smoke checks, bounded training, validation and complete checkpoints. [__main__.py](__main__.py) exposes `python -m src.pretraining`.

Settings are in [pretraining-phase1.json](../../config/pretraining-phase1.json); use [start-pretraining.ps1](../../scripts/start-pretraining.ps1) with the local environment under ignored `data/pretraining/env`. This first run uses only the999 successful Phase1 examples, at most five epochs. It never contacts Isaac. Original collection data and model weights stay unchanged. [Current evidence/status](../../milestones/pretraining-stage1/info.md).

Phase2 now uses independently accepted astra_goal worker/batch/records/policy, checked scene setup and separate phase2 serializer/export modules. NativeAstra chooses/explains actions; persistent instructor independently judges everyattempt; Python enforces and records only. Fixed100attempt/10,000command scope and protected completedPhase1 remain separate. [Current READY/runtime evidence](../../milestones/phase2-collection/start-2026-11-08/info.md). Actual task success and Qwen learning are not established by software tests.

Phase 1 collection is complete: 1,000 finalized records (999 successful), all 1,700 movement dispatches consumed and zero remaining allowance. See [completion checks](../../milestones/phase-1-pilot/completion/info.md) for audit/export/review status. The fixed pilot must not prepare another example; Phase 2 and training remain separate.

[collection/](collection/info.md) implements the persistent Python worker plus compatible CLI for frozen requests, actual raw observations/tool calls, judgments and selected-attempt targets. In Phase 1, Python executes each frozen request's exact movements and separate controls, preserving simultaneous groups as one dispatch. The same persistent native Astra instructor personally inspects actual evidence and judges every example before finalization. Fresh native Astra controllers select actions only in separately authorized Phase 2 collection. Python starts/reuses Isaac but never calls a model API, launches Codex or decides success; no Qwen training.

The new Stage1 code remains separate from collection. Stage2 explanation training and the later direct-weight-edit experiment remain future work; code checks do not establish actual learning or robot performance.

[attention.py](attention.py) registers the same causal attention calculation with explicit shared-head expansion so the proven efficient CUDA kernel can run on this Windows GPU. It preserves the full input and does not change third-party packages. The first full-trace smoke failure and required new GPU proof are recorded in the current milestone.

Collection requirements and exact commands belong to [dataset-building.md](../../docs/pretraining/dataset-building.md). Initial model-learning design belongs to [training.md](../../docs/pretraining/training.md). Robot tool functions live in src/tools; deterministic conversion lives EXACTLY in src/data-parser.


## Validate a saved large-movement checkpoint

validate_snapshot.py evaluates the114validation examples using an explicitly pinned saved checkpoint. It loads only model weights, checks every selected input, uses the shared exclusive training lock and existing validation metrics, and verifies weights/files are unchanged afterward. It does not resume learning or load optimizer, random-state or pending-gradient payloads. The older evaluate.py remains unchanged for its original dataset. The current snapshot validation plan and evidence are under milestones/pretraining-large-fresh/validation-now-20261113.


## Stage2 recorded explanation and action learning

The four stage2_*.py modules prepare audited positive whole-task records as explicitly bounded turn windows, label teacher explanation words separately from supplied context, keep the original robot backbone/head and add text supervision, and run separate source-pinned training/checkpoints/validation. Configuration is pretraining-phase2.json. The current pilot is3whole demonstrations/49windows,37train12validation, exact85-update parent weights/new optimizer,3epochs/max15updates. The plan/evidence is milestones/pretraining-stage2. Existing Stage1sources and checkpoints remain unchanged. GPU proof and actual learning are separate from passing CPUtests.


## Phase2 reasoning and movement runner — November17

The new reasoning_dataset.py, reasoning_encoding.py, reasoning_model.py and reasoning_train.py use reasoning_format.py to train recorded group reasoning and numerical actions together, with no extra final answer. Historical Stage2 modules/caches remain separate. The new runner prepares/checks selected exports and supports new training plus exact own-state resume; no learner is started by this implementation. [Usage](../../docs/pretraining/reasoning-runners.md), [current verification](../../milestones/phase2-reasoning-runners-20261117/info.md).
