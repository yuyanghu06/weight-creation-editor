# Initial pretraining documents

The files are organized under [Phase 1](../../data/pretraining/phase1), [Phase 2](../../data/pretraining/phase2), and [Phase 2 v2](../../data/pretraining/phase2-v2).

- **Phase 1** contains the [raw recordings](../../data/pretraining/phase1/phase_1_raw), movement exports, prepared and encoded inputs, checkpoints, training logs, evaluations, selections, and recovery records.
- **Phase 2** contains the [original raw recordings](../../data/pretraining/phase2/phase_2_raw), prepared and encoded inputs, and its checkpoints and logs.
- **Phase 2 v2** contains the new grouped dataset and its publication package. Its runs folder has no saved training run yet.

The recordings, prepared data, checkpoints, and run logs live in their phase folders. The original directory paths use Windows folder links and the old loose log files use file links. The common Qwen download, Python environments, and speed tools live under Phase 1 and are linked from both Phase 2 folders. The mixed runs directory holds the common training lock, current-run pointer, and links to the archived runs. A run's configuration sets its future output location.

Use the [archive launcher](../../scripts/with-pretraining-archive-paths.py) for older Python commands that compare stored paths verbatim, including archived training and checkpoint verification and the original dataset builders. Place it between the Python executable and the existing command, keeping the same `-m MODULE` or script path and arguments. It verifies the links in `data/pretraining/path-relocations.json` and uses the recorded paths only for that command. Ordinary Python resolves the physical locations.

The Phase 1 exports hold the eight values for each recorded action. The prepared data pairs those answers with the instruction, observations, and action order. Encoded files store the data in arrays Qwen can read, and the runs folders contain model checkpoints and results.

Phase2 software is independently ACCEPTED for the explicit100-attempt start, with166unique checks and all1,000 Phase1 records/55,758files preserved. Root pinned the native-selected100goal plan and checked Python transition; the SAME instructor receives READY for oneworker/ordinarytaskcollection. Actual setup/grasp outcomes are still to be judged. [Current stage/evidence](../../milestones/phase2-collection/start-2026-11-08/info.md). No Qwen training.

Phase 1 collection is complete: 1,000 finalized records (999 successful), all 1,700 movement dispatches consumed and zero remaining allowance. See [completion checks](../../milestones/phase-1-pilot/completion/info.md) for audit/export/review status. The fixed pilot must not prepare another example; Phase 2 and training remain separate.

Phase 2 tasks and allocation are user-selected: lift-and-hold, push-to-target, bucket placement/sorting and block stacking, with 25 recorded attempts each, 100 total. Success is the whole assigned task; positions and sorted/stacked counts vary. Approved limits are one attempt, 100 motor commands/10 minutes maximum, sorting 1–3 objects and stacking 2–3 blocks, with at most 10,000 aggregate motor commands. The [canonical task set](dataset-building.md#phase-2-complex-task-demonstrations-and-roles) still needs checked scene/runtime support. Use [build-phase-2-dataset](../../.agents/skills/build-phase-2-dataset/SKILL.md) for a later agent's preparation/start handoff; this skill-writing task does not start collection.

Phase 2 now has separately requested [movement](../../.codex/agents/phase2_movement.toml) and [instructor](../../.codex/agents/phase2_instructor.toml) definitions for whole multi-turn tasks, with an explanation saved before each actual tool call. The [canonical Phase 2 section](dataset-building.md#phase-2-complex-task-demonstrations-and-roles) distinguishes those instructions from the still-needed goal-driven collection, strict explanation-order checks and training-sequence serialization. Definitions do not start collection or training.

Two canonical plans separate collection from model learning:

- [dataset-building.md](dataset-building.md): Python pinned Phase1 execution with Astra judgment, Astra-controlled Phase2, exact raw records, phase-specific roles, selected attempts, deterministic parser, dataset counts/coverage/pilots/grouped splits and takeover readiness.
- [training.md](training.md): both initial Qwen learning stages, text/action heads, trained switching, objectives/parameters, proposed epoch passes, checkpoints/evaluation and research limits.

Phase 1 now has an authorized 1,000-example pilot: 600 single movements, 200 one-joint-per-step sequences and 200 sequences including simultaneous movement, at most five movement steps. The existing 19 examples count toward it. Final target exports contain raw numerical vectors only; matching inputs and audit records stay separate. [Pilot scope](../../milestones/phase-1-pilot/info.md).

The [project skill](../../.agents/skills/start-dataset-loop/SKILL.md) starts future authorized collection using the dataset handoff. It links training context without making a running Qwen/head/training parameters prerequisites. [Old pretraining-plan.md](../pretraining-plan.md) is navigation/legacy-anchor compatibility only. The later direct-weight-edit experiment remains in [project_outline.md](../project_outline.md).

Phase1 now executes exact frozen movements in Python, while the SAME persistent Astra instructor independently inspects/judges EVERY example. Phase2 selection remains Astra-controlled. This change does not authorize Phase2 collection or training. [Transition](../../milestones/phase1-python-executor/info.md).


## Phase2 reasoning and movement — November17

[reasoning-runners.md](reasoning-runners.md) documents the new explicit reasoning training/resume entrypoint and matching proposal-only live session. It preserves recorded groups, movement vectors, actual feedback and return choices, with no separate final written answer. Actual training has not been launched by this software update. [Current verification](../../milestones/phase2-reasoning-runners-20261117/info.md).
