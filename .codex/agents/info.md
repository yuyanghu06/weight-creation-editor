# Astra role for the small-controller study

The December 2 study uses [Sol to drive the simulated arm](sol_so101_demonstrator.toml)
and [a different Sol agent to write and edit weights](sol_so101_weight_creator.toml).
Select `gpt-6.2-sol` when starting each agent and have it read its role before work.
The [current study](../../milestones/sol-demonstration-pretraining-20261202/info.md)
explains how the recordings feed the exact published architecture.

[astra_controller_creator.toml](astra_controller_creator.toml) defines the
project-local GPT-6.2 Astra role for creating and editing the weights of a
standalone SO-101 controller. The [startup skill](../../.agents/skills/start-astra-controller-experiment/SKILL.md)
describes the handoff and startup checks. The role starts Isaac, waits for
the worker, and starts the controller runner. Its startup receipt is part of
the study handoff before a trial request.

The role descriptions below record earlier Qwen and collection work.

Weight-editor prompt guidance (2026-11-17): [astra_weight_editor.toml](astra_weight_editor.toml) now requires edits to nudge the assigned goal while preserving general language understanding, instruction following and other movement goals. Current-goal success does not justify losing those abilities. Existing edit scope and numerical allowances stay unchanged. This changes saved prompt instructions; actual model ability retention was not tested. [Review record](../../milestones/astra-goal-preserving-prompt-20261117/info.md).

New grouped Brev teachers and judges use the GPT-6.2 Sol model pinned in the dedicated Phase 2 role files. Earlier recordings retain their original model identity. The earlier GPT-6.1 Sol switch remains documented in the [model change record](../../milestones/phase2-grouped-brev-20261116/sol-model-change-20261117.json).

# Project-local Astra agents

For Run 2, the GPT-6.2 Astra editor works through five original benchmark results, selects two language layers and then corrects the tasks in order. One Qwen process keeps the cumulative weights for the full batch. The role uses the Run 2 tool and time limits and accepts valid native motor positions. [Run 2 plan](../../docs/astra-trials/run-2/so-101-four-object-bin-plan.md)

November 18 runner update: fresh reasoning-enabled weight-edit goals default to `robot-reasoning-v1`. The shared model generates reasoning, requests numerical actions, continues numerically on false return, and resumes reasoning on true return. Actual feedback/fresh observations and full earlier history are retained; natural stop produces no extra final written answer. Role/startup guidance and source pins identify this format. Explicit legacy/reasoning-off/historical recovery keep their original path. The editor remains `gpt-6.2-astra`. [Current integration and evidence](../../milestones/astra-reasoning-runner-integration-20261118/info.md).

Latest inference limits: rolecb91f647 distinguishes49152-token Phase2 training windows from131072 total inference tokens/up to20480 new tokens. Runtime88141 and exact earlier source archives passed8 focused CPU checks/finalACCEPT. This does not claim long-context VRAM fit. [Limits/evidence](../../milestones/astra-context-cap-128k-20261116/info.md). Skill036c ownership remains unchanged.

Current weight editor, 2026-11-16: astra_weight_editor operational instructions now match [start-astra-experiment](../../.agents/skills/start-astra-experiment/SKILL.md). Root starts Isaac; every goal gets a fresh native Astra and separate attached runner. Runner owns Qwen loading/reloads and300/50 per-goal accounting. Role95fb and skill036c passed independent review; architecture remains literally first. Old operational descriptions below are historical. [Final scope/evidence](../../milestones/astra-experiment-start-skill-20261116/acceptance.json).

## Weight editor (2026-11-16)

[astra_weight_editor.toml](astra_weight_editor.toml) is the project-scoped native Astra editor, separate from collection roles. Its developer prompt begins with concrete verified fine-tuned Qwen vision/text/adapter/marker/movement-head architecture and connection/output mapping. Learned numerical weight arrays are read through tools rather than embedded in the prompt. The model is gpt-6.2-astra; reasoning effort is inherited. The standalone role needs no global or project registration/settings change.

On an authorized future run, the editor directs one project Python startup; Python starts/validates the selected simulator state before loading Qwen. Both text/head observation are default requirements. Head weights remain uneditable; existing language-column edit bounds and the actual per-run specification govern. The combined startup still needs implementation. This file does not launch or update an existing actor. [Scope, evidence and usage](../../milestones/astra-weight-editor-agent-20261116/info.md).

## Earlier collection-role guidance

The current native instructor may run only ten new trials at up to 20 minutes each. Each attempt keeps the 100-command limit; the batch allows 1,000 new commands. The same instructor and fresh teachers receive the complete updated instructions so they use the saved 1,200-second deadline. The other 13 original starts remain held. [Current scope](../../milestones/phase2-collection/twenty-minute-ten-trials/info.md).

Current Phase2 resume,2026-11-08: the user explicitly removed the broad startup process scan requirement and resumed100 demonstrations, not Qwen training. The instructor role keeps all direct checks and saved first-task bindings. The earlier instructor conversation was unavailable; one honestly identified native replacement is used. [Current work](../../milestones/phase2-collection/startup-scan-removal/info.md).

User hold is explicit: Phase2 remains blocked until resume and permitted process reads. Keep the SAME instructor conversation; no teacher has launched. Updated instructor instructions forbid repeating the completed old51100 stop and require a fresh root handoff. [Blocked state](../../milestones/phase2-collection/start-2026-11-08/blocked-handoff.md).

The instructor now describes the exact first-lift continuation and original request/controller binding. It requires final independent acceptance and root's explicit file/hash handoff; a role-file edit alone never updates the running conversation. Later tasks retain the normal fresh native teacher process. Current real setup remains held pending final tests/review.

CurrentPhase2 startup uses the dedicated phase2_instructor/phase2_movement roles below, full instructions loaded through the documented nativeAstra fallback. Software ACCEPT/166checks and exact100-goal selection are recorded; SAME persistent instructor waits rootREADY after the checked old-Python transition. Oneprojectworker/sameAPI/oneIsaacworker, fresh movementchild perWHOLEtask, independentinstructor everyattempt judgment and strictpreaction/return/closure guards. [Current evidence](../../milestones/phase2-collection/start-2026-11-08/info.md). EarlierPhase1roles/counts below are historical and retain zero allowance.

[dataset_evaluator.toml](dataset_evaluator.toml) defines the persistent instructor and independent judge. New Astra instructor sessions use `gpt-6.2-astra`. It loads original manuals once and manages one project Python worker. For Phase1, Python executes exact frozen movements and Astra independently views actual original/subsequent images and raw evidence, judging EVERY example. No fresh Phase1 Astra controller, invented conversation/report/binding or synthetic inference time.

[astra_dataset_builder.toml](astra_dataset_builder.toml) remains the fresh native gpt-6.2-astra controller for a separately authorized Phase2 demonstration. It views originals before action, selects worker tools/explanations and stays for that sequence/feedback. It cannot judge or spawn descendants. Both native Astra roles inherit reasoning; Phase1 Python never calls a model API or launches Codex.

The existing1,000-total Phase1 pilot remains600single/200sequential/200coordinated,max5steps,1700totaldispatches including19originals/25dispatches. At the checked process transition339records/338positive and347dispatches were consumed;661examples/1353commands remained, nextsingle319. Actual runtime counts override those historical boundary figures. User explicitly authorized code/tests/integration and remaining collection, with no budget expansion/extra real tests/replacements/reset/uncertain replay. Phase2 collection/training/install/publication/externalIsaac edits remain outside this authorization.

Python owns Isaac startup/reuse, measured-state/tool validation, original observations/raw calls/replies, parser-only labels, accounting/receipts/journals and phase times. It follows each pinned Phase1 step; groups remain one shared-duration dispatch and controls separate. It never decides success. Astra opens judging timing before inspecting/deciding, submits its actual judgment and asks Python to finalize/check before another example. Program_execution and Astra judging times are separate. Final target export has raw eight-number arrays only; matching inputs/audit links remain separate.

The [canonical handoff](../../docs/pretraining/dataset-building.md), [startup skill](../../.agents/skills/start-dataset-loop/SKILL.md) and [source guide](../../src/pretraining/collection/info.md) own usage. At this change keep the SAME instructor; root explicitly supplies complete updated role/skill and receives acknowledgment after independent ACCEPT. Editing a TOML alone does not update a conversation. For new Astra editors, instructors or controllers, use the named selector when it advertises `gpt-6.2-astra` and loads the current role. If the host still pins the selector to an older version, use `agent_type=default,model=gpt-6.2-astra,fork_turns=none` with the complete role instructions. An existing conversation retains the model it started with. A task_name does not select a role. No global registration/settings change.

Preserve all old records and consumed allowance. The user deleted prior temporary Phase2 workflow examples; exclude them without restoring their old budget. The separate weight editor is now defined above as astra_weight_editor; its configuration grants no collection or experiment run. [Transition scope/evidence](../../milestones/phase1-python-executor/info.md).

## Dedicated Phase 2 definitions

[phase2_movement.toml](phase2_movement.toml) defines one Sol movement teacher for a whole multi-turn task. It views the actual input, saves a short explanation BEFORE every movement/group and separate stop control, waits for the explanation save, calls the tool and uses the actual result for its next decision. Keep the same child across the task's turns; a fresh child belongs to the next task. It cannot judge itself or derive vectors.

[phase2_instructor.toml](phase2_instructor.toml) defines the persistent Sol task author and independent judge. It freezes the goal, success criteria and concrete allowance, explicitly requires the pre-action explanations, reviews original images/state/calls/replies and explanation order, and saves honest judgments before selected-attempt finalization. Both definitions inherit reasoning and use one project Python worker in a future authorized Phase 2 run. They do not replace, relaunch or compete with the existing Phase 1 instructor. Use the Sol model pinned in each role file for new dedicated Phase 2 agents.

User explicitly requested the100-attempt Phase2 start after Phase1 completed. The new accepted astra_goal runtime supports teacher-selected moves, original600-second/100-command clocks/caps, fresh saved explanations, exact returned feedback, confirmed closure and aligned separate text/vector/input exports. RootREADY and pinned newhandoff/config still gate actual collection; roledefinitions alone grant none and Phase1 budget never transfers. Missing/uncertain evidence stays blocked, no invented text or automatic success. Qwen learner/token IDs/training remain unimplemented. See [canonical loop](../../docs/pretraining/dataset-building.md#phase-2-complex-task-demonstrations-and-roles).

Each standalone TOML supplies its own name, description, model and complete developer instructions. Use an available named selector or the documented full-instructions fallback after a future checked handoff. A task name is not proof that Codex loaded a file, and writing these definitions does not change an already running conversation. No global configuration or registration is changed.

## Grouped Brev collection (2026-11-16)

The same phase2_movement nativeAstra role now has an explicit latest-user override fornewgrouped-v1 IDs: one explanation per sequential group, individual actions after freshfeedback, predispatchreturnlabels andSSHCLI toitsdedicatedremotecollector. Historicalper-tool rules remain foroldIDs. Rootassigns exact200fixedpaths across3lanes;noQwenmodelduringcollection. Olddefinition archivedinmilestones/phase2-grouped-brev-20261116. [Scope](../../milestones/phase2-grouped-brev-20261116/info.md).
