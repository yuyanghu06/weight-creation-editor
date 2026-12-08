# Weight Creation Editor

## Purpose

Explore whether Astra can create and directly edit the weights of a small neural network that controls an SO-101 arm in the same five simulated SO-101 Bench cases used in the earlier Qwen study.

The user describes the desired behavior, then Astra writes the actual controller weights. The runner loads the exact candidate and holds its weights fixed through the trial. Isaac records the observations and official result. Astra reviews the full trial, including its final outcome, then directly edits the weight values to improve performance. Compare an edit with its predecessor on the same benchmark case and instruction.

Reference: [Weight-space programming for tractor guidance controller](https://arxiv.org/abs/2611.21958). Read its methods before planning work that depends on them. Its network size, weight bounds, evaluation counts and other study choices are references, not approved settings for this project. Applying its method to camera-based arm manipulation remains an experiment, not an established result.

## Current authorization

On 2026-12-02 the user authorized a new Scene 11 study and switched future
weight creation and editing to GPT-6.2 Sol. One Sol agent reads the movement
manual and drives Isaac through the direct local connection. A different Sol
agent uses the confirmed demonstration to write fresh weights, then the
trainer fits a copy of those weights to the recorded actions. Run the fitted
copy autonomously, then continue direct edits and matched trials. The sole
architecture for this study is the published 249-step controller's architecture:
hidden width 128, five blocks, eight heads of width 16, feed-forward width 256,
and two feed-forward hidden layers per block. The user approved up to 20 fresh
weight creations for this round. Fitting, direct edits, and retests of a
created controller do not use another creation. See the
[current milestone](milestones/sol-demonstration-pretraining-20261202/info.md).

Grow the successful checkpoint into one policy for all four objects. After a
movement is reproduced, collect the next movement and add it by directly
editing the last successful checkpoint. Verify the earlier placements and
the new one in the same autonomous trial starting from the saved scene reset.
In live demonstrations, each move returns at arrival or after the step window
Sol chose so it can inspect an obstruction and choose a clear recovery move.
The user also approved autonomous recovery after a confirmed stall. A target
counts as reached when all six joints are within 0.01 radians. When two fresh
native step replies report at most 0.00003 radians of change per joint and
the target is still outside arrival tolerance, Sol's controller may receive
the latest frames and choose its next target. The user approved this stall
tolerance on December 2 to account for measured simulator jitter. Record
every such transition with the benchmark result.

### Earlier Astra-only study

The user authorized starting the small-controller experiments on 2026-11-28. The Orchestrator assigns the native Astra subagent the specific benchmark task and study paths. Begin with the two-head candidate and use the agreed architecture and arrival tolerance. The copied setup and production inputs were verified before live experiment startup.

## Agreed direction

- Keep Qwen 800M's tokenizer, text embedding table and vision encoder with its image preprocessing. The runner supplies separate 1,024-number text and image tokens plus measured joint angles in radians. The small controller combines these inputs and chooses movements. Keep simulator object/bin poses out of its inputs.
- Give the robot manual to Astra as a design reference. The controller receives the task instruction and the trial observations.
- Astra specifies each candidate's hidden width and writes the input conversion inside the controller. Compare hidden width, layer count and attention block size. Prepare and verify the runner before choosing the first hidden width and layer count.
- Use the eight-entry robot command below and test on the same five saved SO-101 scenes when execution is authorized.

For the first head-count comparison, the user chose two layers, hidden width 128, and the head sequence 2, 4, then 8. The matched comparison design uses 64, 32 and 16 numbers per head, respectively. Each block uses one feed-forward hidden layer, with two learned steps from 128 to 256 and back to 128. Astra authors the exact initial weight values from the assigned task. Task history, additional editable scope and experiment budgets remain open.

Astra starts the Isaac worker and controller runner using the startup skill and checks both ready records before any trial. In the initial trial, Astra provides the instruction once and lets the controller run. The runner records the overhead scene and wrist camera views for review with the final state and official score. The runner must separately identify any stop or skip-turn intervention issued by Astra so that a comparison distinguishes the controller's own decisions.

Use the [small-controller startup skill](.agents/skills/start-astra-controller-experiment/SKILL.md) and [Astra controller creator](.codex/agents/astra_controller_creator.toml) for this study. The copied Run 2 skill and role describe the earlier Qwen experiment.

## Robot command interface

Keep this eight-entry order:

```text
[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
 wrist_roll, gripper, stop_turn, stop_movement]
```

The first six entries are absolute joint angles in radians. The runner checks them against the measured native joint bounds and forwards the targets to Isaac. Isaac moves each joint at half its configured maximum speed. Once the arm reaches the targets, the runner captures fresh images and measured angles and supplies the instruction to start the next controller turn. A grasp alone does not count as target arrival. The user approved an arrival tolerance of 0.01 radians for all six joints. A blocked target continues to use the established benchmark and explicit stop behavior.

The final two entries are separate model outputs. stop_turn skips the movement and requests a fresh observation. stop_movement ends the trial and requests official scoring. These preserve the copied runner's behavior and keep the robot command at eight entries.

Keep the agreed joint order, units, target meaning and speed. Preserve the benchmark's timing and scoring and document any approved protocol change.

## Five benchmark cases

Use saved scene IDs 11, 12, 57, 59 and 102. Each scene asks the arm to place four objects into a bin. These are five scene arrangements of the bin task, not five unrelated scoring metrics.

Keep architecture comparisons matched in their inputs, scenes, robot interface and scoring; record any differences. Use official bin results to report task success. Distance, approach, grasp or movement measurements can explain partial progress but do not replace the official result. Results on these five cases alone do not establish performance on unseen arrangements or physical hardware.

If the experiment is meant to test complete task control, disclose which component chooses approach, grasp, lift, carry and release. Do not silently supply those decisions through a scripted planner and attribute them to the network.

## Existing code and required changes

The current runnable entry point is the copied Qwen runner:

```text
python -m src.astra_loop.runner
```

The command has a separate serve-controller mode for the small-controller study. See the [runner guide](src/astra_loop/info.md#astra-written-controller-mode) for setup and requests. The legacy serve mode keeps the earlier Qwen experiment path.

- `src/astra_loop/`: current model loading, trial execution, simulator connection, weight tools, records and recovery.
- `src/pretraining/`: shared Qwen model, token/image processing and training-format helpers.
- `docs/astra-trials/run-2/config/scenes/`: the five saved scenes.
- `docs/astra-trials/run-2/vendor/`: pinned benchmark and IsaacLab source/assets, with their existing licenses.
- `docs/astra-trials/run-2/scripts/`: copied earlier-study launchers.
- `docs/manual/`: original robot manuals.
- `environments/`: preserved Isaac and Qwen Python installation snapshots.

Reuse scene/reset behavior, absolute-target validation, native simulator stepping, official scoring and durable evidence where applicable. The copied Qwen path adds relative moves to measured angles. The new controller path accepts absolute targets directly. Adapt model-specific checkpoint/restart handling, completion labels and weight tools for the chosen controller.

The current movement head receives features after Qwen has processed the combined text/image input. Replacing only that head keeps Qwen doing that interpretation. A new small network that combines token and image features needs its own inference path. Clearly distinguish the size of the new controller from the size of the whole system, including retained encoders, and state exactly which weights Astra creates or edits.

Optional copied training/collection/history utilities retain additional original dependencies; this is not a complete standalone training/data-collection project. See [README.md](README.md) and the [assessment](milestones/so101-setup-copy-20261120/assessment.md).

## Limits and approval

Never invent, assume, add or tighten arbitrary limits on weights, layers, attention dimensions, actions, movement size, model count, test count, runtime or resources. Obtain the user's choice where a limit is needed. Explain actual software, hardware or physical constraints and their source separately from chosen study limits.

The old Qwen 0.02% edit allowance, selected-language-layer rules, call/time limits and other Run 1/Run 2 settings belong to their recorded studies. Copying them does not approve them for this new network. Do not silently carry those restrictions over or choose new bounds from examples in the paper.

Preserve any limits explicitly approved for this project until the user changes them. Keep unresolved choices visible in notes rather than turning them into defaults.

## Copy provenance and runtime setup

Original project: `C:/Users/Yuyang Hu/Documents/qwen-800m-robot`.

`copy-manifest.json` records the initial 177 copied source/support files. `setup-copy-manifest.json` records the additional 150,596 setup/support files. All 150,773 copied files were independently verified against original sizes and SHA256 hashes. The manifests describe original bytes; record later intentional edits without rewriting that provenance.

`environments/isaac-run2` is the repaired C:/ar2 installation snapshot used in the latest trials. `environments/qwen-inference` is the physical phase1/env snapshot. Two external Isaac extension dependencies were copied as ordinary local trees, with source provenance in the setup manifest.

These snapshots have not been activated or verified as working relocations. They retain original absolute paths, editable-package references and external base Python dependencies. The earlier Isaac setup used a short C:/ar2 path after Windows path/DLL issues. Future runtime preparation must account for that actual history; do not claim the deep Documents copy runs independently.

Copied configs/launchers/skills may still point to original checkpoint, output, session and weight-store locations. Prepare intended paths before future execution so a new study does not write into old runs. Do not alter original project files, installations or saved experiment records as a side effect of work in this clone.

## Shared workflow and documentation

Follow the shared coding-team workflow under Shared coding agent team in [the personal Codex instructions](<C:/Users/Yuyang Hu/.codex/AGENTS.md>): plan, implement, test, evaluate, fix/retest and integrate. Use the shared roles and existing registrations; do not create a second coordinator or duplicate role files here. Specialists must not spawn further agents. Assign exclusive ownership and preserve other people's edits.

The AGENT_WORKFLOW.md and ~/.codex/agents/ locations referenced by those personal instructions were not found during the copy. Do not invent their contents or change global registrations to compensate. Follow the available shared instructions and report any actual limitation.

The Orchestrator spawns the Astra controller subagent with a specific task. Give Astra the goal, approved settings, benchmark cases and study paths. The Orchestrator monitors the handoff and serializes project journal writes. After each meaningful pass, inspect the actual evidence, update `milestones/milestone.md` and `milestones/to-do.md`, append an immutable America/New_York timestamped history entry under `milestones/history/` using `docs/templates/history-entry.md`, and refresh the affected milestone's `info.md`. Preserve unrelated unfinished work and mark superseded items with the reason.

Keep dated project notes and user decisions in `notes.md`. Keep plain-English folder guides for human-authored source; do not modify third-party/generated package trees merely to add guides. Do not overwrite old evidence or imply untested behavior works.

Communicate in plain English. Explain what reads or changes, who does it, what has been verified and what remains open. Keep changes focused on the user's request.
