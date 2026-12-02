# Astra Run 2 plan for SO-101 Bench

Run 2 study inputs and launch instructions live here. New runner records and restart files can live under `data/astra_runs/`. See the [launch and restart guide](scripts/info.md).

## Goal

Run five four-object bin experiments with the new Phase 2 v2 Qwen model. First see what the trained model can do on its own. Then have Astra edit Qwen’s weights using the results from real simulator attempts. Compare the original and edited model on the same five starts. The goal is one saved model that bins more objects while preserving the abilities the earlier attempts demonstrated.

Run 1 showed why this comparison matters. Different saved versions completed their assigned movement goals, but the final model stopped early and failed to demonstrate any of the five goals in the later three-model comparison. Run 2 uses full tasks and retests a single final version across the whole set. [Run 1 results](../20261116-large-goals/final-report.md) | [Three-model comparison](../../validation/2026-11-17-model-comparison-validation/final-report.md)

## Starting model

Use the selected Phase 2 v2 checkpoint from the separate retraining job that started from the best saved Phase 1 checkpoint, epoch 5 at update 495. The remade Phase 2 release contains 200 attempts. The 109 eligible positive demonstrations in the release are marked separately from failed, uncertain, or otherwise ineligible attempts. The separate training job uses its recorded split and selection. Take the exact dataset and checkpoint identities from its final delivery rather than inferring them from the collection count. [Grouped dataset](../../../data/pretraining/phase2-v2/phase2-grouped-v1/README.md) | [Training format](../../pretraining/reasoning-runners.md)

The separate training record was still in progress when this plan was written on November 18. Confirm its delivered checkpoint in `data/pretraining/phase2-v2/runs/` and record the selected checkpoint ID and its file manifest hash before the first baseline. Save that unedited checkpoint reference for every comparison. [Separate training record](<C:/Users/Yuyang Hu/Documents/qwen-800m-robot-uncleaned/milestones/phase2-v2-isolated-training-20261117/info.md>)

## Selected public trials

| Experiment | Public trial ID | Object split | Scene appearance | Objects |
| --- | ---: | --- | --- | --- |
| 1 | 11 | Seen by the benchmark | Canonical | Green shoes, orange walkie talkie, yellow screwdriver, hose splitter |
| 2 | 12 | Seen by the benchmark | Varied | White air pump, grey camera, Altoids container, white die |
| 3 | 57 | New objects in familiar categories | Canonical | Red LEGO, black camera, blue sponge, grey remote |
| 4 | 59 | New objects in familiar categories | Varied | Grey scissors, yellow flash drive, brown paintbrush, black trimmer |
| 5 | 102 | New object categories | Varied | Toy dinosaur, playing cards, blue controller, razor |

These trials cover all three benchmark object splits and both appearance profiles. The split labels refer to the benchmark’s training collection. Fix the list before seeing Qwen’s scores. Use the public instruction, object layout, robot start, and scoring from the pinned version. The task is to place all four objects in the same plastic bin.

[Public trials](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/tasks/val_set.jsonl) | [Fixed scene layouts](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/tasks/layouts/val_set_layouts.jsonl) | [Evaluation and scoring](https://github.com/5hadytru/so101_bench/blob/470e09e2b66658049e1248378f20ce39bd134ad6/README.md#evaluate-a-policy-on-the-validation-set)

## What the runner needs

1. **Load the selected model.** Run 2 has a loader for the delivered reasoning checkpoint, its processor and movement head. At startup, verify the actual checkpoint files and bind the shared edit allowance to the unedited model before any changes. Check that a saved edit can be restored into that same model. [Shared checkpoint loader](../../../src/astra_loop/model/checkpoint.py)
2. **Connect the public benchmark.** Verify that the evaluator restores each official layout and sends the expected camera views and measured joint state. Qwen produces relative joint changes, while the evaluator expects joint positions. Confirm joint order, signs, units, gripper handling, and how a relative move is converted using the current measured pose. Check the reset, score, timing and episode end behavior. Keep any evaluator-only scene information in the scoring records. Record any evaluator default that changes a command or ends a run, and use the same settings on both sides of each comparison.
3. **Match how Qwen was trained.** Use reasoning on, the training-matched system message, and the new `robot-reasoning-v1` format. Qwen reasons, emits an action marker, and acts. The movement head’s return choice tells it to continue moving or reason again. Give it the actual result and fresh observations after a decision while keeping earlier task history. A movement stop ends the rollout without extra final text. Confirm that relevant observations reach Qwen and keep simulator diagnostics in the experiment logs. Run 1 found that debug output entered Qwen’s movement feedback and inflated its input. [Reasoning and movement format](../../pretraining/reasoning-runners.md) | [Run 1 input finding](../../observations/2026-11-17/08-17-13-runner-debug-text-inflated-qwen-history.md)

## Run order and model versions

1. **Original baseline.** Keep one Qwen runner and model loaded for the entire batch. Run the unedited Phase 2 v2 checkpoint on trials 11, 12, 57, 59 and 102 in that order. Give every attempt a fresh scene reset and fresh Qwen history. Save the score, observations, reasoning, actions, failures and how the attempt ended.
2. **Investigate, then edit.** Astra compares language-layer activity across all five original runs and seals up to six evidence-backed layers for the pass-9 batch. It starts with the strongest two or three. GPT-6.2 Astra works through the five tasks one at a time in the same order. The orchestrator owns the simulator, starts, settings and software fixes. Qwen controls the robot. Astra inspects what happened and chooses weight edits. Each task has its own records and counters. [Astra editor role](../../../.codex/agents/astra_weight_editor.toml)
3. **Incoming comparison.** For each experiment, run its incoming weights on the assigned scene before trying changes. Experiment 1 can use its original baseline. Each later experiment starts with the previous experiment’s selected weights still loaded. Record the incoming score alongside the original score so we can see whether earlier edits already helped or hurt that scene.
4. **Edit and retest.** For each candidate, Astra identifies the specific failure, cites the trial and model signals that support the proposed weight change, and says what the next test should improve. If the evidence is too weak to choose an edit, investigate further before changing weights. Qwen retries from the same reset with the candidate weights and the same evaluator settings. Treat an interrupted command, bad observation, or simulator fault as a software issue for the orchestrator. Preserve the attempt and its known results.
5. **Select what carries forward.** Keep a candidate when it improves the assigned task and preserves the behavior already demonstrated on earlier trials. Rerun the earlier trials needed to make that comparison. Keep the incoming version eligible if a candidate worsens earlier behavior, makes no measured improvement, or the task already succeeds. Save the selected cumulative weights and leave those weights loaded for the next task.
6. **Final comparison.** Freeze the final selected cumulative model and test it across the five fixed starts with the remaining test calls in the last experiment. Show the original and final results side by side. Record gains, losses and any comparisons that could not be run within the allowance.

Each task gets 300 submitted Python executions and 50 model tests. Its original baseline consumes one test. During editing, incoming tests, candidate tests and retests of earlier scenes count against the current task. Charge the shared layer investigation to the first task. Each test has a one-hour wall-clock timeout. A running GPU operation may take longer to return. Allow any finite target within the robot's actual joint bounds. The simulator governs motor speeds and uses the official 75-second simulated episode. Qwen's moves have no added size or count cap.

If Astra finds evidence that another layer is worth editing, pause the batch and tell the user. Give the proposed layer, supporting evidence, expected benefit, and current allowance use. Ask for approval of the wider scope and, only if needed, a specific increase to the 0.02% weight cap. Save the current weights and evidence while waiting. The existing runner enforces the sealed pair and cap until an approved change is implemented.

The user approved a shared **0.02% allowance across Run 2**, counting individual native-precision weights currently different from the original unedited checkpoint. Restoring an original value frees its position. Compute the maximum as the actual unique model parameter count divided by 5,000, rounded down; count tied aliases once and include fixed components in that denominator. Each experiment keeps the same original reference rather than resetting the allowance to its incoming edited model.

Run **five unedited diagnostic experiments first** on the fixed trials. For the pass-9 batch, the user approved **at most six layers**. Astra compares activity around successful and failed actions, ranks the evidence and seals its selection before editing. Start with the strongest two or three and use additional sealed layers if the evidence warrants it. Report weak or inconclusive evidence honestly. The runner rejects edits before selection and outside the sealed layers.

Within the selected pair, ordinary attention, feed-forward and internal-normalization weights are eligible at their native BF16/float32 precision. Internal language adapters/LoRA, vision, movement head, embeddings/text output, action-token adapter and outer final normalization remain fixed. FFN output weights (`mlp.down_proj`) are a suggested first investigation target, not another hard matrix restriction. The earlier broader, adapter-editable, uncapped Run 1 scope is historical. [Approved allowance](preparation/approved-edit-policy.json), [research](research/sparse-weight-edit-limit-research.md), [Astra editor role](../../../.codex/agents/astra_weight_editor.toml).

## Scoring and evidence

- Record the simulator’s full-task success and the final number of objects in the bin, from zero to four. Score partial progress and clean failures as observed. Mark an interrupted or uncheckable outcome separately.
- Record whether Qwen tried to stop early, stopped on its own, or the evaluator ended the episode. Official success can end the episode before a Qwen stop. Record whether Qwen’s reasoning matches its observations, planned actions, and actual results separately from the bin score.
- Save the reset and score records, instructions and observations sent to Qwen, reasoning and action outputs, real camera and movement evidence, and the weight version used. Save Astra’s edit analyses and restorable weight versions, including the incoming and selected model for every experiment.
- Report the results per trial and the totals for the fixed five trials. The official leaderboard uses a separate evaluation set. A public comparison uses these same trials and evaluator settings for every model being compared.

Use a subfolder under Run 2 for each of the five experiments. Keep the original baseline results, the final five-trial retest, and the summary of selected weights at the batch level under Run 2. The result report should let someone reopen the exact version and evidence behind any score.

## Checks beyond the five edit trials

Reserve the other ten public four-object bin trials for a later test of the frozen model on scenes withheld from edit selection. A separate retention check can compare Phase 1 joint accuracy and the existing lift, push, stack, and two-bin sorting tasks before and after editing. These checks answer how far the changes carry beyond the five edit trials. The five experiments themselves use the official single-bin task.

## Open before a live start

- Select and verify the delivered Phase 2 v2 checkpoint and its weight-only load and restore path.
- Check the official evaluator connection, reset and scoring, command mapping, and model feedback. Verify the actual model and simulator fit on the selected machine.
- Verify the delivered model's context capacity on the available hardware. Use the [software test report](tests/shared-process-final-report.md) and [retry fix report](tests/shared-process-run-id-delta-report.md) for the completed checks of counters, timeout and weight handoffs.

The fixed scene inputs and separate simulator environment are prepared. Live checkpoint loading, scene rendering and combined GPU fit remain to be verified. [Preparation status](info.md)
