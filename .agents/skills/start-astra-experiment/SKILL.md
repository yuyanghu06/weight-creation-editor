---
name: start-astra-experiment
description: Attach the reusable Qwen weight-editing runner to a verified Isaac session, then hand it to Astra for the study's trials and edits.
---

# Start or resume an Astra weight-editing study

Root owns the simulator startup and attaches the [shared runner](../../../src/astra_loop/info.md).
Use the study's saved scene files, original training manuals, supplied checkpoint path
and approved limits. Read the state of the existing simulator and Qwen processes
before starting anything. Verify scene readiness and model resources first, including
combined GPU and host memory. Follow the actual study goal for the trial count and order.

Use `python -m src.astra_loop.runner serve` or the study's launch script. Supply the
user-selected checkpoint through `--model-path` or the study config. Archive-format
checkpoints also need their original model, processor and movement head files.
Keep one loaded Qwen runner through the requested study. Start fresh Qwen history
and load the selected saved scene for each attempt. Qwen requests relative motion;
the runner sends six absolute radian targets and Isaac handles speed and timing.

Hand Astra the runner folder, original checkpoint identity, scene choices, approved
limits, and the study goal. Astra controls model, trial and simulator operations
through runner requests. The runner records observations, results, weights and the
used counts. Software and simulator faults go back to Root with evidence.

Tell Astra to use one append-only `astra-journal.md` in `-RunnerDirectory`.
It logs every trial, inspection, analysis, edit and monitoring check as it
happens, with links to the runner's detailed records. Use the same journal
through all five tasks, the final comparison, and any restart or handoff.

## Run 2 order and edit rules

Use the [Run 2 plan](../../../docs/astra-trials/run-2/so-101-four-object-bin-plan.md)
and [launcher and requests](../../../docs/astra-trials/run-2/scripts/info.md).
Reuse a verified Isaac worker with the same scene files. Otherwise run
`start-simulator.ps1` and use its session folder after `ready.json` appears.
The simulator launcher runs preflight itself. For a first start, check whether
this Isaac installation still requires the NVIDIA license response. Surface
any prompt while the user is available. Confirm the worker actually reaches
`ready.json` before giving the user an all-clear. Start the editor with that
session folder and pass the verified final pre-shrink Phase 2 v2 Qwen
checkpoint through `-ModelPath`.

Each task has 300 Python executions and 50 model tests, with the approved
cooperative 3,600-second test timeout. Valid targets use native Isaac speeds and
benchmark timing.

1. Run unedited trials 11, 12, 57, 59 and 102 in order, with the same original
   checkpoint. Each charges its own task. Save actual decisions, outputs,
   object scores, observations and failures.
2. Use counted `analysis` to inspect saved layer activity and evidence. Explain
   the association with action failures and its uncertainty. Send `seal_layers`
   with the five original result references, the analysis reference and the
   selected language layers. Identify the strongest two or three as the first
   choices. Include additional evidence-backed layers in the seal only if
   they could help address distinct failures. The maximum is six. Record the
   ranking, reasons and seal receipt in `astra-journal.md`. The runner keeps
   edits locked until it verifies the evidence and seals the scope for the batch.
3. Correct tasks in the same order. Use `save_snapshot` to record incoming and
   selected versions for each task. Before each edit, record the observed failure,
   evidence and expected improvement. Pass these in `apply_candidate.evidence`.
   Edit ordinary attention, feed-forward and internal normalization weights
   only in the sealed layers. Start with the strongest two or three and use
   additional sealed layers when matched retests support doing so. Keep
   adapters, vision, the movement head,
   embeddings, output weights, the token adapter and the outer final norm fixed.
   The shared cap is 0.02% of unique loaded parameters, rounded down by
   dividing the count by 5,000. Count only values different from the original
   checkpoint. Restoring a value frees its place. If evidence suggests a
   seventh layer or a larger weight cap, pause before changing the study.
4. Run matched retests on the same scenes and check earlier tasks for regressions.
   Explicitly set `task_id` to the current correction task for its analysis and
   any cross-task trial. Use task 102's remaining tests for the final comparison
   on all five scenes. Use `finish` to save the selected cumulative result
   and `close` to release the model.

## Restart

Use the same config and saved runner directory with `resume.json` and pass
`--resume` or the launcher's `-Resume`. Check the restored version, sealed scope,
used counts, and last result. An interrupted attempt stays charged and unknown.
The runner never replays old commands. Unknown physical execution requires a
different verified live Isaac session before another movement. Astra chooses
the next request using the saved study progress.

The earlier timed setup, per-goal instructions and exact recovery scripts
are kept in the [Run 1 archive](../../../docs/astra-trials/run-1/source/info.md).
