# Run 2 launch and requests

1. Root checks available resources and reuses a verified Isaac worker with the
   same scene files. For a new worker, run `start-simulator.ps1` with a fresh
   session folder. The launcher runs preflight and the worker reports the
   registered scene identities in `ready.json` in that folder.
2. Start the editor with `start-edit-runner.ps1`, the study config, a
   new `-RunnerDirectory`, the verified `-SessionDirectory`, and the
   Qwen `-Python`. Supply `-ModelPath` for the compatible checkpoint or
   weight file to use. If omitted, the runner reads the path from the config.
   The runner checks the actual selected weights and keeps one model loaded.
3. Give Astra the ready runner folder and [study instructions](../../../../.agents/skills/start-astra-experiment/SKILL.md).
   It can make requests via `python -m src.astra_loop.runner request`
   with `--runner-directory`, `--method`, `--arguments-file` and a stable
   `--request-id`. Use JSON for the arguments.

   Astra keeps `astra-journal.md` in that runner folder, for example
   `data/astra_runs/run-2/<runner-id>/astra-journal.md`. This is one running log
   for all five baselines, the sealed layer choice, individual edits and
   retests, and monitoring through the final comparison. Keep appending to
   it after restart. Link detailed request and trial records in `runner-records`.

## Tools

| Method | Arguments and result |
| --- | --- |
| `list_scenes` | Lists available scene IDs, data refs and instructions |
| `load_scene` | `trial_id`, loads that saved setup and returns its observation reference |
| `run_trial` | `trial_id`, new `run_id`, optional `task_id` for the charged task. Resets the selected scene and returns admission. |
| `status` | Shows admission, final outcome, used counts and the exact current model version |
| `read_result` | `run_id`, returns the committed outcome and its record |
| `read_activations` | `run_id` and `decision_id`, returns saved layer and head capture references |
| `export_weights` | `names`, saves exact current CPU tensor copies |
| `analysis` | `task_id`, `code`, optional saved tensor inputs and current weight names. Charges one Python execution. |
| `seal_layers` | `layer_indices`, `baseline_result_refs`, and `analysis_ref`. The pass-9 study allows up to six evidence-selected layers and requires all five original baseline records. |
| `prepare_candidate` | `candidate_id` and `tensors` with names and tensor file references. Checks scope and current differences. |
| `apply_candidate` | `candidate_id`, `version_id`, and Run 2's `evidence` with `failure`, `evidence_refs` and `expected_improvement` |
| `save_snapshot` | Optional `label` and `explanation`. Saves exact cumulative weights and keeps the study open. |
| `restore_version` | `manifest_ref` and `version_id`. Restores against the original checkpoint and the approved edit scope. |
| `finish`, `close` | Save and freeze the chosen result, then close the model runner. Root owns the simulator process. |

`run-qwen-trial.ps1` sends a single trial request to the attached runner. Use
`-TaskId` for a retest charged against a different task. Use `status` until the
attempt ends. Reusing a request ID retrieves its saved receipt.

## Resume

Pass `-Resume` with the same runner directory, its original config,
the Python path, and a verified Isaac session. The runner reloads the original
model path from `resume.json` and checks the saved weights and progress before
serving requests. If the previous simulator action is unknown, attach a
different verified live worker for the next trial. The interrupted trial stays
charged and unknown.

```powershell
& ./docs/astra-trials/run-2/scripts/start-edit-runner.ps1 -Resume `
    -Config $runConfig -RunnerDirectory $savedRun -SessionDirectory $isaacSession -Python $qwenPython
```

See the [checkpoint formats](../../../../src/astra_loop/model/info.md) and
[restart record](../../../../src/astra_loop/recovery/info.md).
