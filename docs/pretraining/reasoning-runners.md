# Phase2 reasoning and movement training

The new Phase2 path teaches recorded reasoning and numerical robot commands together. The model explains a recorded movement group, requests a numerical action, receives the real result, and either continues moving or reasons again. It does not produce an extra final written answer.

Qwen's word output layer remains in place because it produces the reasoning words and the action handoff. The numerical head continues to predict six relative joint changes, the two separate stop controls and the separate return choice. No additional reasoning model or output head is introduced.

## Recorded sequence

Each recorded group contributes its original explanation once. The first action follows that explanation and a model-emitted action marker. Later actions in the same group use a controller-supplied action marker, without an invented explanation between actions. The actual result and next recorded observation precede every next decision.

Training predicts the reasoning words, the closing thinking delimiter and model-emitted action markers. Supplied opening formatting, feedback, images and controller-supplied markers are inputs. Every action marker supplies a numerical training position, including markers that are not language targets. Movement vectors and recorded true/false return choices remain separate numerical targets.

A false return continues directly with the numerical head. A true return resumes reasoning. A recorded interruption can begin new reasoning after fresh evidence even if the preceding recorded return was false; preparation must preserve that event rather than rewrite the label. Stop-turn and stop-movement keep their existing meanings. Stop-movement finishes without generating a final answer.

## Compatibility and scope

The new path uses its own preparation, encoding, model-loss, training and live-session modules. Historical Stage2 runners and their ordinary-explanation caches remain separate, so completed run provenance remains reproducible. New caches and checkpoints identify the reasoning format and its template.

This software update does not select a dataset release, launch a learner, change saved weights, collect more examples or operate the robot. The historical three/five/ten-pass budgets, fixed 49-window/141-action pilot and parent85-only rule do not define a new training run. Actual data membership, parent model and run choices must be supplied explicitly before a later launch.

## Using the runner

Copy [the configuration template](../../config/pretraining-phase2-reasoning.template.json) to a new file in the same `config` folder, such as `config/pretraining-phase2-reasoning.json`, and fill in the actual dataset membership, saved parent and learning settings. Relative paths resolve from the project root; a configuration stored elsewhere can set `project_root` explicitly. Empty values deliberately choose no new run budget. Each episode entry supplies its portable export `directory`, the exact `manifest_sha256`, and its existing `train` or `validation` split. `manual_refs` binds accessible local manual files by `path` and `sha256`; their contents must match the manuals used in the recording.

The new command is `python -m src.pretraining.reasoning_train`. Its `prepare` and `inspect` commands prepare/check the selected data and reasoning targets. The `train` command starts a new reasoning run from verified parent weights with a new optimizer. The `resume` command continues a checkpoint produced by this new runner, including its optimizer, random state and unfinished accumulation.

On Windows, [start-phase2-reasoning.ps1](../../scripts/start-phase2-reasoning.ps1) uses the existing project environment:

```powershell
.\scripts\start-phase2-reasoning.ps1 -Config <filled-config-path> -Command prepare
.\scripts\start-phase2-reasoning.ps1 -Config <filled-config-path> -Command inspect
```

Training is a separate explicit invocation with `-Command train -RunId <new-run-name>`. Resuming uses `-Command resume`, a new output run name, `-Checkpoint <saved-directory>` and `-CheckpointSha256 <reasoning-manifest-hash>`. It keeps the original configuration and saved training progress, while writing the resumed process's results to that new output folder. Do not point the new resume command at a historical ordinary-explanation training state; that state trained a different objective.

`max_sequence_tokens: null` imposes no chosen sequence cap and never truncates an episode. A real model's supported context length remains a software compatibility constraint. The template does not carry over the old 49,152-token pilot limit or choose a new epoch count.

## Matching live decisions

The Astra weight-edit goal runner now connects this session through [ReasoningWeightRuntime](../../src/astra_loop/reasoning_weight_runtime.py). Fresh reasoning-enabled goals default to `inference_format: "robot-reasoning-v1"`; explicit `"legacy"`, reasoning-off goals and historical recovery keep the earlier path. The bridge preserves shared editable weights, text/head recordings, cancellation, copied full-history inputs and actual feedback/fresh views between actions. Stop finishes without an extra answer. [Integration scope and verification](../../milestones/astra-reasoning-runner-integration-20261118/info.md). This update uses the already selected weight-only checkpoint loader; it does not launch training or establish that existing weights reliably follow the new reasoning format.

[ReasoningRuntime](../../src/astra_loop/reasoning_runtime.py) is a separate inference session for the new reasoning format. It predicts a command; it does not transport or execute robot commands. A caller validates and executes that proposal, then supplies the actual completed result and a fresh confirmed observation before asking for another decision.

The session's `start` method accepts the exact prepared episode's system message, instruction and first observation. Keeping that system message identical is part of matching training. `decide` generates the reasoning and emitted marker, or directly evaluates the numerical head in motor mode. `record_feedback` records the result and next observation; it preserves the separate return choice even after a stop-turn. An issued stop-movement closes the session without an extra answer. The caller supplies the generation allowance explicitly. The model's configured context capacity remains enforced.

All earlier reasoning and feedback remain in the session when observations refresh. For an interrupted group, the caller must supply the recorded reason and its actual new observation; an ordinary false return otherwise continues directly in motor mode.

## Verification of the November 17 standalone update

At the completion of the November 17 standalone update, its integrated CPU suite passed 53 tests, including 25 independent acceptance cases. Thirteen full-history training/live decision prefixes matched with the saved multimodal processor. Masks, joint gradients, direct motor continuation, stops, checkpoint/resume, tamper checks and write recovery passed. All 34 protected historical files and 4 saved processor files were unchanged by that update. Independent final review ACCEPTED it. [Historical report and evidence](../../milestones/phase2-reasoning-runners-20261117/report.md).

The November 18 weight-edit integration intentionally changes the goal/robot/session/capture code and adds a bridge. Its own current source hashes and independent executor/startup tests are recorded in [the integration milestone](../../milestones/astra-reasoning-runner-integration-20261118/info.md); the earlier 34-file freeze is not a claim about this later update.

These checks establish software behavior. No real training run or robot operation has started; improved reasoning, physical movement quality and GPU memory/performance require a later configured run and evaluation.

## Design sources

The implementation follows the saved [project design](../../milestones/phase2-reasoning-action-design-20261116/info.md). Research checked the [pinned official Qwen template](https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17/chat_template.jinja), the [official Qwen3.5 tool-use example](https://github.com/QwenLM/Qwen-Agent/blob/main/examples/assistant_qwen3.5.py) and [TRL assistant-only training](https://huggingface.co/docs/trl/sft_trainer). The existing project keeps its own numerical-head training and does not add those frameworks as dependencies.
