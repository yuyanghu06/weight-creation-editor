## Fresh larger-movement Phase1 collection

`phase1_large.py` prepares the separate user-selected 1,000-example rebuild: every moving member receives 15/20/25/30 degrees over 5/6/7/8 simulated seconds. Existing tools, executor and parser stay unchanged. Use only `config/collection-worker-phase1-large-v1.json` for this new scope; the old pilot remains fully consumed. Requests/spec/config/runtime and numerical export are separate. 53 independent tests passed; actual large-motion outcomes still need collection evidence. [Scope and pins](../../../milestones/phase1-large-movements/info.md).

# Persistent demonstration collection

New trial limit, 2026-11-09: newly saved requests may allow up to 20 minutes. Existing ten-minute requests and clocks stay unchanged. The current batch contains only the ten untouched stacking starts 003–012, with at most 100 movement commands each and 1,000 total. The prior 77 records and 1,821 consumed commands are preserved. [Scope and evidence](../../../milestones/phase2-collection/twenty-minute-ten-trials/info.md).

Latest resume, 2026-11-08: the user explicitly requested removal of the broad Windows process scan in first-setup continuation and resumption of the existing 100 Phase2 demonstrations. Keep direct current/API/known-old-PID/listener checks and all file/budget/one-launch guards. The narrow change passed59 independent checks and final review; NEW inputv3 completed one actual original-setup continuation. The first ordinary attempt finalized honestly as unsuccessful; native collection continues within its existing bounds. Old inputs are preserved. See [current work](../../../milestones/phase2-collection/startup-scan-removal/info.md).

Current operational status: Phase2 software is tested/accepted, but the user chose to leave collection blocked after Windows denied required reads for Sunshine's console host. No dataset attempt or motor is consumed. The precision fix uses fresh native Get-Process.StartTime for the collector's own inventory row while retaining exact comparisons and all other guards. Oldcollector51100 was stopped once; do not repeat it. [Blocked handoff](../../../milestones/phase2-collection/start-2026-11-08/blocked-handoff.md).

Windows process inspection returns `None` only when Get-Process reports the exact expected missing PID. Present identities retain PID, creation time, name and parent; unexpected inspection errors, blank output and invalid JSON block startup. The actual first Phase2 startup failure and supplemental fix evidence are recorded in the current milestone; no task or scene ran before it exited.

Component launches now use CREATE_NO_WINDOW with CREATE_NEW_PROCESS_GROUP. DETACHED_PROCESS was removed after isolated Windows reproduction showed the stub silently exited with that combination. A separate `launch-isaac-<component>-diagnostic.json` saves actual PopenPID/poll before identity lookup, then confirmed/absent/error lookup state and paths. Missing historical PID/exit values in the first failed real scene launch remain unknown; this code change does not resolve its unfinished setup. Current test/review and recovery status is in the linked milestone.

`SceneSetup.continue_first_prepare` is the scene portion of the specific first-lift startup repair under integration. It requires the original request/archive and immutable reviewed continuation marker, a fixed new evidence directory and exact API/source identities. It starts only the missing worker, checks fresh preflight/joint state and saves new evidence with the original failure linked. It never repeats the old worker stop or normal prepare. Ordinary startup/setup barriers are unchanged. A separate guarded worker startup path must validate the whole continuation before calling it; current milestone controls whether that path is accepted for use.

`phase2_prepare_continuation.py` supplies that explicit startup path for the one original first-lift request. A root-pinned file names original evidence and sources. The new worker checks it under its existing batch lock, archives the originals, records its one-launch marker, continues the scene and captures the original attempt in the same process. It completes the original request with an explicit continuation link. Incomplete work blocks repetition; a completed duplicate can only inspect saved evidence. This implementation is still under independent fix/retest and has no live clearance yet.

Phase2 astra_goal software and checked per-task setup/serialization are independently ACCEPTED:166unique cases and all1,000 Phase1 records/55,758protected files pass. Scope100attempts,25perfamily,oneattempt,100motors OR600seconds/10000aggregate. Root pinned the selected config and completed the oldPython-only transition; SAME native instructor receives READY for ONEworker and ordinary bounded tasks. Actual scene/grasp evidence remains to be collected. [Current READY/acceptance](../../../milestones/phase2-collection/start-2026-11-08/info.md). Older exact-step-only statements describe legacy configurations.

Phase 1 collection is complete: 1,000 finalized records (999 successful), all 1,700 movement dispatches consumed and zero remaining allowance. See [completion checks](../../../milestones/phase-1-pilot/completion/info.md) for audit/export/review status. The fixed pilot must not prepare another example; Phase 2 and training remain separate.

## Accepted Phase 2 goal mode

Use only the separately materialized/pinned Phase2 config with phase2_execution_mode=astra_goal and the new completed1000 handoff. prepare still takes example_id and a fresh controller_id; existing tool/explain/controller_phase/judge/finalize/check operations remain. No execute_phase2 command or Python model loop is introduced. One persistent native instructor manages a fresh movement child per whole task. Root activates the config only after actual test PASS/Evaluator ACCEPT, then gives explicit READY; the fixed Phase1 budget remains consumed.

SceneSetup.bootstrap checks only existing transferred services. Before each original task input, the per-task callback checks the pinned environment/start, performs any necessary exact worker-only stage replacement, and captures fresh setup evidence; the API is retained. A pending/started transition blocks automatic repetition. The durable600-second goal clock starts once when controller timing opens, before native child launch. Counts and time cannot be restored by a new window, RPC or restart. A separately explained zero-change standard motor hold advances physics and counts as a motor command; paused waiting/repeated snapshots do not establish stability.

Every bound standard tool attempt consumes its fresh explanation and records action_requested, including actual local argument rejection and feedback. Missing/reused text remains a quality gap. Finalize saves/rechecks phase2-sequence.json and phase2_sequence_ref. Actual Astra physical outcome is retained separately from certain-execution/full-quality positive eligibility. Base parser.py alone supplies issued-command labels; phase2.py only aligns them with recorded text/results/observations. The final vector folder contains only raw arrays; text/boundaries/input/audit files stay separate. All pinned attempts must finalize before the final Phase2 export.

The goal-only action_returned event records the exact actual tool-function reply after its observation/release work, including errors; it does not claim successful movement. Structural return-to-text follows that actual reply. All observation statuses/uncertain feedback stay in order. Finalize/check/export require proven ended AND released control, bound to recorded DELETE evidence and literal released:true, rather than active=false alone. An ended-but-unreleased goal blocks progress; no stop/DELETE retry, automatic clearing or generic Phase1 recovery shortcut. Independent final negative cases and source review accepted this guard before activation.

Actual object/contact telemetry is unavailable. Authored USD transforms describe setup only; the instructor judges visible whole-task completion against frozen image/joint/result/simulation-time criteria. Missing/occluded/ambiguous evidence stays honest. No force tuning, additional real trial, active reset, uncertain replay, training or publication.

## Phase1 Python executor (unchanged completed path)

The active pilot uses explicit top-level config `phase1_execution_mode: "python_pinned"`.
Other configs default to their existing Astra process. Phase1 no longer launches
fresh Astra controllers. The SAME native Astra instructor independently inspects
actual saved evidence and judges EVERY example; Python executes only exact frozen
steps and returns evidence/results, never a success judgment. Phase2 remains
Astra-controlled and rejects `execute_phase1`.

After independent tests/review and a checked completed-example reload/adoption:

1. Instructor `prepare` arguments are ONLY `example_id` for Python Phase1. It
   saves the frozen request, honest `executor=python` provenance/source snapshots,
   original manuals/instructions/front+wrist images/measured state and references.
   Do not supply or invent an Astra controller ID, report, conversation or window.
2. Instructor `execute_phase1` arguments are ONLY `example_id, attempt_id`.
   The worker checks frozen request/manifest equality, uses the SAME private
   checked tool path, calls `Batch.require_step`, and dispatches each prescribed
   movement followed by separate `stop_turn`; final separate `stop_movement` ends
   the lesson/releases control. A group remains one combined shared-duration
   command. Original and subsequent observations and exact raw calls/replies stay.
3. Durable execution-start/result markers supplement the outer RPC receipt.
   A second execution under a different ID rejects even after handled failure or
   restart. A completed identical RPC returns saved bytes/results only. Missing
   observations, rejection, unknown/lost response or interruption halts further
   motors; no automatic sequence resume, guessed step or replay.
4. Astra opens `phase=judging` BEFORE reviewing original/subsequent actual PNGs,
   raw measured state, issued requests/replies/order/groups/controls and criteria.
   It submits its own honest `judge` outcome; Python never generates one. Finalize
   requires the saved judgment. The next Python prepare additionally waits for
   prior judgment AND finalization. Honest failures count; no replacements.
5. `program_execution` times actual Python execution, with nested motor/
   observation/saving times. `judging` measures actual Astra evidence review and
   decision separately. No synthetic controller phase or Python-as-inference label.
   Preserve immutable implementation/provenance references on new input/final
   records; legacy fields remain optional and old bytes unchanged. Numerical
   targets stay exclusively in EXACT `src/data-parser`, using issued commands.

Use `scripts/dataset-rpc.ps1` with stable explicit RequestId. On timeout inspect
actual receipts/evidence and the SAME process; never rerun under a new ID. Existing
bounds stay1,000totalexamples/1,700dispatches,600/200/200,max5steps. At transition
339records/347dispatches were consumed; nextsingle319 and661examples/1353commands
remained. Check actual live counts. No extra real test movements, Phase2 collection,
Qwen training, installs, publication or externalIsaac edits. See
[transition evidence](../../../milestones/phase1-python-executor/info.md).

## Selected Phase 1 pilot

The new pilot config is [collection-worker-phase1-pilot.json](../../../config/collection-worker-phase1-pilot.json).
It covers 1,000 total examples: 600 single movements, 200 sequences with one
joint per step and 200 sequences containing simultaneous joint movements. The
19 original examples count toward these totals and remain unchanged. Each
sequence category has 100 two-step, 60 three-step, 30 four-step and 10 five-step
examples. The exact bound is 1,700 movement dispatches total, including the
original 25: at most 981 new examples and 1,675 new dispatches. A group is one
movement step and one dispatch; its individual joints are counted separately.

`pilot.build_pilot_plan(project_root)` prepares the deterministic candidate for
the native Astra instructor to select. It does not operate the robot or call a
model. After code verification and instructor selection,
`python -B -m pretraining.collection.pilot --materialize` saves new frozen
requests, their manifest and the pinned pilot config. This materialization has ALREADY completed for the active pilot. Do not rerun it
or replace the pinned manifest/requests when resuming; only the explicit Phase1
execution-mode config field changes at the checked transition. Original raw/final
records and consumed earlier batch configurations are never rewritten.

Grouped controller calls use the existing `tool` operation, with the binding
fields plus `calls: [{tool, delta_radians}, ...]` and one outer
`duration_seconds`. There are two or three different motor members; no control
or marker is accepted inside the group. The worker checks the exact next pinned
step, calls `records.call_group`, and dispatches one combined command. The eight
vector positions are unchanged. A movement target has both stop entries zero;
a stop target has all six motor entries zero. The old flat tool calls remain
supported.

`Batch` hashes the manifest once per reconciliation. It caches fully checked
finalized summaries, checking evidence-file fingerprints to invalidate changed
or deleted evidence; changed finalized data receives full record checks before
recaching. Startup, adoption and final audits still verify all records. Receipt
blockers are indexed after startup and updated by the single writer; duplicate
request IDs still verify the exact saved receipt and never replay a movement.
Each blocker check also enumerates receipt filenames independently of the
directory timestamp, so a newly present or deleted receipt cannot be missed
when Windows leaves that timestamp unchanged. A writer marks only its own
receipt as indexed; unchanged completed receipts require no JSON rereads.

`export.export_vectors(config_path, output_directory, index_path)` checks the
pinned Phase 1 records and exports successful, positive, certain targets only.
The dedicated output folder contains just `vectors.jsonl`: one eight-number
array per line, with stop booleans encoded as numeric zero/one. It contains no
explanations, code, headers or audit metadata. The index must be outside that
folder and outside original example folders; it preserves line/example/step
boundaries and links to separate original instructions, images and measured
state. Failed, uncertain and unfinished examples remain in the audit records
and are reported as exclusions. This exports labels; it does not train Qwen.

The earlier configs and execution reports below describe their own consumed
batches. Their old limits do not apply to the separately authorized pilot.

## Final-stop checkpoint rename and one outstanding lease release

The record callback writes/flushes/fsyncs `session.pending.json` once, then retries
ONLY that same file's rename to `session.json` up to five times for Windows
permission/sharing errors5,32or33. It never repeats the raw append, callback, tool
or movement. Other/permanent errors remain blockers with pending bytes retained.

`recover_stop_checkpoint.recover_stop_checkpoint(...)` is a narrow OFFLINE root
operation, not automatic collection behavior. It handles ONLY the proven single339
case: one confirmed prescribed motor, full stop_turn observations, already-issued
final stop_movement event25, old checkpoint24 and existing pending25 differing
only active/known/sequence, and a checkpoint rename failure BEFORE lease DELETE.
Do not call the motor or stop_movement again. Original program ERROR is retained.

Root requires independent fixture tests/EvaluatorACCEPT, exact reviewed identity/
body/config/manifest/request/provenance/captured source/checkpoint hashes, all-data
baseline and expected counters, then stops only identity-verified idle project
Python. The helper takes the existing runtime OSlock, proves oldPIDabsent, archives
all original bytes/timings/sources, and promotes EXISTING pending bytes exactly.
Its sole HTTP operation is ONE DELETE of the saved lease token through project
transport/recording. No motor, acquire, renew, observation turn or new stop event.

A fsynced release-start marker forbids a second DELETE after partial failure or
lost response. HTTP200 released:true confirms release; only HTTP409 with exact
`A current exclusive control lease is required` proves that saved token is no
longer current. Record that fact as lease_not_current, never pretend released:true
or touch another owner's different token. Other replies remain blocked. There is
no GET lease endpoint; a clock expiry assumption is not release evidence. API
source bytes/hashes are pinned/archived read-only; external service stays unchanged.

Keep original execution-result.json ERROR/two returned calls and original
program_execution ERROR timing unchanged. Append actual lease evidence and a
strict execution-recovery certificate with captured repair sources and separate
actual control_recovery timing. Do not invent a third original reply or an Astra
judgment. Normal completion checks stay intact; only this fully certified case
can reference original error PLUS recovery in its final record. The same started
RPC receipt becomes an honest FAILED-operation response plus recovery reference,
not a fabricated original success. Accounting catches up only conservatively
(maximum saved/scanned), never replenishing consumed allowance.

CLI: `python -B -m pretraining.collection.recover_stop_checkpoint --config
config/collection-worker-phase1-pilot.json --arguments-json
milestones/phase1-checkpoint-recovery/real-recovery-arguments.json` with project
src on process-local PYTHONPATH. This is concrete reviewed repair data, not a
readiness probe or a general receipt-clearing tool. Completed repeats verify saved
proof read-only and send zero HTTP; incomplete repairs remain blocked. After
repair/checks, reload/adopt360 and have SAME Astra independently inspect all
original/failure/recovery evidence, judge honestly and finalize/check single339
before another prepare. No forced success, parser change, extra real test or
movement replay. [Actual scope/proof](../../../milestones/phase1-checkpoint-recovery/info.md).

## Journal replacement failure and saved-finalization reconciliation

The journal writer retries only a derived text file's `replace` operation when
Windows reports permission/sharing error 5, 32 or 33. It reuses the same temporary
file, with five attempts total and short waits. Other errors and persistent
failures remain errors; no tool or movement is retried. The specific cause of
the observed Windows access-denied error has not been established.

`JournalWriter.refresh_views(saved_progress)` rebuilds only `progress.md` and the
managed blocks in the shared milestone snapshot/work list. It does not rewrite
`progress.json`, increase its phase count or append another history receipt.

`recover_finalize.recover_finalize(config_path, request_id=..., example_id=...,
selected_attempt=..., instance_id=..., body_sha256=...)` is an offline operation
for the confirmed case where record saving, checking, durable accounting and
immutable finalize history all completed before those derived journal views
failed. The command requires the existing runtime lifetime lock, so it cannot
run while the worker is alive. Its CLI uses the same six named arguments, with
hyphenated option names.

Reconciliation checks the exact original instructor finalize request/hash and
worker instance; all saved raw records; no uncertain/pending dispatch, active
attempt or open/interrupted model phase; actual counts equal to durable
accounting; matching progress/history/record/check results; and timings proving
that only journal replacement failed. It immutably archives the original started
receipt and supporting bytes/hashes under `runtime/recovery/`. It then refreshes
the derived views and completes that same receipt with the actual saved result,
original error/timings and audit reference. It never calls finalization again,
judges an example, starts a worker, contacts Isaac or runs a tool. A mismatch or
view-write failure leaves the receipt started. Repeating a completed checked
reconciliation returns its saved result without duplicating phases/history or
changing the movement allowance. This is not a general receipt-clearing command.

## Completed judging-start receipt pending file

`atomic_json` writes and flushes its pending JSON once. It then retries only that
same file's rename for Windows permission/sharing errors 5, 32 or 33, five
attempts total with short waits. It never reruns the operation that produced the
JSON. A permanent rename failure retains the pending file and the original
receipt blocker.

`promote_judging_receipt.promote_judging_receipt(...)` handles only the confirmed
case where an instructor's `phase=judging, action=start` operation completed and
its already-written `.json.pending` contains the complete successful response,
but renaming it over the started receipt failed. Unlike the offline finalized
record repair above, this narrow command keeps the same live Python worker and
its one open judging window. The instructor must hold all mutations throughout.

The helper requires explicit request/example/attempt/instance/body hash, judging
timing ID, expected PID and creation identity, all five held counts and a frozen
all-data hash baseline. It verifies loopback GET status, the exact live and saved
window, pinned configuration/manifest, full raw records, confirmed ended movement
and lease release, no existing judgment/final record, progress/history/timings,
durable accounting, and this receipt as the sole blocker. It archives original
started and complete pending bytes plus supporting hashes outside `data/`, then
re-reads every guard before directly renaming the existing pending file. It does
not serialize a replacement response or call any mutating RPC, phase, judgment,
finalizer, robot tool, worker startup or simulator operation.

Postchecks require identical destination bytes, no pending file, unchanged raw
data/counters/PID/window/timing and removal of only that receipt blocker through
the worker's normal directory-change detection. Idempotent verification can
re-read an archived promotion while the same held state still exists. A failed
guard or permanent rename error leaves collection held; this is not a general
pending-file or movement-receipt promotion command.

One native Astra instructor manages this persistent Python worker. Python starts
or reuses headless Isaac on startup, verifies the pinned environment, supplies
observations, dispatches separate standard tools and saves raw records, parser
labels, checks, journals and phase timings. It never calls a model API or launches
Codex. The instructor uses Python for pinned Phase1 and spawns fresh native Astra
controllers only for separately authorized Phase2 demonstrations.

## Start once, send tools without another Python process

From the project root in PowerShell:

```powershell
./scripts/start-dataset-worker.ps1 -Config config/collection-worker-phase1-pilot.json
./scripts/dataset-rpc.ps1 -Config config/collection-worker-phase1-pilot.json -Actor instructor -Operation status -RequestId status-001
./scripts/dataset-rpc.ps1 -Config config/collection-worker-phase1-pilot.json -Actor instructor -Operation adopt -RequestId adopt-001
```

The instructor runs the launcher. Only Python's runtime.py launches Isaac through
its unchanged external scripts. The wrapper checks PID plus creation time,
configuration hash and live instance before reusing the worker. Default port zero
selects a free loopback port; runtime/current.json records it. A batch lifetime
lock prevents a competing project worker. No package installation or saved
PYTHONPATH change is needed. Both launchers retain exact PID/ownership/log evidence.
Mismatch errors do not replace/kill another service. Worker and Isaac stay alive
after controller stop_movement.

GET /status is read-only. POST /rpc takes schema_version=1, current instance_id,
stable unique request_id, actor, operation and arguments. The PowerShell client
reads/verifies current.json and sends HTTP directly; it starts no Python process
per tool and performs no automatic retry. Pass explicit RequestId for mutations.
Receipts are saved BEFORE mutations; completed identical IDs return saved results,
changed bodies reject, and an incomplete result blocks movement/replay. Across a
worker restart the new instance must be targeted; a cached completed result does
not execute its action again. An interrupted attempt is retained and blocks a new
one. Do not bypass errors with a different request ID.

## Operations and arguments

| Actor | Operation | Arguments |
| --- | --- | --- |
| instructor | status, adopt | {}. adopt checks all saved manifest examples. |
| instructor | prepare | Python Phase1: ONLY example_id. Astra-mode/Phase2: example_id, NEW controller_id. Freezes request/criteria and captures original attempt-001 input/images/state. |
| instructor | execute_phase1 | ONLY example_id,attempt_id; Python-mode Phase1 only. Executes frozen steps/controls; returns actual evidence, no judgment. |
| instructor | controller_phase | action=start/finish, example_id, attempt_id, controller_id. Start BEFORE native controller spawn. |
| instructor | phase | phase=judging, action=start/finish, example_id, attempt_id. Start BEFORE evaluating evidence. |
| instructor | judge | example_id, judgment={attempt_id,outcome,feedback}. Saves judgment and closes the judging window. |
| instructor | finalize | example_id, selected_attempt. Parses/saves selected record and checks it. |
| instructor | check | example_id. Checks saved source/record integrity. |
| controller | tool | controller_id, example_id, attempt_id, tool, and delta_radians/duration_seconds for motors. Controls omit numbers. |
| controller | tool (simultaneous group) | controller_id, example_id, attempt_id, calls=[{tool,delta_radians},...], duration_seconds. No flat tool or control fields. |
| controller | explain | controller_id, example_id, attempt_id, text. Saves phase_2 explanation at its actual trace position. |

Operations enforce pinned manifest/request hashes, approved example/attempt/motor/
judgment limits. Python Phase1 uses checked executor provenance and no fake
controller binding; Phase2 retains one fresh controller binding. A controller cannot
prepare/judge/finalize. It uses only worker tools and automatically supplied
observations, never direct Isaac calls. Astra-controller tools require an open
controller timing window; Python Phase1 uses actual program_execution timing.
Native Phase2 windows include real startup/manual/image reading/model decisions.
Astra judging stays separate, with motor durations recorded independently.

The default legacy `collection-worker.json` config adopts the COMPLETED batch: 18 examples/24 motor dispatches,
**zero new real movement or examples allowed**. Do not run prepare as a readiness
probe. The separate latest-authorized config/collection-worker-real-tests.json
adopts the old 18-example / 24-call batch and adds ONLY three temporary phase_2 examples/six tiny motor
calls. Root saves checks/report, then deletes ONLY those three named directories
as the user requested. Consumed accounting stays consumed after deletion.
Isolated fixture tests use temp configs/fake services, never real data/.

## Evidence, stops and selected records

The eight public robot functions remain grouped in src/tools/motors.py and
controls.py. Six motors use signed relative radians with explicit duration. Local
checks use confirmed cached measurements and measured replies, without additional
validation-only reads. Unknown-before-dispatch state and every dispatch_started
are durable; uncertain outcomes are never automatically replayed.

prepare saves task/criteria before starting a turn, without approval pause.
Original front/wrist PNGs and raw state are returned as saved references. A
controller MUST view the original images with Codex image viewing and read raw
state/input. stop_turn automatically supplies next-turn images/state;
stop_movement ends only the current run and releases control, leaving the worker,
instructor and Isaac available.

An example lives at <data-root>/<phase>/<example-id>. request/setup references,
raw/<attempt-id>, evaluation and final paths remain separate. input.json is that
attempt's OWN initial input. events.jsonl preserves exact calls, statuses and
ordering; raw/ holds exact HTTP bytes, images/ original PNG bytes, session.json
confirmed/unknown measured-state checkpoints. Later observations do not rewrite
starting inputs. ALL earlier attempts remain retained.

Only [src/data-parser/parser.py](../../data-parser/parser.py) derives labels from
actual ISSUED standard calls. finalize pairs the SELECTED ended attempt with its
OWN input and an honest successful/unsuccessful/uncertain judgment (maximum three).
No model creates vectors. check verifies saved references/bytes and deterministic
labels; it does not prove physical task success or calibration.

## Modules, journals and verification

worker.py owns serialized loopback RPC/receipts/phase windows; batch.py pins scope,
adopts existing evidence and counts dispatch starts conservatively. runtime.py
owns Isaac startup/reuse/preflight. timing.py records UTC/Eastern timestamps and
monotonic elapsed seconds. journal.py uses the existing history template,
append-only receipts and generated progress plus marked blocks in milestone.md
and to-do.md. Runtime NEVER rewrites AGENTS or human info.md guides. Root alone
updates static instructions and implementation-pass journals outside runtime.

records.py retains path-based record functions and the original CLI remains
available through scripts/dataset.ps1 for compatibility. The persistent worker
calls them in-process; the legacy per-command Python launcher is not the Astra
movement path. No later Qwen/head/weight runtime is created.

[Actual acceptance evidence](../../../milestones/persistent-dataset-worker/info.md)
separates fake examples from real read-only adoption and preserves the original
real data hash baseline. Legacy records have no phase elapsed timestamps; mtimes
are not an earlier speed baseline. [Canonical collection plan](../../../docs/pretraining/dataset-building.md).

## Observed result

One instructor managed two isolated native examples, then the same instructor
started one actual worker (PID32244) and managed three real phase_2 examples with
fresh Astra controllers. All passed on judgment 1 with six motors total; original
784files are unchanged. All 33 AGENTS and human info.md guides stayed unchanged throughout
sample execution. Python reused existing Isaac worker 39116 / API 32612 and started neither
again. Cold startup branches were tested with isolated process/network fixtures.

Both requested cleanup commands were rejected before execution by automatic
approval review (reason only "blocked by policy"). All three temporary examples
remain, not approved for training. Remaining movement allowance stays zero;
cleanup is unfinished. [Results/timing/cleanup](../../../milestones/persistent-dataset-worker/real-tests/report.md).

## New version: grouped Astra demonstrations on Brev

New grouped_phase2.py records one explanation per sequential action group, pre-dispatch return labels and fresh feedback after each separately issued call. No Qwen is loaded. CLI init/open-group/action/observe/finalize/status uses a dedicated per-attempt directory,100 motor submissions and1200 seconds. Root assigns exactly200 new manifest IDs and paths; no replacement path to refill a budget. Lost/rejected calls can be archived honestly without replay. See [scope](../../../milestones/phase2-grouped-brev-20261116/info.md). Legacy collectors/data remain unchanged.

