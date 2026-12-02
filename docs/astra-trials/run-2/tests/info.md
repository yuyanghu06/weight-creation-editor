# Independent Run 2 software checks

The `test_*.py` files exercise the actual Run 2 code using small CPU models,
saved files and in-process official-environment stand-ins. They never load a
trained checkpoint or start Isaac, a listener, training or a GPU experiment.

The current tests include the required five original-model records, review of
all recorded layer outputs, an immutable two-layer choice, the shared current
weight-difference allowance and persistent edit/trial/restore behavior. The
evidence helper marks its invented records as disposable software fixtures.
These records cannot establish which layers to select for the real model.

The latest shared-batch checks also cover the approved per-task call counts,
five task handoffs, final comparisons, separate CPU analysis and cooperative
whole-trial deadlines. See `shared-process-final-report.md` and
`shared-process-final-summary.json` for the current 91-case evidence. The
earlier 64- and 79-case reports remain unchanged historical records.
The final narrow run-name reservation fix was then checked with all 12
affected cases; `shared-process-run-id-delta-report.md` states the exact
difference from the preserved full 91-case run.

Run `run-independent.py` with the official source path, current configuration
and a new evidence label. Each run saves a dated JSON result and full log, with
before/after hashes. `summarize-layer-selection.py` creates the new workflow's
separate summary. The older `independent-final-report.md` and its 64-test
summary remain unchanged historical evidence from before the layer-selection
requirement. The PowerShell evidence parses scripts without launching them.
