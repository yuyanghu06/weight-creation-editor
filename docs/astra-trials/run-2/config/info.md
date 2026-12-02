# Run 2 configuration

`run2.json` binds the pinned benchmark source/assets, exact five trial rows, separate simulator environment and approved shared edit policy. The checkpoint is deliberately unset until the user supplies its path and manifest identity can be verified. No actual parameter count or selected layer indices are invented.

For a restart, keep the original bound config and its referenced inputs with the saved run. `resume.json` checks their hashes before it restores the model and used counts. [Restart commands](../scripts/info.md).

`selected-public-trials.json` preserves the complete original public task/layout rows for 11, 12, 57, 59 and 102. It is checked against the official source identities, not regenerated from random placements.

`manual_refs` links the three project manuals in their training order. Their file hashes match the copies used in the isolated Phase 2 v2 training configuration.

The two selected language layers remain unset until the five unedited diagnostics and native Astra analysis are recorded and sealed in the shared allowance store. The 0.02% count always refers to the original checkpoint.

`experiment_limits` sets 300 Python executions and 50 model tests per task and a 3,600-second wall-clock timeout per test. Each original baseline uses one test from its own task. The simulator sets native joint ranges, motor speeds and episode timing. Qwen can request any valid joint position.

`scene_refs` points to [five saved scene files](scenes/). Each records the
original public task, object layout and calibrated robot start. Isaac confirms
the selected scene identity when the runner requests it. The file list
defines the available inputs. Use the Run 2 skill for their trial order.
