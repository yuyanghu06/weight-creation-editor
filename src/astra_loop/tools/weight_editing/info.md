# Weight edits

`policy.py` reads the editable scope and any count limit from the study config.
`allowance.py` checks a proposed edit against the original model. Each tied
parameter is counted once, and restoring an original value frees its slot. If
the study requires an evidence-based choice of layers, it records that choice
before permitting edits. The config can require an exact count or set a maximum
for that choice. The choice and the original weights stay identified
when reopening the study. A study without an edit policy can run and inspect a
model with its loaded weights.

`snapshot.py` loads the relative changes in a complete saved edited version onto
the exact original model it names. A new edit allowance starts from the verified
original checkpoint and uses the study's own restore path for saved edits.
