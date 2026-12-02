# Qwen robot model

Pass the runner the actual checkpoint path to load. `checkpoint.py` accepts a
reasoning checkpoint, a complete Phase 2 checkpoint, or a Phase 1 partial
checkpoint with canonical weights. The path may name the directory, manifest,
metadata, or its verified canonical weights, adapter weights, or movement head.
The loader reads the base model, processor and robot head identified by that
checkpoint and checks that their saved weight values match. Inference does not
load the optimizer, pending gradients or random state.

The loader also accepts a complete saved edited version that names its original
checkpoint and changed tensors. Supply its manifest or the verified `weights.pt`
from a current snapshot directory. An archived Run 1 version uses the archived
manifest to identify its native tensor files. This form loads the selected
weights for running and inspection. To resume editing a study, bind its existing
allowance to the original checkpoint and use the study's saved version.

An arbitrary tensor file needs the matching robot checkpoint metadata, base
model, processor and movement head to be usable here. The proof records the path
you supplied, the verified checkpoint hash and its model format.

## Small-controller inputs and weights

[controller_inputs.py](controller_inputs.py) reads the tokenizer, text
embedding table and vision tower from a local Qwen 800M snapshot. It uses
the image preprocessing and output merger to produce distinct front and
wrist streams alongside the text token stream. Each token contains 1,024
numbers. It hashes the retained tensors and input files for the trial
record. Its loading path instantiates the vision tower and tokenizer.

[controller_network.py](controller_network.py) defines the controller's
declared dimensions. It projects the text and two camera streams into the
chosen internal width and combines them with the six measured joint angles.
Its eight outputs are direct angle targets and the two separate stop values.
[controller_store.py](controller_store.py) saves and verifies complete
float32 weight versions, with exact file references and edit lineage.

`layer_count` counts attention blocks, each followed by a feed-forward
network. Use `head_count` and `head_width` to set the number and width of
attention heads. An optional `feedforward_layer_count` sets the number of
hidden feed-forward layers per block, each of width `feedforward_width`.
[controller_network_deep.py](controller_network_deep.py) implements that
option. Its saved checkpoints identify both source files. Earlier
checkpoints load through their original code and shape.
