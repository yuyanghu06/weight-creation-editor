# Weight Creation Editor

Astra writes and edits the weights of a small neural network that controls a simulated SO-101 arm. The runner holds those weights fixed during a trial and records the controller's decisions, both camera views, and the official SO-101 Bench score. The study uses saved scenes 11, 12, 57, 59, and 102. Each scene asks the arm to place four objects in a bin.

## Install the Qwen inputs

From the repository root, run this with Python 3.10 or later:

```sh
python scripts/install_qwen_encoders.py
```

The installer puts about **710 MB** of Qwen weights in `models/qwen3.5-0.8b-encoders/`. It downloads only the byte ranges for the weights below, plus the small configuration, tokenizer, image preprocessing, and license files. The installer uses Python's standard library. A Hugging Face account, the Hugging Face CLI, and the full Qwen download are unnecessary.

| Qwen3.5-0.8B files or weights | What the runner uses them for |
| --- | --- |
| `model.language_model.embed_tokens.weight` | Looks up a 1,024-number vector for each token in the instruction. |
| Every `model.visual.*` tensor | Processes the overhead and wrist images. This includes the merger that produces 1,024-number image tokens. |
| `config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `preprocessor_config.json` | Provides the matching architecture, tokenizer, and image preprocessing settings. |

All components come from the same [pinned Qwen3.5-0.8B release](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). The small controller combines the instruction tokens, camera tokens, and six measured joint angles. Qwen's language layers and output head are unused in this mode. The older `serve` command for the full Qwen study has separate checkpoint requirements.

## Set up the simulator and runner

1. Set up Isaac Sim 5.1 and the matching Isaac Lab v2.3.2 release. Put the [pinned Isaac Lab source](https://github.com/isaac-sim/IsaacLab/tree/37ddf626871758333d6ed89cf64ad702aef127d0) under `docs/astra-trials/run-2/vendor/IsaacLab/`. See the [runtime setup notes](docs/astra-trials/run-2/preparation/info.md).
2. With Python 3.12, run `python docs/astra-trials/run-2/preparation/prepare-pinned-inputs.py` to fetch the pinned SO-101 Bench source and assets and prepare their local paths.
3. Use a runner Python environment with PyTorch, Pillow, SafeTensors, and Transformers with Qwen3.5 support. The [tested dependency versions](config/pretraining-lock.txt) are recorded for the Windows CUDA environment.
4. Generate a config with your Isaac Python and install paths. Keep the Qwen directory supplied by the installer in `--encoder-snapshot`.

```sh
python -m src.astra_loop.controller_setup --output config/controller-study.local.json --simulator-python "PATH_TO_ISAAC_PYTHON" --isaac-sim-root "PATH_TO_ISAAC_SIM" --encoder-snapshot models/qwen3.5-0.8b-encoders
python -m src.astra_loop.simulator.isaac.preflight --config config/controller-study.local.json
```

Use the [controller runner guide](src/astra_loop/info.md#astra-written-controller-mode) to start the worker and runner, register a controller, and run a trial. This Git repository tracks source and setup files. Checkpoints, the installed model inputs, simulator environments, and recordings are kept locally outside Git.

The exact checkpoint that placed a shoe in the bin by step 249 is available in the [private Hugging Face model repository](https://huggingface.co/yuyanghu06/weight-creation-editor) for users with access.

## Project files

- [Runner and trial logic](src/astra_loop/info.md)
- [Saved scenes and benchmark setup](docs/astra-trials/run-2/info.md)
- [Robot manual](docs/manual/info.md)
- [Astra startup skill](.agents/skills/start-astra-controller-experiment/SKILL.md)
