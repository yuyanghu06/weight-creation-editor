# Preparing the fixed Run 2 inputs

`prepare-pinned-inputs.py` downloads the exact official benchmark source and public-v2 asset archive, verifies pinned source files and the official archive checksum, saves file manifests and preserves all five selected task/layout rows. It never starts a simulator or model. Reusing prepared inputs verifies their recorded hashes.

`benchmark-source-manifest.json`, `benchmark-asset-manifest.json` and `isaaclab-source-manifest.json` identify the actual local prepared files. The benchmark manifests and archives are generated locally. Git stores the Isaac Lab source manifest. Put the pinned Isaac Lab release under `../vendor/IsaacLab` before preparing the controller config. Source licenses are retained; the asset card's missing explicit license field is not replaced with the code license.

The simulator environment is isolated under `../.sim-env`, with Isaac Sim 5.1 and Isaac Lab release v2.3.2 (package version 0.54.2). `build-constraints.txt` handles the actual flatdict build dependency on pkg_resources, removed by setuptools 82. This is a package compatibility requirement, not an experiment limit. [Dependency research](../research/runtime-dependency-compatibility.md) records the upstream FastAPI/Starlette metadata conflict and its headless preparation treatment; a raw failing pip check must remain honestly reported.

`approved-edit-policy.json` records the user's counting/scope choices and subsequent five-diagnostic/two-layer instruction. `historical-weight-count.json` under research is only an illustration from Run 1; actual Run 2 parameter count and layer selection remain unbound.

The [latest read-only preflight](shared-runner-preflight-20261118T1926361598792Z.json) verified the static inputs, installed simulator versions and selected limits. The delivered checkpoint is unbound. At that check the GPU had 128 MiB free. Scene rendering, checkpoint loading and combined memory use still need a live check.
