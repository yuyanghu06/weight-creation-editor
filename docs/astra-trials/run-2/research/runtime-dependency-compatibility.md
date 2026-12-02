# Isaac Sim 5.1 / Isaac Lab 2.3.2 dependency compatibility

November 18, 2026. Narrow read-only investigation: no installation, package modification, simulator launch, GPU work or training interruption performed.

## Finding

The FastAPI/Starlette conflict is an acknowledged upstream packaging conflict, not a mistake in the Run 2 scene. In [Isaac Lab issue 4367](https://github.com/isaac-sim/IsaacLab/issues/4367), a user reported the same Isaac Sim 5.1 kernel requirement for FastAPI 0.115.7 and Lab's conflicting Starlette 0.49.1 pin. Contributor Mayankm96 replied: “This error can be ignored. It shouldn't affect the operation.” The issue was closed completed on February 26. This is upstream guidance about the conflict, not proof that this machine can render the benchmark.

The minimal preparation is to keep the selected official Sim 5.1 and Lab 2.3.2 code, resolve the unrelated packaging/pytest conflict, and explicitly record the single acknowledged Starlette metadata exception. Do not silently downgrade Lab to an older source release, edit benchmark physics/scenes, falsify package metadata or call `pip check` clean.

## Exact incompatible requirements

Inspected local installed metadata under Run 2's `.sim-env` without importing Isaac:

| Package | Declared requirement |
| --- | --- |
| `isaacsim-kernel 5.1.0.0` | `fastapi==0.115.7` |
| `fastapi 0.115.7` | `starlette>=0.40.0,<0.46.0` |
| `isaaclab 0.54.2` | `starlette==0.49.1` |
| `isaacsim-core 5.1.0.0` | `packaging==23.0` |
| `pytest 9.2.0` | `packaging>=24` |

The Starlette constraints have no common version. Changing a resolver flag cannot make them all true. The official Lab 2.3.2 setup source labels its Starlette requirement as a livestream dependency. A local search found no Starlette/FastAPI import in the selected `source/isaaclab` runtime or `apps` files; this is bounded source evidence, not a guarantee about every installed Kit extension. [Official2.3.2 setup](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/setup.py).

The earlier 2.3.0 setup used Starlette 0.45.3, but replacing 2.3.2 with it also changes Lab's package/runtime version and other dependencies. That is not a targeted dependency repair. [Earlier setup](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/setup.py).

## Recommended explicitly recorded profile

For this isolated headless benchmark process, prefer retaining Isaac Sim kernel's exact FastAPI 0.115.7 with Starlette 0.45.3, the combination shown at the end of the upstream issue. Keep official Lab 0.54.2 code and its declared metadata intact, and acknowledge that its exact Starlette requirement remains unsatisfied. This chooses one documented exception rather than upgrading an SDK-pinned FastAPI dependency or rewriting package metadata. The upstream comment does not formally certify this particular Windows Run 2 stack, so actual initialization/render verification is still required.

Resolve the independent packaging conflict with packaging 23.0 and a compatible pytest 8 release. PyPI's exact pytest 8.4.2 metadata requires packaging>=20 and therefore permits 23.0; pytest 9.2.0 does not. These are package compatibility pins, not experiment limits. [pytest 8.4.2 metadata](https://pypi.org/pypi/pytest/8.4.2/json), [pytest 9.2.0 metadata](https://pypi.org/pypi/pytest/9.2.0/json).

The official Lab2.3 installation instructions separately require a CUDA-enabled PyTorch build, with torch 2.7.0 and torchvision 0.22.0 from the CUDA 12.8 index. A generic CPU wheel is not the documented GPU runtime. Root is handling that installation; this research did not change it. [NVIDIA 2.3 installation instructions](https://docs.nvidia.com/isaaclab/2.3/isaac-lab/local-installation/installation-using-isaac-sim-pip-package).

## Honest readiness evidence

After any installation adjustment, save the actual package list, raw `pip check` output and exit code. Match only the exact known Lab 0.54.2/Starlette 0.45.3 exception; any other conflict is a new finding. Useful separate status fields are:

- Package metadata consistent: false while the exception exists.
- Known upstream exception: issue 4367, exact installed versions and expected failing requirement.
- Unexpected conflicts: actual current list, ideally empty.
- Official source/scene identity preserved: independently hashed evidence.
- Simulator initialization, camera rendering and benchmark reset: unverified until actually exercised.

Keep the currently running Qwen training process untouched. A prepared environment with an acknowledged exception is not a completed scene/render check.

## Alternatives and their limits

NVIDIA supports composing a smaller Isaac Sim install from namespace packages, but the unavoidable kernel is itself the source of the pinned FastAPI requirement; removing unrelated optional packages does not solve that requirement conflict. The standard documented install remains the full 5.1 package set. [Isaac Sim 5.1 package documentation](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html).

Newer Lab/Sim branches have their own Starlette pin relaxation, but it targets FastAPI 0.117.1 with Sim 6.0 and is not a compatibility patch for the pinned 5.1 stack. Do not swap simulator versions to obtain a green resolver without evaluating that change to the benchmark. [Upstream changelog](https://isaac-sim.github.io/IsaacLab/v3.0.0-beta2/source/refs/changelog.html).

A separate official issue documents an Isaac Lab 2.3.1/Sim 5.1 URDF extension-version mismatch. Maintainers recommended 2.3.2, though the thread includes follow-up reports. Treat it as an actual startup check, not evidence that every 2.3.2 install works. It is independent of the metadata conflict investigated here. [Issue 6618](https://github.com/isaac-sim/IsaacLab/issues/6618).
