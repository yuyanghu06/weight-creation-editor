# Simulator inputs and outputs

Each study lists the saved scene files its runner may load. Each file contains the trial ID, episode and object layout. It can also give the six native joint positions for the robot's starting pose. `scenes.py` verifies the file and can prepare separate files from selected rows of a pinned official benchmark.

`joint_targets.py` holds the shared SO-101 joint names, order, units and bounds check. The trial loop adds Qwen's requested changes to Isaac's latest measured positions. The Isaac worker checks the resulting absolute positions against its live limits. `observations.py` keeps robot observations and issued tool results separate from evaluator scores and debug records.

The [Isaac worker](isaac/info.md) loads scenes and runs the simulator step.
