# Runner test source

This folder contains selected current Astra runner tests copied from the original project. They are reference test sources; some fixtures rely on original project resources. Copy verification used hashes, syntax parsing and runner CLI help, without loading a model or simulator. See ../milestones/runner-copy-20261120/info.md for actual evidence.

The project's camera-recording regression test exercises the new paired
overhead and wrist output with a disposable backend. It checks trial result
links, recording recovery, and decoded video when the host has FFmpeg and
FFprobe. It starts no model or simulator.
The tests also verify that matching recording and observation images can
share one file under both filenames, and that separate files are written
for mismatched or terminal captures.

The controller runner and component tests use synthetic model weights and a
disposable simulator backend. They cover selective Qwen input loading,
exact controller versions, motion and stop behavior, offline scoring and
camera linkage, and recovery without uncertain movement replay.

The direct Isaac connection tests use a disposable local worker. They check archived replies, duplicate IDs, missing replies, changes to a pending command and pickup without a request-folder scan.

The feed-forward depth tests check exact weight shapes and outputs on CPU.
They cover the original one-layer controller, extra hidden layers, rejected
weights, and reopening a saved version through the controller service.
