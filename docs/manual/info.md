# Original Astra robotic control manual

Imported: 2026-11-04. These are unchanged copies of the three canonical files that the original simulator project explicitly called the **full Astra manual**.

## Raw files

| File | Contents | Bytes |
| --- | --- | ---: |
| [body-manual.v0.1.json](body-manual.v0.1.json) | Machine-readable SO101 body, joint, camera and control metadata | 52,262 |
| [so101-body-manual.md](so101-body-manual.md) | Human-readable body/control instructions | 19,221 |
| [so101-control-primitives.md](so101-control-primitives.md) | Joint-control primitives and Astra-to-Jev handoff instructions | 6,570 |

Read all three as the original manual set. Their text, formatting, version labels, limitations and source-relative paths have not been rewritten.

## Original sources

Source project: `/Users/yuyang/Documents/astraBot`.

- `robots/so101/body-manual.v0.1.json`
- `docs/so101-body-manual.md`
- `docs/so101-control-primitives.md`

The source project's [Jev fine-movement instructions](/Users/yuyang/Documents/astraBot/skills/jev-fine-movements/SKILL.md:36) identify these three files as the full Astra manual and require their complete contents in Jev's shared prompt. Astra originally consulted them separately.

These files retain their original unverified calibration status and historical qualifications. Relative links and evidence paths inside them still refer to the original project's layout; the simulator, linked evidence, assets and services have not been copied or started.

The source also has a later additional movement-evidence manual, `robots/so101/movement-manual.physical-effects.v1.3.json`. It is separate from the three-file canonical Astra manual copied here. The source's `docs/so101-operating-manual.md` is a partial working overview rather than a substitute for this raw set.

## Copy verification

Byte comparisons against all three original files passed. SHA-256 values:

```text
c2f1e80b9138baa6718fc9d08bd49593c9364711969ddc62b6cba65e6da9f79f  body-manual.v0.1.json
fe7160a2a7dc88eb10b7ebb42f6c9b52bd73c338c804844b01300752921455e0  so101-body-manual.md
8dae5eb4f3e9a64ded409c0d81b2c6d23417edbf657930900beb19467b7fae9d  so101-control-primitives.md
```

No source file was changed. Importing these documents does not select a runtime manual configuration or start robot/model execution.

## Current dataset-role requirements and local copy check

2026-11-05: both Astra dataset roles must read all three original manuals. Their source/calibration qualifications remain in force. This does not select every historical primitive as a Qwen tool.

Historical hashes above describe original LF bytes. Independent offline checks found CRLF in all three working files. Removing only CRLF reproduces every listed original hash and byte count; current raw working-file hashes differ. Raw manuals were not rewritten by this pass.

The selected original-manual/raw-observation input and environment-match requirements are maintained in the [single dataset-building handoff](../pretraining/dataset-building.md). Preserve these manual originals and their historical qualifications; no manual import, copied name or empty-scene connection check establishes complete calibration or collection readiness.
