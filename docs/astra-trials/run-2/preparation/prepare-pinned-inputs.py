"""Fetch the fixed public benchmark inputs; never starts a simulator or model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

RUN2 = Path(__file__).resolve().parents[1]
COMMIT = "470e09e2b66658049e1248378f20ce39bd134ad6"
ASSET_REVISION = "eddc24fdf05531da17bbefda3916f0469bb8b156"
ASSET_NAME = "so101_bench_assets_public_v2.tar.gz"
ASSET_SHA256 = "672a19e7de218579af50c99c8e53c9fe4757bb927008e2b5cf8c806e198773b3"
PINNED_FILES = {
    "tasks/val_set.jsonl": "e2433371ee13063e36f5e7386a49f1ff3d7635e16c27a95903ecd09338e4b5c1",
    "tasks/layouts/val_set_layouts.jsonl": "1e03d708b73e221470f6d94f9d9463870f52790023df02b4470c31038ec81505",
    "scripts/download_assets.py": "61a8fbb8b782c73dd8d8d92026e593eb552dbeface499d6aeca948c874fa4a41",
}
TRIAL_IDS = [11, 12, 57, 59, 102]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"path": str(path.resolve()), "sha256": sha(path)}


def download(url, path, expected=None):
    if path.is_file() and (expected is None or sha(path) == expected):
        print("Using downloaded file:", path.name, flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading:", url, flush=True)
    with urllib.request.urlopen(url) as response, path.open("wb") as out:
        done, reported = 0, 0
        while data := response.read(4 << 20):
            out.write(data)
            done += len(data)
            if done - reported >= 256 << 20:
                print(f"Downloaded {done / (1 << 20):.0f} MiB", flush=True)
                reported = done
    if expected is not None and sha(path) != expected:
        raise ValueError("Downloaded archive differs from its official checksum")


def inventory(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def prepare(skip_assets=False):
    directory = RUN2 / "preparation"
    repository = RUN2 / "vendor/so101_bench"
    source_archive = directory / "downloads" / ("so101_bench-" + COMMIT + ".tar.gz")
    source_url = "https://codeload.github.com/5hadytru/so101_bench/tar.gz/" + COMMIT
    if not repository.exists():
        download(source_url, source_archive)
        staging = directory / "downloads/source-extracted"
        staging.mkdir(parents=True, exist_ok=True)
        with tarfile.open(source_archive) as archive:
            archive.extractall(staging, filter="data")
        extracted = staging / ("so101_bench-" + COMMIT)
        repository.parent.mkdir(parents=True, exist_ok=True)
        extracted.rename(repository)
    for relative, expected in PINNED_FILES.items():
        if sha(repository / relative) != expected:
            raise ValueError("Pinned benchmark input changed: " + relative)
    source_manifest_path = directory / "benchmark-source-manifest.json"
    if source_manifest_path.is_file():
        source_manifest = json.loads(source_manifest_path.read_bytes())
        for relative, expected in source_manifest["files"].items():
            if sha(repository / relative) != expected:
                raise ValueError("Prepared benchmark source changed: " + relative)
        source_ref = {"path": str(source_manifest_path), "sha256": sha(source_manifest_path)}
    else:
        source_ref = write(source_manifest_path, {
            "schema_version": 1, "repository": "https://github.com/5hadytru/so101_bench",
            "commit": COMMIT, "root": str(repository), "archive_url": source_url,
            "archive_sha256": sha(source_archive), "files": inventory(repository),
        })
    rows = {}
    for key, relative in (("tasks", "tasks/val_set.jsonl"), ("layouts", "tasks/layouts/val_set_layouts.jsonl")):
        all_rows = [json.loads(line) for line in (repository / relative).read_text(encoding="utf-8").splitlines() if line.strip()]
        selected = [row for row in all_rows if row.get("trial_id") in TRIAL_IDS]
        if len(selected) != len(TRIAL_IDS):
            raise ValueError("The official file does not contain the exact five trial IDs: " + relative)
        rows[key] = selected
    trials_ref = write(RUN2 / "config/selected-public-trials.json", {
        "schema_version": 1, "commit": COMMIT, "selected_trial_ids": TRIAL_IDS,
        "source_files": PINNED_FILES, **rows,
    })
    assets = repository / "source/so101_bench/so101_bench/assets"
    asset_ref = None
    if not skip_assets:
        asset_archive = directory / "downloads" / ASSET_NAME
        asset_url = ("https://huggingface.co/datasets/5hadytru/so101_bench_assets/resolve/"
                     + ASSET_REVISION + "/" + ASSET_NAME)
        download(asset_url, asset_archive, ASSET_SHA256)
        asset_manifest_path = directory / "benchmark-asset-manifest.json"
        if not asset_manifest_path.exists():
            with tarfile.open(asset_archive) as archive:
                archive.extractall(assets, filter="data")
            asset_ref = write(asset_manifest_path, {
                "schema_version": 1, "root": str(assets), "repository_revision": ASSET_REVISION,
                "archive_url": asset_url, "archive_sha256": ASSET_SHA256,
                "license_note": "The asset card has no explicit license field; the code license is not asserted for these assets.",
                "files": inventory(assets),
            })
        else:
            manifest = json.loads(asset_manifest_path.read_bytes())
            for relative, expected in manifest["files"].items():
                if sha(assets / relative) != expected:
                    raise ValueError("Prepared benchmark asset changed: " + relative)
            asset_ref = {"path": str(asset_manifest_path), "sha256": sha(asset_manifest_path)}
    config_path = RUN2 / "config/run2.json"
    if config_path.exists():
        config = json.loads(config_path.read_bytes())
    else:
        config = {"schema_version": 1, "selected_trial_ids": TRIAL_IDS,
            "simulator": {"isaaclab_root": None, "isaac_sim_root": None,
                "python_executable": None, "expected_isaac_sim_version": "5.1",
                "expected_isaaclab_version": "2.3", "device": "cuda:0", "headless": True},
            "checkpoint": None, "output_directory": str(RUN2 / "records"),
            "experiment_limits": None, "edit_allowance": None}
    config["benchmark"] = {"repository_root": str(repository), "commit": COMMIT,
        "episodes_jsonl": str(repository / "tasks/val_set.jsonl"),
        "layouts_jsonl": str(repository / "tasks/layouts/val_set_layouts.jsonl"),
        "source_manifest_ref": source_ref, "assets_root": str(assets / "usd"),
        "asset_manifest_ref": asset_ref, "selected_trials_ref": trials_ref}
    write(config_path, config)
    receipt = {"prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest_ref": source_ref, "asset_manifest_ref": asset_ref,
        "selected_trials_ref": trials_ref, "configuration": str(config_path),
        "simulator_started": False, "model_loaded": False,
        "remaining_checks": ["matching simulator installation/import/render", "available GPU after training", "delivered checkpoint verification", "batch settings"]}
    write(directory / "prepared-inputs.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-assets", action="store_true")
    prepare(parser.parse_args().skip_assets)
