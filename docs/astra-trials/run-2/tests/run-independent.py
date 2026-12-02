"""Run only independent Run2 CPU fixtures, with explicit official source binding."""
from datetime import datetime, timezone
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import unittest

HERE = Path(__file__).resolve().parent
RUN2 = HERE.parent
ROOT = RUN2.parents[2]
sys.path[:0] = [str(ROOT), str(HERE)]
parser = argparse.ArgumentParser()
parser.add_argument("--official-source", required=True)
parser.add_argument("--config")
parser.add_argument("--label", required=True)
parser.add_argument("--pattern", default="test_*.py")
args = parser.parse_args()
os.environ["RUN2_OFFICIAL_SOURCE"] = str(Path(args.official_source).resolve())
if args.config:
    os.environ["RUN2_CONFIG"] = str(Path(args.config).resolve())
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.modules["triton"] = None

def hashes():
    paths = sorted((RUN2 / "runtime").glob("*.py")) + sorted(HERE.glob("test_*.py"))
    paths += [HERE / "layer_selection_fixtures.py", Path(__file__).resolve()]
    paths += sorted((RUN2 / "scripts").glob("*.ps1"))
    if args.config:
        paths += [Path(args.config).resolve()]
        selected_config = json.loads(Path(args.config).read_bytes())
        for owner, key in (("benchmark", "source_manifest_ref"), ("benchmark", "asset_manifest_ref"),
                           ("benchmark", "selected_trials_ref"), ("simulator", "isaaclab_source_manifest_ref")):
            if selected_config.get(owner, {}).get(key):
                paths.append(Path(selected_config[owner][key]["path"]).resolve())
    return {path.relative_to(RUN2).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}

before = hashes()
start = time.monotonic()
suite = unittest.defaultTestLoader.discover(str(HERE), pattern=args.pattern)
stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
after = hashes()
now = datetime.now(timezone.utc)
prefix = HERE / (args.label + "-" + now.strftime("%Y%m%dT%H%M%S%fZ"))
prefix.with_suffix(".log").write_text(stream.getvalue(), encoding="utf-8")
torch = sys.modules.get("torch")
report = {"created_at_utc": now.isoformat(), "role": "Independent Tester", "command_arguments": sys.argv,
    "official_source": os.environ["RUN2_OFFICIAL_SOURCE"], "config": os.environ.get("RUN2_CONFIG"),
    "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
    "skipped": len(result.skipped), "passed": result.wasSuccessful(), "elapsed_seconds": time.monotonic() - start,
    "cuda_initialized": bool(torch is not None and torch.cuda.is_initialized()),
    "source_hashes_before": before, "source_hashes_after": after, "source_unchanged_during_run": before == after,
    "failure_details": [{"test": str(test), "traceback": trace} for test, trace in result.failures],
    "error_details": [{"test": str(test), "traceback": trace} for test, trace in result.errors],
    "log": prefix.with_suffix(".log").relative_to(RUN2).as_posix(),
    "scope": "Disposable CPU files and in-process fake backends only; no model/GPU/simulator/training/services/network listeners."}
prefix.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps({key: value for key, value in report.items() if key not in ("source_hashes_before", "source_hashes_after")}, indent=2))
raise SystemExit(0 if result.wasSuccessful() and not report["cuda_initialized"] else 1)
