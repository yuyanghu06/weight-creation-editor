"""Check pre-scene cache release without importing or using a GPU runtime."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.astra_loop.model.runtime import WeightRuntime
from src.astra_loop.trials.execute import run_trial


class SceneCacheReleaseTests(unittest.TestCase):
    def test_releases_only_unused_cached_bytes_on_the_loaded_device(self):
        runtime = WeightRuntime.__new__(WeightRuntime)
        device = Mock(type="cuda")
        device.__str__ = Mock(return_value="cuda:1")
        parameter = SimpleNamespace(device=device)
        runtime.model = SimpleNamespace(parameters=lambda: iter([parameter]))
        runtime.session = session = object()
        cuda = Mock()
        cuda.memory_allocated.side_effect = [32, 32]
        cuda.memory_reserved.side_effect = [96, 32]
        cuda.device.return_value = nullcontext()

        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}):
            memory = runtime.release_unused_cuda_cache()
            parameter.device = SimpleNamespace(type="cpu")
            self.assertIsNone(runtime.release_unused_cuda_cache())

        cuda.device.assert_called_once_with(device)
        cuda.empty_cache.assert_called_once_with()
        self.assertEqual(memory, {"device": "cuda:1", "allocated_bytes_before": 32,
                                 "reserved_bytes_before": 96, "allocated_bytes_after": 32,
                                 "reserved_bytes_after": 32})
        self.assertIs(runtime.session, session)
        self.assertIs(next(runtime.model.parameters()), parameter)

    def test_trial_releases_after_weight_audit_and_before_isaac_load(self):
        calls = []
        allowance = SimpleNamespace(audit_current=lambda: calls.append("audit") or {})
        memory = {"allocated_bytes_before": 32, "reserved_bytes_before": 96,
                  "allocated_bytes_after": 32, "reserved_bytes_after": 32}
        runtime = SimpleNamespace(version_id="saved", identity={"fixture": True},
            release_unused_cuda_cache=lambda: calls.append("release") or memory,
            start_session=lambda *_args: calls.append("start_session"),
            prepare_session_input=lambda _log: {},
            decide=lambda *_args, **_kwargs: {"stop_reason": "operator_stopped"})
        scene = {"scene_ref": {"path": "fixture"}, "episode": {"instruction": "fixture"}}
        observation = {"status": "confirmed", "turn_id": 1, "state": {}, "image_refs": [],
                       "camera_mapping": {}, "frame_timing": "current_explicit_step"}

        with TemporaryDirectory() as temporary:
            directory = Path(temporary) / "trial"

            def request(method, arguments):
                calls.append(method)
                self.assertEqual(arguments, {"scene_ref": scene["scene_ref"]})
                record = directory / "pre-scene-cuda-memory.json"
                self.assertEqual(json.loads(record.read_bytes()), memory)
                return {"reset_identity": scene, "observation": observation}

            client = SimpleNamespace(request=request)
            result = run_trial(runtime, client, scene, 11, [], directory, allowance=allowance)

        self.assertEqual(calls, ["audit", "release", "load_scene", "start_session", "audit"])
        self.assertEqual(result["version_id"], "saved")
