"""Independent actual-handler checks on an ephemeral loopback fixture only."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import socket
import os
import hashlib
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import numpy as np

from src.astra_loop.runner import PilotService, create_server, read_config, main
from src.astra_loop.inspection_tools import CandidateManager
from src.astra_loop.run_logs import write_new_json
from tests.test_astra_loop_candidates import FakeRuntime, update

ROOT = Path(__file__).resolve().parents[1]


class Client:
    def __init__(self, server):
        self.base_url = f"http://127.0.0.1:{server.server_address[1]}"

    def request(self, path, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        request = Request(self.base_url + path, data=body, headers={"Content-Type": "application/json"},
                          method="GET" if body is None else "POST")
        try:
            with urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except HTTPError as error:
            return error.code, json.loads(error.read())


@contextmanager
def served(server):
    if server.server_address[0] != "127.0.0.1":
        raise AssertionError("Only the disposable loopback HTTP fixture is allowed")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield Client(server)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


class FakeRobot:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir()
        self.blocked, self.calls = False, []
        self.started, self.release = threading.Event(), threading.Event()
        self.block_run, self.unknown = False, False
        self.counters = dict.fromkeys(("runs", "resets", "motor_dispatches", "decisions", "joint_commands"), 0)

    def run_case(self, run_id, case, version_id, stop_event):
        self.calls.append((run_id, case["case_id"], version_id))
        self.counters["runs"] += 1
        self.counters["resets"] += 1
        self.started.set()
        if self.block_run and not self.release.wait(timeout=5):
            raise AssertionError("Test forgot to release its fake-only batch")
        if self.unknown:
            self.blocked = True
            raise RuntimeError("TEST ONLY: unknown movement was charged and must not replay")
        scores = [.2, .4] if version_id == "baseline" else [.4, .6]
        score = scores[0 if case["case_id"] == "eval-a" else 1] if case["role"] == "evaluation" else 0.
        status = "operator_stopped" if stop_event.is_set() else "model_stopped"
        result = {"run_id": run_id, "case_id": case["case_id"], "case_role": case["role"], "version_id": version_id,
                  "score": score if status == "model_stopped" else 0., "status": status}
        return {**result, "result_ref": write_new_json(self.directory / (run_id + ".json"), result)}


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="astra-ephemeral-http-only-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, mode="FULL", suffix="one"):
        root = self.root / suffix
        root.mkdir()
        runtime = FakeRuntime()
        robot = FakeRobot(root / "robot")
        manager = CandidateManager(runtime, root / "candidates", mode)
        config = {"trial_mode": mode, "live_enabled": mode != "UNSELECTED", "cases": [
            {"case_id": "practice", "role": "practice"}, {"case_id": "eval-a", "role": "evaluation"},
            {"case_id": "eval-b", "role": "evaluation"}, {"case_id": "confirm-a", "role": "confirmation"},
            {"case_id": "confirm-b", "role": "confirmation"}]}
        service = PilotService(config, runtime, robot, manager, root / "service")
        return service, runtime, robot, manager

    def post(self, client, request_id, operation, arguments=None):
        return client.request("/request", {"request_id": request_id, "operation": operation, "arguments": arguments or {}})

    def test_actual_http_namespace_persists_and_completed_requests_replay_without_reexecution(self):
        service, runtime, robot, manager = self.fixture()
        with served(create_server(service, port=0)) as client:
            code = "counter = 41"
            status, first = self.post(client, "set", "analysis", {"code": code})
            self.assertEqual(status, 200)
            self.assertTrue(first["ok"])
            increment = {"code": "assert counter == 41\ncounter += 1\nprint(counter)"}
            _, result = self.post(client, "increment", "analysis", increment)
            self.assertTrue(result["ok"])
            self.assertEqual(result["result"]["stdout"].strip(), "42")
            _, repeated = self.post(client, "increment", "analysis", increment)
            self.assertEqual(repeated, result)
            _, still42 = self.post(client, "prove-once", "analysis", {"code": "assert counter == 42"})
            self.assertTrue(still42["ok"])
            status, changed = self.post(client, "increment", "analysis", {"code": "counter = 1000"})
            self.assertEqual(status, 400)
            self.assertFalse(changed["ok"])
            _, current = client.request("/state")
            self.assertFalse(current["active"])
            self.assertEqual(robot.calls, [])
        self.assertTrue((service.directory / "requests/increment/started.json").is_file())
        self.assertTrue((service.directory / "requests/increment/result.json").is_file())

    def test_unselected_and_baseline_block_every_mutation_endpoint_including_namespace_save_edit(self):
        for mode in ("UNSELECTED", "BASELINE"):
            with self.subTest(mode=mode):
                service, runtime, robot, manager = self.fixture(mode, mode)
                before = runtime.read_weight("language.0.weight")
                operations = [("propose", {"id": "p", "updates": [update()]}),
                              ("scale", {"id": "s", "original_id": "p"}),
                              ("removals", {"prefix": "r", "source_id": "p", "seeds": list(range(10))}),
                              ("discard", {"id": "p"}), ("select", {"id": "p"}), ("accept", {"id": "baseline"}),
                              ("analysis", {"code": "save_edit('namespace-bypass', [{'name':'language.0.weight','column':1,'rows':[0],'deltas':[.25]}])"})]
                with served(create_server(service, port=0)) as client:
                    for index, (operation, arguments) in enumerate(operations):
                        _, response = self.post(client, f"deny-{index}", operation, arguments)
                        self.assertFalse(response["ok"], (mode, operation, response))
                    _, run = self.post(client, "deny-run", "run", {"run_id": "new", "case_id": "eval-a", "version_id": "p"})
                    self.assertFalse(run["ok"])
                self.assertEqual(manager.list(), [{"candidate_id": "baseline", "kind": "unchanged", "effective_changes": 0}])
                self.assertTrue(np.array_equal(runtime.read_weight("language.0.weight"), before))
                self.assertEqual(robot.calls, [])

    def test_active_batch_inprogress_ids_mutation_lock_and_cooperative_stop(self):
        service, runtime, robot, manager = self.fixture()
        robot.block_run = True
        responses = []
        with served(create_server(service, port=0)) as client:
            args = {"run_id": "one", "case_id": "eval-a", "version_id": "baseline"}
            request_thread = threading.Thread(target=lambda: responses.append(self.post(client, "running", "run", args)))
            request_thread.start()
            try:
                self.assertTrue(robot.started.wait(timeout=3))
                _, state = client.request("/state")
                self.assertTrue(state["active"])
                _, in_progress = self.post(client, "running", "run", args)
                self.assertEqual(in_progress, {"ok": False, "status": "in_progress_no_replay"})
                _, denied = self.post(client, "mutate-active", "propose", {"id": "x", "updates": [update()]})
                self.assertFalse(denied["ok"])
                _, analysis = self.post(client, "namespace-active", "analysis", {"code": "save_edit('x', [])"})
                self.assertFalse(analysis["ok"])
                self.assertEqual(len(robot.calls), 1)
                _, stopped = self.post(client, "stop", "stop")
                self.assertTrue(stopped["ok"])
                self.assertTrue(stopped["result"]["cooperative_stop_requested"])
            finally:
                robot.release.set()
                request_thread.join(timeout=3)
            self.assertFalse(request_thread.is_alive())
            self.assertTrue(responses[0][1]["ok"])
            self.assertEqual(responses[0][1]["result"]["status"], "operator_stopped")
            repeated = service.request("running", "run", args)
            self.assertEqual(repeated, responses[0][1])
            self.assertEqual(len(robot.calls), 1)

    def test_weight_activation_arrays_are_file_backed_copies_and_external_arrays_are_not_exposed(self):
        service, runtime, robot, manager = self.fixture()
        activation = robot.directory / "actual-fixture-row.npy"
        np.save(activation, np.array([.25, -.5], dtype=np.float32))
        outside = self.root / "outside.npy"
        np.save(outside, np.array([999], dtype=np.float32))
        with served(create_server(service, port=0)) as client:
            _, weight = self.post(client, "weight", "read_weight", {"name": "language.0.weight"})
            self.assertTrue(weight["ok"])
            info = weight["result"]
            copied = np.load(info["array_ref"]["path"], allow_pickle=False)
            self.assertEqual(info["shape"], [12, 8])
            self.assertTrue(np.array_equal(copied, runtime.read_weight("language.0.weight")))
            copied[:] = 123
            self.assertFalse(np.array_equal(copied, runtime.read_weight("language.0.weight")))
            _, row = self.post(client, "activation", "read_activation", {"name": str(activation)})
            self.assertTrue(row["ok"])
            self.assertTrue(np.array_equal(np.load(row["result"]["array_ref"]["path"], allow_pickle=False), [.25, -.5]))
            _, refused = self.post(client, "outside", "read_activation", {"name": str(outside)})
            self.assertFalse(refused["ok"])

    def test_full_fixed_comparison_requires_two_evals_all13_versions_and_separate_frozen_confirmation(self):
        service, runtime, robot, manager = self.fixture()
        request_index = 0
        with served(create_server(service, port=0)) as client:
            def call(operation, arguments=None, ok=True):
                nonlocal request_index
                request_index += 1
                _, response = self.post(client, f"r{request_index:03d}", operation, arguments)
                self.assertEqual(response["ok"], ok, response)
                return response.get("result", response)
            def run(case_id, version):
                return call("run", {"run_id": f"run-{len(robot.calls):02d}", "case_id": case_id, "version_id": version})
            run("practice", "baseline")
            run("eval-a", "baseline")
            run("eval-b", "baseline")
            call("propose", {"id": "original", "updates": [update()]})
            call("scale", {"id": "too-early", "original_id": "original"}, ok=False)
            call("run", {"run_id": "new-id-cannot-repeat", "case_id": "eval-a", "version_id": "baseline"}, ok=False)
            run("eval-a", "original")
            run("eval-b", "original")
            call("scale", {"id": "scaled", "original_id": "original"})
            run("eval-a", "scaled")
            run("eval-b", "scaled")
            call("removals", {"prefix": "wrong-tie-source", "source_id": "scaled", "seeds": list(range(10))}, ok=False)
            call("removals", {"prefix": "drop", "source_id": "original", "seeds": list(range(10))})
            call("accept", {"id": "original"}, ok=False)
            for i in range(1, 11):
                run("eval-a", f"drop-{i:02d}")
                run("eval-b", f"drop-{i:02d}")
            self.assertEqual(len(robot.calls), 27)
            accepted = call("accept", {"id": "baseline"})
            self.assertEqual(accepted["accepted"], "baseline")
            self.assertTrue(np.array_equal(runtime.read_weight("language.0.weight"), np.ones((12, 8), dtype=np.float32)))
            self.assertTrue(manager.frozen)
            original_scores = service._scores("original")
            run("confirm-a", "baseline")
            run("confirm-b", "baseline")
            self.assertEqual(len(robot.calls), 29)
            self.assertEqual(service._scores("original"), original_scores)
            self.assertEqual([r["score"] for r in service.results if r["case_role"] == "confirmation"], [0., 0.])
            call("propose", {"id": "second-cycle", "updates": [update()]}, ok=False)
            call("select", {"id": "original"}, ok=False)
            call("run", {"run_id": "extra-confirm", "case_id": "confirm-a", "version_id": "baseline"}, ok=False)
            self.assertEqual(len(robot.calls), 29)
            self.assertIn("baseline", {v["candidate_id"] for v in manager.list()})

    def test_unknown_result_saved_reply_and_new_ids_never_replay_or_refund(self):
        service, runtime, robot, manager = self.fixture()
        robot.unknown = True
        with served(create_server(service, port=0)) as client:
            args = {"run_id": "unknown", "case_id": "eval-a", "version_id": "baseline"}
            _, first = self.post(client, "unknown-request", "run", args)
            self.assertFalse(first["ok"])
            self.assertTrue(robot.blocked)
            _, repeat = self.post(client, "unknown-request", "run", args)
            self.assertEqual(repeat, first)
            _, other = self.post(client, "new-request", "run", {"run_id": "new", "case_id": "eval-b", "version_id": "baseline"})
            self.assertFalse(other["ok"])
            self.assertEqual(len(robot.calls), 1)
            self.assertEqual(robot.counters["runs"], 1)
            self.assertEqual(robot.counters["resets"], 1)
        with self.assertRaises(FileExistsError):
            PilotService(service.config, runtime, robot, manager, service.directory)

    def test_production_unselected_configuration_rejects_before_model_transport_listener_or_outputs(self):
        config_path = ROOT / "config/astra-loop-pilot.json"
        before = config_path.read_bytes()
        config = read_config(config_path)
        self.assertEqual(config["trial_mode"], "UNSELECTED")
        self.assertFalse(config["live_enabled"])
        self.assertTrue(all(v == 0 for v in config["caps"].values()))
        self.assertEqual(config["cases"], [])
        with patch("src.astra_loop.model_runtime.load_runtime", side_effect=AssertionError("No real model")), \
             patch("src.tools.CurlTransport", side_effect=AssertionError("No existing services")), \
             patch("src.astra_loop.runner.create_server", side_effect=AssertionError("No production listener")), \
             self.assertRaisesRegex(ValueError, "disabled"):
            main(["--config", str(config_path), "--ready", str(self.root / "no-ready"), "--ready-sha256", "none"])
        self.assertEqual(config_path.read_bytes(), before)

    def test_discarded_same_version_fastpath_never_reaches_robot_backend(self):
        service, runtime, robot, manager = self.fixture()
        with served(create_server(service, port=0)) as client:
            _, proposal = self.post(client, "propose", "propose", {"id": "discarded", "updates": [update()]})
            self.assertTrue(proposal["ok"])
            _, dropped = self.post(client, "discard", "discard", {"id": "discarded"})
            self.assertTrue(dropped["ok"])
            _, selected = self.post(client, "select", "select", {"id": "discarded"})
            self.assertFalse(selected["ok"])
            # Simulate a stale runtime label; run must validate eligibility even
            # when its ordinary same-version branch would skip apply().
            runtime.version_id = "discarded"
            _, run = self.post(client, "run", "run", {"run_id": "stale-label", "case_id": "eval-a", "version_id": "discarded"})
            self.assertFalse(run["ok"])
            self.assertIn("discarded", run["error"])
            self.assertEqual(robot.calls, [])

    def test_failed_partial_weights_block_same_baseline_run_namespace_and_select_but_stop_works(self):
        service, runtime, robot, manager = self.fixture()
        manager.propose("partial", [update(column=0, rows=[0], deltas=[.25]),
            update(name="language.1.weight", column=0, rows=[0], deltas=[.25])])
        writes = []
        def faulty_writer(name, rows, columns, values):
            writes.append(name)
            if len(writes) == 2:
                raise RuntimeError("TEST ONLY second write failed")
            manager._write(name, rows, columns, values)
        manager.writer = faulty_writer
        with served(create_server(service, port=0)) as client:
            _, apply = self.post(client, "partial", "select", {"id": "partial"})
            self.assertFalse(apply["ok"])
            self.assertEqual(runtime.version_id, "baseline")
            self.assertEqual(runtime.read_weight("language.0.weight")[0, 0], 1.25)
            _, state = client.request("/state")
            self.assertTrue(state["unverified_weight_state"])
            self.assertFalse(state["weights_verified"])
            for request_id, operation, args in (("baseline-run", "run", {"run_id": "new", "case_id": "eval-a", "version_id": "baseline"}),
                    ("baseline-select", "select", {"id": "baseline"}),
                    ("new-edit", "analysis", {"code": "save_edit('new', [{'name':'language.0.weight','column':1,'rows':[0],'deltas':[.25]}])"})):
                _, response = self.post(client, request_id, operation, args)
                self.assertFalse(response["ok"])
                self.assertIn("unverified", response["error"])
            self.assertEqual(robot.calls, [])
            self.assertEqual(len(writes), 2)
            _, stopped = self.post(client, "stop-unverified", "stop")
            self.assertTrue(stopped["ok"])

    def stop_drain_main(self, active):
        from src.astra_loop import runner
        import msvcrt
        root = self.root / ("active-main" if active else "idle-main")
        (root / "config").mkdir(parents=True)
        lock_dir = root / "gpu-ownership-fixture"
        lock_dir.mkdir()
        (root / "environment.json").write_text(json.dumps({"base_url": "http://127.0.0.1:1"}), encoding="utf-8")
        config = {"trial_mode": "FULL", "live_enabled": True, "host": "127.0.0.1", "port": 0,
                  "output_directory": "new-output", "environment_spec": {"path": "environment.json"}, "manual_refs": [],
                  "caps": {"runs": 29, "motor_dispatches": 87, "decisions": 232, "resets": 29},
                  "per_run_caps": {"motor_dispatches": 3, "decisions": 8, "wall_seconds": 120},
                  "cases": [{"case_id": "eval-a", "role": "evaluation"}]}
        config_path = root / "config/fixture.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        runtime = FakeRuntime()
        ready, holder, errors, results = threading.Event(), {}, [], []
        actual_create = runner.create_server
        def create(service, host, port):
            server = actual_create(service, host, port)
            holder.update(service=service, server=server)
            self.assertFalse(server.daemon_threads)
            self.assertTrue(server.block_on_close)
            ready.set()
            return server
        def robot_factory(*args, **kwargs):
            robot = FakeRobot(args[4])
            robot.block_run = active
            holder["robot"] = robot
            return robot
        def execute():
            try:
                results.append(runner.main(["--config", str(config_path), "--ready", "DISPOSABLE_FIXTURE_ONLY", "--ready-sha256", "fixture"]))
            except BaseException as error:
                errors.append(error)
                ready.set()
        def is_lock_free():
            with (lock_dir / "training.lock").open("r+b") as stream:
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    return False
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            return True
        with patch.object(runner, "verify_live", return_value={"DISPOSABLE_TEST_INJECTION": True}), \
             patch("src.astra_loop.model_runtime.verify_checkpoint", return_value={"metadata": {"config": {"runs_directory": str(lock_dir)}}}), \
             patch("src.astra_loop.model_runtime.load_runtime", return_value=runtime), \
             patch("src.tools.CurlTransport", return_value=object()), \
             patch("src.astra_loop.robot_runtime.RobotExecutor", side_effect=robot_factory), \
             patch.object(runner, "create_server", side_effect=create):
            worker = threading.Thread(target=execute)
            worker.start()
            request_worker = None
            responses = []
            try:
                self.assertTrue(ready.wait(timeout=4))
                self.assertEqual(errors, [])
                client = Client(holder["server"])
                self.assertFalse(is_lock_free(), "The real shared lock helper must be held until after drain")
                if active:
                    request_worker = threading.Thread(target=lambda: responses.append(self.post(client, "active-run", "run", {
                        "run_id": "one", "case_id": "eval-a", "version_id": "baseline"})))
                    request_worker.start()
                    self.assertTrue(holder["robot"].started.wait(timeout=3))
                _, stop = self.post(client, "durable-stop", "stop")
                self.assertTrue(stop["ok"])
                service_dir = holder["service"].directory
                self.assertEqual(json.loads((service_dir / "requests/durable-stop/result.json").read_bytes()), stop)
                if active:
                    self.assertTrue(worker.is_alive())
                    self.assertFalse((service_dir / "ended.json").exists())
                    self.assertFalse(is_lock_free())
                    holder["robot"].release.set()
                    request_worker.join(timeout=4)
                    self.assertFalse(request_worker.is_alive())
                    self.assertTrue(responses[0][1]["ok"])
                    self.assertEqual(responses[0][1]["result"]["status"], "operator_stopped")
                    self.assertEqual(json.loads((service_dir / "requests/active-run/result.json").read_bytes()), responses[0][1])
                worker.join(timeout=5)
                self.assertFalse(worker.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(results, [0])
                ended = json.loads((service_dir / "ended.json").read_bytes())
                self.assertEqual(ended["status"], "stopped")
                self.assertTrue(ended["stop_requested"] and ended["handlers_drained"] and ended["listener_closed"] and ended["serial_idle"])
                self.assertFalse(ended["active"])
                self.assertEqual(holder["service"].namespace, {})
                self.assertTrue(is_lock_free(), "Actual main must leave its ownership context after durable drain")
                with self.assertRaises(OSError):
                    socket.create_connection(holder["server"].server_address, timeout=.5)
                self.assertEqual(len(holder["robot"].calls), 1 if active else 0)
                if os.environ.get("ASTRA_A2_TEST_EVIDENCE_DIRECTORY"):
                    evidence = Path(os.environ["ASTRA_A2_TEST_EVIDENCE_DIRECTORY"]).resolve()
                    self.assertTrue(evidence.is_relative_to(ROOT / "milestones/astra-loop-pilot/tests"))
                    ended_bytes = (service_dir / "ended.json").read_bytes()
                    proof = {"fixture_only": True, "active_run_case": active,
                        "actual_production_main_return": results[0], "stop_response": stop,
                        "stop_response_equal_durable_request_result": True,
                        "run_response": responses[0][1] if active else None,
                        "run_response_equal_durable_request_result": True if active else None,
                        "exact_ended_receipt_utf8": ended_bytes.decode("utf-8"),
                        "ended_receipt_sha256": hashlib.sha256(ended_bytes).hexdigest(),
                        "non_daemon_request_handlers": not holder["server"].daemon_threads,
                        "server_close_blocks_for_handlers": holder["server"].block_on_close,
                        "serial_idle_after_drain": not holder["service"].serial.locked(),
                        "analysis_namespace_cleared_by_main": holder["service"].namespace == {},
                        "disposable_real_os_ownership_lock_released": is_lock_free(),
                        "listener_connection_refused_after_end": True,
                        "fake_backend_run_calls": len(holder["robot"].calls),
                        "real_model_gpu_robot_or_existing_service_actions": False,
                        "scope": "Actual main/serve/HTTP/OS-lock code with explicitly injected fake model/backend/authorization, temporary paths and ephemeral loopback port only."}
                    with (evidence / ("a2-stop-drain-active.json" if active else "a2-stop-drain-idle.json")).open("x", encoding="utf-8") as stream:
                        json.dump(proof, stream, indent=2)
                        stream.write("\n")
            finally:
                if "robot" in holder:
                    holder["robot"].release.set()
                if worker.is_alive() and "server" in holder:
                    holder["server"].shutdown()
                worker.join(timeout=4)
                if request_worker:
                    request_worker.join(timeout=3)

    def test_idle_stop_drains_response_closes_listener_returns_main_and_releases_fixture_ownership_lock(self):
        self.stop_drain_main(False)

    def test_active_stop_waits_run_and_http_receipts_then_ends_and_releases_fixture_ownership_lock(self):
        self.stop_drain_main(True)


if __name__ == "__main__":
    unittest.main()
