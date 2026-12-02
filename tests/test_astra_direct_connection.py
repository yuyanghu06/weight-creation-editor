from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from src.astra_loop.records import read_json
from src.astra_loop.simulator.isaac import direct
from src.astra_loop.simulator.isaac.client import UnknownReply, controller_client


class FixtureWorker:
    def __init__(self, directory):
        self.directory = directory / "worker-records"
        self.directory.mkdir()
        self.calls = []

    def info(self):
        return {"fixture": True}

    def dispatch(self, request):
        self.calls.append(request)
        request_id = request["request_id"]
        if request["method"] == "step_absolute" and not request["arguments"]:
            return {"request_id": request_id, "ok": False, "error": {
                "message": "Fixture movement requires targets", "execution_may_be_unknown": False,
            }}
        return {"request_id": request_id, "ok": True, "result": {
            "sequence": len(self.calls), "arguments": request["arguments"],
        }}


class DirectConnectionTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name).resolve()
        self.worker = FixtureWorker(self.directory)
        self.target = {"targets": [0.2, 0.1, -0.3, 0.0, 0.4, 0.5]}
        self.stop_worker = threading.Event()
        self.worker_errors = []
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_fixture)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and self.thread.is_alive():
            try:
                ready = read_json(self.directory / "ready.json")
            except (FileNotFoundError, PermissionError, json.JSONDecodeError):
                time.sleep(.005)
            else:
                self.assertEqual(ready["protocol"], direct.DIRECT_PROTOCOL)
                break
        else:
            self.fail(f"Direct fixture never became ready. Worker errors: {self.worker_errors}")

    def serve(self):
        try:
            direct.serve_direct(self.worker, self.directory, is_running=lambda: not self.stop_worker.is_set())
        except Exception as error:
            self.worker_errors.append(error)

    def stop_fixture(self):
        self.stop_worker.set()
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive(), "The direct fixture worker did not stop")
        self.assertEqual(self.worker_errors, [])

    @contextmanager
    def change_wire_message(self, matches, rewrite):
        send = direct._SocketLines.send

        def changed(stream, value):
            if matches(value):
                value = rewrite(value)
            return send(stream, value)

        with patch.object(direct._SocketLines, "send", new=changed):
            yield

    def change_wire_reply(self, request_id, rewrite):
        return self.change_wire_message(lambda value: value.get("request_id") == request_id and "ok" in value,
                                        rewrite)

    @staticmethod
    def drop_reply(_):
        raise OSError("Fixture lost the reply after the worker finished the command")

    def test_reply_archives_and_reused_ids_across_connections(self):
        request_id = "movement"
        asked = {"request_id": request_id, "method": "step_absolute", "arguments": self.target}
        with direct.DirectClient(self.directory) as client:
            result = client.request("step_absolute", self.target, request_id=request_id)
            self.assertEqual(result, {"sequence": 1, "arguments": self.target})
            self.assertEqual(client.request("step_absolute", self.target, request_id=request_id), result)
            self.assertFalse((self.directory / "pending.json").exists())

        with direct.DirectClient(self.directory) as client:
            self.assertEqual(client.request("step_absolute", self.target, request_id=request_id), result)
            with self.assertRaises(ValueError):
                client.request("step_absolute", {"targets": [0.0] * 6}, request_id=request_id)
            self.assertEqual(client.request("info", request_id="read-after-conflict")["sequence"], 2)

        self.assertEqual(self.worker.calls[0], asked)
        self.assertEqual(len(self.worker.calls), 2)
        self.assertEqual(read_json(self.directory / "requests" / f"{request_id}.json"), asked)
        reply = read_json(self.directory / "replies" / f"{request_id}.json")
        self.assertEqual(reply, {"request_id": request_id, "ok": True, "result": result})

    def test_definite_rejection_keeps_connection_usable(self):
        with direct.DirectClient(self.directory) as client:
            with self.assertRaisesRegex(RuntimeError, "requires targets") as rejection:
                client.request("step_absolute", request_id="rejected")
            self.assertNotIsInstance(rejection.exception, UnknownReply)
            self.assertFalse(client.uncertain)
            self.assertFalse((self.directory / "pending.json").exists())
            self.assertEqual(client.request("step_absolute", self.target, request_id="valid")["sequence"], 2)

    def test_lost_movement_reply_blocks_replay_and_reattachment(self):
        request_id = "move-lost"
        with direct.DirectClient(self.directory) as client:
            with self.change_wire_reply(request_id, self.drop_reply):
                with self.assertRaises(UnknownReply):
                    client.request("step_absolute", self.target, request_id=request_id)
            self.assertTrue(client.uncertain)
            with self.assertRaises(UnknownReply):
                client.request("step_absolute", self.target, request_id="another-move")
        self.assertEqual(len(self.worker.calls), 1)
        self.assertEqual(read_json(self.directory / "pending.json"), self.worker.calls[0])
        self.assertTrue(read_json(self.directory / "replies" / f"{request_id}.json")["ok"])
        with self.assertRaises(UnknownReply):
            direct.DirectClient(self.directory)

    def test_mismatched_reply_is_not_a_confirmation(self):
        request_id = "move-mismatch"
        with direct.DirectClient(self.directory) as client:
            with self.change_wire_reply(request_id, lambda reply: {**reply, "request_id": "different-request"}):
                with self.assertRaises(UnknownReply):
                    client.request("step_absolute", self.target, request_id=request_id)
            self.assertTrue(client.uncertain)
        self.assertEqual(len(self.worker.calls), 1)
        self.assertEqual(read_json(self.directory / "pending.json")["request_id"], request_id)

    def test_wire_request_that_differs_from_pending_request_is_not_dispatched(self):
        request_id = "wire-request-mismatch"
        with direct.DirectClient(self.directory) as client:
            with self.change_wire_message(
                lambda value: value.get("request_id") == request_id and "method" in value,
                lambda request: {**request, "arguments": {"targets": [0.0] * 6}},
            ):
                with self.assertRaises(UnknownReply):
                    client.request("step_absolute", self.target, request_id=request_id)
            self.assertTrue(client.uncertain)
        self.assertEqual(self.worker.calls, [])
        self.assertFalse((self.directory / "requests" / f"{request_id}.json").exists())
        self.assertFalse((self.directory / "replies" / f"{request_id}.json").exists())
        self.assertEqual(read_json(self.directory / "pending.json")["arguments"], self.target)

    def test_archived_request_without_reply_is_never_dispatched_again(self):
        request_id = "incomplete"
        asked = {"request_id": request_id, "method": "step_absolute", "arguments": self.target}
        (self.directory / "requests" / f"{request_id}.json").write_text(
            json.dumps(asked), encoding="utf-8",
        )
        with direct.DirectClient(self.directory) as client:
            with self.assertRaises(UnknownReply):
                client.request("step_absolute", self.target, request_id=request_id)
            self.assertTrue(client.uncertain)
        self.assertEqual(self.worker.calls, [])
        self.assertEqual(read_json(self.directory / "pending.json"), asked)
        with self.assertRaises(UnknownReply):
            direct.DirectClient(self.directory)

    def test_lost_recording_reply_leaves_arm_position_known(self):
        with direct.DirectClient(self.directory) as client:
            with self.change_wire_reply("camera-lost", self.drop_reply):
                with self.assertRaises(RuntimeError) as lost:
                    client.request("finalize_camera_recording", request_id="camera-lost")
            self.assertNotIsInstance(lost.exception, UnknownReply)
            self.assertFalse(client.uncertain)
        self.assertEqual([call["method"] for call in self.worker.calls], ["finalize_camera_recording"])

    def test_attachment_and_pickup_do_not_enumerate_history(self):
        archives = {self.directory / "requests", self.directory / "replies"}
        for index in range(512):
            for archive in archives:
                (archive / f"historical-{index}.json").write_text("{}", encoding="utf-8")

        scandir = os.scandir

        def fail_on_archive_walk(path="."):
            if isinstance(path, (str, Path)) and Path(path).resolve() in archives:
                self.fail(f"The command path scanned an archive: {path}")
            return scandir(path)

        with patch.object(os, "scandir", side_effect=fail_on_archive_walk):
            with controller_client(self.directory) as client:
                self.assertIsInstance(client, direct.DirectClient)
                self.assertEqual(client.request("step_absolute", self.target, request_id="new-move")["sequence"], 1)


if __name__ == "__main__":
    unittest.main()
