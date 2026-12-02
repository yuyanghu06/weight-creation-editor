"""Dual-camera trial evidence tests without an Isaac process or a model."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.astra_loop.records import checked_reference, reference, write_record
from src.astra_loop.simulator.isaac.client import MAILBOX_PROTOCOL, MailboxClient, checked_reply
from src.astra_loop.simulator.isaac.recording import CameraRecording, configure_camera_recorder
from src.astra_loop.simulator.isaac.worker import BenchmarkWorker, OfficialBackend
from src.astra_loop.simulator.joint_targets import USD_JOINTS, measured_state
from src.astra_loop.simulator.scenes import load_scene
from src.astra_loop.trials.execute import run_trial


def camera_pair(step):
    return {
        "overhead": np.full((12, 16, 3), (28 + step * 17, 58 + step * 5, 145 - step * 8), dtype=np.uint8),
        "wrist": np.full((12, 16, 3), (134 - step * 15, 32 + step * 11, 51 + step * 8), dtype=np.uint8),
    }


class RecordingBackend:
    """A disposable worker backend with distinct frames after automatic reset."""

    control_dt = 1 / 30

    def __init__(self):
        self.camera_recording = None
        self.native_step = 0
        self.trial_id = None
        self.state = measured_state(USD_JOINTS, [0] * 6, [0] * 6, [(-2, 2)] * 6)

    def set_camera_recording(self, recording):
        self.camera_recording = recording

    def load_scene(self, scene):
        self.trial_id = scene["episode"]["trial_id"]
        self.native_step = 0
        return self.observe()

    def observe(self):
        return {"state": deepcopy(self.state), "images": camera_pair(self.native_step),
                "frame_timing": "current_explicit_step", "terminated": False, "truncated": False,
                "evaluator": {"trial_id": self.trial_id}}

    def step_absolute(self, targets):
        last_visible = self.observe()
        for self.native_step in range(1, 4):
            self.camera_recording.capture(lambda: camera_pair(self.native_step), terminal=self.native_step == 3)
        last_visible.update(terminated=True, frame_timing="pre_terminal_step")
        last_visible["evaluator"].update(end_source="official_evaluator", official_success=True,
                                         objects_in_bin=4, terminal_frames_available=False)
        self.native_step = 6
        return last_visible


class SingleStepRecordingBackend(RecordingBackend):
    """Capture one native frame and return an independent observation of it."""

    def step_absolute(self, targets):
        self.native_step += 1
        self.camera_recording.capture(lambda: camera_pair(self.native_step))
        return self.observe()


class CameraRecordingTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)
        root = Path(__file__).resolve().parents[1]
        scene_folder = root / "docs/astra-trials/run-2/config/scenes"
        self.scene = load_scene(reference(scene_folder / "trial-11.json"))
        self.next_scene = load_scene(reference(scene_folder / "trial-12.json"))
        self.backend = RecordingBackend()
        self.worker = BenchmarkWorker(self.backend, self.directory / "worker", {11: self.scene, 12: self.next_scene})

    def request(self, name, method, arguments=None):
        request = {"request_id": name, "method": method, "arguments": arguments or {}}
        return checked_reply(self.worker.dispatch(request), name)

    def terminal_trial(self):
        started = self.request("load", "load_scene", {"scene_ref": self.scene["scene_ref"]})
        self.assertEqual(started["camera_recording"]["frame_count"], 1)
        observed = self.request("observe", "observe")
        self.assertEqual(observed["camera_recording"]["frame_count"], 1)
        movement = {"targets": [0.3] * 6}
        finished = self.request("move", "step_absolute", movement)
        self.assertEqual(self.request("move", "step_absolute", movement), finished)
        self.assertEqual(self.backend.native_step, 6)
        self.assertTrue(finished["evaluator"]["official_success"])
        self.assertEqual(finished["observation"]["frame_timing"], "pre_terminal_step")
        recording = finished["camera_recording"]
        self.assertEqual(recording["start_ref"], started["camera_recording"]["start_ref"])
        checked_reference(recording["start_ref"])
        checked_reference(recording["completion_ref"])
        self.assertEqual(recording["frame_count"], 4)
        self.assertTrue(recording["terminal_frame_available"])
        return recording

    def test_records_native_pairs_through_terminal_without_extra_frames(self):
        recording = self.terminal_trial()
        frames = checked_reference(recording["start_ref"]).parent / "frames"
        self.assertEqual(len(list(frames.glob("*/scene.png"))), 4)
        self.assertEqual(len(list(frames.glob("*/wrist.png"))), 4)
        for step in range(4):
            for source, label in (("overhead", "scene"), ("wrist", "wrist")):
                with Image.open(frames / f"{step:08d}" / f"{label}.png") as image:
                    np.testing.assert_array_equal(np.asarray(image), camera_pair(step)[source])

    def load_single_step_scene(self):
        self.backend = SingleStepRecordingBackend()
        self.worker.backend = self.backend
        return self.request("load", "load_scene", {"scene_ref": self.scene["scene_ref"]})

    def step_once(self):
        return self.request("move", "step_absolute", {"targets": [0.3] * 6})

    def assert_observation_storage(self, reply, frame_step, observation_images, *,
                                   linked_sources=(), recording_images=None):
        observation = reply["observation"]
        if recording_images is None:
            recording_images = camera_pair(frame_step)
        observation_folder = self.worker.directory / "observations" / f"{observation['turn_id']:06d}"
        recording = reply["camera_recording"]
        frame_folder = checked_reference(recording["start_ref"]).parent / "frames" / f"{frame_step:08d}"
        frame_record = json.loads((frame_folder / "frame.json").read_text(encoding="utf-8"))
        self.assertEqual(frame_record["native_step"], frame_step)
        self.assertEqual(
            [(item["camera"], item["source_camera"]) for item in observation["image_refs"]],
            [("front", "overhead"), ("wrist", "wrist")],
        )
        for image in observation["image_refs"]:
            source = image["source_camera"]
            recording_name = "scene" if source == "overhead" else source
            recording_ref = frame_record["images"][recording_name]
            recording_path = checked_reference(recording_ref)
            observation_path = checked_reference(image)
            self.assertEqual(recording_path, frame_folder / f"{recording_name}.png")
            self.assertEqual(observation_path, observation_folder / f"{source}.png")
            self.assertEqual(os.path.samefile(recording_path, observation_path), source in linked_sources)
            if source in linked_sources:
                self.assertEqual(recording_ref["sha256"], image["sha256"])
            with Image.open(recording_path) as pixels:
                np.testing.assert_array_equal(np.asarray(pixels), recording_images[source])
            with Image.open(observation_path) as pixels:
                np.testing.assert_array_equal(np.asarray(pixels), observation_images[source])

    def test_same_step_pixels_keep_both_paths_and_share_storage(self):
        loaded = self.load_single_step_scene()
        shared = ("overhead", "wrist")
        self.assert_observation_storage(loaded, 0, camera_pair(0), linked_sources=shared)
        moved = self.step_once()
        self.assert_observation_storage(moved, 1, camera_pair(1), linked_sources=shared)
        observed = self.request("observe", "observe")
        self.assertEqual(observed["camera_recording"]["frame_count"], 2)
        self.assert_observation_storage(observed, 1, camera_pair(1))

    def test_one_pixel_difference_keeps_that_camera_independent(self):
        self.load_single_step_scene()
        observe = self.backend.observe

        def different_wrist():
            observed = observe()
            observed["images"]["wrist"][0, 0, 0] ^= np.uint8(1)
            return observed

        with patch.object(self.backend, "observe", side_effect=different_wrist):
            reply = self.step_once()
        self.assert_observation_storage(reply, 1, different_wrist()["images"], linked_sources=("overhead",))

    def test_extra_capture_does_not_share_an_ambiguous_frame(self):
        self.load_single_step_scene()
        capture = self.backend.camera_recording.capture

        def two_frames(read_images, *, terminal=False):
            capture(read_images, terminal=terminal)
            capture(read_images, terminal=terminal)

        with patch.object(self.backend.camera_recording, "capture", side_effect=two_frames):
            reply = self.step_once()
        self.assertEqual(reply["camera_recording"]["frame_count"], 3)
        self.assert_observation_storage(reply, 1, camera_pair(1))
        self.assert_observation_storage(reply, 2, camera_pair(1), recording_images=camera_pair(1))

    def test_missing_capture_does_not_share_the_previous_identical_frame(self):
        self.load_single_step_scene()
        recording = self.backend.camera_recording
        observe = self.backend.observe

        def unchanged_image():
            observed = observe()
            observed["images"] = camera_pair(0)
            return observed

        with patch.object(self.backend, "observe", side_effect=unchanged_image), patch.object(
            recording, "capture", side_effect=lambda _read: recording.missing_frame("fixture omitted frame"),
        ):
            reply = self.step_once()
        self.assertEqual(reply["camera_recording"]["expected_frame_count"], 2)
        self.assertEqual(reply["camera_recording"]["capture_error_count"], 1)
        self.assert_observation_storage(reply, 0, camera_pair(0))

    def test_failed_link_writes_an_independent_png(self):
        self.load_single_step_scene()
        with patch("src.astra_loop.simulator.isaac.recording.os.link", side_effect=OSError("fixture link denial")) as link:
            reply = self.step_once()
        self.assertEqual(link.call_count, 2)
        self.assert_observation_storage(reply, 1, camera_pair(1))

    def test_pre_terminal_observation_keeps_its_own_files(self):
        self.request("load", "load_scene", {"scene_ref": self.scene["scene_ref"]})
        reply = self.step_once()
        self.assertEqual(reply["observation"]["frame_timing"], "pre_terminal_step")
        self.assertTrue(reply["evaluator"]["official_success"])
        self.assertTrue(reply["camera_recording"]["terminal_frame_available"])
        self.assert_observation_storage(reply, 0, camera_pair(0))
        self.assert_observation_storage(reply, 3, camera_pair(0))

    def make_test_recording(self, name):
        return CameraRecording(self.directory / name, trial_id=11,
                               scene_ref=self.scene["scene_ref"], control_dt=1 / 30)

    def assert_native_frame(self, recording, step, images, *, terminal=False):
        folder = recording.frames / f"{step:08d}"
        frame = json.loads((folder / "frame.json").read_text(encoding="utf-8"))
        self.assertEqual(frame["native_step"], step)
        self.assertAlmostEqual(frame["simulated_seconds_from_start"], step / 30)
        self.assertIs(frame["pre_auto_reset_terminal"], terminal)
        self.assertEqual(set(frame["images"]), {"scene", "wrist"})
        paths = {}
        for camera, source in (("scene", "overhead"), ("wrist", "wrist")):
            path = checked_reference(frame["images"][camera])
            self.assertEqual(path, folder / f"{camera}.png")
            with Image.open(path) as pixels:
                np.testing.assert_array_equal(np.asarray(pixels), images[source])
            paths[source] = path
        return paths

    def test_repeated_native_frames_keep_numbered_files_and_share_current_observation(self):
        images = camera_pair(0)
        with patch(f"{__name__}.camera_pair", return_value=images), patch(
            "src.astra_loop.simulator.isaac.recording.os.link", wraps=os.link,
        ) as link:
            loaded = self.load_single_step_scene()
            moved = self.step_once()
            moved_again = self.request("move-again", "step_absolute", {"targets": [0.3] * 6})

        recording = self.backend.camera_recording
        self.assertEqual(moved_again["camera_recording"]["frame_count"], 3)
        self.assertEqual(moved_again["camera_recording"]["expected_frame_count"], 3)
        self.assertEqual(moved_again["camera_recording"]["capture_error_count"], 0)
        paths = [self.assert_native_frame(recording, step, images) for step in range(3)]
        for source in images:
            self.assertTrue(os.path.samefile(paths[0][source], paths[1][source]))
            self.assertTrue(os.path.samefile(paths[1][source], paths[2][source]))
        link_sources = {Path(dst): Path(src) for (src, dst), _ in link.call_args_list}
        for step, reply in enumerate((loaded, moved, moved_again)):
            self.assert_observation_storage(reply, step, images, linked_sources=images, recording_images=images)
            for observation in reply["observation"]["image_refs"]:
                self.assertEqual(link_sources[Path(observation["path"])], paths[step][observation["source_camera"]])

    def test_temporal_sharing_requires_same_camera_pixels_and_shape(self):
        recording = self.make_test_recording("different-frames")
        images = camera_pair(0)
        recording.capture(lambda: images)
        changed_pixel = images["overhead"].copy()
        changed_pixel[0, 0, 0] ^= np.uint8(1)
        recordings = (
            {**images, "overhead": changed_pixel},
            {"overhead": changed_pixel, "wrist": images["wrist"].reshape((16, 12, 3))},
            {"overhead": images["wrist"].reshape((16, 12, 3)), "wrist": changed_pixel},
        )
        first = self.assert_native_frame(recording, 0, images)
        for frames in recordings:
            recording.capture(lambda: frames)
        second, third, fourth = (self.assert_native_frame(recording, step, frames)
                                 for step, frames in enumerate(recordings, 1))
        self.assertFalse(os.path.samefile(first["overhead"], second["overhead"]))
        self.assertTrue(os.path.samefile(first["wrist"], second["wrist"]))
        self.assertTrue(os.path.samefile(second["overhead"], third["overhead"]))
        self.assertFalse(os.path.samefile(second["wrist"], third["wrist"]))
        self.assertFalse(os.path.samefile(third["wrist"], fourth["overhead"]))
        self.assertFalse(os.path.samefile(third["overhead"], fourth["wrist"]))
        self.assertEqual(recording.summary()["frame_count"], 4)

    def test_temporal_sharing_starts_fresh_after_missing_or_failed_capture(self):
        images = camera_pair(0)
        for reason in ("missing", "failed"):
            with self.subTest(reason=reason):
                recording = self.make_test_recording(reason)
                recording.capture(lambda: images)
                if reason == "missing":
                    recording.missing_frame("fixture omitted native frame")
                else:
                    recording.capture(lambda: {**images, "wrist": None})
                recording.capture(lambda: images)
                recording.capture(lambda: images)

                first = self.assert_native_frame(recording, 0, images)
                third = self.assert_native_frame(recording, 2, images)
                fourth = self.assert_native_frame(recording, 3, images)
                self.assertFalse((recording.frames / "00000001").exists())
                summary = recording.summary()
                self.assertEqual(summary["frame_count"], 3)
                self.assertEqual(summary["expected_frame_count"], 4)
                self.assertEqual(summary["capture_error_count"], 1)
                for source in images:
                    self.assertFalse(os.path.samefile(first[source], third[source]))
                    self.assertTrue(os.path.samefile(third[source], fourth[source]))

    def test_terminal_native_capture_stays_independent_even_with_identical_pixels(self):
        recording = self.make_test_recording("terminal-native-frame")
        images = camera_pair(0)
        recording.capture(lambda: images)
        recording.capture(lambda: images, terminal=True)
        first = self.assert_native_frame(recording, 0, images)
        terminal = self.assert_native_frame(recording, 1, images, terminal=True)
        for source in images:
            self.assertFalse(os.path.samefile(first[source], terminal[source]))
            target = self.directory / f"terminal-{source}.png"
            self.assertIsNone(recording.link_observation(1, source, images[source], target))
            self.assertFalse(target.exists())
        summary = recording.summary()
        self.assertEqual(summary["frame_count"], 2)
        self.assertTrue(summary["terminal_frame_available"])

    def test_temporal_link_failure_writes_an_independent_numbered_frame(self):
        recording = self.make_test_recording("denied-native-link")
        images = camera_pair(0)
        recording.capture(lambda: images)
        with patch("src.astra_loop.simulator.isaac.recording.os.link", side_effect=OSError("fixture denial")) as link:
            recording.capture(lambda: images)
        self.assertEqual(link.call_count, 2)
        recording.capture(lambda: images)
        first = self.assert_native_frame(recording, 0, images)
        second = self.assert_native_frame(recording, 1, images)
        third = self.assert_native_frame(recording, 2, images)
        for source in images:
            self.assertFalse(os.path.samefile(first[source], second[source]))
            self.assertTrue(os.path.samefile(second[source], third[source]))
        self.assertEqual(recording.summary()["frame_count"], 3)
        self.assertEqual(recording.summary()["capture_error_count"], 0)

    def test_stale_finalize_cannot_seal_recording_for_the_next_scene(self):
        first = self.request("load-first", "load_scene", {"scene_ref": self.scene["scene_ref"]})["camera_recording"]
        second = self.request("load-next", "load_scene", {"scene_ref": self.next_scene["scene_ref"]})["camera_recording"]
        first_directory = checked_reference(first["start_ref"]).parent
        second_directory = checked_reference(second["start_ref"]).parent
        self.assertNotEqual(first_directory, second_directory)
        old_completion = json.loads((first_directory / "completion.json").read_text(encoding="utf-8"))
        self.assertEqual(old_completion["end_reason"], "scene_reloaded")
        stale_arguments = {"end_reason": "operator_stopped", "recording_start_ref": first["start_ref"]}
        with self.assertRaises(RuntimeError):
            self.request("stale-finalize", "finalize_camera_recording", stale_arguments)
        after = self.request("observe-next", "observe")["camera_recording"]
        self.assertTrue(self.worker.active)
        self.assertEqual(second, after)
        self.assertFalse((second_directory / "completion.json").exists())
        self.assertTrue((first_directory / "frames" / "00000000" / "scene.png").is_file())

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and FFprobe are required to decode MP4")
    def test_terminal_trial_links_both_native_rate_clips_and_excludes_reset_scene(self):
        calls = []

        def request(method, arguments=None):
            calls.append(method)
            return self.request(f"request-{len(calls)}", method, arguments)

        client = SimpleNamespace(request=request, stop_event=None, uncertain=False)
        def decide(live_input, log, decision_id, **_kwargs):
            context = log.start_decision(decision_id, live_input)
            return log.finish_decision(context, {"stop_reason": "action_marker",
                "raw_head": {"motors": [0.3] * 6, "stop_logits": [-1, -1], "return_logit": -1}}, [])

        runtime = SimpleNamespace(
            version_id="fixture-version", identity={"model": "disposable"}, start_session=lambda *_: None,
            prepare_session_input=lambda _log: {
                "provenance": {"manuals": [], "images": []}, "messages": [], "turn_id": 1,
            },
            decide=decide,
        )
        result = run_trial(runtime, client, self.scene, 11, [], self.directory / "trial")
        self.assertEqual(result["end_source"], "official_evaluator")
        self.assertEqual(calls, ["load_scene", "step_absolute", "finalize_camera_recording"])
        recording = result["camera_recording"]
        self.assertEqual(recording["media_status"], "available")
        self.assertTrue(recording["terminal_frame_available"])
        final = json.loads(checked_reference(result["result_ref"]).read_text(encoding="utf-8"))
        self.assertEqual(final["camera_recording"], recording)
        for source, label in (("overhead", "scene"), ("wrist", "wrist")):
            path = checked_reference(recording["media"][label])
            probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                    "-show_entries", "stream=r_frame_rate", "-of", "json", str(path)],
                                   check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(probe.stdout)["streams"][0]["r_frame_rate"], "30/1")
            decode = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo",
                                     "-pix_fmt", "rgb24", "-"], check=True, capture_output=True)
            decoded = np.frombuffer(decode.stdout, dtype=np.uint8).reshape((-1, 12, 16, 3))
            self.assertEqual(decoded.shape[0], 4)
            for index, frame in enumerate(decoded):
                np.testing.assert_allclose(frame.mean(axis=(0, 1)), camera_pair(index)[source][0, 0], atol=5)

    def test_official_recorder_reads_both_terminal_images_from_the_native_callback(self):
        import torch

        class RecorderTerm:
            def __init__(self, env):
                self._env = env

        isaac, managers = ModuleType("isaaclab"), ModuleType("isaaclab.managers")
        managers.DatasetExportMode = SimpleNamespace(EXPORT_NONE="disabled")
        managers.RecorderManagerBaseCfg = managers.RecorderTermCfg = SimpleNamespace
        managers.RecorderTerm = RecorderTerm
        cfg = SimpleNamespace()
        backend = OfficialBackend.__new__(OfficialBackend)
        recording = CameraRecording(self.directory / "hook-recording", trial_id=11,
                                    scene_ref=self.scene["scene_ref"], control_dt=1 / 30)
        backend.set_camera_recording(recording)
        with patch.dict(sys.modules, {"isaaclab": isaac, "isaaclab.managers": managers}):
            configure_camera_recorder(cfg, backend._record_camera_step)

        env = SimpleNamespace(reset_buf=[True], obs_buf={"visual": {
            "rgb_" + camera: torch.from_numpy(image).unsqueeze(0) for camera, image in camera_pair(3).items()
        }})
        callback = cfg.recorders.camera_pair.class_type(env)
        self.assertEqual(callback.record_post_step(), (None, None))
        self.assertEqual(cfg.recorders.dataset_export_mode, "disabled")
        frame = recording.frames / "00000000"
        self.assertTrue(json.loads((frame / "frame.json").read_text(encoding="utf-8"))["pre_auto_reset_terminal"])
        for source, label in (("overhead", "scene"), ("wrist", "wrist")):
            with Image.open(frame / f"{label}.png") as image:
                np.testing.assert_array_equal(np.asarray(image), camera_pair(3)[source])

    def test_cancelled_trial_links_capture_and_keeps_raw_frames_without_ffmpeg(self):
        event = threading.Event()
        calls = []
        clock = [100.0]

        def request(method, arguments=None):
            calls.append(method)
            if method == "finalize_camera_recording":
                clock[0] += 12.0
            return self.request(f"request-{len(calls)}", method, arguments)

        client = SimpleNamespace(request=request, stop_event=None, uncertain=False)
        runtime = SimpleNamespace(version_id="fixture-version", identity={"model": "disposable"},
                                  start_session=lambda *_: event.set())
        with patch.dict(os.environ, {"PATH": ""}):
            result = run_trial(runtime, client, self.scene, 11, [], self.directory / "trial",
                               stop_event=event, clock=lambda: clock[0])
        self.assertEqual(result["end_source"], "operator_stopped")
        self.assertEqual(result["elapsed_wall_seconds"], 0.0)
        self.assertEqual(calls, ["load_scene", "finalize_camera_recording"])
        self.assertTrue(self.worker.active)
        recording = result["camera_recording"]
        self.assertEqual(recording["status"], "partial")
        self.assertEqual(recording["frame_count"], 1)
        self.assertFalse(recording["terminal_frame_available"])
        self.assertFalse(recording.get("media"))
        frames = checked_reference(recording["start_ref"]).parent / "frames" / "00000000"
        self.assertTrue((frames / "scene.png").is_file())
        self.assertTrue((frames / "wrist.png").is_file())
        final = json.loads(checked_reference(result["result_ref"]).read_text(encoding="utf-8"))
        self.assertEqual(final["camera_recording"], recording)
        repeated = self.request("finalize-again", "finalize_camera_recording",
                                {"end_reason": "closed", "recording_start_ref": recording["start_ref"]})
        self.assertEqual(recording["completion_ref"], repeated["completion_ref"])

    def test_finalize_wait_failure_preserves_recording_and_known_movement_state(self):
        for reason in ("stopped", "worker-exited"):
            with self.subTest(reason=reason):
                self.check_finalize_wait_failure(reason)

    def check_finalize_wait_failure(self, reason):
        mailbox = self.directory / reason
        (mailbox / "requests").mkdir(parents=True)
        (mailbox / "replies").mkdir()
        write_record(mailbox / "ready.json",
                     {"protocol": MAILBOX_PROTOCOL, "pid": 4321, "native_creation": "fixture"})
        trial_stop = threading.Event()
        waits = []

        def poll(_seconds):
            self.assertFalse(waits, "Recording finalization should exit on the next wait check")
            waits.append(reason)
            if reason == "stopped":
                trial_stop.set()

        with MailboxClient(mailbox) as client:
            mailbox_request = client.request

            def request(method, arguments=None):
                if method == "load_scene":
                    return self.request(f"load-{reason}", method, arguments)
                self.assertEqual(method, "finalize_camera_recording")
                return mailbox_request(method, arguments, request_id="finalize")

            client.request = request
            runtime = SimpleNamespace(version_id="fixture-version", identity={"model": "disposable"},
                                      start_session=lambda *_: None, prepare_session_input=lambda _log: {},
                                      decide=lambda *_args, **_kwargs: {"stop_reason": "fixture_finished"})
            with patch("src.astra_loop.simulator.isaac.client.time.sleep", side_effect=poll), patch(
                "src.astra_loop.simulator.isaac.client.verified_worker_process",
                side_effect=lambda _pid, _birth: not (reason == "worker-exited" and waits),
            ):
                result = run_trial(runtime, client, self.scene, 11, [], mailbox / "trial", stop_event=trial_stop)
            self.assertFalse(client.uncertain)
        self.assertEqual(waits, [reason])
        self.assertEqual(result["end_source"], "fixture_finished")
        self.assertTrue(result.get("camera_recording_finalize_error"))
        recording = result["camera_recording"]
        prefix = checked_reference(recording["start_ref"]).parent / "frames" / "00000000"
        self.assertTrue((prefix / "scene.png").is_file())
        self.assertTrue((prefix / "wrist.png").is_file())
        finalization = json.loads((mailbox / "requests" / "finalize.json").read_text(encoding="utf-8"))
        self.assertEqual(finalization["arguments"]["recording_start_ref"], recording["start_ref"])
        self.assertFalse((mailbox / "replies" / "finalize.json").exists())
        self.assertTrue(checked_reference(result["result_ref"]).is_file())


if __name__ == "__main__":
    unittest.main()
