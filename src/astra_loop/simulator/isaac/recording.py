"""Durable paired images and optional playback for one Isaac scene load."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import math
import os
from pathlib import Path
from shutil import which
import subprocess
import uuid

from ...records import durable_record, reference


CAMERAS = {"scene": "overhead", "wrist": "wrist"}


def _link_frame(ref, path):
    try:
        os.link(ref["path"], path)
    except OSError:
        if path.exists():
            raise
        return None
    return {**ref, "path": str(path)}


class CameraRecording:
    def __init__(self, directory, *, trial_id, scene_ref, control_dt):
        self.directory = Path(directory).resolve()
        self.control_dt = float(control_dt)
        if not math.isfinite(self.control_dt) or self.control_dt <= 0:
            raise ValueError("Camera recording needs the simulator's positive native control interval")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.frames = self.directory / "frames"
        self.frames.mkdir()
        self.frame_count = self.expected_frame_count = 0
        self.terminal_frame_available = False
        self.errors = []
        self.finished = None
        self._observation_source = None
        self.start_ref = self._record("start.json", {
            "kind": "isaac_camera_recording_start",
            "trial_id": trial_id,
            "scene_ref": scene_ref,
            "control_dt_seconds": self.control_dt,
            "camera_sources": CAMERAS,
            "frames_directory": str(self.frames),
            "frame_zero": "first_controllable_observation_after_warmup",
            "following_frames": "native_control_steps_before_auto_reset",
        })

    def _record(self, name, value):
        path = self.directory / name
        durable_record(path, value)
        return reference(path)

    def capture(self, read_images, *, terminal=False):
        """Publish both views together or record the missing native sample."""
        if self.finished is not None:
            return
        step = self.expected_frame_count
        self.expected_frame_count += 1
        previous = self._observation_source
        self._observation_source = None
        previous_sources = previous[1] if previous is not None and previous[0] == step - 1 else {}
        try:
            import numpy as np
            from PIL import Image

            images = read_images()
            destination = self.frames / f"{step:08d}"
            staging = self.frames / f".{destination.name}-{uuid.uuid4().hex}.tmp"
            staging.mkdir()
            refs = {}
            sources = {}
            for camera, source in CAMERAS.items():
                pixels = np.asarray(images[source])
                if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
                    raise ValueError(f"{source} must be an HWC RGB uint8 camera frame")
                path = staging / f"{camera}.png"
                with Image.fromarray(pixels) as image:
                    pixel_digest = sha256(image.tobytes()).digest() if not terminal else None
                    saved = previous_sources.get(source)
                    ref = (_link_frame(saved[2], path)
                           if pixel_digest is not None and saved is not None
                           and saved[:2] == (pixels.shape, pixel_digest) else None)
                    if ref is None:
                        with path.open("xb") as stream:
                            image.save(stream, format="PNG", compress_level=4)
                            stream.flush()
                            os.fsync(stream.fileno())
                        ref = reference(path)
                refs[camera] = {**ref, "path": str(destination / path.name)}
                if pixel_digest is not None:
                    sources[source] = (pixels.shape, pixel_digest, refs[camera])
            durable_record(staging / "frame.json", {
                "native_step": step,
                "simulated_seconds_from_start": step * self.control_dt,
                "pre_auto_reset_terminal": bool(terminal),
                "images": refs,
            })
            staging.rename(destination)
        except Exception as error:
            self._capture_error(step, error, terminal)
        else:
            self.frame_count += 1
            self.terminal_frame_available |= bool(terminal)
            if not terminal:
                self._observation_source = step, sources

    def link_observation(self, step, source, pixels, path):
        """Share the exact published PNG for the same camera and native capture."""
        if self._observation_source is None or self._observation_source[0] != step:
            return None
        saved = self._observation_source[1].get(source)
        if saved is None:
            return None
        shape, digest, ref = saved
        if pixels.shape != shape or sha256(pixels.tobytes()).digest() != digest:
            return None
        return _link_frame(ref, path)

    def missing_frame(self, reason, *, terminal=False):
        if self.finished is None:
            step = self.expected_frame_count
            self.expected_frame_count += 1
            self._observation_source = None
            self._capture_error(step, RuntimeError(reason), terminal)

    def _capture_error(self, step, error, terminal):
        issue = {"native_step": step, "pre_auto_reset_terminal": bool(terminal),
                 "type": type(error).__name__, "message": str(error)}
        self.errors.append(issue)
        try:
            self._record(f"errors/{step:08d}.json", issue)
        except OSError:
            # The same disk failure can also prevent saving the error file.
            pass

    def summary(self):
        if self.finished is not None:
            return deepcopy(self.finished)
        return {"start_ref": deepcopy(self.start_ref), "status": "recording",
                "frames_directory": str(self.frames), "frame_count": self.frame_count,
                "expected_frame_count": self.expected_frame_count, "capture_error_count": len(self.errors),
                "terminal_frame_available": self.terminal_frame_available}

    def seal(self, end_reason, *, reached_end=False, expect_terminal_frame=False):
        """Finish capture promptly and leave playback encoding to the caller."""
        if self.finished is not None:
            return self.summary()
        result = self.summary()
        capture_complete = (self.frame_count > 0 and not self.errors
                            and (self.terminal_frame_available or not expect_terminal_frame))
        result.update(kind="isaac_camera_recording_completion",
                      status="complete" if reached_end and capture_complete else "partial",
                      end_reason=end_reason, reached_end=reached_end,
                      expected_terminal_frame=expect_terminal_frame,
                      capture_errors=deepcopy(self.errors),
                      media_status="pending" if self.frame_count and not self.errors else "unavailable",
                      media={})
        try:
            result["completion_ref"] = self._record("completion.json", result)
        except OSError as error:
            result["completion_error"] = str(error)
        self.finished = result
        return self.summary()

    def finish(self, end_reason, *, reached_end=False, expect_terminal_frame=False):
        self.seal(end_reason, reached_end=reached_end, expect_terminal_frame=expect_terminal_frame)
        if self.finished["media_status"] != "pending":
            return self.summary()
        media, errors = self._playback()
        playback = {"media_status": "available" if len(media) == len(CAMERAS) else "partial" if media else "unavailable",
                    "media": media, "encoding_errors": errors}
        self.finished.update(playback)
        try:
            self.finished["media_ref"] = self._record("playback.json", {
                "kind": "isaac_camera_playback", **playback,
                "start_ref": self.start_ref, "completion_ref": self.finished.get("completion_ref"),
            })
        except OSError as error:
            self.finished["media_record_error"] = str(error)
        return self.summary()

    def _playback(self):
        ffmpeg = which("ffmpeg")
        if ffmpeg is None:
            return {}, {"paired": "FFmpeg is not available on the worker PATH"}
        media, errors = {}, {}
        frame_rate = Fraction(1 / self.control_dt).limit_denominator()
        for camera in CAMERAS:
            destination = self.directory / f"{camera}.mp4"
            staging = self.directory / f".{camera}-{uuid.uuid4().hex}.mp4"
            command = [ffmpeg, "-nostdin", "-loglevel", "error", "-f", "image2",
                       "-framerate", str(frame_rate), "-start_number", "0",
                       "-i", f"frames/%08d/{camera}.png", "-frames:v", str(self.frame_count),
                       "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt",
                       "yuv420p", "-movflags", "+faststart", str(staging)]
            try:
                subprocess.run(command, cwd=self.directory, capture_output=True, text=True, errors="replace",
                               check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                with staging.open("rb+") as stream:
                    if not os.fstat(stream.fileno()).st_size:
                        raise OSError(f"FFmpeg produced an empty {camera} video")
                    os.fsync(stream.fileno())
                staging.rename(destination)
                media[camera] = reference(destination)
            except (OSError, subprocess.CalledProcessError) as error:
                errors[camera] = (getattr(error, "stderr", "") or "").strip() or str(error)
        return media, errors


def configure_camera_recorder(cfg, capture_step):
    """Register with Isaac's pre-auto-reset post-step callback."""
    from isaaclab.managers import DatasetExportMode, RecorderManagerBaseCfg, RecorderTerm, RecorderTermCfg

    class CameraRecorderTerm(RecorderTerm):
        def record_post_step(self):
            capture_step(self._env)
            return None, None

    recorders = RecorderManagerBaseCfg(
        dataset_export_mode=DatasetExportMode.EXPORT_NONE,
        export_in_record_pre_reset=False,
    )
    recorders.camera_pair = RecorderTermCfg(class_type=CameraRecorderTerm)
    cfg.recorders = recorders
