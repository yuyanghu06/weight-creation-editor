"""Connect to a live Isaac worker without replaying unconfirmed commands."""
from __future__ import annotations
import json
import os
from pathlib import Path
import time
import uuid

from src.pretraining.control import native_creation

from ...records import canonical, read_json, reference


PROTOCOL_TAG = "SO101_JSON:"
MAILBOX_PROTOCOL = "astra-isaac-mailbox-v1"


def mailbox_request_id(value):
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
    if not isinstance(value, str) or not value or any(character not in alphabet for character in value):
        raise ValueError("Mailbox request_id must be a simple file identifier")
    return value


class UnknownReply(RuntimeError):
    pass


def checked_reply(reply, request_id):
    if reply.get("request_id") != request_id:
        raise UnknownReply("Simulator reply belongs to another request; no automatic resubmission")
    if not reply.get("ok"):
        error = reply.get("error", {})
        if error.get("execution_may_be_unknown"):
            raise UnknownReply(error.get("message", "Simulator command result is unknown"))
        raise RuntimeError(error.get("message", "Simulator operation failed"))
    return reply["result"]


class JsonLineClient:
    def __init__(self, reader, writer):
        self.reader, self.writer, self.uncertain = reader, writer, False

    def request(self, method, arguments=None, *, request_id=None):
        if self.uncertain:
            raise UnknownReply("An earlier missing reply blocks automatic new commands")
        request_id = request_id or uuid.uuid4().hex
        request = {"request_id": request_id, "method": method, "arguments": arguments or {}}
        try:
            self.writer.write(PROTOCOL_TAG + canonical(request) + "\n")
            self.writer.flush()
            while True:
                line = self.reader.readline()
                if not line:
                    raise UnknownReply("Simulator stdio ended before its reply; no automatic command replay")
                if line.startswith(PROTOCOL_TAG):
                    return checked_reply(json.loads(line[len(PROTOCOL_TAG):]), request_id)
        except (UnknownReply, OSError, json.JSONDecodeError, KeyboardInterrupt):
            self.uncertain = True
            raise


class MailboxClient:
    """Attach to Root's live worker without starting or replacing that worker."""
    def __init__(self, session_directory, *, stop_event=None, protocol=MAILBOX_PROTOCOL, check_worker=False):
        self.check_worker = check_worker
        self.directory = Path(session_directory).resolve()
        self.ready = read_json(self.directory / "ready.json")
        if self.ready.get("protocol") != protocol:
            raise ValueError("This directory does not have the requested mailbox protocol")
        if any(not (self.directory / "replies" / path.name).exists()
               for path in (self.directory / "requests").glob("*.json")):
            raise UnknownReply("An earlier request still lacks a reply; inspect it before attaching a new controller")
        self.stop_event, self.uncertain = stop_event, False
        self.token = uuid.uuid4().hex
        self.lock = self.directory / "controller.lock"
        with self.lock.open("x", encoding="utf-8") as stream:
            stream.write(self.token)
        self.closed = False

    def request(self, method, arguments=None, *, request_id=None):
        if self.closed or self.uncertain:
            raise UnknownReply("Controller is closed or an earlier reply is unknown; no automatic replay")
        request_id = mailbox_request_id(request_id or uuid.uuid4().hex)
        request = {"request_id": request_id, "method": method, "arguments": arguments or {}}
        request_path = self.directory / "requests" / (request_id + ".json")
        reply_path = self.directory / "replies" / (request_id + ".json")
        if request_path.exists():
            if read_json(request_path) != request:
                raise ValueError("An existing request ID belongs to another operation")
        else:
            staging = request_path.with_name(request_path.name + ".tmp-" + self.token)
            with staging.open("x", encoding="utf-8") as stream:
                stream.write(canonical(request))
            staging.rename(request_path)
        recording_only = method == "finalize_camera_recording"
        try:
            while not reply_path.exists():
                if self.stop_event is not None and self.stop_event.is_set():
                    if recording_only:
                        raise RuntimeError("Stopped waiting for camera playback; saved frames remain available")
                    raise UnknownReply("Stopped waiting for a simulator reply; the issued command must not be replayed")
                if (recording_only or self.check_worker) and not verified_worker_process(
                        self.ready.get("pid"), self.ready.get("native_creation")):
                    if recording_only:
                        raise RuntimeError("Isaac exited before camera playback finished; saved frames remain available")
                    raise UnknownReply("The verified worker exited before replying; no automatic request replay")
                # Waiting only reads files; it never advances simulated time.
                time.sleep(.05)
            return checked_reply(read_json(reply_path), request_id)
        except (UnknownReply, OSError, json.JSONDecodeError, KeyboardInterrupt):
            self.uncertain = True
            raise

    def close(self):
        if not self.closed:
            if self.lock.exists() and self.lock.read_text(encoding="utf-8") == self.token:
                self.lock.unlink()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def verified_worker_process(pid, birth):
    if not isinstance(birth, str) or not birth:
        return False
    try:
        if os.name != "nt":
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            return state != "Z" and native_creation(pid) == birth
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            exit_code = wintypes.DWORD()
            return (bool(kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code))) and exit_code.value == 259
                    and native_creation(pid, handle) == birth)
        finally:
            kernel.CloseHandle(handle)
    except OSError:
        return False


def controller_client(session_directory):
    from .direct import DIRECT_PROTOCOL, DirectClient

    ready = read_json(Path(session_directory) / "ready.json")
    if ready.get("protocol") == DIRECT_PROTOCOL:
        return DirectClient(session_directory)
    return MailboxClient(session_directory, check_worker=True)


def attached_simulator(client, config, scenes):
    from .direct import DIRECT_PROTOCOL

    ready = client.ready
    protocol = ready.get("protocol")
    session_id, pid = ready.get("session_id"), ready.get("pid")
    records = (client.directory / "worker-records").resolve()
    info = ready.get("info", {})
    refs = {str(trial): scene["scene_ref"] for trial, scene in scenes.items()}
    if (protocol not in (MAILBOX_PROTOCOL, DIRECT_PROTOCOL) or not isinstance(session_id, str) or not session_id
            or type(pid) is not int or pid <= 0 or not records.is_dir() or ready.get("worker_records") != str(records)
            or info.get("benchmark_commit") != config["benchmark"]["commit"] or info.get("scene_refs") != refs):
        raise ValueError("The ready Isaac worker must match the configured benchmark and saved scene files")
    birth = ready.get("native_creation")
    if not verified_worker_process(pid, birth):
        raise ValueError("The ready record's Isaac worker is no longer running with that process identity")
    identity = {"session_id": session_id, "pid": pid, "native_creation": birth, "directory": str(client.directory),
                "ready_ref": reference(client.directory / "ready.json")}
    if protocol == DIRECT_PROTOCOL:
        # The worker creates this folder when it records its first dispatch.
        fresh = not (records / "requests").exists()
    else:
        fresh = (not any((client.directory / "requests").glob("*.json"))
                 and not any((records / "requests").glob("*")))
    return identity, fresh
