"""Send commands to a local Isaac worker without polling the request archive."""
from __future__ import annotations

from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import secrets
import select
import socket
import sys
import threading
import uuid

from src.pretraining.control import native_creation

from ...records import canonical, durable_record, read_json
from .client import UnknownReply, checked_reply, mailbox_request_id, verified_worker_process


DIRECT_PROTOCOL = "astra-isaac-direct-v1"
LOOPBACK = "127.0.0.1"
PENDING = "pending.json"


class _SocketLines:
    def __init__(self, connection):
        self.connection = connection
        self.buffer = bytearray()

    def send(self, value):
        self.connection.sendall((canonical(value) + "\n").encode("utf-8"))

    def receive(self, *, is_running=None):
        while True:
            newline = self.buffer.find(b"\n")
            if newline >= 0:
                line = self.buffer[:newline]
                del self.buffer[:newline + 1]
                return json.loads(line)
            if is_running is not None:
                if not is_running():
                    raise EOFError("The Isaac worker is stopping")
                if not select.select([self.connection], [], [], .05)[0]:
                    continue
            chunk = self.connection.recv(65536)
            if not chunk:
                raise EOFError("The Isaac connection closed before a complete message")
            self.buffer.extend(chunk)


def _request_id(request):
    if (not isinstance(request, dict) or set(request) != {"request_id", "method", "arguments"}
            or not isinstance(request["method"], str) or not request["method"]
            or not isinstance(request["arguments"], dict)):
        raise ValueError("Send an Isaac operation with JSON object arguments")
    return mailbox_request_id(request["request_id"])


def _require_definite_reply(reply, request_id):
    if not isinstance(reply, dict) or not isinstance(reply.get("ok"), bool):
        raise UnknownReply("Isaac returned a malformed reply")
    if reply.get("request_id") != request_id:
        raise UnknownReply("Isaac returned a reply for a different request")
    if reply["ok"]:
        if "result" not in reply:
            raise UnknownReply("Isaac's reply is missing its result")
    else:
        error = reply.get("error")
        if (not isinstance(error, dict) or not isinstance(error.get("message"), str)
                or not isinstance(error.get("execution_may_be_unknown"), bool)):
            raise UnknownReply("Isaac returned a malformed error reply")
        if error["execution_may_be_unknown"]:
            checked_reply(reply, request_id)


class DirectClient:
    """Keep one connection to Isaac, with a saved record of any in-flight command."""

    def __init__(self, session_directory):
        self.directory = Path(session_directory).resolve()
        self.ready = read_json(self.directory / "ready.json")
        if not isinstance(self.ready, dict) or self.ready.get("protocol") != DIRECT_PROTOCOL:
            raise ValueError("This directory does not have the direct Isaac protocol")
        pid, port = self.ready.get("pid"), self.ready.get("port")
        session_id, token = self.ready.get("session_id"), self.ready.get("token")
        if (type(pid) is not int or pid <= 0 or type(port) is not int or not 0 < port < 65536
                or not isinstance(session_id, str) or not session_id
                or not isinstance(token, str) or not token
                or not verified_worker_process(pid, self.ready.get("native_creation"))):
            raise ValueError("The ready record does not identify a live direct Isaac session")
        self.lock = self.directory / "controller.lock"
        self.pending = self.directory / PENDING
        self.lock_token = uuid.uuid4().hex
        self.connection = None
        self.closed = self.uncertain = False
        self._request_lock = threading.Lock()
        with self.lock.open("x", encoding="utf-8") as stream:
            stream.write(self.lock_token)
        try:
            if self.pending.exists():
                raise UnknownReply("An earlier Isaac request still lacks a confirmed reply")
            self.connection = socket.create_connection((LOOPBACK, port))
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.messages = _SocketLines(self.connection)
            self.messages.send({"session_id": session_id, "token": token})
            if self.messages.receive() != {"session_id": session_id}:
                raise ValueError("The direct connection did not confirm the verified Isaac session")
        except BaseException:
            self.close()
            raise

    def request(self, method, arguments=None, *, request_id=None):
        with self._request_lock:
            return self._request(method, arguments, request_id)

    def _request(self, method, arguments, request_id):
        if self.uncertain:
            raise UnknownReply("An earlier Isaac reply is unknown; no automatic replay")
        if self.closed:
            raise RuntimeError("The direct Isaac connection is closed")
        request = {"request_id": uuid.uuid4().hex if request_id is None else request_id,
                   "method": method, "arguments": {} if arguments is None else arguments}
        request_id = _request_id(request)
        fingerprint = canonical(request)
        request_path = self.directory / "requests" / f"{request_id}.json"
        reply_path = self.directory / "replies" / f"{request_id}.json"
        cached = request_path.exists()
        if cached and canonical(read_json(request_path)) != fingerprint:
            raise ValueError("An existing request ID belongs to another operation")
        durable_record(self.pending, request)
        recording_only = method == "finalize_camera_recording"
        try:
            if cached:
                reply = read_json(reply_path)
            else:
                self.messages.send(request)
                reply = self.messages.receive()
            _require_definite_reply(reply, request_id)
            self.pending.unlink()
        except (EOFError, OSError, ValueError, UnknownReply, KeyboardInterrupt) as error:
            self.uncertain = not recording_only
            self.close()
            if isinstance(error, KeyboardInterrupt):
                raise
            if recording_only:
                raise RuntimeError("Isaac did not confirm camera playback; saved frames remain available") from error
            if isinstance(error, UnknownReply):
                raise
            raise UnknownReply("Isaac did not confirm the request; no automatic replay") from error
        return checked_reply(reply, request_id)

    def close(self):
        if not self.closed:
            self.closed = True
            if self.connection is not None:
                self.connection.close()
            if self.lock.exists() and self.lock.read_text(encoding="utf-8") == self.lock_token:
                self.lock.unlink()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _archive_reply(worker, directory, request, request_id, serialize):
    request_path = directory / "requests" / f"{request_id}.json"
    reply_path = directory / "replies" / f"{request_id}.json"
    request_exists, reply_exists = request_path.exists(), reply_path.exists()
    if request_exists and canonical(read_json(request_path)) != canonical(request):
        return {"request_id": request_id, "ok": False, "error": {
            "message": "An existing request ID belongs to another operation", "execution_may_be_unknown": False}}
    if request_exists or reply_exists:
        if request_exists and reply_exists:
            return read_json(reply_path)
        return {"request_id": request_id, "ok": False, "error": {
            "message": "An earlier Isaac request still lacks a confirmed reply", "execution_may_be_unknown": True}}
    durable_record(request_path, request)
    with redirect_stdout(sys.stderr):
        reply = serialize(worker.dispatch(request))
    durable_record(reply_path, reply)
    return reply


def _serve_connection(messages, worker, directory, session_id, token, is_running, serialize):
    try:
        if messages.receive(is_running=is_running) != {"session_id": session_id, "token": token}:
            return False
        messages.send({"session_id": session_id})
    except (EOFError, OSError, ValueError):
        return False
    pending = directory / PENDING
    while is_running():
        try:
            request = messages.receive(is_running=is_running)
            request_id = _request_id(request)
            if canonical(read_json(pending)) != canonical(request):
                return False
        except (EOFError, OSError, ValueError):
            return False
        reply = _archive_reply(worker, directory, request, request_id, serialize)
        closed = request["method"] == "close" and reply["ok"]
        try:
            messages.send(reply)
        except OSError:
            return closed
        if closed:
            return True
    return False


def serve_direct(worker, session_directory, *, is_running=lambda: True, serialize=lambda value: value):
    """Wait for commands on Isaac's own thread and save each result before replying."""
    directory = Path(session_directory).resolve()
    (directory / "requests").mkdir(exist_ok=True)
    (directory / "replies").mkdir(exist_ok=True)
    session_id, token = uuid.uuid4().hex, secrets.token_hex()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((LOOPBACK, 0))
        listener.listen()
        durable_record(directory / "ready.json", {
            "protocol": DIRECT_PROTOCOL, "pid": os.getpid(), "native_creation": native_creation(os.getpid()),
            "session_id": session_id, "port": listener.getsockname()[1], "token": token,
            "worker_records": str(worker.directory), "info": worker.info(),
        })
        while is_running():
            if not select.select([listener], [], [], .05)[0]:
                continue
            connection, _ = listener.accept()
            with connection:
                if (directory / PENDING).exists():
                    continue
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                messages = _SocketLines(connection)
                if _serve_connection(messages, worker, directory, session_id, token, is_running, serialize):
                    return
