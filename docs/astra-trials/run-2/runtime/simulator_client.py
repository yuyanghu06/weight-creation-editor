"""Standard-library stdio or single-controller mailbox attachment to Run 2."""
from __future__ import annotations
import json
from pathlib import Path
import time
import uuid

from .benchmark_contract import PROTOCOL_TAG, canonical, read_json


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
    def __init__(self, session_directory, *, stop_event=None, protocol="run2-mailbox-v1"):
        self.directory = Path(session_directory).resolve()
        self.ready = read_json(self.directory / "ready.json")
        if self.ready.get("protocol") != protocol:
            raise ValueError("This directory is not a prepared Run 2 worker session")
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
        request_id = request_id or uuid.uuid4().hex
        if not request_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in request_id):
            raise ValueError("Mailbox request_id must be a simple file identifier")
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
        try:
            while not reply_path.exists():
                if self.stop_event is not None and self.stop_event.is_set():
                    raise UnknownReply("Stopped waiting for a simulator reply; the issued command must not be replayed")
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
