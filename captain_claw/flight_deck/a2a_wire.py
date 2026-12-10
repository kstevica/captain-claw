"""A2A (Agent2Agent) on the wire: what Flight Deck's A2A doors and its A2A
client share.

Two generations are in use. **v1.0** (JSON-RPC methods ``SendMessage``,
``GetTask`` …; parts told apart by their member — ``text``, ``raw``, ``url``,
``data``; enums such as ``ROLE_AGENT`` and ``TASK_STATE_COMPLETED``) and
**v0.3** (``message/send``, ``tasks/get`` …; ``kind`` on every object;
``agent``, ``completed``). A door answers each request in the generation it
was asked in: the method's name decides, and an ``A2A-Version`` header that
names neither is refused. Inside Flight Deck everything is v1.0;
:func:`legacy` gives an object's v0.3 shape and :func:`modern` reads one.

One card for both: :func:`card` puts v1.0's ``supportedInterfaces`` beside
v0.3's ``url`` / ``preferredTransport`` / ``protocolVersion`` and writes the
security schemes the v0.3 way (``type``), which the v1.0 SDKs convert as
they read. A request that asks for v1.0 (the header, or ``?A2A-Version=1.0``)
gets a pure v1.0 card.
"""

from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import re
import secrets
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any

V1 = "1.0"
V03 = "0.3"
VERSIONS = (V1, V03)
BINDING = "JSONRPC"
LEGACY_PROTOCOL_VERSION = "0.3.0"   # what v0.3 cards write
VERSION_HEADER = "A2A-Version"
CARD_PATH = "/.well-known/agent-card.json"
LEGACY_CARD_PATH = "/.well-known/agent.json"   # before v0.3
ERROR_DOMAIN = "a2a-protocol.org"
ERROR_INFO_TYPE = "type.googleapis.com/google.rpc.ErrorInfo"

# v1.0 method → the same method's v0.3 name.
METHODS_V1 = (
    "SendMessage", "SendStreamingMessage", "GetTask", "ListTasks", "CancelTask", "SubscribeToTask",
    "CreateTaskPushNotificationConfig", "GetTaskPushNotificationConfig",
    "ListTaskPushNotificationConfigs", "DeleteTaskPushNotificationConfig", "GetExtendedAgentCard",
)
METHODS_V03 = {
    "message/send": "SendMessage",
    "message/stream": "SendStreamingMessage",
    "tasks/get": "GetTask",
    "tasks/list": "ListTasks",
    "tasks/cancel": "CancelTask",
    "tasks/resubscribe": "SubscribeToTask",
    "tasks/pushNotificationConfig/set": "CreateTaskPushNotificationConfig",
    "tasks/pushNotificationConfig/get": "GetTaskPushNotificationConfig",
    "tasks/pushNotificationConfig/list": "ListTaskPushNotificationConfigs",
    "tasks/pushNotificationConfig/delete": "DeleteTaskPushNotificationConfig",
    "agent/getAuthenticatedExtendedCard": "GetExtendedAgentCard",
}
METHOD_V03_OF = {v: k for k, v in METHODS_V03.items()}

# Task states (v1.0 names) and their v0.3 spelling.
SUBMITTED, WORKING, COMPLETED = "TASK_STATE_SUBMITTED", "TASK_STATE_WORKING", "TASK_STATE_COMPLETED"
FAILED, CANCELED, REJECTED = "TASK_STATE_FAILED", "TASK_STATE_CANCELED", "TASK_STATE_REJECTED"
INPUT_REQUIRED, AUTH_REQUIRED = "TASK_STATE_INPUT_REQUIRED", "TASK_STATE_AUTH_REQUIRED"
UNSPECIFIED = "TASK_STATE_UNSPECIFIED"
TERMINAL = frozenset({COMPLETED, FAILED, CANCELED, REJECTED})
INTERRUPTED = frozenset({INPUT_REQUIRED, AUTH_REQUIRED})
_STATE_V03 = {SUBMITTED: "submitted", WORKING: "working", COMPLETED: "completed", FAILED: "failed",
              CANCELED: "canceled", REJECTED: "rejected", INPUT_REQUIRED: "input-required",
              AUTH_REQUIRED: "auth-required", UNSPECIFIED: "unknown"}
_STATE_V1 = {v: k for k, v in _STATE_V03.items()} | {"cancelled": CANCELED}
ROLE_USER, ROLE_AGENT = "ROLE_USER", "ROLE_AGENT"
_ROLE_V03 = {ROLE_USER: "user", ROLE_AGENT: "agent"}
_ROLE_V1 = {"user": ROLE_USER, "agent": ROLE_AGENT}

# The protocol's own errors: reason → (JSON-RPC code, message).
ERRORS: dict[str, tuple[int, str]] = {
    "TASK_NOT_FOUND": (-32001, "Task not found"),
    "TASK_NOT_CANCELABLE": (-32002, "Task cannot be canceled"),
    "PUSH_NOTIFICATION_NOT_SUPPORTED": (-32003, "Push notifications are not supported"),
    "UNSUPPORTED_OPERATION": (-32004, "This operation is not supported"),
    "CONTENT_TYPE_NOT_SUPPORTED": (-32005, "Incompatible content types"),
    "INVALID_AGENT_RESPONSE": (-32006, "Invalid agent response"),
    "EXTENDED_AGENT_CARD_NOT_CONFIGURED": (-32007, "Extended agent card is not configured"),
    "EXTENSION_SUPPORT_REQUIRED": (-32008, "Extension support required"),
    "VERSION_NOT_SUPPORTED": (-32009, "This A2A version is not supported"),
    "PARSE_ERROR": (-32700, "Invalid JSON payload"),
    "INVALID_REQUEST": (-32600, "Request payload validation error"),
    "METHOD_NOT_FOUND": (-32601, "Method not found"),
    "INVALID_PARAMS": (-32602, "Invalid parameters"),
    "INTERNAL": (-32603, "Internal error"),
}
_A2A_CODES = range(-32099, -32000)

MAX_PARTS = 50
_B64URL = re.compile(r"[A-Za-z0-9_-]+={0,2}")
MAX_RAW_BYTES = 10 * 1024 * 1024


class A2AError(Exception):
    """A request the door can't do: told to the caller as a JSON-RPC error."""

    def __init__(self, reason: str, message: str = "", metadata: dict | None = None):
        code, default = ERRORS.get(reason, ERRORS["INTERNAL"])
        super().__init__(message or default)
        self.reason, self.code = reason, code
        self.message = message or default
        self.metadata = metadata or {}


def iso_of(ts: float) -> str:
    """A timestamp as A2A writes them: UTC, milliseconds, ``Z``."""
    when = datetime.fromtimestamp(ts, UTC)
    return when.strftime("%Y-%m-%dT%H:%M:%S.") + f"{when.microsecond // 1000:03d}Z"


def now_iso() -> str:
    return iso_of(time.time())


def new_id(prefix: str) -> str:
    return prefix + secrets.token_hex(12)


# ── Versions and methods ──────────────────────────────────────────────────


def asked_version(headers: Any, query: Any = None) -> str:
    """The version a request names (header, else ``?A2A-Version=``), as
    major.minor; "" when it names none. An empty value means 0.3."""
    raw = None
    if headers is not None:
        raw = headers.get(VERSION_HEADER)
    if raw is None and query is not None:
        raw = query.get(VERSION_HEADER)
    if raw is None:
        return ""
    parts = str(raw).strip().split(".")
    if parts == [""]:
        return V03
    try:
        return f"{int(parts[0])}.{int(parts[1]) if len(parts) > 1 else 0}"
    except ValueError:
        return str(raw).strip()[:20]


def method_of(method: object, headers: Any = None) -> tuple[str, str]:
    """``(v1.0 method name, version to answer in)`` for a request; A2AError
    when the method is unknown or the header names a version no door speaks."""
    name = str(method or "")
    asked = asked_version(headers)
    if asked and asked not in VERSIONS:
        major = asked.split(".", 1)[0]
        if major not in ("0", "1"):
            raise A2AError("VERSION_NOT_SUPPORTED", f"A2A {asked} is not supported; use 1.0 or 0.3",
                           {"supportedVersions": ",".join(VERSIONS)})
    if name in METHODS_V1:
        return name, V1
    if name in METHODS_V03:
        return METHODS_V03[name], V03
    raise A2AError("METHOD_NOT_FOUND", f"Method not found: {name[:80]}")


def result(req_id: Any, value: Any) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "result": value}


def error(req_id: Any, err: A2AError, version: str = V1) -> dict:
    """The JSON-RPC error for *err*: v1.0 carries a ``google.rpc.ErrorInfo``
    naming the A2A reason; v0.3 had none."""
    body: dict[str, Any] = {"code": err.code, "message": err.message}
    if version == V1 and err.code in _A2A_CODES:
        info: dict[str, Any] = {"@type": ERROR_INFO_TYPE, "reason": err.reason, "domain": ERROR_DOMAIN}
        if err.metadata:
            info["metadata"] = {k: str(v) for k, v in err.metadata.items()}
        body["data"] = [info]
    elif err.metadata:
        body["data"] = dict(err.metadata)
    return {"jsonrpc": "2.0", "id": req_id, "error": body}


# ── Parts and messages coming in ──────────────────────────────────────────


@dataclass
class InPart:
    kind: str                     # text | raw | url | data
    text: str = ""
    raw: bytes = b""
    url: str = ""
    data: Any = None
    filename: str = ""
    media_type: str = ""


@dataclass
class InMessage:
    message_id: str
    parts: list[InPart]
    context_id: str = ""
    task_id: str = ""
    metadata: dict = field(default_factory=dict)
    wire: dict = field(default_factory=dict)     # the message as v1.0 writes it (for history)


def _b64(value: object, what: str) -> bytes:
    if not isinstance(value, str) or not value:
        raise A2AError("INVALID_PARAMS", f"{what}: the file's content is missing")
    if len(value) > MAX_RAW_BYTES * 4 // 3 + 8:
        raise A2AError("INVALID_PARAMS", f"{what}: over {MAX_RAW_BYTES // (1024 * 1024)} MB")
    try:
        blob = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        blob = b""
        if _B64URL.fullmatch(value):   # some clients send base64url
            try:
                blob = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
            except (binascii.Error, ValueError):
                blob = b""
    if not blob:
        raise A2AError("INVALID_PARAMS", f"{what}: the file's content isn't base64")
    return blob


def read_part(raw: object, index: int) -> InPart:
    """One part, written either way (v1.0 members or v0.3 ``kind``)."""
    what = f"part {index + 1}"
    if not isinstance(raw, dict):
        raise A2AError("INVALID_PARAMS", f"{what} must be an object")
    filename = str(raw.get("filename") or "")
    media = str(raw.get("mediaType") or "")
    kind = raw.get("kind")
    if kind == "text" or (kind is None and "text" in raw):
        if not isinstance(raw.get("text"), str):
            raise A2AError("INVALID_PARAMS", f"{what}: text must be a string")
        return InPart("text", text=raw["text"], media_type=media)
    if kind == "data" or (kind is None and "data" in raw):
        return InPart("data", data=raw.get("data"), media_type=media or "application/json")
    if kind == "file":
        file = raw.get("file")
        if not isinstance(file, dict):
            raise A2AError("INVALID_PARAMS", f"{what}: file must be an object")
        filename = str(file.get("name") or filename)
        media = str(file.get("mimeType") or media)
        if file.get("bytes") is not None:
            return InPart("raw", raw=_b64(file.get("bytes"), what), filename=filename, media_type=media)
        if isinstance(file.get("uri"), str) and file["uri"]:
            return InPart("url", url=file["uri"], filename=filename, media_type=media)
        raise A2AError("INVALID_PARAMS", f"{what}: a file part needs bytes or a uri")
    if kind is None and "raw" in raw:
        return InPart("raw", raw=_b64(raw.get("raw"), what), filename=filename, media_type=media)
    if kind is None and isinstance(raw.get("url"), str) and raw["url"]:
        return InPart("url", url=raw["url"], filename=filename, media_type=media)
    raise A2AError("INVALID_PARAMS", f"{what}: unknown part (expected text, raw, url or data)")


def read_message(params: object) -> InMessage:
    """``params.message`` of a send, checked; A2AError otherwise."""
    if not isinstance(params, dict) or not isinstance(params.get("message"), dict):
        raise A2AError("INVALID_PARAMS", "params.message is required")
    msg = params["message"]
    role = msg.get("role")
    if role not in (ROLE_USER, "user"):
        raise A2AError("INVALID_PARAMS", "message.role must be ROLE_USER")
    raw_parts = msg.get("parts")
    if not isinstance(raw_parts, list) or not raw_parts:
        raise A2AError("INVALID_PARAMS", "message.parts must be a non-empty list")
    if len(raw_parts) > MAX_PARTS:
        raise A2AError("INVALID_PARAMS", f"At most {MAX_PARTS} parts in one message")
    parts = [read_part(p, i) for i, p in enumerate(raw_parts)]
    message_id = str(msg.get("messageId") or "") or new_id("m")
    meta = msg.get("metadata") if isinstance(msg.get("metadata"), dict) else {}
    wire = modern_message(msg)
    wire["messageId"] = message_id
    for p in wire.get("parts", []):   # history keeps the words, not the file's bytes
        if "raw" in p:
            p.pop("raw")
            p["text"] = f"[file: {p.get('filename') or 'attachment'}]"
    return InMessage(message_id=message_id, parts=parts, context_id=str(msg.get("contextId") or ""),
                     task_id=str(msg.get("taskId") or ""), metadata=dict(meta), wire=wire)


def extension_for(part: InPart, index: int) -> str:
    """A file name for a part that gave none, from its media type."""
    name = PurePosixPath(part.filename.replace("\\", "/")).name.strip()
    if name and not name.startswith("."):
        return name[:200]
    ext = mimetypes.guess_extension(part.media_type or "") or ".bin"
    return f"file-{index + 1}{'.jpg' if ext == '.jpe' else ext}"


def text_of(parts: list[InPart]) -> str:
    """The message as words for an agent: text parts, data as JSON, links."""
    out: list[str] = []
    for p in parts:
        if p.kind == "text" and p.text.strip():
            out.append(p.text.strip())
        elif p.kind == "data":
            out.append("```json\n" + json.dumps(p.data, ensure_ascii=False, indent=1)[:20_000] + "\n```")
        elif p.kind == "url":
            label = f" ({p.filename})" if p.filename else ""
            out.append(f"[File at {p.url}{label}]")
    return "\n\n".join(out)


# ── Objects going out (v1.0) ──────────────────────────────────────────────


def text_part(text: str, media_type: str = "") -> dict:
    part: dict[str, Any] = {"text": text}
    if media_type:
        part["mediaType"] = media_type
    return part


_TYPES = {".md": "text/markdown", ".markdown": "text/markdown", ".yaml": "application/yaml",
          ".yml": "application/yaml", ".csv": "text/csv", ".json": "application/json"}


def media_type_of(name: str) -> str:
    return (_TYPES.get(PurePosixPath(name).suffix.lower()) or mimetypes.guess_type(name)[0]
            or "application/octet-stream")


def url_part(url: str, filename: str = "", media_type: str = "") -> dict:
    part: dict[str, Any] = {"url": url}
    if filename:
        part["filename"] = filename
    part["mediaType"] = media_type or media_type_of(filename)
    return part


def agent_message(parts: list[dict], *, task_id: str = "", context_id: str = "",
                  message_id: str = "") -> dict:
    msg: dict[str, Any] = {"messageId": message_id or new_id("m"), "role": ROLE_AGENT, "parts": parts}
    if task_id:
        msg["taskId"] = task_id
    if context_id:
        msg["contextId"] = context_id
    return msg


def status(state: str, *, message: dict | None = None, timestamp: str = "") -> dict:
    out: dict[str, Any] = {"state": state, "timestamp": timestamp or now_iso()}
    if message is not None:
        out["message"] = message
    return out


def task(task_id: str, context_id: str, state_obj: dict, *, artifacts: list[dict] | None = None,
         history: list[dict] | None = None, metadata: dict | None = None) -> dict:
    out: dict[str, Any] = {"id": task_id, "contextId": context_id, "status": state_obj}
    if artifacts:
        out["artifacts"] = artifacts
    if history:
        out["history"] = history
    if metadata:
        out["metadata"] = metadata
    return out


def status_update(task_id: str, context_id: str, state_obj: dict) -> dict:
    return {"taskId": task_id, "contextId": context_id, "status": state_obj}


def artifact_update(task_id: str, context_id: str, artifact: dict) -> dict:
    return {"taskId": task_id, "contextId": context_id, "artifact": artifact, "lastChunk": True}


def history_slice(history: list[dict], length: object) -> list[dict]:
    """``historyLength``: unset → all, 0 → none, n → the last n."""
    if length is None or isinstance(length, bool) or not isinstance(length, int):
        return history
    return history[-length:] if length > 0 else []


# ── v1.0 ↔ v0.3 ───────────────────────────────────────────────────────────


def legacy_part(part: dict) -> dict:
    meta = {"metadata": part["metadata"]} if isinstance(part.get("metadata"), dict) else {}
    if "text" in part:
        return {"kind": "text", "text": part["text"], **meta}
    if "data" in part:
        data = part["data"]
        return {"kind": "data", "data": data if isinstance(data, dict) else {"value": data}, **meta}
    file: dict[str, Any] = {}
    if "raw" in part:
        file["bytes"] = part["raw"]
    elif "url" in part:
        file["uri"] = part["url"]
    if part.get("filename"):
        file["name"] = part["filename"]
    if part.get("mediaType"):
        file["mimeType"] = part["mediaType"]
    return {"kind": "file", "file": file, **meta}


def legacy_message(msg: dict) -> dict:
    out = {k: v for k, v in msg.items() if k not in ("role", "parts")}
    out["kind"] = "message"
    out["role"] = _ROLE_V03.get(str(msg.get("role")), "agent")
    out["parts"] = [legacy_part(p) for p in msg.get("parts") or []]
    return out


def legacy_status(st: dict) -> dict:
    out = {k: v for k, v in st.items() if k not in ("state", "message")}
    out["state"] = _STATE_V03.get(str(st.get("state")), "unknown")
    if isinstance(st.get("message"), dict):
        out["message"] = legacy_message(st["message"])
    return out


def legacy_artifact(art: dict) -> dict:
    return {**art, "parts": [legacy_part(p) for p in art.get("parts") or []]}


def legacy_task(t: dict) -> dict:
    out = {k: v for k, v in t.items() if k not in ("status", "artifacts", "history")}
    out["kind"] = "task"
    out["status"] = legacy_status(t["status"])
    if t.get("artifacts"):
        out["artifacts"] = [legacy_artifact(a) for a in t["artifacts"]]
    if t.get("history"):
        out["history"] = [legacy_message(m) for m in t["history"]]
    return out


def legacy(value: dict) -> dict:
    """A v1.0 ``SendMessage`` result or stream event (``{"task": …}``,
    ``{"message": …}``, ``{"statusUpdate": …}``, ``{"artifactUpdate": …}``)
    as v0.3 sends it: the object itself, with its ``kind``."""
    if "task" in value:
        return legacy_task(value["task"])
    if "message" in value:
        return legacy_message(value["message"])
    if "statusUpdate" in value:
        ev = value["statusUpdate"]
        state = str(ev["status"].get("state"))
        return {"kind": "status-update", "taskId": ev["taskId"], "contextId": ev["contextId"],
                "status": legacy_status(ev["status"]), "final": state in TERMINAL or state in INTERRUPTED}
    if "artifactUpdate" in value:
        ev = value["artifactUpdate"]
        return {"kind": "artifact-update", "taskId": ev["taskId"], "contextId": ev["contextId"],
                "artifact": legacy_artifact(ev["artifact"]), "append": False,
                "lastChunk": bool(ev.get("lastChunk", True))}
    return value


def modern_part(part: object) -> dict:
    if not isinstance(part, dict):
        return {"text": ""}
    kind = part.get("kind")
    if kind is None:
        return dict(part)
    meta = {"metadata": part["metadata"]} if isinstance(part.get("metadata"), dict) else {}
    if kind == "text":
        return {"text": str(part.get("text") or ""), **meta}
    if kind == "data":
        return {"data": part.get("data"), **meta}
    file = part.get("file") if isinstance(part.get("file"), dict) else {}
    out: dict[str, Any] = {}
    if file.get("bytes") is not None:
        out["raw"] = file["bytes"]
    elif file.get("uri"):
        out["url"] = file["uri"]
    if file.get("name"):
        out["filename"] = file["name"]
    if file.get("mimeType"):
        out["mediaType"] = file["mimeType"]
    return {**out, **meta}


def modern_message(msg: dict) -> dict:
    out = {k: v for k, v in msg.items() if k not in ("kind", "role", "parts")}
    role = msg.get("role")
    out["role"] = _ROLE_V1.get(str(role), str(role or ROLE_AGENT))
    out["parts"] = [modern_part(p) for p in msg.get("parts") or []]
    return out


def modern_status(st: object) -> dict:
    st = st if isinstance(st, dict) else {}
    out = {k: v for k, v in st.items() if k not in ("state", "message")}
    state = str(st.get("state") or "")
    out["state"] = _STATE_V1.get(state, state or UNSPECIFIED)
    if isinstance(st.get("message"), dict):
        out["message"] = modern_message(st["message"])
    return out


def modern_task(t: dict) -> dict:
    out = {k: v for k, v in t.items() if k not in ("kind", "status", "artifacts", "history")}
    out["status"] = modern_status(t.get("status"))
    if isinstance(t.get("artifacts"), list):
        out["artifacts"] = [{**a, "parts": [modern_part(p) for p in a.get("parts") or []]}
                            for a in t["artifacts"] if isinstance(a, dict)]
    if isinstance(t.get("history"), list):
        out["history"] = [modern_message(m) for m in t["history"] if isinstance(m, dict)]
    return out


def modern(value: object, version: str) -> dict:
    """A send's result or a stream event, read in either version, as v1.0's
    one-member object (``{"task": …}``, ``{"message": …}``, ``{"statusUpdate": …}``,
    ``{"artifactUpdate": …}``); ``{}`` when it is none of them."""
    if not isinstance(value, dict):
        return {}
    if version == V1 or any(k in value for k in ("task", "statusUpdate", "artifactUpdate")) or (
            "message" in value and "kind" not in value and "role" not in value):
        if isinstance(value.get("task"), dict):
            return {"task": modern_task(value["task"])}
        if isinstance(value.get("message"), dict):
            return {"message": modern_message(value["message"])}
        for key in ("statusUpdate", "artifactUpdate"):
            if isinstance(value.get(key), dict):
                ev = dict(value[key])
                if key == "statusUpdate":
                    ev["status"] = modern_status(ev.get("status"))
                elif isinstance(ev.get("artifact"), dict):
                    ev["artifact"] = {**ev["artifact"],
                                      "parts": [modern_part(p) for p in ev["artifact"].get("parts") or []]}
                return {key: ev}
        if version == V1:
            return {}
    kind = value.get("kind")
    if kind == "task" or (kind is None and "status" in value and "id" in value):
        return {"task": modern_task(value)}
    if kind == "message" or (kind is None and "role" in value):
        return {"message": modern_message(value)}
    if kind == "status-update":
        return {"statusUpdate": {"taskId": value.get("taskId"), "contextId": value.get("contextId"),
                                 "status": modern_status(value.get("status"))}}
    if kind == "artifact-update":
        art = value.get("artifact") if isinstance(value.get("artifact"), dict) else {}
        return {"artifactUpdate": {"taskId": value.get("taskId"), "contextId": value.get("contextId"),
                                   "artifact": {**art, "parts": [modern_part(p) for p in art.get("parts") or []]},
                                   "append": bool(value.get("append")),
                                   "lastChunk": bool(value.get("lastChunk", True))}}
    return {}


# ── Cards ─────────────────────────────────────────────────────────────────


@dataclass
class Scheme:
    """How a caller signs in: ``bearer`` (a key sent as a bearer token) or
    ``oauth2`` (authorization code with PKCE)."""
    name: str
    kind: str
    description: str = ""
    bearer_format: str = ""
    authorization_url: str = ""
    token_url: str = ""
    scopes: dict = field(default_factory=dict)
    metadata_url: str = ""

    def legacy(self) -> dict:
        if self.kind == "bearer":
            out: dict[str, Any] = {"type": "http", "scheme": "bearer"}
            if self.bearer_format:
                out["bearerFormat"] = self.bearer_format
        else:
            out = {"type": "oauth2", "flows": {"authorizationCode": {
                "authorizationUrl": self.authorization_url, "tokenUrl": self.token_url,
                "scopes": dict(self.scopes)}}}
            if self.metadata_url:
                out["oauth2MetadataUrl"] = self.metadata_url
        if self.description:
            out["description"] = self.description
        return out

    def modern(self) -> dict:
        if self.kind == "bearer":
            inner: dict[str, Any] = {"scheme": "Bearer"}
            if self.bearer_format:
                inner["bearerFormat"] = self.bearer_format
            key = "httpAuthSecurityScheme"
        else:
            inner = {"flows": {"authorizationCode": {
                "authorizationUrl": self.authorization_url, "tokenUrl": self.token_url,
                "scopes": dict(self.scopes), "pkceRequired": True}}}
            if self.metadata_url:
                inner["oauth2MetadataUrl"] = self.metadata_url
            key = "oauth2SecurityScheme"
        if self.description:
            inner["description"] = self.description
        return {key: inner}


@dataclass
class Skill:
    id: str
    name: str
    description: str
    tags: list[str]
    examples: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        out: dict[str, Any] = {"id": self.id, "name": self.name, "description": self.description,
                               "tags": list(self.tags)}
        if self.examples:
            out["examples"] = list(self.examples)
        return out


def card(*, name: str, description: str, url: str, version: str, skills: list[Skill],
         schemes: list[Scheme], provider: dict | None = None, documentation_url: str = "",
         icon_url: str = "", input_modes: list[str] | None = None,
         output_modes: list[str] | None = None, streaming: bool = True, shape: str = "both") -> dict:
    """An Agent Card. ``shape``: ``both`` (v1.0 and v0.3 read it), ``v1``."""
    out: dict[str, Any] = {
        "name": name,
        "description": description,
        "supportedInterfaces": [{"url": url, "protocolBinding": BINDING, "protocolVersion": V1},
                                {"url": url, "protocolBinding": BINDING, "protocolVersion": V03}],
    }
    if shape != "v1":
        out |= {"url": url, "preferredTransport": BINDING, "protocolVersion": LEGACY_PROTOCOL_VERSION}
    if provider:
        out["provider"] = provider
    out["version"] = version
    if documentation_url:
        out["documentationUrl"] = documentation_url
    if icon_url:
        out["iconUrl"] = icon_url
    out["capabilities"] = {"streaming": streaming, "pushNotifications": False, "extendedAgentCard": False}
    out["defaultInputModes"] = list(input_modes or ["text/plain"])
    out["defaultOutputModes"] = list(output_modes or ["text/plain"])
    out["skills"] = [s.as_dict() for s in skills]
    if schemes:
        if shape == "v1":
            out["securitySchemes"] = {s.name: s.modern() for s in schemes}
            out["securityRequirements"] = [{"schemes": {s.name: {"list": sorted(s.scopes)}}} for s in schemes]
        else:
            out["securitySchemes"] = {s.name: s.legacy() for s in schemes}
            out["security"] = [{s.name: sorted(s.scopes)} for s in schemes]
    return out


def card_shape(headers: Any, query: Any) -> str:
    """Which card a request gets: pure v1.0 when it asks for 1.x."""
    asked = asked_version(headers, query)
    return "v1" if asked.startswith("1.") else "both"


# ── Reading someone else's card (the client) ──────────────────────────────


@dataclass
class Endpoint:
    url: str
    version: str     # V1 | V03


def endpoint_of(card_data: dict) -> Endpoint:
    """Where and how to call the agent a card describes: its first JSON-RPC
    interface this client speaks (v1.0 first), else the v0.3 card's own
    ``url``. ValueError when it offers none (only gRPC or HTTP+JSON)."""
    if not isinstance(card_data, dict):
        raise ValueError("The card isn't a JSON object")
    found: list[Endpoint] = []
    for iface in card_data.get("supportedInterfaces") or []:
        if not isinstance(iface, dict) or str(iface.get("protocolBinding") or "").upper() != BINDING:
            continue
        url = str(iface.get("url") or "")
        ver = str(iface.get("protocolVersion") or "")
        if url.startswith(("https://", "http://")) and ver.split(".", 1)[0] in ("0", "1"):
            found.append(Endpoint(url, V1 if ver.startswith("1") else V03))
    for ep in sorted(found, key=lambda e: e.version != V1):
        return ep
    transport = str(card_data.get("preferredTransport") or BINDING).upper()
    url = str(card_data.get("url") or "")
    if transport == BINDING and url.startswith(("https://", "http://")):
        return Endpoint(url, V03)
    for iface in card_data.get("additionalInterfaces") or []:
        if isinstance(iface, dict) and str(iface.get("transport") or "").upper() == BINDING:
            url = str(iface.get("url") or "")
            if url.startswith(("https://", "http://")):
                return Endpoint(url, V03)
    raise ValueError("The agent offers no JSON-RPC interface (only gRPC or HTTP+JSON), "
                     "which Captain doesn't speak yet")


def auth_kinds(card_data: dict) -> list[str]:
    """How the card's agent wants callers to sign in, in plain words."""
    out: list[str] = []
    for scheme in (card_data.get("securitySchemes") or {}).values():
        if not isinstance(scheme, dict):
            continue
        kind = scheme.get("type") or next(iter(scheme), "")
        inner = scheme if "type" in scheme else (scheme.get(kind) or {})
        if kind in ("http", "httpAuthSecurityScheme"):
            out.append(f"{str(inner.get('scheme') or 'bearer').capitalize()} token")
        elif kind in ("apiKey", "apiKeySecurityScheme"):
            out.append(f"API key ({inner.get('in') or inner.get('location') or 'header'} "
                       f"{inner.get('name') or ''})".replace(" )", ")"))
        elif kind in ("oauth2", "oauth2SecurityScheme"):
            out.append("OAuth 2")
        elif kind in ("openIdConnect", "openIdConnectSecurityScheme"):
            out.append("OpenID Connect")
        elif kind in ("mutualTLS", "mtlsSecurityScheme"):
            out.append("Mutual TLS")
    return out


def api_key_header(card_data: dict) -> str:
    """The header an API-key scheme names ("" when the card has none in a header)."""
    for scheme in (card_data.get("securitySchemes") or {}).values():
        if not isinstance(scheme, dict):
            continue
        inner = scheme if scheme.get("type") == "apiKey" else scheme.get("apiKeySecurityScheme")
        if isinstance(inner, dict) and (inner.get("in") or inner.get("location")) == "header":
            return str(inner.get("name") or "")
    return ""


def card_summary(card_data: dict) -> dict:
    """The parts of a card an agent needs to decide whether to call it."""
    skills = []
    for s in (card_data.get("skills") or [])[:30]:
        if not isinstance(s, dict):
            continue
        skill = {"name": str(s.get("name") or s.get("id") or "")[:200],
                 "description": str(s.get("description") or "")[:1000]}
        if s.get("examples"):
            skill["examples"] = [str(e)[:300] for e in s["examples"][:5]]
        skills.append(skill)
    return {
        "name": str(card_data.get("name") or "")[:200],
        "description": str(card_data.get("description") or "")[:2000],
        "skills": skills,
        "input_modes": [str(m) for m in (card_data.get("defaultInputModes") or [])][:20],
        "output_modes": [str(m) for m in (card_data.get("defaultOutputModes") or [])][:20],
        "streaming": bool((card_data.get("capabilities") or {}).get("streaming")),
        "sign_in": auth_kinds(card_data),
        "provider": str((card_data.get("provider") or {}).get("organization") or "")[:200]
        if isinstance(card_data.get("provider"), dict) else "",
        "documentation_url": _web_url(card_data.get("documentationUrl")),
        "icon_url": _web_url(card_data.get("iconUrl")),
        "version": str(card_data.get("version") or "")[:40],
    }


def _web_url(value: object) -> str:
    text = str(value or "").strip()
    return text[:500] if text.startswith(("https://", "http://")) else ""


# ── Server-Sent Events ────────────────────────────────────────────────────

KEEPALIVE = b": keepalive\n\n"


def sse(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode() + b"\n\n"

