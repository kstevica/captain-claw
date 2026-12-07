"""HTTP APIs as MCP connections (public agents plan §5.14.1).

An owner connects an HTTP API the way they connect an MCP server: one record
in ``mcp_storage`` with ``transport: "api"``, its base address, how it signs
in, and its operations. :class:`ApiTransport` answers the MCP methods the
manager sends, so each operation is a tool everywhere an MCP server's tools
are: the owner's agents, the per-agent allowlist, and a public agent's
visitors (the tools the owner ticked).

An operation::

    {"name": "find_order", "description": "Look up an order by its number",
     "method": "GET", "path": "/orders/{number}",
     "input_schema": {"type": "object", "properties": {"number": {"type": "string"}},
                      "required": ["number"]},
     "query": [], "body": ""}

Path inputs (``{number}``) are URL-encoded into the path. The other inputs go
to the query for GET and DELETE, and to a JSON body for POST, PUT and PATCH —
except those named in ``query``, which always go to the query. ``body``
names one input whose value is the whole JSON body (an API whose body isn't
an object of fields).

Only the base address's scheme and host are called, redirects aren't
followed, a call waits at most :data:`CALL_TIMEOUT_S` and the answer is cut
at :data:`MAX_ANSWER_BYTES`. The secret is the record's ``client_secret``
(masked like an MCP server's) and never appears in an error.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from captain_claw.flight_deck.mcp_transport import HttpTransport, MCPTransportError
from captain_claw.logging import get_logger

log = get_logger(__name__)

API_TRANSPORT = "api"
# How the API signs in. The secret is the record's ``client_secret`` (a token,
# a key or a password); ``api_key_name`` names the header or query parameter
# that carries a key; basic uses ``client_id`` as the user name;
# client_credentials uses ``client_id``, ``client_secret`` and ``token_endpoint``.
AUTH_KINDS = ("", "bearer", "header", "query", "basic", "client_credentials")
METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")
_BODY_METHODS = frozenset({"POST", "PUT", "PATCH"})

MAX_OPERATIONS = 100
MAX_DESCRIPTION = 1000
MAX_PATH = 500
MAX_SCHEMA_BYTES = 20_000
MAX_SPEC_BYTES = 5_000_000
CALL_TIMEOUT_S = 30.0
MAX_ANSWER_BYTES = 100_000
_ERROR_BODY_CHARS = 2000

OP_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
KEY_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_PLACEHOLDER_RE = re.compile(r"\{([^{}]*)\}")
_PARAM_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")

REDIRECT_MESSAGE = "The API answered with a redirect ({status}), which isn't followed."
CUT_NOTE = "\n…(the answer was cut at {kb} KB)"


# ── The record's API fields ───────────────────────────────────────────────


def clean_base_url(value: object) -> str:
    """The API's base address: http(s), a host, no query, fragment or user
    info; no trailing slash. ValueError otherwise."""
    url = str(value or "").strip().rstrip("/")
    try:
        parts = urlsplit(url)
    except ValueError:
        raise ValueError("The API's address isn't a valid URL") from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("The API's address starts with https:// (or http://) and names a host")
    if parts.query or parts.fragment or "@" in parts.netloc:
        raise ValueError("The API's address has no query, fragment or user name in it")
    return url


def clean_auth(kind: object, key_name: object) -> tuple[str, str]:
    """``(api_auth, api_key_name)``, validated. ValueError otherwise."""
    auth = str(kind or "").strip().lower()
    if auth == "none":
        auth = ""
    if auth not in AUTH_KINDS:
        raise ValueError("Sign-in is none, bearer, header, query, basic or client_credentials")
    name = str(key_name or "").strip()
    if auth in ("header", "query"):
        if not KEY_NAME_RE.fullmatch(name):
            raise ValueError("Name the header or query parameter that carries the key")
        return auth, name
    return auth, ""


def _schema_object(value: object) -> dict:
    if value in (None, "", {}):
        return {"type": "object", "properties": {}}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError("An operation's inputs are a JSON Schema object") from None
    if not isinstance(value, dict):
        raise ValueError("An operation's inputs are a JSON Schema object")
    schema = dict(value)
    schema["type"] = "object"
    props = schema.get("properties")
    if props is None:
        schema["properties"] = {}
    elif not isinstance(props, dict):
        raise ValueError("An operation's inputs need properties as an object")
    if "required" in schema and not (isinstance(schema["required"], list)
                                     and all(isinstance(r, str) for r in schema["required"])):
        raise ValueError("An operation's required inputs are a list of names")
    if len(json.dumps(schema)) > MAX_SCHEMA_BYTES:
        raise ValueError(f"An operation's inputs are at most {MAX_SCHEMA_BYTES // 1000} KB")
    return schema


def placeholders(path: str) -> list[str]:
    return _PLACEHOLDER_RE.findall(path)


def clean_operation(value: object) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Each operation is an object")
    name = str(value.get("name") or "").strip()
    if not OP_NAME_RE.fullmatch(name):
        raise ValueError("An operation's name is 1–64 letters, digits, - or _")
    method = str(value.get("method") or "GET").strip().upper()
    if method not in METHODS:
        raise ValueError(f"{name}: the method is GET, POST, PUT, PATCH or DELETE")
    path = str(value.get("path") or "").strip()
    if not path.startswith("/") or len(path) > MAX_PATH or "?" in path or "#" in path:
        raise ValueError(f"{name}: the path starts with / and has no ? or #")
    if path.count("{") != path.count("}"):
        raise ValueError(f"{name}: the path's {{placeholders}} aren't closed")
    schema = _schema_object(value.get("input_schema"))
    props: dict = schema["properties"]
    required = list(schema.get("required") or [])
    for ph in placeholders(path):
        if not _PARAM_NAME_RE.fullmatch(ph):
            raise ValueError(f"{name}: {{{ph}}} isn't a valid placeholder")
        if ph not in props:
            props[ph] = {"type": "string"}
        if ph not in required:
            required.append(ph)
    if required:
        schema["required"] = required
    query = value.get("query") or []
    if not isinstance(query, list) or not all(isinstance(q, str) and q in props for q in query):
        raise ValueError(f"{name}: the query inputs are names of its inputs")
    body = str(value.get("body") or "").strip()
    if body and body not in props:
        raise ValueError(f"{name}: the body input is one of its inputs")
    description = str(value.get("description") or "").strip()[:MAX_DESCRIPTION]
    return {"name": name, "description": description, "method": method, "path": path,
            "input_schema": schema, "query": list(dict.fromkeys(query)), "body": body}


def clean_operations(value: object) -> list[dict]:
    """An API's operations, validated (ValueError otherwise). Names are
    unique; at most :data:`MAX_OPERATIONS`."""
    if value in (None, ""):
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError("The operations are a JSON list") from None
    if not isinstance(value, list):
        raise ValueError("The operations are a list")
    if len(value) > MAX_OPERATIONS:
        raise ValueError(f"An API has at most {MAX_OPERATIONS} operations")
    out: list[dict] = []
    seen: set[str] = set()
    for item in value:
        op = clean_operation(item)
        if op["name"] in seen:
            raise ValueError(f"Two operations are named {op['name']}")
        seen.add(op["name"])
        out.append(op)
    return out


def coerce_operations(value: object) -> list[dict]:
    """The operations of a record read from disk: the valid ones (never raises)."""
    if not isinstance(value, list):
        return []
    out: list[dict] = []
    seen: set[str] = set()
    for item in value[:MAX_OPERATIONS]:
        try:
            op = clean_operation(item)
        except ValueError:
            continue
        if op["name"] not in seen:
            seen.add(op["name"])
            out.append(op)
    return out


# ── OpenAPI ───────────────────────────────────────────────────────────────

_REF_HOPS = 8          # $refs followed on one branch (a cycle stops here)
_NEST_DEPTH = 40       # objects inside objects
_RESOLVE_BUDGET = 50_000  # objects and lists made for one operation, at most


def _resolve(spec: dict, node: Any, budget: list[int], hops: int = 0, depth: int = 0) -> Any:
    """``node`` with local ``$ref``s (``#/…``) replaced, within bounds: a
    document whose references multiply stops growing at ``budget``."""
    if isinstance(node, (dict, list)):
        budget[0] -= 1
        if budget[0] < 0 or depth > _NEST_DEPTH:
            return {} if isinstance(node, dict) else []
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str):
            if not ref.startswith("#/") or hops >= _REF_HOPS:
                return {}
            target: Any = spec
            for part in ref[2:].split("/"):
                part = part.replace("~1", "/").replace("~0", "~")
                if not isinstance(target, dict) or part not in target:
                    return {}
                target = target[part]
            return _resolve(spec, target, budget, hops + 1, depth + 1)
        return {k: _resolve(spec, v, budget, hops, depth + 1) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve(spec, v, budget, hops, depth + 1) for v in node]
    return node


def _op_name(method: str, path: str, op: dict, taken: set[str]) -> str:
    raw = str(op.get("operationId") or "")
    if not raw:
        words = [w for w in re.split(r"[^A-Za-z0-9]+", path) if w]
        raw = "_".join([method.lower(), *words])
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")[:64] or method.lower()
    base, n = name, 2
    while name in taken:
        suffix = f"_{n}"
        name = base[:64 - len(suffix)] + suffix
        n += 1
    taken.add(name)
    return name


_SCHEMA_DEPTH = 3       # nested objects a model sees in an imported input
_SCHEMA_PROPERTIES = 50


def _small_schema(schema: Any, depth: int = 0) -> dict:
    """A parameter's schema, trimmed to what a model needs: a few levels of
    nesting (a recursive schema stops there) and short descriptions."""
    if not isinstance(schema, dict):
        return {"type": "string"}
    out: dict = {}
    kind = schema.get("type")
    if isinstance(kind, str) or (isinstance(kind, list) and all(isinstance(k, str) for k in kind)):
        out["type"] = kind
    for key in ("enum", "format", "minimum", "maximum", "default"):
        if key in schema and not isinstance(schema[key], dict):
            out[key] = schema[key]
    if isinstance(schema.get("description"), str) and schema["description"].strip():
        out["description"] = schema["description"].strip()[:300]
    if depth < _SCHEMA_DEPTH:
        if isinstance(schema.get("items"), dict):
            out["items"] = _small_schema(schema["items"], depth + 1)
        props = schema.get("properties")
        if isinstance(props, dict) and props:
            out["properties"] = {str(k): _small_schema(v, depth + 1)
                                 for k, v in list(props.items())[:_SCHEMA_PROPERTIES]}
            req = [r for r in (schema.get("required") or []) if isinstance(r, str) and r in out["properties"]]
            if req:
                out["required"] = req
    return out or {"type": "string"}


def from_openapi(spec: object) -> dict:
    """Operations from an OpenAPI 3 (or Swagger 2) document, as JSON text or
    a dict: ``{"operations": [...], "base_url": str, "skipped": int}``.
    Header and cookie parameters are left out; so are operations past
    :data:`MAX_OPERATIONS`. ValueError when it isn't one."""
    if isinstance(spec, str):
        if len(spec.encode("utf-8")) > MAX_SPEC_BYTES:
            raise ValueError(f"The document is at most {MAX_SPEC_BYTES // 1_000_000} MB")
        try:
            spec = json.loads(spec)
        except ValueError:
            raise ValueError("Paste the OpenAPI document as JSON") from None
    if not isinstance(spec, dict) or not isinstance(spec.get("paths"), dict):
        raise ValueError("That isn't an OpenAPI document (no paths)")
    base_url = ""
    servers = spec.get("servers")
    if isinstance(servers, list) and servers and isinstance(servers[0], dict):
        candidate = str(servers[0].get("url") or "")
        if candidate.startswith(("http://", "https://")):
            base_url = candidate.rstrip("/")
    elif spec.get("host"):  # Swagger 2
        scheme = "https"
        schemes = spec.get("schemes")
        if isinstance(schemes, list) and schemes and schemes[0] in ("http", "https"):
            scheme = schemes[0]
        base_url = f"{scheme}://{spec['host']}{str(spec.get('basePath') or '')}".rstrip("/")

    ops: list[dict] = []
    taken: set[str] = set()
    skipped = 0
    for path, item in spec["paths"].items():
        if not isinstance(path, str) or not isinstance(item, dict):
            continue
        shared_raw = item.get("parameters")
        for method in ("get", "post", "put", "patch", "delete"):
            if not isinstance(item.get(method), dict):
                continue
            budget = [_RESOLVE_BUDGET]
            op = _resolve(spec, item[method], budget)
            shared = _resolve(spec, shared_raw, budget) if isinstance(shared_raw, list) else []
            if len(ops) >= MAX_OPERATIONS:
                skipped += 1
                continue
            props: dict = {}
            required: list[str] = []
            query: list[str] = []
            params = list(shared) + (op.get("parameters") if isinstance(op.get("parameters"), list) else [])
            for p in params:
                if not isinstance(p, dict) or p.get("in") not in ("path", "query"):
                    continue
                pname = str(p.get("name") or "")
                if not _PARAM_NAME_RE.fullmatch(pname):
                    continue
                schema = _small_schema(p.get("schema") if "schema" in p else
                                       {k: p[k] for k in ("type", "enum", "format", "items") if k in p})
                if p.get("description"):
                    schema["description"] = str(p["description"])[:300]
                props[pname] = schema
                if p.get("in") == "query":
                    query.append(pname)
                if p.get("required") or p.get("in") == "path":
                    required.append(pname)
            body = ""
            if method.upper() in _BODY_METHODS:
                content = op.get("requestBody", {}).get("content") if isinstance(op.get("requestBody"), dict) else None
                json_body = None
                if isinstance(content, dict):
                    for ctype, media in content.items():
                        if "json" in str(ctype) and isinstance(media, dict):
                            json_body = media.get("schema")
                            break
                if json_body is None:  # Swagger 2: an "in: body" parameter
                    for p in params:
                        if isinstance(p, dict) and p.get("in") == "body":
                            json_body = p.get("schema")
                            break
                if isinstance(json_body, dict):
                    fields = json_body.get("properties")
                    if json_body.get("type", "object") == "object" and isinstance(fields, dict) and fields:
                        for fname, fschema in fields.items():
                            if _PARAM_NAME_RE.fullmatch(str(fname)) and fname not in props:
                                props[fname] = _small_schema(fschema)
                        required += [r for r in (json_body.get("required") or [])
                                     if isinstance(r, str) and r in props]
                    else:
                        props["body"] = _small_schema(json_body)
                        required.append("body")
                        body = "body"
            description = str(op.get("summary") or op.get("description") or "").strip()
            candidate = {
                "name": _op_name(method, path, op, taken),
                "description": description,
                "method": method.upper(),
                "path": path,
                "input_schema": {"type": "object", "properties": props,
                                 **({"required": list(dict.fromkeys(required))} if required else {})},
                "query": query if method.upper() in _BODY_METHODS else [],
                "body": body,
            }
            try:
                ops.append(clean_operation(candidate))
            except ValueError:
                skipped += 1
    return {"operations": ops, "base_url": base_url, "skipped": skipped}


# ── The transport ─────────────────────────────────────────────────────────


def _scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def _segment(value: Any) -> str:
    """A path input as one encoded path segment; never ``.`` or ``..``."""
    text = quote(_scalar(value), safe="")
    if text and set(text) <= {"."}:
        text = text.replace(".", "%2E")
    return text


def _query_items(name: str, value: Any) -> list[tuple[str, str]]:
    if isinstance(value, list):
        return [(name, _scalar(v)) for v in value]
    return [(name, _scalar(value))]


def _text_result(text: str, *, error: bool) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": error}


class ApiTransport(HttpTransport):
    """Answers the MCP methods for an HTTP API record (no MCP server behind
    it): ``initialize``, ``tools/list`` from the operations, ``tools/call``
    as one HTTP request. Inherits the HTTP client, OAuth client credentials
    and the manager's session reset from :class:`HttpTransport`."""

    def __init__(self, record: dict[str, Any]) -> None:
        super().__init__(record)
        self._ops = {op["name"]: op for op in coerce_operations(record.get("operations"))}

    async def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        if method == "initialize":
            return {"protocolVersion": self.protocol_version, "capabilities": {"tools": {}},
                    "serverInfo": {"name": str(self._record.get("name") or "api"),
                                   "version": "api"}}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [{"name": op["name"], "description": op["description"] or op["name"],
                               "inputSchema": op["input_schema"]} for op in self._ops.values()]}
        if method == "tools/call":
            name = str((params or {}).get("name") or "")
            op = self._ops.get(name)
            if op is None:
                raise MCPTransportError(f"This API has no operation named '{name}'")
            arguments = (params or {}).get("arguments") or {}
            if not isinstance(arguments, dict):
                raise MCPTransportError("arguments must be an object")
            return await self._call(op, arguments)
        raise MCPTransportError(f"An API connection doesn't answer {method}")

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        return None

    def _build(self, op: dict, arguments: dict) -> tuple[str, list[tuple[str, str]], Any] | str:
        """``(url, query, body)`` for one call, or the reason it can't go."""
        base = self.url
        path = op["path"]
        used: set[str] = set()
        for ph in placeholders(path):
            if ph not in arguments or arguments[ph] in (None, ""):
                return f"Missing input: {ph}"
            path = path.replace("{" + ph + "}", _segment(arguments[ph]))
            used.add(ph)
        url = base + path
        b, u = urlsplit(base), urlsplit(url)
        if (u.scheme, u.netloc) != (b.scheme, b.netloc) or not (u.path or "/").startswith(b.path or "/"):
            return "That call would leave the API's address"
        declared = set((op["input_schema"].get("properties") or {}).keys())
        query: list[tuple[str, str]] = []
        fields: dict[str, Any] = {}
        to_query = op["method"] not in _BODY_METHODS
        for key, value in arguments.items():
            if key in used or key not in declared:
                continue
            if to_query or key in op["query"]:
                if value is not None:
                    query += _query_items(key, value)
            elif key != op["body"]:
                fields[key] = value
        body: Any = None
        if op["method"] in _BODY_METHODS:
            body = arguments.get(op["body"]) if op["body"] else fields
        return url, query, body

    async def _call(self, op: dict, arguments: dict) -> dict[str, Any]:
        built = self._build(op, arguments)
        if isinstance(built, str):
            return _text_result(built, error=True)
        url, query, body = built
        headers = {"Accept": "application/json, text/plain;q=0.9, */*;q=0.5"}
        for k, v in (self._record.get("headers") or {}).items():
            headers[str(k)] = str(v)
        auth_kind = str(self._record.get("api_auth") or "")
        secret = str(self._record.get("client_secret") or "")
        key_name = str(self._record.get("api_key_name") or "")
        auth: tuple[str, str] | None = None
        token = ""
        if self.token_source is not None:
            # A visitor's own sign-in (visitor_accounts): their token only.
            token = await self.token_source(False, "")
            headers["Authorization"] = f"Bearer {token}"
        elif auth_kind == "bearer" and secret:
            headers["Authorization"] = f"Bearer {secret}"
        elif auth_kind == "header" and secret and key_name:
            headers[key_name] = secret
        elif auth_kind == "query" and secret and key_name:
            query = [(k, v) for k, v in query if k != key_name] + [(key_name, secret)]
        elif auth_kind == "basic":
            auth = (str(self._record.get("client_id") or ""), secret)
        elif auth_kind == "client_credentials":
            token = await self._ensure_token()
            if token:
                headers["Authorization"] = f"Bearer {token}"

        kwargs: dict[str, Any] = {"params": query or None, "headers": headers,
                                  "timeout": CALL_TIMEOUT_S, "follow_redirects": False}
        if auth is not None:
            kwargs["auth"] = auth
        if body is not None:
            kwargs["json"] = body
        status, text, cut = await self._send(op["method"], url, kwargs)
        if status == 401 and self.token_source is not None:
            # Revoked or expired early: their token once more, refreshed.
            headers["Authorization"] = f"Bearer {await self.token_source(True, token)}"
            status, text, cut = await self._send(op["method"], url, kwargs)
        if status == 401 and auth_kind == "client_credentials":
            self._access_token = None  # fetched again on the next call
        if 300 <= status < 400:
            return _text_result(REDIRECT_MESSAGE.format(status=status), error=True)
        if status >= 400:
            return _text_result(f"HTTP {status}\n{text[:_ERROR_BODY_CHARS]}", error=True)
        if cut:
            text += CUT_NOTE.format(kb=MAX_ANSWER_BYTES // 1000)
        return _text_result(text or f"HTTP {status} (no content)", error=False)

    async def _send(self, method: str, url: str, kwargs: dict[str, Any]) -> tuple[int, str, bool]:
        """One request: ``(status, text, cut)``, the answer read up to the cap."""
        client = await self._http()
        try:
            async with client.stream(method, url, **kwargs) as resp:
                self.last_status_code = resp.status_code
                chunks: list[bytes] = []
                size = 0
                cut = False
                async for chunk in resp.aiter_bytes():
                    room = MAX_ANSWER_BYTES - size
                    if len(chunk) > room:
                        chunks.append(chunk[:room])
                        cut = True
                        break
                    chunks.append(chunk)
                    size += len(chunk)
                status = resp.status_code
                encoding = resp.encoding or "utf-8"
        except httpx.TimeoutException:
            raise MCPTransportError(f"The API didn't answer within {int(CALL_TIMEOUT_S)} s") from None
        except httpx.HTTPError as exc:
            # The request's URL may carry a key in its query: never in the message.
            raise MCPTransportError(f"The API couldn't be reached ({type(exc).__name__})") from None
        return status, b"".join(chunks).decode(encoding, "replace"), cut
