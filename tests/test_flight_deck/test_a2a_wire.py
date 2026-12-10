"""A2A on the wire (a2a_wire.py): parts both ways, v1.0 ↔ v0.3, cards, the
methods and versions a door answers, errors, and reading someone else's card."""

from __future__ import annotations

import base64

import pytest

from captain_claw.flight_deck import a2a_wire as w


class TestParts:
    def test_v1_and_v03_parts(self):
        raw = base64.b64encode(b"hi").decode()
        assert w.read_part({"text": "x"}, 0).text == "x"
        assert w.read_part({"kind": "text", "text": "x"}, 0).text == "x"
        p = w.read_part({"raw": raw, "filename": "a.txt", "mediaType": "text/plain"}, 0)
        assert (p.kind, p.raw, p.filename, p.media_type) == ("raw", b"hi", "a.txt", "text/plain")
        p = w.read_part({"kind": "file", "file": {"bytes": raw, "name": "b.txt", "mimeType": "text/plain"}}, 0)
        assert (p.kind, p.raw, p.filename) == ("raw", b"hi", "b.txt")
        assert w.read_part({"url": "https://x/f.pdf"}, 0).url == "https://x/f.pdf"
        assert w.read_part({"kind": "file", "file": {"uri": "https://x/f"}}, 0).kind == "url"
        assert w.read_part({"data": {"a": 1}}, 0).data == {"a": 1}
        assert w.read_part({"kind": "data", "data": [1]}, 0).data == [1]
        # base64url, as some clients send it
        assert w.read_part({"raw": base64.urlsafe_b64encode(b"\xff\xfe").decode().rstrip("=")}, 0).raw == b"\xff\xfe"

    @pytest.mark.parametrize("bad", ["x", {"nothing": 1}, {"text": 5}, {"raw": ""}, {"raw": "!!!"},
                                     {"kind": "file", "file": {}}, {"kind": "file", "file": "x"}])
    def test_bad_parts(self, bad):
        with pytest.raises(w.A2AError) as err:
            w.read_part(bad, 0)
        assert err.value.code == -32602

    def test_a_message(self):
        raw = base64.b64encode(b"x").decode()
        msg = w.read_message({"message": {"role": "ROLE_USER", "contextId": "c", "metadata": {"chat": "B"},
                                          "parts": [{"text": "hi"}, {"raw": raw, "filename": "f.txt"}]}})
        assert msg.message_id.startswith("m") and msg.context_id == "c" and msg.metadata == {"chat": "B"}
        # History keeps the words, never the file's bytes.
        assert msg.wire["parts"][1] == {"filename": "f.txt", "text": "[file: f.txt]"}
        old = w.read_message({"message": {"kind": "message", "role": "user", "messageId": "m9",
                                          "parts": [{"kind": "text", "text": "hey"}]}})
        assert old.message_id == "m9" and old.wire["role"] == "ROLE_USER" and old.wire["parts"] == [{"text": "hey"}]
        for bad in ({}, {"message": {"role": "ROLE_AGENT", "parts": [{"text": "x"}]}},
                    {"message": {"role": "user", "parts": []}},
                    {"message": {"role": "user", "parts": [{"text": "x"}] * (w.MAX_PARTS + 1)}}):
            with pytest.raises(w.A2AError):
                w.read_message(bad)

    def test_words_for_the_agent(self):
        parts = [w.InPart("text", text=" Hello "), w.InPart("data", data={"n": 1}),
                 w.InPart("url", url="https://x/y.pdf", filename="y.pdf"), w.InPart("raw", raw=b"z")]
        assert w.text_of(parts) == 'Hello\n\n```json\n{\n "n": 1\n}\n```\n\n[File at https://x/y.pdf (y.pdf)]'
        assert w.extension_for(w.InPart("raw", media_type="image/png"), 0) == "file-1.png"
        assert w.extension_for(w.InPart("raw", filename="../../etc/x.csv"), 0) == "x.csv"
        assert w.extension_for(w.InPart("raw"), 2) == "file-3.bin"
        assert w.media_type_of("notes.md") == "text/markdown"


class TestVersions:
    def test_both_generations_of_one_task(self):
        msg = w.agent_message([w.text_part("done", "text/markdown")], task_id="t", context_id="c", message_id="m")
        art = {"artifactId": "f", "parts": [w.url_part("https://x/a.pdf", "a.pdf")]}
        t = w.task("t", "c", w.status(w.COMPLETED, timestamp="2026-01-01T00:00:00.000Z"),
                   artifacts=[art], history=[msg])
        old = w.legacy({"task": t})
        assert old["kind"] == "task" and old["status"] == {"state": "completed", "timestamp": "2026-01-01T00:00:00.000Z"}
        assert old["history"][0]["role"] == "agent" and old["history"][0]["kind"] == "message"
        assert old["history"][0]["parts"] == [{"kind": "text", "text": "done"}]
        assert old["artifacts"][0]["parts"] == [{"kind": "file", "file": {
            "uri": "https://x/a.pdf", "name": "a.pdf", "mimeType": "application/pdf"}}]
        back = w.modern(old, w.V03)["task"]
        assert back["status"]["state"] == w.COMPLETED and back["history"][0]["role"] == w.ROLE_AGENT
        assert back["artifacts"][0]["parts"][0]["url"] == "https://x/a.pdf"
        assert w.modern({"task": t}, w.V1) == {"task": t}

    def test_stream_events(self):
        st = w.status_update("t", "c", w.status(w.WORKING))
        old = w.legacy({"statusUpdate": st})
        assert old["kind"] == "status-update" and old["final"] is False and old["status"]["state"] == "working"
        assert w.legacy({"statusUpdate": w.status_update("t", "c", w.status(w.FAILED))})["final"] is True
        assert w.legacy({"statusUpdate": w.status_update("t", "c", w.status(w.INPUT_REQUIRED))})["final"] is True
        art = w.legacy({"artifactUpdate": w.artifact_update("t", "c", {"artifactId": "a", "parts": [{"data": 3}]})})
        assert art["kind"] == "artifact-update" and art["artifact"]["parts"] == [{"kind": "data", "data": {"value": 3}}]
        assert w.modern(old, w.V03)["statusUpdate"]["status"]["state"] == w.WORKING
        assert w.modern({"kind": "message", "role": "agent", "parts": [{"kind": "text", "text": "x"}]}, w.V03) == {
            "message": {"role": w.ROLE_AGENT, "parts": [{"text": "x"}]}}
        assert w.modern("nonsense", w.V1) == {} and w.modern({"what": 1}, w.V1) == {}

    def test_methods_and_versions(self):
        assert w.method_of("SendMessage") == ("SendMessage", w.V1)
        assert w.method_of("message/send") == ("SendMessage", w.V03)
        assert w.method_of("tasks/resubscribe") == ("SubscribeToTask", w.V03)
        assert w.method_of("GetTask", {"A2A-Version": "1.0"}) == ("GetTask", w.V1)
        assert w.method_of("tasks/get", {"A2A-Version": "0.3"}) == ("GetTask", w.V03)
        with pytest.raises(w.A2AError) as err:
            w.method_of("GetTask", {"A2A-Version": "2.0"})
        assert err.value.code == -32009
        with pytest.raises(w.A2AError) as err:
            w.method_of("tasks/send")   # 0.2's name
        assert err.value.code == -32601
        assert w.asked_version({"A2A-Version": ""}) == "0.3"
        assert w.asked_version({}, {"A2A-Version": "1"}) == "1.0"
        assert w.asked_version({}) == ""

    def test_errors(self):
        e = w.error(3, w.A2AError("TASK_NOT_FOUND"))
        assert e["error"]["code"] == -32001 and e["error"]["data"] == [
            {"@type": w.ERROR_INFO_TYPE, "reason": "TASK_NOT_FOUND", "domain": "a2a-protocol.org"}]
        assert "data" not in w.error(3, w.A2AError("TASK_NOT_FOUND"), w.V03)["error"]
        assert "data" not in w.error(3, w.A2AError("INVALID_PARAMS", "bad"))["error"]
        assert w.error(3, w.A2AError("INVALID_PARAMS", "bad"))["error"]["message"] == "bad"

    def test_history(self):
        h = [1, 2, 3]
        assert w.history_slice(h, None) == h and w.history_slice(h, 0) == [] and w.history_slice(h, 2) == [2, 3]


class TestCards:
    def _card(self, shape="both"):
        return w.card(name="A", description="d", url="https://deck/x/a2a", version="1",
                      skills=[w.Skill("s", "S", "does", ["t"], ["ex"])],
                      schemes=[w.Scheme("code", "bearer"),
                               w.Scheme("oauth", "oauth2", authorization_url="https://deck/authorize",
                                        token_url="https://deck/token", scopes={"public:x": "visit"})],
                      shape=shape)

    def test_one_card_for_both(self):
        c = self._card()
        assert c["url"] == "https://deck/x/a2a" and c["protocolVersion"] == "0.3.0"
        assert [i["protocolVersion"] for i in c["supportedInterfaces"]] == ["1.0", "0.3"]
        assert c["securitySchemes"]["code"] == {"type": "http", "scheme": "bearer"}
        assert c["security"] == [{"code": []}, {"oauth": ["public:x"]}]
        assert c["skills"] == [{"id": "s", "name": "S", "description": "does", "tags": ["t"], "examples": ["ex"]}]

    def test_a_pure_v1_card(self):
        c = self._card("v1")
        assert "url" not in c and "security" not in c
        assert c["securitySchemes"]["code"] == {"httpAuthSecurityScheme": {"scheme": "Bearer"}}
        assert c["securityRequirements"][1] == {"schemes": {"oauth": {"list": ["public:x"]}}}
        assert w.card_shape({"A2A-Version": "1.0"}, {}) == "v1" and w.card_shape({}, {}) == "both"

    def test_where_to_call(self):
        assert w.endpoint_of(self._card()) == w.Endpoint("https://deck/x/a2a", w.V1)
        old = {"url": "https://o/a2a", "preferredTransport": "JSONRPC", "protocolVersion": "0.3.0"}
        assert w.endpoint_of(old) == w.Endpoint("https://o/a2a", w.V03)
        assert w.endpoint_of({"url": "https://o/g", "preferredTransport": "GRPC", "additionalInterfaces": [
            {"url": "https://o/j", "transport": "JSONRPC"}]}) == w.Endpoint("https://o/j", w.V03)
        only_v03 = {"supportedInterfaces": [{"url": "https://n/a", "protocolBinding": "JSONRPC",
                                             "protocolVersion": "0.3"}]}
        assert w.endpoint_of(only_v03).version == w.V03
        for bad in ({"supportedInterfaces": [{"url": "h:1", "protocolBinding": "GRPC", "protocolVersion": "1.0"}]},
                    {"url": "ftp://x"}, "x"):
            with pytest.raises(ValueError):
                w.endpoint_of(bad)

    def test_a_summary(self):
        s = w.card_summary(self._card())
        assert s["name"] == "A" and s["skills"] == [{"name": "S", "description": "does", "examples": ["ex"]}]
        assert s["sign_in"] == ["Bearer token", "OAuth 2"] and s["streaming"] is True
        assert w.auth_kinds(self._card("v1")) == ["Bearer token", "OAuth 2"]
        assert w.api_key_header({"securitySchemes": {"k": {"type": "apiKey", "in": "header", "name": "X-Key"}}}) == "X-Key"
        assert w.api_key_header({"securitySchemes": {"k": {"apiKeySecurityScheme": {
            "location": "header", "name": "X-Api"}}}}) == "X-Api"
