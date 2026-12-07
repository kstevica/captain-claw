"""The WhatsApp Web supervisor polls /events every few seconds through one
client, not a new client per poll."""

import httpx
import pytest

from captain_claw.flight_deck import whatsapp_web_supervisor as sup


class FakeDB:
    def __init__(self):
        self.bells = []

    async def add_notification(self, user_id, kind, title, body):
        self.bells.append((user_id, kind, title, body))


@pytest.fixture
def service(monkeypatch):
    """Every AsyncClient the supervisor makes talks to a fake service."""
    made, seen = [], []
    state = {"down": False}

    def handler(request):
        if state["down"]:
            raise httpx.ConnectError("refused", request=request)
        seen.append(request)
        after = int(request.url.params.get("after", 0))
        return httpx.Response(200, json={"events": [
            {"seq": after + 1, "user_id": "u1", "kind": "notice", "title": "Unlinked", "body": "On the phone"},
        ]})

    real = httpx.AsyncClient

    class Recording(real):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(sup.httpx, "AsyncClient", Recording)
    return made, seen, state


async def test_polls_share_one_client(tmp_path, service):
    made, seen, _ = service
    db = FakeDB()
    s = sup.Supervisor(tmp_path, db)
    s._port = 4321
    for _ in range(3):
        await s._tick()
    assert len(made) == 1
    assert [r.url.params["after"] for r in seen] == ["0", "1", "2"]
    assert s._seq == 3
    assert len(db.bells) == 3


async def test_detach_closes_the_client_and_a_later_poll_opens_a_new_one(tmp_path, service):
    made, _, _ = service
    s = sup.Supervisor(tmp_path, FakeDB())
    s._port = 4321
    await s._tick()
    await s.detach()
    assert made[0].is_closed
    assert s._poll_client is None
    await s._tick()
    assert len(made) == 2 and not made[1].is_closed


async def test_service_not_answering_drops_the_port(tmp_path, service):
    made, _, state = service
    s = sup.Supervisor(tmp_path, FakeDB())
    s._port = 4321
    state["down"] = True
    await s._tick()
    assert s._port == 0
    assert len(made) == 1
