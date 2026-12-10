"""vast.ai client: instance listing uses /api/v1/instances/ and follows next_token;
get_instance() unwraps the {"instances": obj} response.

/api/v0/instances/ answers 410 deprecated_endpoint, so list_instances() must not call it.
"""

from __future__ import annotations

import httpx

from captain_claw.vastai.client import VastAIClient


def _client(handler) -> tuple[VastAIClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def _h(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = VastAIClient("test-key")
    client._http = httpx.AsyncClient(
        transport=httpx.MockTransport(_h),
        headers={"Authorization": "Bearer test-key"},
    )
    return client, seen


async def test_list_instances_uses_v1_and_pages():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/v1/instances/":
            return httpx.Response(410, json={"error": "deprecated_endpoint"})
        if request.url.params.get("after_token") == "page2":
            return httpx.Response(200, json={"instances": [{"id": 3}], "next_token": None})
        return httpx.Response(
            200, json={"instances": [{"id": 1}, {"id": 2}], "next_token": "page2"}
        )

    client, seen = _client(handler)
    try:
        instances = await client.list_instances()
    finally:
        await client.close()

    assert [i["id"] for i in instances] == [1, 2, 3], "both pages returned in order"
    assert [r.url.host for r in seen] == ["console.vast.ai"] * 2
    assert "after_token" not in seen[0].url.params
    assert seen[1].url.params["after_token"] == "page2"


async def test_list_instances_empty_account():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"instances": [], "next_token": None})

    client, _ = _client(handler)
    try:
        assert await client.list_instances() == []
    finally:
        await client.close()


async def test_get_instance_unwraps_object_and_stays_on_v0():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"instances": {"id": 7, "actual_status": "running", "gpu_name": "RTX 3090"}}
        )

    client, seen = _client(handler)
    try:
        inst = await client.get_instance(7)
    finally:
        await client.close()

    assert seen[0].url.path == "/api/v0/instances/7/"
    assert inst["actual_status"] == "running", "fields read from inside the wrapper"
    assert inst["gpu_name"] == "RTX 3090"
