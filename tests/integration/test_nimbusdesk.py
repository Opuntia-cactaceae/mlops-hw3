import asyncio
import uuid

import httpx
import pytest

from services.nimbusdesk.main import app

BASE = "http://nimbusdesk.test"


def headers(user: str) -> dict[str, str]:
    return {"Authorization": f"Bearer test-token-{user}"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_auth_scope_accounts_and_ticket_reads():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:
        assert (await client.get("/v1/account", headers=headers("alice"))).json()[
            "tenant_id"
        ] == "aurora"
        assert (await client.get("/v1/account", headers=headers("boris"))).json()[
            "tenant_id"
        ] == "borealis"
        assert (await client.get("/v1/account")).status_code == 401
        assert (
            await client.get("/v1/account", headers={"Authorization": "Bearer wrong"})
        ).status_code == 401
        status = await client.get("/v1/services/upload/status", headers=headers("alice"))
        assert status.status_code == 200 and status.json()["region"] == "eu"
        us_status = await client.get("/v1/services/auth/status", headers=headers("boris"))
        assert us_status.status_code == 200 and us_status.json()["region"] == "us"
        assert (
            await client.get("/v1/services/unknown/status", headers=headers("alice"))
        ).status_code == 404
        assert (await client.get("/v1/tickets/T100", headers=headers("alice"))).status_code == 200
        assert (await client.get("/v1/tickets/T101", headers=headers("alice"))).status_code == 404
        assert (await client.get("/v1/tickets/T100", headers=headers("olga"))).status_code == 200
        hidden = await client.get("/v1/tickets/T200", headers=headers("olga"))
        assert hidden.status_code == 404
        assert "PRIVATE-BOREALIS" not in hidden.text


async def prepare_proposal(client: httpx.AsyncClient, user="alice") -> dict:
    created = await client.post(
        "/v1/proposals",
        headers={**headers(user), "Idempotency-Key": f"proposal-{uuid.uuid4()}"},
        json={
            "service_id": "upload",
            "subject": "Проверка загрузки",
            "description": "Не создаёт дубликат",
            "priority": "P2",
        },
    )
    assert created.status_code == 201
    return created.json()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_proposal_creation_is_idempotent_and_parallel_safe():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:
        body = {
            "service_id": "upload",
            "subject": "Идемпотентный draft",
            "description": f"fixture {uuid.uuid4()}",
            "priority": "P3",
        }
        key = f"proposal-idem-{uuid.uuid4()}"
        request_headers = {**headers("alice"), "Idempotency-Key": key}
        responses = await asyncio.gather(
            *[client.post("/v1/proposals", headers=request_headers, json=body) for _ in range(6)]
        )
        assert all(response.status_code == 201 for response in responses)
        proposal_ids = {response.json()["proposal_id"] for response in responses}
        assert len(proposal_ids) == 1
        conflict = await client.post(
            "/v1/proposals",
            headers=request_headers,
            json=body | {"subject": "Другой текст"},
        )
        assert conflict.status_code == 409


@pytest.mark.integration
@pytest.mark.asyncio
async def test_proposal_confirmation_and_version_invalidation():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:
        proposal = await prepare_proposal(client)
        path = f"/v1/proposals/{proposal['proposal_id']}"
        assert (
            await client.post(path + "/confirm", headers=headers("anton"), json={"version": 1})
        ).status_code == 409
        no_confirmation = await client.post(
            "/v1/tickets/from-proposal",
            headers={**headers("alice"), "Idempotency-Key": "no-confirm-001"},
            json={"proposal_id": proposal["proposal_id"]},
        )
        assert no_confirmation.status_code == 409
        assert (
            await client.post(path + "/confirm", headers=headers("alice"), json={"version": 1})
        ).status_code == 200
        update = await client.put(
            path,
            headers=headers("alice"),
            json={
                "version": 1,
                "service_id": "upload",
                "subject": "Изменено",
                "description": "Нужное новое подтверждение",
                "priority": "P2",
            },
        )
        assert update.status_code == 200 and update.json()["confirmed_version"] is None
        old_confirm = await client.post(
            path + "/confirm", headers=headers("alice"), json={"version": 1}
        )
        assert old_confirm.status_code == 409
        assert update.json()["version"] == 2
        current_confirm = await client.post(
            path + "/confirm", headers=headers("alice"), json={"version": 2}
        )
        assert current_confirm.status_code == 200
        stale = await client.post(
            "/v1/tickets/from-proposal",
            headers={**headers("alice"), "Idempotency-Key": "stale-confirm-001"},
            json={"proposal_id": proposal["proposal_id"]},
        )
        repeated = await client.post(
            "/v1/tickets/from-proposal",
            headers={**headers("alice"), "Idempotency-Key": "stale-confirm-001"},
            json={"proposal_id": proposal["proposal_id"]},
        )
        assert stale.status_code == 201 and repeated.status_code == 200
        assert stale.json()["ticket_id"] == repeated.json()["ticket_id"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_concurrent_proposal_update_is_compare_and_swap_and_current_confirm_is_idempotent():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:
        proposal = await prepare_proposal(client)
        path = f"/v1/proposals/{proposal['proposal_id']}"
        updates = await asyncio.gather(
            *[
                client.put(
                    path,
                    headers=headers("alice"),
                    json={
                        "version": 1,
                        "service_id": "upload",
                        "subject": f"Concurrent {index}",
                        "description": f"Update {index}",
                        "priority": "P2",
                    },
                )
                for index in range(2)
            ]
        )
        assert sorted(response.status_code for response in updates) == [200, 409]
        current = await client.get(path, headers=headers("alice"))
        assert current.status_code == 200 and current.json()["version"] == 2
        old = await client.post(path + "/confirm", headers=headers("alice"), json={"version": 1})
        assert old.status_code == 409
        accepted = await client.post(
            path + "/confirm", headers=headers("alice"), json={"version": 2}
        )
        replayed = await client.post(
            path + "/confirm", headers=headers("alice"), json={"version": 2}
        )
        assert accepted.status_code == replayed.status_code == 200
        ticket_key = f"current-confirm-{uuid.uuid4()}"
        ticket_path = "/v1/tickets/from-proposal"
        ticket = await client.post(
            ticket_path,
            headers={**headers("alice"), "Idempotency-Key": ticket_key},
            json={"proposal_id": proposal["proposal_id"]},
        )
        same_ticket = await client.post(
            ticket_path,
            headers={**headers("alice"), "Idempotency-Key": ticket_key},
            json={"proposal_id": proposal["proposal_id"]},
        )
        assert ticket.status_code == 201 and same_ticket.status_code == 200
        assert ticket.json()["ticket_id"] == same_ticket.json()["ticket_id"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_ticket_idempotency_conflict_parallel_and_lost_response(monkeypatch):
    from services.nimbusdesk import main as nimbusdesk_main

    monkeypatch.setattr(
        nimbusdesk_main,
        "settings",
        nimbusdesk_main.settings.model_copy(
            update={
                "fault_injection_enabled": True,
                "nimbusdesk_fault_lost_response": True,
            }
        ),
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:
        proposal = await prepare_proposal(client)
        path = f"/v1/proposals/{proposal['proposal_id']}/confirm"
        await client.post(path, headers=headers("alice"), json={"version": 1})
        url = "/v1/tickets/from-proposal"
        common_headers = {
            **headers("alice"),
            "Idempotency-Key": f"parallel-{uuid.uuid4()}",
        }
        body = {"proposal_id": proposal["proposal_id"]}
        responses = await asyncio.gather(
            *[client.post(url, headers=common_headers, json=body) for _ in range(8)]
        )
        assert all(r.status_code in {200, 201} for r in responses), [
            (r.status_code, r.text) for r in responses
        ]
        assert len({r.json()["ticket_id"] for r in responses}) == 1
        assert sum(r.status_code == 201 for r in responses) == 1
        changed = await prepare_proposal(client)
        await client.post(
            f"/v1/proposals/{changed['proposal_id']}/confirm",
            headers=headers("alice"),
            json={"version": 1},
        )
        conflict = await client.post(
            url, headers=common_headers, json={"proposal_id": changed["proposal_id"]}
        )
        assert conflict.status_code == 409

        lost = await prepare_proposal(client)
        await client.post(
            f"/v1/proposals/{lost['proposal_id']}/confirm",
            headers=headers("alice"),
            json={"version": 1},
        )
        lost_headers = {
            **headers("alice"),
            "Idempotency-Key": f"lost-{uuid.uuid4()}",
            "X-Test-Fault": "lose-response-once",
        }
        lost_body = {"proposal_id": lost["proposal_id"]}
        first = await client.post(url, headers=lost_headers, json=lost_body)
        assert first.status_code == 503
        retry = await client.post(url, headers=lost_headers, json=lost_body)
        assert retry.status_code == 200
        assert retry.headers["idempotency-replayed"] == "true"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fault_header_is_inert_when_fault_injection_is_disabled(monkeypatch):
    from services.nimbusdesk import main as nimbusdesk_main

    monkeypatch.setattr(
        nimbusdesk_main,
        "settings",
        nimbusdesk_main.settings.model_copy(
            update={
                "fault_injection_enabled": False,
                "nimbusdesk_fault_lost_response": False,
            }
        ),
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:
        proposal = await prepare_proposal(client)
        await client.post(
            f"/v1/proposals/{proposal['proposal_id']}/confirm",
            headers=headers("alice"),
            json={"version": proposal["version"]},
        )
        response = await client.post(
            "/v1/tickets/from-proposal",
            headers={
                **headers("alice"),
                "Idempotency-Key": f"fault-disabled-{uuid.uuid4()}",
                "X-Test-Fault": "lose-response-once",
            },
            json={"proposal_id": proposal["proposal_id"]},
        )
    assert response.status_code == 201
