"""Exercise a real HTTP disconnect against the isolated mock API and Jaeger."""

import asyncio
import json
import os
from pathlib import Path
from uuid import uuid4

import httpx

from app.config import get_settings
from app.db.connection import make_pool
from app.db.repositories.admin import AdminRepository

ROOT = Path(__file__).resolve().parents[1]


async def run() -> dict:
    settings = get_settings()
    db_name = settings.database_url.rsplit("/", 1)[-1].split("?", 1)[0]
    if not db_name.endswith("_test"):
        raise RuntimeError("Cancellation smoke requires the isolated *_test database")
    token = "test-token-alice"
    headers = {"Authorization": f"Bearer {token}"}
    base_url = os.environ["AGENT_SMOKE_URL"]
    key = f"cancel-smoke-{uuid4()}"
    pool = make_pool(settings.database_url)
    try:
        await pool.open(wait=True)
        admin = AdminRepository(pool)
        async with httpx.AsyncClient(base_url=base_url, timeout=60) as client:
            dialog = (
                (await client.post("/v1/dialogs", headers=headers, json={}))
                .raise_for_status()
                .json()
            )
            dialog_id = dialog["conversation_id"]
            async with client.stream(
                "POST",
                f"/v1/dialogs/{dialog_id}/messages",
                headers={**headers, "Idempotency-Key": key},
                json={"message": "Остановить медленную потоковую генерацию"},
            ) as response:
                response.raise_for_status()
                request_id = response.headers["x-agent-request-id"]
                trace_id = None
                event_name = None
                async for line in response.aiter_lines():
                    if line.startswith("event: "):
                        event_name = line[7:]
                    elif line.startswith("data: ") and event_name == "start":
                        try:
                            trace_id = json.loads(line[6:]).get("trace_id")
                        except json.JSONDecodeError:
                            trace_id = None
                    if line == "event: delta":
                        break
            state = None
            result_id = None
            assistant_count = -1
            for _ in range(150):
                row = await admin.request_state(request_id)
                if row:
                    state, result_id = row["status"], row["result_message_id"]
                    assistant_count = await admin.assistant_count(request_id)
                if state != "running":
                    break
                await asyncio.sleep(0.05)
            if state != "cancelled" or result_id is not None or assistant_count:
                raise AssertionError("Disconnect did not cancel the unfinished response cleanly")
    finally:
        await pool.close()

    from tools.export_jaeger_traces import export as export_traces

    trace_manifest = export_traces({"cancellation": trace_id}) if trace_id else {}
    exported = trace_manifest.get("cancellation", {})
    result = {
        "status": "PASS" if exported.get("status") == "PASS" else "FAIL",
        "provider": "mock",
        "request_id": request_id,
        "trace_id": trace_id,
        "request_state": state,
        "completed_assistant_messages": assistant_count,
        "trace": exported,
        "trace_json": exported.get("path"),
        "jaeger_trace_found": exported.get("status") == "PASS",
    }
    if result["status"] != "PASS":
        raise AssertionError(f"Cancellation trace is missing or incomplete: {exported}")
    path = ROOT / exported["path"].replace(
        f"cancellation-{trace_id}.json", "cancellation_summary.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    asyncio.run(run())
