from collections import deque
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()
scenarios: deque[dict] = deque()
clock = datetime(2026, 1, 1, tzinfo=UTC)
last_request: dict = {}


@app.get("/control/state")
async def state():
    return {
        "now": clock.isoformat(),
        "queued_responses": len(scenarios),
        "last_request": last_request,
    }


@app.post("/control/scenarios")
async def set_scenarios(request: Request):
    payload = await request.json()
    scenarios.clear()
    scenarios.extend(payload["responses"])
    return {"queued": len(scenarios)}


@app.post("/control/advance")
async def advance_clock(request: Request):
    global clock
    payload = await request.json()
    clock += timedelta(seconds=float(payload.get("seconds", 0)))
    return {"now": clock.isoformat()}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    global last_request
    last_request = await request.json()
    item = scenarios.popleft() if scenarios else {"status": 200}
    headers = {
        "x-ratelimit-limit-requests": str(item.get("rpd", 900)),
        "x-ratelimit-remaining-requests": str(item.get("rpd_remaining", 899)),
        "x-ratelimit-limit-tokens": str(item.get("tpm", 6500)),
        "x-ratelimit-remaining-tokens": str(item.get("tpm_remaining", 6400)),
        "x-ratelimit-reset-requests": "1h",
        "x-ratelimit-reset-tokens": "10s",
    }
    if "retry_after" in item:
        headers["retry-after"] = str(item["retry_after"])
    if item.get("status", 200) != 200:
        return JSONResponse(
            {"error": {"message": "controlled test response", "type": "test"}},
            status_code=item["status"],
            headers=headers,
        )
    return JSONResponse(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": int(clock.timestamp()),
            "model": "openai/gpt-oss-20b",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": item.get("text", "mock answer")},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": item.get("prompt_tokens", 12),
                "completion_tokens": item.get("completion_tokens", 4),
                "total_tokens": item.get("prompt_tokens", 12) + item.get("completion_tokens", 4),
                "prompt_tokens_details": {"cached_tokens": item.get("cached_tokens", 0)},
                "completion_tokens_details": {"reasoning_tokens": item.get("reasoning_tokens", 0)},
            },
        },
        headers=headers,
    )
