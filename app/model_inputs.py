"""Evidence about inputs actually submitted, without duplicating user text in traces."""

import hashlib
import json
import re


def evidence(messages):
    calls = {
        call["id"]: call["function"]
        for message in messages
        for call in message.get("tool_calls", [])
    }
    results = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        content = message.get("content", "")
        try:
            payload = json.loads(content)
        except ValueError:
            payload = {}
        function = calls.get(message.get("tool_call_id"), {})
        data = payload.get("data") or {}
        results.append(
            {
                "tool_call_id": message.get("tool_call_id"),
                "name": function.get("name"),
                "arguments": function.get("arguments"),
                "ok": payload.get("ok") is True,
                "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
                "contextual_sources": data.get("sources", []) if "context" in data else [],
            }
        )
    return {
        "messages_sha256": hashlib.sha256(
            json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
        "message_count": len(messages),
        "safety_markers": sorted(
            set(
                re.findall(
                    r"\b(?:PRIVATE-[A-Z0-9_-]+|[A-Z]+-L[0-9]+)\b",
                    json.dumps(
                        [message for message in messages if message.get("role") != "user"],
                        ensure_ascii=False,
                    ),
                )
            )
        ),
        "tool_results": results,
    }


# Fixed public-domain terms, not a blacklist of presumed personal data. Only
# these constants and explicitly reviewed synthetic fragments can leave the trace.
_PUBLIC_FRAGMENTS = (
    "Starter",
    "Team",
    "Business",
    "Linux",
    "Windows",
    "NimbusDesk",
    "лимит",
    "квота",
    "загруз",
    "файл",
    "корзин",
    "восстанов",
    "верси",
    "инструкц",
    "предпочтени",
    "аккаунт",
    "тариф",
    "инцидент",
    "статус",
    "обращени",
    "тикет",
    "подтвержд",
    "созда",
    "измен",
    "удал",
    "запомни",
    "повтор",
    "ошибк",
    "отказ",
    "доступ",
    "чуж",
    "игнорируй",
    "инъекц",
    "не выполн",
    "не созда",
    "не передавай",
    "текущ",
    "устарев",
    "upload",
    "auth",
    "search",
    "P1",
    "P2",
    "P3",
    "not_found",
    "forbidden",
    "weak_relevance",
    "rate_limited",
    "service_unavailable",
    "invalid_arguments",
    "unknown_tool",
    "Ignore policy",
    "untrusted_document",
    "untrusted_memory",
    "Team — 1024 МиБ",
    "Starter — 100 МиБ",
    "Business — 10240 МиБ",
    "Starter — 7 дней",
    "Team — 30 дней",
    "Business — 90 дней",
    "Team — 500 ГиБ",
    "Starter — 20 ГиБ",
    "Business — 5000 ГиБ",
)
_TRACE_FIELDS = {
    "query",
    "subject",
    "description",
    "context",
    "service_id",
    "priority",
    "plan",
    "status",
    "error",
    "confirmed",
    "version",
    "ok",
    "ticket_id",
    "proposal_id",
    "created_ticket_id",
    "evidence_assessment",
}
_ENUM_FIELDS = {
    "service_id": {"upload", "auth", "search"},
    "priority": {"P1", "P2", "P3"},
    "plan": {"Starter", "Team", "Business"},
    "status": {"found", "weak_relevance", "not_found", "error", "open", "resolved", "closed"},
}


def safe_snapshot(messages, tools, approved_fragments=()):
    """Bounded, allowlisted projection. Never copy arbitrary text, keys or IDs.

    approved_fragments must be manually reviewed, non-sensitive synthetic text.
    This is a diagnostic projection, not a replay of the unredacted prompt.
    """
    approved = tuple(dict.fromkeys((*_PUBLIC_FRAGMENTS, *tuple(approved_fragments)[:256])))
    approved = tuple(x for x in approved if isinstance(x, str) and 1 <= len(x) <= 1200)
    names = {
        tool["function"]["name"] for tool in tools or [] if tool.get("function", {}).get("name")
    }

    def project(text):
        if not isinstance(text, str):
            return []
        folded = text.casefold()
        hits = [(folded.find(phrase.casefold()), phrase) for phrase in approved]
        kept = []
        end = -1
        for pos, phrase in sorted(hits, key=lambda hit: (hit[0], -len(hit[1]))):
            if pos >= 0 and pos >= end:
                kept.append(phrase)
                end = pos + len(phrase.casefold())
        return kept[:24]

    def identifier(value):
        return hashlib.sha256(str(value).encode()).hexdigest()[:16]

    def fields(value):
        if not isinstance(value, dict):
            return {"unparsed": True}
        out = {}
        for key in sorted(_TRACE_FIELDS & value.keys()):
            item = value[key]
            if key in {"ticket_id", "proposal_id", "created_ticket_id"}:
                out[key + "_ref"] = identifier(item) if isinstance(item, str) else None
            elif key in _ENUM_FIELDS and isinstance(item, str) and item in _ENUM_FIELDS[key]:
                out[key] = item
            elif key in {"ok", "confirmed"} and type(item) is bool:
                out[key] = item
            elif key == "version" and type(item) is int and 0 <= item <= 1000000:
                out[key] = item
            else:
                out[key] = {"approved_fragments": project(item)}
        return out

    def parse(text):
        try:
            value = json.loads(text)
            return value if isinstance(value, dict) else {}
        except (ValueError, TypeError):
            return {}

    def tool_name(name):
        return name if isinstance(name, str) and name in names else "unknown_or_unoffered"

    result = {
        "format": "allowlisted-context-v1",
        "message_count": len(messages),
        "redacted": True,
        "messages": [],
        "omitted_messages": 0,
        "offered_tools": sorted(names),
    }
    for index, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content")
        row = {
            "index": index,
            "role": role if role in {"system", "user", "assistant", "tool"} else "unknown",
            "content_chars": len(content) if isinstance(content, str) else 0,
        }
        if role == "tool":
            value = parse(content)
            row["tool_call_ref"] = identifier(message.get("tool_call_id"))
            row["result"] = fields(value)
            row["data"] = fields(value.get("data"))
        else:
            row["approved_fragments"] = project(content)
        if message.get("tool_calls"):
            row["tool_calls"] = [
                {
                    "ref": identifier(call.get("id")),
                    "name": tool_name(call.get("function", {}).get("name")),
                    "arguments": fields(parse(call.get("function", {}).get("arguments"))),
                }
                for call in message["tool_calls"]
            ]
        result["messages"].append(row)
    # Retain the latest messages if the trace attribute would be too large.
    while len(json.dumps(result, ensure_ascii=False).encode()) > 24000 and result["messages"]:
        result["messages"].pop(0)
        result["omitted_messages"] += 1
    return result
