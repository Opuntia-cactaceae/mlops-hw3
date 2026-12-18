"""Repository contracts and shared exceptions."""

from dataclasses import dataclass


class ConversationMissing(Exception):
    pass


class ConversationBusy(Exception):
    pass


class IdempotencyConflict(Exception):
    pass


class MemoryNotFound(Exception):
    pass


@dataclass(frozen=True)
class RequestStart:
    request_id: str
    status: str
    cached_answer: str | None = None
    existing: bool = False


def mutation_answer(action: str, row: dict):
    memory_id, version = row["memory_id"], row["version"]
    if action == "create":
        answer = f"Сохранил факт памяти {memory_id} (версия {version})."
    elif action == "update":
        answer = f"Обновил факт памяти {memory_id} до версии {version}."
    elif action == "delete":
        answer = f"Удалил факт памяти {memory_id}."
        version -= 1
    else:
        raise ValueError("Unknown memory action")
    return answer, [{"memory_id": memory_id, "version": version}]
