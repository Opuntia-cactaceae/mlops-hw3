"""The single agent SSE framing and generation state contract."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field


class StreamProtocolError(ValueError):
    pass


def iter_events(lines: Iterable[str]) -> Iterator[tuple[str, dict]]:
    name, data = "message", []
    for line in lines:
        if not line:
            if data:
                try:
                    payload = json.loads("\n".join(data))
                except ValueError as error:
                    raise StreamProtocolError("invalid_sse_json") from error
                if not isinstance(payload, dict):
                    raise StreamProtocolError("invalid_sse_payload")
                yield name, payload
            name, data = "message", []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            name = line[6:].lstrip(" ")
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    # An event is dispatched only by an empty line, never by EOF.
    if data:
        raise StreamProtocolError("unterminated_sse_event")


@dataclass
class StreamState:
    request_id: str | None = None
    generations: dict[str, str] = field(default_factory=dict)
    discarded: set[str] = field(default_factory=set)
    committed_generation: str | None = None
    answer: str = ""
    terminal: dict | None = None
    error_code: str | None = None
    started: bool = False

    def feed(self, name: str, data: dict) -> None:
        if self.terminal is not None:
            raise StreamProtocolError("event_after_done")
        request_id = data.get("request_id")
        if request_id:
            if self.request_id is not None and self.request_id != request_id:
                raise StreamProtocolError("request_id_mismatch")
            self.request_id = request_id
        if name == "start":
            if self.started or self.generations or not request_id:
                raise StreamProtocolError("invalid_start")
            self.started = True
        elif name in {"delta", "discard", "commit"}:
            generation = data.get("generation_id")
            if not self.started or not isinstance(generation, str) or not generation:
                raise StreamProtocolError("missing_generation_or_start")
            if generation in self.discarded or self.committed_generation is not None:
                raise StreamProtocolError("closed_generation")
            if name == "delta":
                if any(value != generation for value in self.generations):
                    raise StreamProtocolError("overlapping_generations")
                text = data.get("text")
                if not isinstance(text, str) or not text:
                    raise StreamProtocolError("empty_delta")
                self.generations[generation] = self.generations.get(generation, "") + text
            elif name == "discard":
                if generation not in self.generations:
                    raise StreamProtocolError("discard_unknown_generation")
                del self.generations[generation]
                self.discarded.add(generation)
            else:
                answer = self.generations.get(generation, "")
                if not answer.strip():
                    raise StreamProtocolError("commit_empty_generation")
                self.committed_generation, self.answer = generation, answer
        elif name == "error":
            if self.error_code is not None:
                raise StreamProtocolError("duplicate_error")
            self.error_code = data.get("code") or "agent_error"
        elif name == "done":
            status = data.get("status")
            if not request_id or status not in {
                "completed",
                "limit_reached",
                "failed",
                "cancelled",
            }:
                raise StreamProtocolError("invalid_done")
            if status in {"completed", "limit_reached"}:
                if (
                    data.get("committed") is False
                    or self.error_code
                    or self.committed_generation is None
                ):
                    raise StreamProtocolError("done_without_commit")
            elif data.get("committed"):
                raise StreamProtocolError("failed_done_committed")
            self.terminal = data
        elif name not in {"tool_start", "tool_end", "limit", "model_input"}:
            raise StreamProtocolError("unknown_event")

    def finish(self) -> tuple[bool, str | None]:
        if self.terminal is None:
            return False, "incomplete_stream"
        if self.error_code:
            return False, self.error_code
        if self.terminal["status"] != "completed":
            return False, self.terminal["status"]
        return True, None
