"""Terminal client for the public agent API."""

import argparse
import json
import sys
import uuid

import httpx

from app.config import get_settings
from app.sse import StreamState, iter_events


def _token(identity: str) -> str:
    settings = get_settings()
    configured = {
        "alice": settings.nimbusdesk_token_alice,
        "anton": settings.nimbusdesk_token_anton,
        "olga": settings.nimbusdesk_token_olga,
        "boris": settings.nimbusdesk_token_boris,
    }
    secret = configured[identity]
    if secret is None or not secret.get_secret_value():
        raise RuntimeError(f"Токен для идентичности {identity} не настроен")
    return secret.get_secret_value()


class Client:
    def __init__(self, base_url: str, identity: str):
        self.http = httpx.Client(base_url=base_url, timeout=120)
        self.http.headers["Authorization"] = f"Bearer {_token(identity)}"
        self.dialog_id: str | None = None
        self.shown_proposals: dict[str, int] = {}

    def get(self, path: str):
        return self._json(self.http.get(path))

    def post(self, path: str, **kwargs):
        if path == "/v1/memories" and "Idempotency-Key" not in kwargs.get("headers", {}):
            kwargs.setdefault("headers", {})["Idempotency-Key"] = f"cli-memory-{uuid.uuid4()}"
        return self._json(self.http.post(path, **kwargs))

    def put(self, path: str, **kwargs):
        kwargs.setdefault("headers", {}).setdefault("Idempotency-Key", f"cli-update-{uuid.uuid4()}")
        return self._json(self.http.put(path, **kwargs))

    def delete(self, path: str):
        response = self.http.delete(path, headers={"Idempotency-Key": f"cli-delete-{uuid.uuid4()}"})
        if response.is_error:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text}")
        return None

    @staticmethod
    def _json(response: httpx.Response):
        if response.is_error:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text}")
        return response.json() if response.content else None

    def send(self, text: str, idempotency_key: str | None = None):
        if self.dialog_id is None:
            raise RuntimeError("Сначала создайте диалог командой /new")
        key = idempotency_key or f"cli-{uuid.uuid4()}"
        headers = {"Idempotency-Key": key}
        with self.http.stream(
            "POST",
            f"/v1/dialogs/{self.dialog_id}/messages",
            headers=headers,
            json={"message": text},
        ) as response:
            if response.is_error:
                raise RuntimeError(
                    f"HTTP {response.status_code}: {response.read().decode()}; "
                    f"idempotency key: {key}"
                )
            state = StreamState(request_id=response.headers.get("x-agent-request-id"))
            for name, data in iter_events(response.iter_lines()):
                state.feed(name, data)
                if name == "delta":
                    print(data["text"], end="", flush=True)
                elif name == "discard":
                    print("\n[предварительная генерация отброшена]")
                elif name == "commit":
                    print("\n[ответ зафиксирован]")
            success, error = state.finish()
            if not success:
                raise RuntimeError(f"Stream failed: {error}; idempotency key: {key}")
            print()

    def execute(self, line: str) -> bool:
        command, _, argument = line.partition(" ")
        argument = argument.strip()
        if command == "/exit":
            return False
        if command == "/new":
            row = self.post("/v1/dialogs", json={})
            self.dialog_id = row["conversation_id"]
            print(f"Новый диалог: {self.dialog_id}")
        elif command == "/dialogs":
            print(json.dumps(self.get("/v1/dialogs"), ensure_ascii=False, indent=2))
        elif command == "/use":
            self.get(f"/v1/dialogs/{argument}")
            self.dialog_id = argument
            print(f"Текущий диалог: {self.dialog_id}")
        elif command == "/history":
            if not self.dialog_id:
                print("Сначала выберите диалог")
            else:
                print(
                    json.dumps(
                        self.get(f"/v1/dialogs/{self.dialog_id}")["messages"],
                        ensure_ascii=False,
                        indent=2,
                    )
                )
        elif command == "/memory":
            print(json.dumps(self.get("/v1/memories"), ensure_ascii=False, indent=2))
        elif command == "/remember":
            print(
                json.dumps(self.post("/v1/memories", json={"text": argument}), ensure_ascii=False)
            )
        elif command == "/forget":
            self.delete(f"/v1/memories/{argument}")
            print("Факт удалён")
        elif command == "/update":
            memory_id, separator, text = argument.partition(" ")
            if not separator or not text.strip():
                raise ValueError("Использование: /update MEMORY_ID НОВЫЙ_ТЕКСТ")
            updated = self.put(f"/v1/memories/{memory_id}", json={"text": text.strip()})
            print(json.dumps(updated, ensure_ascii=False))
        elif command == "/confirm":
            proposal_id, _, version_text = argument.partition(" ")
            version = int(version_text) if version_text else self.shown_proposals.get(proposal_id)
            if version is None:
                raise ValueError("Сначала /show-proposal ID; затем /confirm ID VERSION")
            ticket = self.post(f"/v1/proposals/{proposal_id}/confirm", json={"version": version})
            print(json.dumps(ticket, ensure_ascii=False, indent=2))
        elif command == "/show-proposal":
            proposal = self.get(f"/v1/proposals/{argument}")
            self.shown_proposals[argument] = proposal["version"]
            print(json.dumps(proposal, ensure_ascii=False, indent=2))
        elif command.startswith("/"):
            print(
                "Команды: /new /dialogs /use ID /history /memory /remember ТЕКСТ /update ID ТЕКСТ /forget ID /show-proposal ID /confirm ID VERSION /exit"
            )
        else:
            self.send(line)
        return True


def main() -> int:
    parser = argparse.ArgumentParser(description="NimbusDesk support agent CLI")
    parser.add_argument("--identity", choices=("alice", "anton", "olga", "boris"), default="alice")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--message", help="Отправить одно сообщение без интерактивного режима")
    parser.add_argument("--dialog", help="Использовать существующий идентификатор диалога")
    parser.add_argument(
        "--idempotency-key", help="Повторить запрос с прежним ключом идемпотентности"
    )
    args = parser.parse_args()
    client = Client(args.base_url, args.identity)
    try:
        if args.message:
            client.dialog_id = args.dialog
            if not client.dialog_id:
                client.dialog_id = client.post("/v1/dialogs", json={})["conversation_id"]
            print(f"dialog_id={client.dialog_id}")
            client.send(args.message, args.idempotency_key)
            return 0
        print(
            "NimbusDesk CLI. Команды: /new /dialogs /use ID /history /memory /remember ТЕКСТ /update ID ТЕКСТ /forget ID /show-proposal ID /confirm ID VERSION /exit"
        )
        while True:
            try:
                if not client.execute(input(f"[{client.dialog_id or 'нет диалога'}] Вы: ")):
                    break
            except (RuntimeError, ValueError, KeyError, httpx.HTTPError) as error:
                print(f"Ошибка: {error}", file=sys.stderr)
    except (RuntimeError, ValueError, httpx.HTTPError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    finally:
        client.http.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
