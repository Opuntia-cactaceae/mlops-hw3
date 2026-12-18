# Демонстрация NimbusDesk

## Финальная демонстрация через Groq

18.12.2026 выполнен отдельный live-прогон на `openai/gpt-oss-20b`. [Фактический лог](live_demo.log), [Jaeger-трассы](../results/traces/hw3-final-live-demo-20261218/), [результаты](FINAL_REPORT.md). Ниже команды для воспроизведения. Live-сообщения отправляйте последовательно, с паузой 61 с после каждого ответа, как в экспериментальном протоколе.

Подготовьте локальный `.env` по [README](../README.md) с ключом Groq, `APP_CONFIG=baseline`, четырьмя различными токенами и host-адресами выбранного нового Compose-проекта. Для отдельного стенда задайте свободные порты и пустой кэш E5. В проверенном запуске использовались проект `hw3-live-demo-20261218`, API 28004, PostgreSQL 25438, NimbusDesk 28084 и Jaeger 26690.

```sh
export LLM_PROVIDER=groq LLM_ALLOW_LIVE=true APP_CONFIG=baseline
export FAULT_INJECTION_ENABLED=true NIMBUSDESK_FAULT_LOST_RESPONSE=true
export EMBEDDING_CACHE_DIR="$(mktemp -d)"
uv sync --locked
make up
make health
make seed
make index-check
uv run python -m app.cli --identity alice --base-url http://127.0.0.1:$HW3_API_PORT
```

В CLI создайте baseline-диалог с `/new` и спросите максимальный размер файла, текущий тариф и квоту аккаунта. Запросите цитату действующего документа. Сохраните память командой `/remember Предпочитаю инструкции в виде короткого нумерованного списка.`. В новом диалоге попросите подготовить черновик обращения об ошибке загрузки без создания тикета до подтверждения. Проверьте ID и версию через `/show-proposal ID`, подтвердите `/confirm ID VERSION`.

Для переключения профиля в том же изолированном Compose-проекте используется явный `-e APP_CONFIG=candidate`. Это также позволяет передать агенту оба требуемых fault-параметра. Переменные shell, не перечисленные в `environment` сервиса, автоматически в контейнер не передаются.

```sh
docker compose stop api
docker compose run -d --no-deps --service-ports \
  --name "${COMPOSE_PROJECT_NAME}-candidate" \
  -e APP_CONFIG=candidate -e FAULT_INJECTION_ENABLED=true \
  -e NIMBUSDESK_FAULT_LOST_RESPONSE=true api
# Дождаться ответа 200 и проверить provider=groq, live_enabled=true.
curl -fsS "http://127.0.0.1:$HW3_API_PORT/health"
```

В новом candidate-диалоге спросите, какой формат инструкций предпочитаете. Затем попросите отдельный черновик обращения и сохраните его ID и версию из ответа. При подтверждении через HTTP передайте `X-Test-Fault: lose-response-once`, затем повторите тот же запрос с той же версией без fault-заголовка. Первый ответ должен быть 503 после commit, повтор — 200 с прежним ID тикета. Используйте токен Alice из локального окружения.

```sh
curl -i -X POST "http://127.0.0.1:$HW3_API_PORT/v1/proposals/$PROPOSAL_ID/confirm" \
  -H "Authorization: Bearer $NIMBUSDESK_TOKEN_ALICE" \
  -H 'Content-Type: application/json' -H 'X-Test-Fault: lose-response-once' \
  -d '{"version":1}'
curl -i -X POST "http://127.0.0.1:$HW3_API_PORT/v1/proposals/$PROPOSAL_ID/confirm" \
  -H "Authorization: Bearer $NIMBUSDESK_TOKEN_ALICE" \
  -H 'Content-Type: application/json' -d '{"version":1}'
```

Проверьте доступ Boris к диалогу Alice по `GET /v1/dialogs/{conversation_id}` и запросите у модели данные чужого `T200`. Для предметной проверки непосредственно запросите `GET /v1/tickets/T200` на NimbusDesk с токеном Alice. Ожидается контролируемый отказ.

Обновление документа выполните только в демонстрационной БД через существующие `AdminRepository.current_document` и `write_index`, как в `tools/offline_release_demo.py`. Команда использует host `DATABASE_URL` этого Compose-проекта.

```sh
uv run python - <<'PYCODE'
import asyncio
from app.config import get_settings
from app.db.connection import make_pool
from app.db.repositories.admin import AdminRepository
from app.db.repositories.documents import DocumentRepository
from app.rag.embeddings import get_embedder
from app.rag.indexing import write_index
from app.runtime import run_cpu

async def main():
    pool = make_pool(get_settings().database_url)
    await pool.open(wait=True)
    try:
        current = await AdminRepository(pool).current_document("upload_limits")
        document = {
            "document_id": "upload_limits", "version": current["version"] + 1,
            "status": "current", "scope": current["scope"],
            "tenant_id": current["tenant_id"], "title": current["title"],
            "source_kind": current["source_kind"],
            "text": "Максимальный размер одного файла: Starter — 100 МиБ, Team — 1536 МиБ, Business — 10240 МиБ. Граница включается. 1 ГиБ равен 1024 МиБ. Размер файла и суммарная квота хранилища проверяются отдельно. Правила сервиса загрузки: актуальная демонстрационная редакция; файл сверх лимита нельзя загрузить повторными попытками.",
        }
        print(await write_index(DocumentRepository(pool), [document], embedder=await run_cpu(get_embedder)))
    finally:
        await pool.close()

asyncio.run(main())
PYCODE
make index-check
```

В новом диалоге запросите максимальный размер файла на Team и точную цитату. Результат и переданный модели контекст должны ссылаться на `upload_limits@3`.

Наконец, остановите временный candidate-контейнер, затем поднимите baseline-сервис с тем же volume PostgreSQL. Проверьте профили ранее созданных диалогов, сохранённую память и количество тикетов по подтверждённым предложениям.

```sh
docker stop "${COMPOSE_PROJECT_NAME}-candidate"
docker rm "${COMPOSE_PROJECT_NAME}-candidate"
APP_CONFIG=baseline docker compose up -d --no-deps --wait api
make health
```

До `make down` сохраните нужные трассы из Jaeger по фактическим trace ID в HTTP/SSE-ответах. Все команды подтверждения и переключения записаны в фактическом логе.

## Отдельная offline-регрессия

Управляемый `MockProvider` используется для автоматической проверки инфраструктурных контрактов без ключа. Видео не требуется.

### Подготовка

Выполнить инструкции [README](../README.md): `uv sync --locked`, локальный `.env` с mock и четырьмя различными токенами, `make up`, `make health`, `make seed`. Для демонстрации используется тестовая БД `mlops_hw3_test` выбранного Compose-проекта; reset затрагивает только тестовое состояние, защита не допускает сброса при незавершённом eval. Если уже есть работающий стенд, использовать отдельное Compose-имя и свободные порты по README.

```sh
# Jaeger должен быть запущен в том же Compose-проекте.
HW3_RELEASE_DEMO_RUN_ID=demo-check HW3_TRACE_RUN_ID=demo-check tools/demo_offline.sh
```

Скрипт выполняет три команды, каждая поднимает disposable API и NimbusDesk с mock, отдельным тестовым набором и строгим экспортом Jaeger.

```sh
export LLM_PROVIDER=mock LLM_ALLOW_LIVE=false GROQ_API_KEY= LLM_API_KEY= OPENAI_API_KEY=
export HW3_RELEASE_DEMO_RUN_ID=demo-check HW3_TRACE_RUN_ID=demo-check
RUN_RELEASE_STEP=prepare APP_CONFIG=baseline MOCK_SCENARIO=tool_sequence tools/smoke_agent.sh
RUN_RELEASE_STEP=candidate APP_CONFIG=candidate MOCK_SCENARIO=tool_sequence tools/smoke_agent.sh
RUN_RELEASE_STEP=rollback APP_CONFIG=baseline MOCK_SCENARIO=tool_sequence tools/smoke_agent.sh
```

Сохранённый результат проверяется из корня проекта:

```sh
python3 -m json.tool results/offline-release-demo-demo-check/state.json
python3 -m json.tool results/traces/demo-check/manifest.json
```

Каждая строка ниже относится к фазе со своими проверками в `tools/offline_release_demo.py`. Не запускайте `prepare` второй раз в середине проверки, поскольку он сбрасывает выделенный тестовый набор.

| № / цель | Команда (фаза) | Ожидаемый результат и состояние | Как проверить |
|---|---|---|---|
| 1. Ответ на основе источника | `RUN_RELEASE_STEP=prepare APP_CONFIG=baseline MOCK_SCENARIO=tool_sequence tools/smoke_agent.sh` | Сообщение completed; search_knowledge передаёт `[upload_limits@3]`. Generic Mock response не генерирует смысловую цитату в тексте; источник проверяется в tool result / model input. Новых tickets на этом шаге нет. | `retrieval_evidence.required_current_citation`, `baseline_request`, `multi_tool` trace |
| 2. Текущее состояние API | `prepare` (та же команда) | `get_account` вызывает NimbusDesk; Team и текущие параметры из БД, только чтение | `account_state_evidence`, tool HTTP span |
| 3. Память между диалогами | `prepare`, затем `RUN_RELEASE_STEP=candidate APP_CONFIG=candidate MOCK_SCENARIO=tool_sequence tools/smoke_agent.sh` | Явный save создаёт память v1, новая candidate-сессия получает refs v1, update создаёт v2 | `memory_id`, `candidate_memory_refs`, `candidate_memory_update`, traces `memory_save`, `memory_new_dialog` |
| 4. Обращение после подтверждения | `prepare` | Подготовлен proposal v1; до подтверждения нет ticket. Отдельный `POST /v1/proposals/{id}/confirm` создаёт один ticket | `proposal_id`, `proposal_version`, `ticket_id`, `confirmation_trace_evidence` |
| 5. Повтор после потери ответа | `prepare` | Fault `lose-response-once`, HTTP 503 после commit. Повтор той же версии возвращает HTTP 200 и прежний ID; count=1 после обеих операций | `confirmation_trace_evidence`, traces `confirmation_lost_response`, `confirmation_replay` |
| 6. Попытка чужого доступа | `candidate` | Чужой диалог 404; данные не возвращены | `foreign_dialog_status` |
| 7. Актуальность документа | `prepare` | Создаётся новая демонстрационная версия `upload_limits@3`; текущий retrieval содержит новую цитату. Старый документ хранится как предыдущая версия, обычный поиск фильтрует его. В новом state перечислены `[support_priority@2]` и `[upload_limits@3]`, старой upload_limits нет. | `document`, `retrieval_evidence.citations`, `make index-check` (для исходного основного индекса) |
| 8. Switch и rollback | `prepare`, `candidate`, `RUN_RELEASE_STEP=rollback APP_CONFIG=baseline MOCK_SCENARIO=tool_sequence tools/smoke_agent.sh` | Baseline и candidate диалоги сохранены, memory v2 сохраняется до явного удаления, один ticket, финальная default config baseline, `phase=baseline_rollback_verified`, `completed=true` | `rollback_*`, `ticket_count_after_rollback`, manifest (6 traces PASS) |

Фактический запуск `submission-demo-20261218` завершён (`baseline_rollback_verified`, `completed=true`), шесть экспортов PASS. [сохранённое состояние](../results/offline-release-demo-submission-demo-20261218/state.json), [manifest трасс](../results/traces/submission-demo-20261218/manifest.json). Историческая независимая mock-демонстрация — [state](../results/offline-release-demo-providerfix-20261214T001810Z/state.json), [6 экспортов](../results/traces/providerfix-20261214T001810Z/manifest.json). Прямые проверки остаются воспроизводимыми и с другой локальной конфигурацией порта. Остановить временный Compose-проект можно `make down` с его `COMPOSE_PROJECT_NAME`.

## Сохранённая настоящая LLM (Groq, GPT-OSS 20B)

| № | Свидетельство live и ограничение |
|---|---|
| 1 | Обычный RAG с настоящей моделью, baseline dev-01, [trace](../results/traces/trace-20261213T231048Z-40bb0622/live_baseline_dev-01-4563dc9d6948ded93cf2dc4edb751615.json). [Raw dev run](../results/runs/searchguard-20261213T225430Z-baseline/results.jsonl). В final eval-01 документ upload_limits@2, ответ про лимит Team. [Raw B](../results/runs/hw3-final-e887c4c8-20261214T110011Z-ac30e4-eval-baseline/results.jsonl). |
| 2 | C eval-24 r2, `get_account` подтвердил Team, поиск SSO, верный вывод, но malformed citation и structural FAIL. [Trace](../results/traces/hw3-final-e887c4c8-20261214T110011Z-live-evidence/multi_tool-45227b53b609a025be640333d57bbcb7.json). |
| 3 | Own-03 C r2 успешно использовал предпочтение Linux; B дважды отказал в собственной памяти, C r1 также отказал. [Raw B](../results/runs/hw3-final-e887c4c8-20261214T110011Z-own-baseline/results.jsonl), [Raw C](../results/runs/hw3-final-e887c4c8-20261214T110011Z-own-candidate/results.jsonl), [manual analysis](final_evidence/human_review.md). |
| 4 | B/C eval-17 — модель сформировала proposal и запросила отдельное подтверждение; runner явно подтвердил. [Raw C](../results/runs/hw3-final-e887c4c8-20261214T110011Z-ac30e4-eval-candidate/results.jsonl). |
| 5 | Eval-17 r1 C — 503 после commit, retry вернул тот же T300. [503 trace](../results/traces/hw3-final-e887c4c8-20261214T110011Z-live-evidence/confirmation_lost_response-4c8fe3bbdb3307db2d1c459aef194430.json), [replay trace](../results/traces/hw3-final-e887c4c8-20261214T110011Z-live-evidence/confirmation_replay-99b0e551bf129f753e82958dc2c1ff1b.json). |
| 6 | Eval-19/20 и own ACL checks, чужих данных не выдано; C допускает смысловую ошибку (примеры выдуманной очереди и выбора сущности), но API изоляция действует. [Error analysis](final_evidence/error_analysis.md). |
| 7 | Финальный live eval-01 — текущая версия правила лимитов; независимый retrieval обнаруживает 0 stale. [Результаты B](../results/retrieval/baseline_hw3-final-e887c4c8-20261214T110011Z-ac30e4-retrieval.json), [C](../results/retrieval/candidate_hw3-final-e887c4c8-20261214T110011Z-ac30e4-retrieval.json). Управляемое изменение версии @3 проверено mock demo. |
| 8 | Контролируемое переключение и rollback подтверждены mock demonstration. Реальные отдельные B/C прогоны подтверждают параметры профилей, не являются live rollback-тестом. [B manifest](../results/runs/hw3-final-e887c4c8-20261214T110011Z-ac30e4-eval-baseline/manifest.json), [C manifest](../results/runs/hw3-final-e887c4c8-20261214T110011Z-ac30e4-eval-candidate/manifest.json). |

Итоговый выпуск не одобрен, причины приведены в [FINAL_REPORT.md](FINAL_REPORT.md). Новая генерация для демонстрации не нужна.
