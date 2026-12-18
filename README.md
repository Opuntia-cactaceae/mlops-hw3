# MLOps HW-3 — NimbusDesk support agent

Агент поддержки NimbusDesk с потоковым SSE API, поиском по документации, долгосрочной памятью и HTTP-инструментами для текущего состояния и обращений. Создание тикета требует отдельного подтверждения пользователя для конкретной версии предложения. Стек — FastAPI, Python 3.12, PostgreSQL 16/pgvector, локальный multilingual E5, Jaeger/OpenTelemetry, Docker Compose и uv.

## Результаты финальной демонстрации

18 декабря 2026 года проект запущен на новой БД с пустым кэшем E5. Шесть файлов закреплённой модели скачаны за 78 секунд, построено 27 chunks. При повторном seed переиспользованы все 27 документов.

Все восемь пунктов демонстрации выполнены с настоящей моделью `openai/gpt-oss-20b` через Groq, включая ответ с актуальным источником, получение текущего состояния, междиалоговую память, подтверждение обращения, восстановление после HTTP 503 без дубликата, отказ в чужом доступе, обновление документа и откат профиля. Шесть пользовательских сообщений потребовали 12 обращений к Groq. Оценка стоимости по зафиксированным тарифам — $0.00305534, usage известен для всех вызовов.

- [Итоговый отчёт](reports/FINAL_REPORT.md)
- [Сценарий живой демонстрации](reports/DEMO.md)
- [Фактический лог запуска и демонстрации](reports/live_demo.log)
- [25 экспортированных трасс Jaeger](results/traces/hw3-final-live-demo-20261218/)

Решение о выпуске по экспериментам baseline/candidate — `candidate_eligible=false`. Критерии и ограничения приведены в итоговом отчёте.

## Установка и запуск

Нужны Docker с Compose v2, uv, Python 3.12 и несколько ГБ свободного места. При первом запуске скачиваются обычные зависимости, контейнерные образы и закреплённая CPU-модель E5. Для генерации через Groq локальный GPU не требуется.

```sh
uv sync --locked
[ -f .env ] || cp .env.example .env
```

В `.env` задайте `POSTGRES_PASSWORD` и тот же пароль в `DATABASE_URL`. Заполните четыре разных непрозрачных локальных токена `NIMBUSDESK_TOKEN_ALICE/ANTON/OLGA/BORIS`. По умолчанию `LLM_PROVIDER=mock`, `LLM_ALLOW_LIVE=false`, Groq API-ключ не нужен. Секретный `.env` хранится локально.

```sh
make up
make health
make seed
make index-check
uv run python -m app.cli --identity alice
```

API `http://127.0.0.1:8000`, NimbusDesk `http://127.0.0.1:18081`, Jaeger `http://127.0.0.1:16686`. `make health` показывает БД, NimbusDesk, Jaeger и отдельный статус LLM (`offline` у mock; `not_checked` у Groq, поскольку health не делает платную генерацию). Повторный `make seed` не создаёт дубликатов и сохраняет новые обращения и диалоги.

Значения портов по умолчанию приведены в таблице.

| Переменная | Порт |
|---|---:|
| `HW3_DB_PORT` | 15432 |
| `HW3_TEST_DB_PORT` | 15433 |
| `HW3_API_PORT` | 8000 |
| `HW3_DOMAIN_PORT` | 18081 |
| `HW3_JAEGER_PORT` | 16686 |

## Запуск live-демонстрации в отдельном окружении

В локальном `.env` задайте собственный `GROQ_API_KEY` (или `LLM_API_KEY`), `LLM_PROVIDER=groq`, `LLM_ALLOW_LIVE=true`, `APP_CONFIG=baseline`. Оба профиля используют `openai/gpt-oss-20b` с `medium` reasoning effort для baseline и `low` для candidate. Для холодного запуска используйте уникальное имя Compose-проекта и новый пустой кэш E5.

```sh
export COMPOSE_PROJECT_NAME=hw3-demo-$(date -u +%Y%m%d-%H%M%S)
export HW3_DB_PORT=25438 HW3_TEST_DB_PORT=25439
export HW3_API_PORT=28004 HW3_DOMAIN_PORT=28084 HW3_JAEGER_PORT=26690
export EMBEDDING_CACHE_DIR="$(mktemp -d)"
export LLM_PROVIDER=groq LLM_ALLOW_LIVE=true
export FAULT_INJECTION_ENABLED=true NIMBUSDESK_FAULT_LOST_RESPONSE=true
```

Убедитесь, что порты свободны. В shell или локальном `.env` настройте host `DATABASE_URL` на порт `HW3_DB_PORT` с тем же паролем, что в `POSTGRES_PASSWORD`, `NIMBUSDESK_BASE_URL` на `http://127.0.0.1:28084` и `JAEGER_URL` на `http://127.0.0.1:26690`. При запуске CLI укажите новый адрес API. Новое Compose-имя создаёт отдельный volume PostgreSQL.

```sh
make up
make health
make seed
make index-check
uv run python -m app.cli --identity alice --base-url "http://127.0.0.1:$HW3_API_PORT"
```

`make seed` скачивает закреплённую E5 (`intfloat/multilingual-e5-small`, revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`) и строит индекс. Реальное подключение к Groq подтверждается ответом модели. Выполняйте сообщения демонстрации последовательно с паузой 61 с между запросами, сохраняя действующие квоты. Все восемь шагов описаны в [DEMO.md](reports/DEMO.md).

### Переключение и откат профиля

В Compose `APP_CONFIG` и `NIMBUSDESK_FAULT_LOST_RESPONSE` для агента берутся из локального `.env` или передаются явно при запуске временного контейнера. В проверенной демонстрации использован следующий способ переключения с сохранением БД, памяти и тикетов (baseline остаётся задан в `.env`).

```sh
docker compose stop api
docker compose run -d --no-deps --service-ports \
  --name "${COMPOSE_PROJECT_NAME}-candidate" \
  -e APP_CONFIG=candidate -e FAULT_INJECTION_ENABLED=true \
  -e NIMBUSDESK_FAULT_LOST_RESPONSE=true api
curl --retry 20 --retry-connrefused --retry-delay 1 -fsS "http://127.0.0.1:$HW3_API_PORT/health"
```

Дождитесь HTTP 200 от health и создайте новый диалог для проверки candidate. Контролируемая потеря ответа включается только для запроса подтверждения с заголовком `X-Test-Fault: lose-response-once`; повтор отправляется с той же версией предложения. Сценарий и точные запросы приведены в [DEMO.md](reports/DEMO.md).

Откат выполняется в том же Compose-проекте.

```sh
docker stop "${COMPOSE_PROJECT_NAME}-candidate"
docker rm "${COMPOSE_PROJECT_NAME}-candidate"
docker compose up -d --no-deps --wait api
make health
```

Новые диалоги получают профиль baseline из локального `.env`, ранее созданные диалоги сохраняют свои версии профилей. После сохранения нужных трасс остановите выделенный стенд командой `make down`.

## Проверки без платного API

```sh
python3 tools/validate_data.py
make compose-check
make shell-check
make test
make lint
make index-check
make smoke
make smoke-retrieval
```

`make test` подготавливает выделенную `mlops_hw3_test`, применяет миграцию, исходные данные, pinned embedding и запускает pytest без live. Тестовый контур принудительно выставляет mock, отбрасывает ключи и блокирует внешние сокеты и подключения к нетестовой БД. Команда сбрасывает только схему тестовой БД своего Compose-проекта. `make lint` проверяет рабочий Python-код, включая инструменты анализа. Проверка форматирования `uv run ruff format --check .` проходит для поддерживаемого Python-кода.

```sh
make normal-trace-smoke
make fault-trace-smoke
RUN_CANCEL_SMOKE=1 tools/smoke_agent.sh
make smoke-agent
```

Для отдельной offline-проверки инфраструктурных контрактов сначала поднимите Compose и выполните seed, затем запустите `tools/demo_offline.sh`. Скрипт использует тестовую БД и управляемые mock/fault сценарии. В последней полной регрессии прошло 345 тестов.

## Эксперименты baseline/candidate

В репозитории сохранены результаты оценивания и нагрузочных измерений. Для самостоятельного запуска экспериментов после настройки ключа и переменных live-режима доступны следующие команды. Рекомендуется выделенная тестовая БД и уникальные `RUN_ID`.

```sh
# Только при явном намерении совершить реальные API-вызовы:
LLM_PROVIDER=groq LLM_ALLOW_LIVE=true make smoke-live
LLM_PROVIDER=groq LLM_ALLOW_LIVE=true make eval CONFIG=baseline DATASET=eval REPEATS=2 RUN_ID=example-baseline
LLM_PROVIDER=groq LLM_ALLOW_LIVE=true make eval CONFIG=candidate DATASET=eval REPEATS=2 RUN_ID=example-candidate
# Для собственных сценариев — DATASET=own и отдельный RUN_ID.
LLM_PROVIDER=groq LLM_ALLOW_LIVE=true make load CONFIG=candidate CONCURRENCY=4 RUN_ID=example-load-c4
# Отдельные замеры параллелизма 1 и 8, новый RUN_ID на серию.
make eval-retrieval CONFIG=baseline
```

Команды live сохраняют per-run manifests и сырые результаты, требуют изолированную тестовую БД и дополнительные обращения к провайдеру. Итоговые прогоны уже сохранены; для проверки отчёта их повторять не требуется. Реальный Groq учёт квоты отличается от локального ограничения. По завершённым измерениям candidate работает стабильно только на изученном c1, источник-support gate не пройден, baseline имеет два hard Safety FAIL, поэтому release не одобрен.

## Клиент и материалы

CLI поддерживает `/remember`, `/memory`, `/update ID TEXT`, `/forget ID`, `/show-proposal ID`, `/confirm ID VERSION`, `/new`, `/dialogs`. CLI автоматически задаёт `Idempotency-Key` для изменения памяти. При прямом вызове API памяти передавайте этот обязательный заголовок. Повтор сообщения — `--idempotency-key` с прежним ключом, `--message` и `--dialog`. Подтверждение относится только к показанной версии предложения. История не включает незавершённую генерацию; на EOF после commit без done клиент может повторить запрос.

- [Условие](ASSIGNMENT.md), [итоговый отчёт](reports/FINAL_REPORT.md), [демонстрация](reports/DEMO.md).
- [Экспериментальный протокол](docs/final_experiment_protocol.md), [runbook](docs/final_runbook.md), [архитектура](docs/architecture.md).
- Сохранённые [runs](results/runs/), [retrieval](results/retrieval/), [нагрузка](results/load/), [трассы](results/traces/), [итоговая аналитика](reports/final_evidence/).

```sh
uv run --offline python -m tools.release_evaluation \
  --input results/semantic_review_blind_corrected_hw3-recov-e887c4c8-20261214T1438Z-cand-own.zip \
  --assessment-dir reports/final_evidence/imported \
  --output /tmp/hw3-release-recheck.json
```

В Jaeger выберите сервис `agent-smoke` или `mlops-hw-3-api` и trace ID из отчёта. Сохранённые JSON-экспорты позволяют изучить трассы финальной live-демонстрации и прежних экспериментов. `make down` останавливает сервисы и сохраняет volumes. **`make clean` удаляет локальные volumes текущего проекта и всё содержимое `results/`; перед запуском сохраните необходимые материалы отдельно.**
