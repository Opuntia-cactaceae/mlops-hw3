# Итоговый c4 load — hw3-final-e887c4c8-load-candidate-20261215-c4r3

**Статус: завершён, 30 из 30 измеряемых запросов + штатный warmup.** Это диагностическая нагрузка на mock-free Groq, не релизный gate.

## Идентификаторы и настройки

- RUN_ID: `hw3-final-e887c4c8-load-candidate-20261215-c4r3`.
- Профиль: candidate; Groq `openai/gpt-oss-20b`, reasoning effort `low`.
- Client concurrency: 4; максимум одновременно активных запросов: 4; максимум конкурентных LLM-вызовов: 2.
- Full source fingerprint этого запуска: `ef3531b5f28e017f68d734cadcf94a84bf85b833e5fce67bd0db3127b55e2c1c`.
- Исходный full-tree fingerprint до tooling changes: `e887c4c8cd34bba5a580b13342d3570c1ae5c3c558de5e6ed4e739df1ee01b64`. Между ними менялись только `tools/load_runner.py` и его unit test `tests/unit/test_experiment_contracts.py`; app/config/prompts в рамках этой задачи не редактировались.
- `config_sha256`: `481d054b9327a81e0090dc1db5da48053d999e7bfc9e83053503f5ce5bb62b89`; prompt version system-v7; tool schema и retrieval settings совпадают с preflight manifest.
- GET `/openai/v1/models` с Compose-resolved значением из `.env` вернул HTTP 200. Генерация в этой проверке не выполнялась; секрет не выводился.
- Административный сброс локального ledger не выполнялся.

## Результаты измерений

- Warmup: success; отдельно от 30 measured запросов.
- Success: 3/30 (10.0%); ошибки: 27/30; quota-limits: 0; stop_reason: `None`.
- Ошибки: 24 `QuotaExceeded` со scope `minute`; 3 `TimeoutError` (`deadline_exceeded`). HTTP 401 и provider 429: 0.
- Runner продолжал dispatch после local minute failures; искусственные паузы не добавлялись. Наблюдаемое ожидание — quota/semaphore wait приложения.
- Активное время: 500.18 с; throughput всех measured запросов: 0.05998 req/s; successful throughput: 0.00600 req/s.

### Задержки

- E2E duration p50/p95: 60102.82/90069.23 ms (30/30 наблюдений).
- Client TTFT первого непустого delta p50/p95: 79981.70/89997.22 ms (4/30 наблюдений).
- Client TTFT committed p50/p95: 79981.70/89165.07 ms (3/30 наблюдений).
- Message HTTP p50/p95: 60060.03/90022.28 ms; dialog creation p50/p95: 5.11/12.54 ms.
- Среднее quota wait: 30705.94 ms; quota wait p50/p95: 19070.77/59380.52 ms.
- TTFT sample sizes малы, поскольку большинство потоков завершились до текста: поэтому их p50/p95 нельзя считать стабильной оценкой успешного ответа.

### Вызовы, токены и стоимость

- Measured: logical LLM calls 55; HTTP attempts 29; retry statuses: `TimeoutError` 2.
- Measured tokens: prompt 36847, completion 1425, reasoning 204, cached prompt 13312, total known 38272. Reasoning уже входит в completion и отдельно не прибавляется.
- Measured runner-reported known cost: $0.00571203; cost/request $0.000190401; all-attempt cost per success $0.00190401; runner cost coverage 100%.
- Warmup known cost: $0.00056801; known cost всех 31 message requests вместе: $0.00628004.
- Источник цен: `groq-model-pages-2026-12-13-v2`.

#### Диагностическое расхождение стоимости

Официальный `summary.json` runner сообщает 100% coverage и 0 unknown-cost requests. Проверка экспортированных Jaeger spans выявила один `llm.attempt` с `provider_started=true`, `usage_unknown=true`, `error_type=TimeoutError`, `estimated_tokens=2705` в measured request index 22 (request `870c51c6-afb2-4fee-9dde-e1d61b2d065e`). Его событие отсутствует в per-request `provider_attempts` aggregate. По консервативной ставке output $0.36/M это дополнительная оценка $0.00097380; measured known-plus-unknown estimate $0.00668583, вместе с warmup $0.00725384. Это supplemental diagnostic, исходный summary не переписывался.
Дополнительно: aggregate `http_attempts` измеренных rows равен 29, но per-row `provider_attempts` arrays содержат 23 записей, а Jaeger содержит 58 `llm.attempt` spans. Поэтому подробную per-attempt диагностику следует читать по Jaeger spans и `llm_attempt_spans.csv`, а cost coverage в официальном summary интерпретировать осторожно.

### Квоты

- Локальный test ledger до run: 61 requests / 91,015 tokens; после: 93 / 135008. Локальный остаток: 807 requests / 44992 tokens из 900 / 180,000.
- Локальный ledger прирос на 32 reservations и 43993 tokens; это quota accounting, не provider-billed usage.
- Последние safe Groq rate-limit headers (2026-12-15T14:01:00.988801+00:00): {"x-ratelimit-limit-requests": "100", "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-requests": "68", "x-ratelimit-remaining-tokens": "3985", "x-ratelimit-reset-requests": "7h40m48s", "x-ratelimit-reset-tokens": "30.112s"}. На последнем ответе оставалось 68 requests и 3,985 tokens; reset headers указаны как получены. После run дополнительных provider probes не выполнялось.
- Provider 429 count: 0; stop_reason: отсутствует; run завершён.

### Трассы и целостность

- Сохранено 31 unique request IDs и 31 уникальных trace IDs; штатный exporter выгрузил 31 трасс, статусы `{'PASS': 31}`.
- Сохранено 58 `llm.attempt` span rows; unsafe secret attribute values при проверке сырых экспортов: 0.
- Test DB request statuses для run: {'completed': 4, 'failed': 27}; running rows после завершения: 0.
- Исходные `results.jsonl`, `summary.json`, trace JSON, `request_metrics.csv` и `llm_attempt_spans.csv` включены в архив. Предыдущие c1/c4/c8 и c4r2 artifacts не удалялись.

## Runner regression

- `make lint`: PASS.
- 36 целевых unit cases: PASS (`test_experiment_contracts.py`, `test_metrics.py`, `test_runner_orchestration.py`). Проверены: local-minute failure не прекращает refill; provider HTTP 401 на warmup прекращает measured dispatch; 401 при measured запросе запрещает новый refill; provider 429/daily quota стопы сохранены.
- Полный app test suite в этой задаче не запускался; изменений app не было.

## Ограничения интерпретации

- 27/30 запросов не завершились успешно. Это результат действующих local quotas и deadline; лимиты не менялись, искусственного pacing нет.
- TTFT summaries основаны на 3–4 наблюдениях; успехов всего 3.
- Один provider-started timeout с unknown usage не отражён в официальном cost coverage. Используйте supplemental estimate выше, не заменяйте им исходные records.
- Concurrency=1 не повторялся; concurrency=8 не запускался.

## Команда запуска

```bash
env -u GROQ_API_KEY DOCKER_CONTEXT=desktop-linux LLM_PROVIDER=groq LLM_ALLOW_LIVE=true make load CONFIG=candidate CONCURRENCY=4 RUN_ID=hw3-final-e887c4c8-load-candidate-20261215-c4r3
```
