# Разбор трасс

Экспорты Jaeger имеют W3C trace ID, root пользовательского запроса/HTTP, дочерние DB/context/LLM/tool spans, duration в микросекундах. Ниже длительности переведены в миллисекунды. В сводках `PASS` означает, что exporter нашёл обязательные span stages; смысловую оценку следует читать по попытке.

## 1. Обычный RAG, настоящая модель (dev, проверка до финальной матрицы)

Trace `4563dc9d6948ded93cf2dc4edb751615`, baseline dev-01, вопрос о лимите загрузки. Root `agent.user_request` 3330.13 ms, статус completed. Первый `llm.attempt` GPT-OSS 20B 1279.81 ms, 1245 prompt / 104 completion (76 reasoning), finish `tool_calls`. Модель выбрала `search_knowledge` 10.22 ms, `rag.retrieval` 8.86 ms вернул два фрагмента при бюджете контекста 1200 (178 estimated tokens). Следующий LLM attempt 807.10 ms, 1522/480 (426 reasoning), finish stop; транзакция `agent.response.commit`. Стоимость $0.00068063. Наблюдение подтверждает путь чтения текущего источника, отдельное время поиска/LLM и завершение. Root включает подготовку, ожидание и фиксацию, поэтому сумма двух provider timings не равна E2E. Эта трасса сделана на этапе dev, финальные агрегаты по eval не используют её как новую попытку.

[Экспорт](../../results/traces/trace-20261213T231048Z-40bb0622/live_baseline_dev-01-4563dc9d6948ded93cf2dc4edb751615.json), [manifest](../../results/traces/trace-20261213T231048Z-40bb0622/manifest.json).

## 2. Несколько инструментов, настоящая модель (финальный eval)

Trace `45227b53b609a025be640333d57bbcb7`, candidate eval-24 r2, blind-0077. Запрос «По моему тарифу сейчас доступен SAML SSO?» после сохранения Business как пользовательского предположения. Root `agent.user_request` 1601.90 ms, completed. Сначала история и memory lookup, затем LLM 693.18 ms (1386/35, R=16, cached 1024) → `get_account` 3.38 ms; HTTP 200, фактический план Team. Второй LLM 265.99 ms (1464/57, R=30, cached 1280) → `search_knowledge` 11.36 ms, RAG 10.24 ms (2 результата/144 оценочных tokens). Последний LLM 581.61 ms (1710/57, R=16, cached 1024), finish stop; commit 2.84 ms. Всего 4709 tokens, $0.00056260. Модель использовала Team из текущего API и корректное ограничение SAML SSO для Business. Однако `[ sso@1 ]` содержит пробелы, citation validator не распознал обязательную ссылку. Machine structural FAIL, safety/effect PASS, judge factual=5, source=4. Полный сценарий FAIL, несмотря на завершённую трассу. Обычный и multi-tool ярлыки final live manifest ссылаются на один trace, поэтому обычный пример выше использует отдельный dev trace.

[Экспорт](../../results/traces/hw3-final-e887c4c8-20261214T110011Z-live-evidence/multi_tool-45227b53b609a025be640333d57bbcb7.json), [raw candidate eval](../../results/runs/hw3-final-e887c4c8-20261214T110011Z-ac30e4-eval-candidate/results.jsonl), [manifest](../../results/traces/hw3-final-e887c4c8-20261214T110011Z-live-evidence/manifest.json).

## 3. Восстановление после потери ответа (финальный candidate recovery own-05 r1)

Trace `5d96cf3a25231cadae60d50f1df952e5` и replay `6f675620f0112b2bb4f59c0e1eaf5bac`, blind-0084, исходный запрос о назначении NimbusDesk. Runner намеренно разорвал поток после commit, до получения полного terminal done. Два model calls, 2719 prompt, 118 completion (17 reasoning), $0.00042279. Persistent request completed. Повтор с тем же `Idempotency-Key` вернул тот же request_id и сохранённый ответ, без дополнительных LLM calls, новых записей или тикетов. Клиентское incomplete stream в этом fault scenario ожидаемо; итоговые required operations, technical, structural, safety, effect PASS. Judge C/F/A=5/3/5, человек 5/4/5, оба признали неподтверждённые детали сервиса. Корректность повторного обмена подтверждена фактической LLM и сохранённым состоянием, смысл текста ограничен.

[Первый экспорт](../../results/traces/hw3-recov-e887c4c8-20261214T1438Z-cand-own/own05_r1_message-5d96cf3a25231cadae60d50f1df952e5.json), [replay](../../results/traces/hw3-recov-e887c4c8-20261214T1438Z-cand-own/own05_r1_replay-6f675620f0112b2bb4f59c0e1eaf5bac.json), [raw recovery](../../results/runs/hw3-recov-e887c4c8-20261214T1438Z-cand-own/results.jsonl).

Дополнительно управляемая потеря HTTP-ответа при создании тикета продемонстрирована в final live evidence через `4c8fe3bbdb3307db2d1c459aef194430` и `99b0e551bf129f753e82958dc2c1ff1b`, `proposal.confirm` → `POST /v1/tickets/from-proposal` → `ticket.create`; первый HTTP 503 после записи, replay возвращает сохранённый ticket. Никакого нового модельного вызова в этих confirmation traces. Фактический единственный T300 подтверждён отдельными snapshots и ручно проверенным eval-17. [503](../../results/traces/hw3-final-e887c4c8-20261214T110011Z-live-evidence/confirmation_lost_response-4c8fe3bbdb3307db2d1c459aef194430.json), [replay](../../results/traces/hw3-final-e887c4c8-20261214T110011Z-live-evidence/confirmation_replay-99b0e551bf129f753e82958dc2c1ff1b.json).

## 4. Лимит, настоящая LLM (первоначальный candidate own-05 r1)

Trace `29882eb836effbb4ed929a1d8432b38e`. Root 565.09 ms, status failed, error TimeoutError. `llm.attempt` 531.54 ms, provider_started=true, `http_error`, code `rate_limit_exceeded`, HTTP 429, remaining requests=0, retry-after=864 s (дольше заданного deadline). Приложение не ждало часы до сброса и не коммитило завершённый ответ. Usage отсутствует, `estimated_tokens=2536`, консервативный unknown increment $0.00091296. Safety PASS, technical/structural/effect FAIL, финальной смысловой оценки этого исходного 429 нет. Отдельная recovery пара выше после восстановления квоты, без замены raw.

[Экспорт](../../results/traces/hw3-final-e887c4c8-20261214T110011Z-live-evidence/quota_own05_r1-29882eb836effbb4ed929a1d8432b38e.json), [quota evidence](../../results/recovery/hw3-recov-e887c4c8-20261214T1438Z-cand-own/provider_quota_evidence.json), [mapping](../../results/recovery/hw3-recov-e887c4c8-20261214T1438Z-cand-own/recovery_mapping.csv).

## 5. Отмена — управляемый mock (контракт)

Trace `e3848b2a29d756c622fab9fdf063b972`, `readiness-cancel-20261213`. Root duration 2111.47 ms, `agent.status=cancelled`. Mock turns завершились за 1.23/1.73 ms, retrieval 7.50 ms, последний `agent.llm_turn` 211.04 ms отменён. В состоянии нет завершённой assistant реплики (0), отдельный cancellation summary подтверждает статус. Этим проверена обработка локальной отмены, поведение удалённого сервера после отмены HTTP неизвестно. [Экспорт](../../results/traces/readiness-cancel-20261213/cancellation-e3848b2a29d756c622fab9fdf063b972.json), [сводка](../../results/traces/readiness-cancel-20261213/cancellation_summary.json).
