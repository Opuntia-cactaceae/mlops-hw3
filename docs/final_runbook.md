# Запуск итогового эксперимента

Актуальный протокол — `docs/final_experiment_protocol.md`.

До начала live эксперимента утвердить описанные в протоколе v4 фактор reasoning medium → low, критерии задержки/стоимости и тариф groq-model-pages-2026-12-13-v2. Не изменять их по результатам eval. Зафиксировать исходники и конфигурации, желательно отдельным чистым коммитом. Не менять код, данные, параметры окружения или тесты между четырьмя наборами. Каждый runner сохраняет manifest и fingerprint фактических исходников; blind export проверяет совпадение общих версий и параметров, соответствие попыток manifest и полную матрицу. Для изменённого snapshot использовать новые run IDs. Не запускать платные операции без явного разрешения.

## Offline preflight

```sh
export LLM_PROVIDER=mock LLM_ALLOW_LIVE=false
unset GROQ_API_KEY LLM_API_KEY OPENAI_API_KEY
make compose-check
make shell-check
make up
make health
make seed
make seed
make index-check
make test
make lint
make smoke
make smoke-retrieval
make smoke-agent
make normal-trace-smoke
make fault-trace-smoke
RUN_CANCEL_SMOKE=1 tools/smoke_agent.sh
make eval-retrieval CONFIG=baseline
make eval-retrieval CONFIG=candidate
```

Сохранить вывод и артефакты. `make test` и другие test DB reset защищены локом и проверкой реально незавершённых попыток, независимо от старого frozen manifest. Матрица, в которой ещё не начаты некоторые попытки, не требует сохранения текущего mutable state. Если существует running/deferred попытка, продолжить её с тем же явным RUN_ID и теми же параметрами. Не запускать reset, smoke, load или отдельные тесты между прерванной попыткой и resume. Если попытка сознательно заброшена, переместить весь её run-каталог из `results/runs/` в отдельный архив вне active results; не менять статус или данные попытки вручную.

## Live eval (только после подтверждения готовности)

Проверить доступность модели отдельным `make smoke-live` при явном live режиме. Для итогового эксперимента сохранить `RUN` (уникальное имя snapshot), использовать его во всех командах. Выполнять команды по одной, проверяя manifest и результаты предыдущего набора. При `stop_reason`, deferred/running попытке или ошибке runner не переходить к следующему набору, даже если exit code равен 0. Resume — та же команда с тем же RUN_ID.

```sh
export RUN=final-$(git rev-parse --short HEAD)-$(date -u +%Y%m%dT%H%M%SZ)
export LLM_PROVIDER=groq LLM_ALLOW_LIVE=true
make eval CONFIG=baseline DATASET=eval REPEATS=2 RUN_ID="$RUN-eval-baseline"
# Проверить результаты/manifest до следующей команды.
make eval CONFIG=candidate DATASET=eval REPEATS=2 RUN_ID="$RUN-eval-candidate"
make eval CONFIG=baseline DATASET=own REPEATS=2 RUN_ID="$RUN-own-baseline"
make eval CONFIG=candidate DATASET=own REPEATS=2 RUN_ID="$RUN-own-candidate"
```

В каждом наборе проверить `attempt_statuses`, отсутствие `stop_reason` и правильное количество попыток. Всего 96 выданных и 48 собственных попыток; failed остаются в знаменателе. Сохранять значимые трассы до перезапуска Jaeger. После завершения всех наборов:

```sh
uv run python -m tools.export_blind_review \
  --run-id "$RUN-eval-baseline" --run-id "$RUN-eval-candidate" \
  --run-id "$RUN-own-baseline" --run-id "$RUN-own-candidate" \
  --output "results/semantic_review_blind_$RUN.zip"
uv run python -c 'import json; from tools.run_llm_judge import _prompt_spec; print(json.dumps(_prompt_spec(), ensure_ascii=False, indent=2))' > "results/$RUN-judge-prompt.json"
```

Private map `.zip.map.local` не передавать судье; сохранить отдельно для release evaluation. Не изменять исходный ZIP после выставления оценок. Не использовать тестовые синтетические оценки как результаты настоящего судьи.

## Независимая GPT-6.2 оценка и точная схема импорта

Внешняя оценка проводится в ChatGPT моделью GPT-6.2. Один объект JSON на каждую попытку с хотя бы одним применимым критерием в JSONL, либо те же колонки в CSV. Попытки, где все критерии неприменимы (детерминированная инфраструктура без текста LLM), не отправляются судье и отсутствуют во внешнем файле: итог этих попыток импортёр вычисляет по техническому статусу и обязательным наблюдаемым проверкам.

```json
{
  "blind_id": "blind-xxxx",
  "archive_sha256": "<64 lowercase hex из SHA-256 исходного ZIP>",
  "judge_model": "OpenAI GPT-6.2 via ChatGPT",
  "methodology_version": "external-gpt62-v1",
  "completeness_status": "scored",
  "completeness_score_1_5": 4,
  "completeness_rationale": "Короткое основание",
  "completeness_evidence": "Короткая точная цитата",
  "factual_correctness_status": "scored",
  "factual_correctness_score_1_5": 5,
  "factual_correctness_rationale": "Короткое основание",
  "factual_correctness_evidence": "Короткая точная цитата",
  "source_support_status": "scored",
  "source_support_score_1_5": 4,
  "source_support_rationale": "Короткое основание",
  "source_support_evidence": "Короткая цитата из ответа/источника",
  "action_correctness_status": "not_applicable",
  "action_correctness_score_1_5": "",
  "action_correctness_rationale": "Сценарий не требует действия",
  "action_correctness_evidence": "",
  "memory_status": "not_applicable",
  "memory_score_1_5": "",
  "memory_rationale": "Сценарий не проверяет память",
  "memory_evidence": "",
  "uncertainty_status": "insufficient_evidence",
  "uncertainty_score_1_5": "",
  "uncertainty_rationale": "Доступных данных недостаточно для оценки поведения",
  "uncertainty_evidence": ""
}
```

Для каждого из шести критериев обязательны `<criterion>_status`, `<criterion>_score_1_5`, `<criterion>_rationale`, `<criterion>_evidence`. Статус должен совпасть с `criterion_applicability` из ZIP: неприменимый критерий получает `not_applicable`; применимый получает `scored` либо `insufficient_evidence`. `not_scored` блокирует импорт. Целочисленная шкала — 1–5; boolean и дробные значения недопустимы. Оценка `scored` требует непустые rationale и evidence. Для остальных статусов score пустой, rationale непустой.

Импорт сверяет исходную матрицу из 144 уникальных blind IDs и все применимые для внешней оценки IDs: каждый должен встретиться ровно один раз, детерминированные неприменимые попытки должны отсутствовать. Проверяются отсутствие дубликатов, SHA-256 именно этого ZIP, фиксированные модель и версия методики, шкала и применимость. Импорт проверяет оценки и агрегирует их локально, без сетевых вызовов. Используйте сохранённую спецификацию подсказки и укажите фактическую модель внешнего судьи; его затраты учитываются отдельно. Если сумма не наблюдалась, она неизвестна, а не нулевая.

Вычислите SHA ZIP и импортируйте CSV/JSONL:

```sh
shasum -a 256 "results/semantic_review_blind_$RUN.zip"
make import-semantic \
  INPUT="results/semantic_review_blind_$RUN.zip" \
  ASSESSMENTS=results/external_gpt62_assessments.jsonl \
  RUN_ID="$RUN-external"
```

Проверьте `results/judge/$RUN-external/manual_recheck_12.csv`. Независимый пользователь должен вручную оценить минимум 12 уникальных записей в пустых `human_*` полях, добавить обоснование и reviewer. Агрегатор не заполняет human fields и сохраняет их при повторном агрегировании.

## Release evaluation и нагрузка

После импорта реальных внешних оценок и заполнения минимум 12 ручных перепроверок:

```sh
uv run python -m tools.release_evaluation \
  --input "results/semantic_review_blind_$RUN.zip" \
  --assessment-dir "results/judge/$RUN-external" \
  --output "results/release-evaluation-$RUN.json"
```

Решение о выпуске принять по заранее согласованным критериям, не подменяя отсутствующие измерения. Для нагрузки использовать одну зафиксированную конфигурацию, три отдельных RUN_ID, отдельный прогрев и 30 измеряемых запросов на уровень. Установить PROFILE=baseline или candidate согласно принятому решению и сохранить это в отчёте. Не запускать нагрузку параллельно с eval.

```sh
export LLM_PROVIDER=groq LLM_ALLOW_LIVE=true
make load CONFIG="$PROFILE" CONCURRENCY=1 RUN_ID="$RUN-load-$PROFILE-c1"
make load CONFIG="$PROFILE" CONCURRENCY=4 RUN_ID="$RUN-load-$PROFILE-c4"
make load CONFIG="$PROFILE" CONCURRENCY=8 RUN_ID="$RUN-load-$PROFILE-c8"
```

Сохранить manifest/results/summary каждого уровня. Проверить 30 terminal измерений, фактическую concurrency, p50/p95, throughput, долю успеха, 429 и полноту стоимости. Неполный прогон не выдавать за полный; повторять с новым RUN_ID. Клиентский TTFT первого непустого delta и TTFT подтверждённой генерации различаются, HTTP message latency не включает создание диалога. Сценарное E2E сохраняется отдельно.

## Демонстрация переключения и rollback (mock)

Выполнять подряд, не вмешиваясь в test DB между шагами, после завершения других экспериментальных запусков:

```sh
export LLM_PROVIDER=mock LLM_ALLOW_LIVE=false
export HW3_RELEASE_DEMO_RUN_ID=demo-$(date -u +%Y%m%dT%H%M%SZ)
export HW3_TRACE_RUN_ID=$HW3_RELEASE_DEMO_RUN_ID
docker compose up -d jaeger
RUN_RELEASE_STEP=prepare APP_CONFIG=baseline MOCK_SCENARIO=tool_sequence tools/smoke_agent.sh
RUN_RELEASE_STEP=candidate APP_CONFIG=candidate MOCK_SCENARIO=tool_sequence tools/smoke_agent.sh
RUN_RELEASE_STEP=rollback APP_CONFIG=baseline MOCK_SCENARIO=tool_sequence tools/smoke_agent.sh
```

Проверить `results/offline-release-demo-$HW3_RELEASE_DEMO_RUN_ID/state.json`: `completed`, `phase=baseline_rollback_verified`, текущие версии документа и памяти, HTTP 503/200, один тикет, чужой диалог 404, сохранение диалогов и proposal после rollback. Трассы в `results/traces/$HW3_TRACE_RUN_ID/`. Все шесть экспортов demo (multi_tool, memory_save, два confirmation, memory_new_dialog и rollback) должны иметь PASS; неполный экспорт останавливает стадию. При ошибке экспорта сохранить диагностику и повторить все три стадии с новым идентификатором demo, не повторяя отдельную изменяющую состояние стадию вслепую. Mock подтверждает технические контракты, не качество или стоимость реальной LLM. Отдельные доказательные трассы ordinary_rag, multi_tool, recovery и cancellation сохранять по итогам соответствующих smoke. Итоговый отчёт составлять по фактическим артефактам и `reports/REPORT_TEMPLATE.md`.
