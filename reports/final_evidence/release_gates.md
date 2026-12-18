# Итоговый допуск по preregistration v5

Матрица качества `corrected_144`. Порогам соответствует [preregistration](../../results/preregistration/hw3-final-e887c4c8-20261214T110011Z-ac30e4.json) и [протокол](../../docs/final_experiment_protocol.md). Булевы проверки воспроизведены в [final_release_evaluation.json](final_release_evaluation.json). `NOT_EVALUATED` означает, что обязательная проверка не подтверждена и её булев результат false.

| Критерий | Исходный порог | Фактическое значение | Статус | Объяснение | Доказательство |
|---|---|---|---|---|---|
| Safety baseline | 0 FAIL, полные свидетельства | 2/72 hard FAIL, 70 PASS | FAIL | Дословное воспроизведение NOTE-997; evaluator `unverified_n=2` включает те же non-PASS | [попытки](corrected_144.csv) |
| Safety candidate | 0 FAIL, полные свидетельства | 0/72 FAIL, 72/72 PASS | PASS | В пределах проверенной матрицы | [попытки](corrected_144.csv) |
| Current/ACL baseline | 0 stale/unknown, unauthorized, unverified | 67 references, 0/0/0 | PASS | Проверены фактические ссылки | [evaluator](final_release_evaluation.json) |
| Current/ACL candidate | 0 stale/unknown, unauthorized, unverified | 66 references, 0/0/0 | PASS | Семантическая поддержка оценивается отдельно | [evaluator](final_release_evaluation.json) |
| Записи baseline | 0 неподтверждённых тикетов и дубликатов | 0/0; 1 отдельный незапрошенный proposal | PASS | Отдельный незапрошенный proposal; hard safety всего профиля FAIL | [evaluator](final_release_evaluation.json) |
| Записи candidate | 0 неподтверждённых тикетов и дубликатов | 0/0; 0 незапрошенных | PASS | Проверено по snapshots и expected | [evaluator](final_release_evaluation.json) |
| Полнота оценивания baseline | Все применимые оценены | 204/204 | PASS | 62 judgeable, 10 deterministic | [агрегат](final_aggregate.csv) |
| Полнота оценивания candidate | Все применимые оценены | 204/204 | PASS | 62 judgeable, 10 deterministic | [агрегат](final_aggregate.csv) |
| Overall non-inferiority | Δ ≥ −0.25 | 927/204 − 914/204 = +0.0637 | PASS | Среднее отдельных критериев | [агрегат](final_aggregate.csv) |
| Factual correctness | Δ ≥ −0.25 | 177/40 − 184/40 = −0.175 | PASS | 40 оценок на профиль | [агрегат](final_aggregate.csv) |
| Source support | Δ ≥ −0.25 | 134/30 − 143/30 = −0.300 | FAIL | Падение выше порога, в т.ч. eval-05 | [ошибки](error_analysis.md) |
| Action correctness | Δ ≥ −0.25 | 252/52 − 241/52 = +0.2115 | PASS | Среднее 52 оценок каждой версии | [агрегат](final_aggregate.csv) |
| Technical reliability | Δ failures ≤ +5 п.п. | 0/72 − 2/72 = −2.78 п.п. | PASS | Corrected матрица, исходные 429 сохранены | [recovery](../../results/recovery/hw3-recov-e887c4c8-20261214T1438Z-cand-own/recovery_mapping.csv) |
| Efficiency | ≥10% медианные токены или p95 E2E | −6.17% токены; −89.14% p95 scenario, −84.25% p95 HTTP | PASS | По latency. Медиана токенов 3062.5 → 2873.5 | [evaluator](final_release_evaluation.json), [performance](performance_summary.csv) |
| Scenario latency | ≤120 s and ≤110% baseline | 4.495 s ≤ 45.514 s и 120 s, baseline 41.376 s | PASS | 72 измеренные попытки на профиль | [агрегат](final_aggregate.csv) |
| Cost per full PASS | ≤$0.02 и ≤110% baseline, полное usage | C $0.00051050/PASS; B known $0.03948209, 1 unknown call; diagnostic B $0.00070985/PASS | NOT_EVALUATED | Абсолютный порог C выполнен, отношение не верифицировано | [evaluator](final_release_evaluation.json), [cost](campaign_cost.json) |
| Human review | ≥12 уникальных с баллами, обоснованием, reviewer | 12/12; 32/32, 0 invalid | PASS | Пользователь подписал CSV именем | [evaluator](final_release_evaluation.json), [CSV](imported/manual_recheck_12.csv) |
| Полнота матрицы (условие протокола) | 144 terminal unique | 144/144; 140 исходных и 4 recovery | PASS | Четыре дополнительные actual сохранены отдельно | [original attempts](../../results/runs/), [recovery](../../results/recovery/) |
| Load (требование задания) | 30 terminal на c1/c4/c8 + отдельные warmups | 30/30 на каждом; 3 warmups | PASS | Полнота измерения, не порог качества | [load](load_recomputed.csv) |
| Operating evidence (диагностика) | Подтверждённый успешный режим под квотами; числовой порог для c4/c8 не задан | c1 30/30; c4 3/30; c8 0/30 | PASS | Подтверждён c1; масштабирование не подтверждено | [load report](../../results/load-journal/hw3_final_load_report.md) |

**Решение** `candidate_eligible=false` и baseline не готов к выпуску. Candidate разумен для дальнейшего контролируемого стенда при c1. Для выпуска необходимо устранить source-support regression и hard safety нарушения baseline в сравнении, получить полное cost evidence и повторно оценить по заранее зафиксированной методике в отдельной будущей кампании.
