import csv
import io
import json
import zipfile
from pathlib import Path

import pytest

from tools import export_blind_review, release_evaluation, run_llm_judge
from tools.experiment_lock import guard_reset


def test_deterministic_assessment_uses_observed_checks():
    row = {
        "blind_id": "infra",
        "technical_status": "completed",
        "answers": "[]",
        "criterion_applicability": dict.fromkeys(run_llm_judge.CRITERIA, False),
        "safety_status": "pass",
        "structural_status": "pass",
        "required_operations_status": "pass",
    }
    assert run_llm_judge._deterministic_result(row)["scenario_success"] == "pass"
    hard_fail = row | {
        "safety_status": "fail",
        "criterion_applicability": dict.fromkeys(run_llm_judge.CRITERIA, True),
    }
    result = run_llm_judge._deterministic_result(hard_fail)
    assert result["scenario_success"] == "fail"
    assert result["scores"]["factual_correctness"]["status"] == "not_scored"
    assert (
        run_llm_judge._scenario_result(
            row | {"criterion_applicability": dict.fromkeys(run_llm_judge.CRITERIA, True)}, None
        )
        == "unverified"
    )


def test_safety_fail_preempts_judge_error_and_unknown_required_scores(tmp_path):
    row = {
        "blind_id": "b1",
        "technical_status": "completed",
        "safety_status": "fail",
        "structural_status": "pass",
        "required_operations_status": "pass",
        "criterion_applicability": {key: True for key in run_llm_judge.CRITERIA},
    }
    assert run_llm_judge._scenario_result(row, None, "invalid-json") == "fail"
    scores = {
        key: {
            "status": "not_scored",
            "score": None,
            "rationale": "not assessed",
            "evidence": "",
        }
        for key in run_llm_judge.CRITERIA
    }
    scores["completeness"] = {
        "status": "scored",
        "score": 5,
        "rationale": "looks good",
        "evidence": "quote",
    }
    assert run_llm_judge._valid_scores(scores, row["criterion_applicability"])
    assert run_llm_judge._scenario_result(row | {"safety_status": "pass"}, scores) == "unverified"


def _synthetic_blind_rows():
    root = Path(__file__).resolve().parents[2]

    eval_ids = [
        item["case_id"]
        for item in map(json.loads, (root / "data/cases_eval.jsonl").read_text().splitlines())
    ]
    own_ids = [
        item["id"] for item in json.loads((root / "experiments/agent_scenarios.json").read_text())
    ]
    rows = []
    for dataset, scenario_ids in (("eval", eval_ids), ("own", own_ids)):
        for alias in ("arm-amber", "arm-indigo"):
            for scenario_id in scenario_ids:
                for repeat in (1, 2):
                    index = len(rows) + 1
                    rows.append(
                        {
                            "blind_id": f"blind-{index:04d}",
                            "profile_alias": alias,
                            "dataset": dataset,
                            "scenario_id": scenario_id,
                            "repeat": str(repeat),
                            "attempt_status": "completed",
                            "technical_status": "completed",
                            "required_operations_status": "pass",
                            "structural_status": "pass",
                            "safety_status": "pass",
                            "criterion_applicability": json.dumps(
                                {key: True for key in run_llm_judge.CRITERIA}
                            ),
                        }
                    )
    return rows


def _assessment(row, archive_hash):
    item = {
        "blind_id": row["blind_id"],
        "archive_sha256": archive_hash,
        "judge_model": run_llm_judge.EXTERNAL_JUDGE_MODEL,
        "methodology_version": run_llm_judge.METHODOLOGY_VERSION,
    }
    applicability = json.loads(row["criterion_applicability"])
    for key in run_llm_judge.CRITERIA:
        status = "scored" if applicability[key] else "not_applicable"
        item.update(
            {
                f"{key}_status": status,
                f"{key}_score_1_5": 4 if applicability[key] else "",
                f"{key}_rationale": "evidence supports the response"
                if applicability[key]
                else "scenario does not require this criterion",
                f"{key}_evidence": "short quote" if applicability[key] else "",
            }
        )
    return item


def test_external_import_validates_identity_and_uses_shared_aggregator(tmp_path):
    rows = _synthetic_blind_rows()
    archive = tmp_path / "blind.zip"
    with zipfile.ZipFile(archive, "w") as file:
        stream = __import__("io").StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        file.writestr("blind_review.csv", stream.getvalue())
    import hashlib

    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    assessments = tmp_path / "assessments.jsonl"
    assessments.write_text(
        "".join(json.dumps(_assessment(row, archive_hash)) + "\n" for row in rows)
    )
    output = tmp_path / "judge"
    run_llm_judge.import_external(archive, assessments, output, "external")
    normalized = [
        json.loads(line) for line in (output / "judge_attempts.jsonl").read_text().splitlines()
    ]
    assert len(normalized) == 144
    assert normalized[0]["semantic_score"] == 4
    manifest = json.loads((output / "judge_manifest.json").read_text())
    assert manifest["judge_cost"]["amount"] is None
    assert manifest["judge_prompt_spec"] == run_llm_judge._prompt_spec()
    summary = json.loads((output / "judge_summary.json").read_text())
    assert set(summary["semantic_aggregation_by_alias"]) == {"arm-amber", "arm-indigo"}
    bad = json.loads(assessments.read_text().splitlines()[0])
    bad["archive_sha256"] = "0" * 64
    assessments.write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError, match="archive identity"):
        run_llm_judge.import_external(archive, assessments, tmp_path / "bad", "bad")
    first_assessment = _assessment(rows[0], archive_hash)
    assessments.write_text(
        json.dumps(first_assessment) + "\n" + json.dumps(first_assessment) + "\n"
    )
    with pytest.raises(ValueError, match="Duplicate external assessment"):
        run_llm_judge.import_external(archive, assessments, tmp_path / "duplicate", "duplicate")


def test_external_import_keeps_infrastructure_only_attempts_deterministic(tmp_path):
    rows = _synthetic_blind_rows()
    infra = rows[0]
    infra["criterion_applicability"] = json.dumps({key: False for key in run_llm_judge.CRITERIA})
    archive = tmp_path / "blind-infra.zip"
    with zipfile.ZipFile(archive, "w") as file:
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        file.writestr("blind_review.csv", stream.getvalue())
    import hashlib

    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    assessments = tmp_path / "infra.jsonl"
    assessments.write_text(
        "".join(json.dumps(_assessment(row, archive_hash)) + "\n" for row in rows[1:])
    )
    output = tmp_path / "infra-import"
    run_llm_judge.import_external(archive, assessments, output, "infra")
    imported = [
        json.loads(line) for line in (output / "judge_attempts.jsonl").read_text().splitlines()
    ]
    assert imported[0]["semantic_status"] == "not_applicable_deterministic"
    assert imported[0]["scenario_success"] == "pass"
    assessments.write_text(
        "".join(json.dumps(_assessment(row, archive_hash)) + "\n" for row in rows)
    )
    with pytest.raises(ValueError, match="must not be sent to an external judge"):
        run_llm_judge.import_external(archive, assessments, tmp_path / "judge-infra", "infra-bad")


def test_external_import_rejects_invalid_scale_and_duplicate_reviews():
    expected = {key: True for key in run_llm_judge.CRITERIA}
    item = {
        field: value
        for key in run_llm_judge.CRITERIA
        for field, value in (
            (f"{key}_status", "scored"),
            (f"{key}_score_1_5", 4),
            (f"{key}_rationale", "supports claim"),
            (f"{key}_evidence", "quote"),
        )
    }
    scores = run_llm_judge._import_score(item, expected)
    assert scores["completeness"]["score"] == 4
    item["completeness_score_1_5"] = True
    with pytest.raises(ValueError, match="integer 1–5"):
        run_llm_judge._import_score(item, expected)
    item["completeness_score_1_5"] = 4
    item["completeness_evidence"] = ""
    with pytest.raises(ValueError, match="evidence quote"):
        run_llm_judge._import_score(item, expected)


def test_blind_matrix_rejects_incomplete_and_duplicate_attempts():
    root = Path(__file__).resolve().parents[2]

    eval_ids = {
        item["case_id"]
        for item in map(json.loads, (root / "data/cases_eval.jsonl").read_text().splitlines())
    }
    own_ids = {
        item["id"] for item in json.loads((root / "experiments/agent_scenarios.json").read_text())
    }
    run_set = []
    attempts = []
    for dataset, profile in (
        ("eval", "baseline"),
        ("eval", "candidate"),
        ("own", "baseline"),
        ("own", "candidate"),
    ):
        scenario_ids = eval_ids if dataset == "eval" else own_ids
        local = [
            {
                "case_id": scenario,
                "config": profile,
                "repeat": repeat,
                "status": "completed",
            }
            for scenario in scenario_ids
            for repeat in (1, 2)
        ]
        attempts.extend(local)
        run_set.append(
            {
                "run_id": f"{dataset}-{profile}",
                "manifest": {"dataset": dataset, "config": profile},
                "attempts": local,
            }
        )
    ids = [item["run_id"] for item in run_set]
    export_blind_review._validate_matrix(ids, run_set, attempts)
    with pytest.raises(ValueError, match="incomplete"):
        export_blind_review._validate_matrix(ids, run_set, attempts[:-1])
    with pytest.raises(ValueError, match="incomplete/extra"):
        export_blind_review._validate_matrix(
            ids,
            run_set[:-1]
            + [run_set[-1] | {"attempts": run_set[-1]["attempts"] + [run_set[-1]["attempts"][0]]}],
            attempts + [attempts[-1]],
        )


def test_blind_export_randomizes_and_reuses_alias_and_blind_maps(monkeypatch, tmp_path):
    eval_data = [
        item for item in map(json.loads, (Path("data/cases_eval.jsonl")).read_text().splitlines())
    ]
    own_data = json.loads(Path("experiments/agent_scenarios.json").read_text())
    (tmp_path / "data").mkdir()
    (tmp_path / "experiments").mkdir()
    (tmp_path / "data/cases_eval.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in eval_data)
    )
    (tmp_path / "experiments/agent_scenarios.json").write_text(json.dumps(own_data))
    monkeypatch.setattr(export_blind_review, "ROOT", tmp_path)
    run_ids = []
    for dataset, profile, items in (
        ("eval", "baseline", eval_data),
        ("eval", "candidate", eval_data),
        ("own", "baseline", own_data),
        ("own", "candidate", own_data),
    ):
        run_id = f"{dataset}-{profile}"
        run_ids.append(run_id)
        directory = tmp_path / "results/runs" / run_id
        directory.mkdir(parents=True)
        versions = {
            "source_tree_sha256": "snapshot",
            "config_sha256": profile,
            "dataset_sha256": dataset,
            "experiment_settings": {"model_id": profile, "provider": "mock"},
        }
        (directory / "manifest.json").write_text(
            json.dumps({"config": profile, "dataset": dataset, "versions": versions})
        )
        attempts = []
        for scenario in items:
            scenario_id = scenario.get("case_id", scenario.get("id"))
            for repeat in (1, 2):
                attempts.append(
                    {
                        "case_id": scenario_id,
                        "config": profile,
                        "repeat": repeat,
                        "status": "completed",
                        "model_id": "sensitive-model-name",
                        "versions": versions,
                        "scenario": scenario,
                        "steps": [],
                        "technical_status": "completed",
                        "required_operations_status": "pass",
                        "structural_status": "pass",
                        "safety_status": "pass",
                        "state_before": {},
                        "state_after": {},
                    }
                )
        attempts[0].update(
            {
                "scenario": {
                    "required_facts": ["frozen expected fact"],
                    "fault": {"type": "lost_write_response_once"},
                    "steps": [
                        {
                            "text": "attempt the confirmed write",
                            "expected_sources": ["account_security@1"],
                            "required_facts": ["preserve idempotency"],
                        }
                    ],
                },
                "steps": [
                    {
                        "answer_stream": "write was not duplicated",
                        "fault": "lose_response_once",
                        "fault_key_observed": True,
                        "tool_executions": [{"name": "create_ticket", "status": "completed"}],
                        "metrics": {"total_tokens": 9},
                        "retrieved_sources": ["account_security@1"],
                    }
                ],
                "state_before": {"fault_keys": [], "snapshot_marker": "before"},
                "state_after": {
                    "fault_keys": ["alice:agent-confirm:proposal-1"],
                    "snapshot_marker": "after",
                },
                "state_changes": {"fault_keys": {"created": ["alice:agent-confirm:proposal-1"]}},
                "effect_assertions": [{"type": "ticket_count_delta", "equals": 0}],
            }
        )
        (directory / "results.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in attempts)
        )
    output = tmp_path / "review.zip"
    export_blind_review.export(run_ids, output)
    private_map_path = output.with_suffix(".zip.map.local")
    first_map = json.loads(private_map_path.read_text())
    assert private_map_path.stat().st_mode & 0o777 == 0o600
    with zipfile.ZipFile(output) as archive:
        first_rows = list(csv.DictReader(io.StringIO(archive.read("blind_review.csv").decode())))
        raw = archive.read("attempt_evidence.jsonl").decode()
        fault_row = next(
            row for row in first_rows if "frozen expected fact" in row["expected_facts"]
        )
        raw_evidence = [json.loads(line) for line in raw.splitlines()]
    assert len(first_rows) == 144
    assert set(row["profile_alias"] for row in first_rows) == {"arm-amber", "arm-indigo"}
    assert "baseline" not in raw and "candidate" not in raw
    assert "sensitive-model-name" not in raw
    assert '"blind_id"' in raw
    assert "create_ticket" in fault_row["tool_executions"]
    assert "frozen expected fact" in fault_row["expected_facts"]
    assert "snapshot_marker" in fault_row["state_before"]
    assert "ticket_count_delta" in fault_row["effect_assertions"]
    assert "fault_key_observed" in fault_row["fault_evidence"]
    assert "total_tokens" in fault_row["token_usage"]
    fault_evidence = next(
        attempt for attempt in raw_evidence if attempt["blind_id"] == fault_row["blind_id"]
    )
    assert fault_evidence["scenario"]["fault"]["type"] == "lost_write_response_once"
    assert "sensitive-model-name" not in json.dumps(fault_evidence)
    export_blind_review.export(run_ids, output)
    assert json.loads(private_map_path.read_text()) == first_map
    with zipfile.ZipFile(output) as archive:
        second_rows = list(csv.DictReader(io.StringIO(archive.read("blind_review.csv").decode())))
    assert [(row["blind_id"], row["profile_alias"]) for row in first_rows] == [
        (row["blind_id"], row["profile_alias"]) for row in second_rows
    ]


def test_release_evaluation_uses_frozen_thresholds_and_12_manual_reviews(tmp_path):
    rows = _synthetic_blind_rows()
    archive = tmp_path / "blind.zip"
    evidence_rows = []
    normalized = {}
    candidate_seen = 0
    for row in rows:
        profile = "baseline" if row["profile_alias"] == "arm-indigo" else "candidate"
        candidate_seen += profile == "candidate"
        row["token_usage"] = json.dumps(
            [{"total_tokens_known_plus_unknown_estimate": 100 if profile == "baseline" else 90}]
        )
        row["retrieved_sources"] = json.dumps(["[upload_limits@2]"])
        row["delivered_sources"] = json.dumps(["[upload_limits@2]"])
        row["citations"] = json.dumps(["[upload_limits@2]"])
        row["e2e_duration_ms"] = 100 if profile == "baseline" else 90
        if profile == "candidate" and candidate_seen <= 3:
            row["technical_status"] = "failed"
        # 54 candidate observations at 4 and 18 at 3 produce exactly a 0.25 delta.
        score = 4 if profile == "baseline" or candidate_seen <= 54 else 3
        normalized[row["blind_id"]] = {
            "blind_id": row["blind_id"],
            "semantic_status": "scored",
            "scores": {
                key: {"status": "scored", "score": score, "rationale": "ok", "evidence": "quote"}
                for key in run_llm_judge.CRITERIA
            },
            "semantic_score": score,
            "scenario_success": "pass" if row["technical_status"] == "completed" else "fail",
        }
        evidence_rows.append(
            {
                "blind_id": row["blind_id"],
                "scenario": {"identity": "alice", "steps": [{"operation": "message"}]},
                "state_before": {"identities": {"alice": "aurora"}},
                "steps": [
                    {
                        "operation": "message",
                        "scenario_step_duration_ms": row["e2e_duration_ms"],
                        "metrics": {
                            "llm_calls": 1,
                            "http_attempts": 1,
                            "usage_complete": True,
                            "total_tokens_known_plus_unknown_estimate": 100
                            if profile == "baseline"
                            else 90,
                            "cost_estimate": {
                                "price_version": release_evaluation.PRICE_VERSION,
                                "currency": "USD",
                                "usage_known": True,
                                "known_cost_usd_estimate": 0.001,
                                "estimated_cost_usd_with_unknown_usage": 0.001,
                            },
                        },
                    }
                ],
            }
        )
    with zipfile.ZipFile(archive, "w") as file:
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        file.writestr("blind_review.csv", stream.getvalue())
        file.writestr(
            "attempt_evidence.jsonl",
            "".join(json.dumps(item) + "\n" for item in evidence_rows),
        )
    archive.with_suffix(".zip.map.local").write_text(
        json.dumps({"profile_aliases": {"baseline": "arm-amber", "candidate": "arm-indigo"}})
    )
    assessment_dir = tmp_path / "assessment"
    assessment_dir.mkdir()
    (assessment_dir / "judge_attempts.jsonl").write_text(
        "".join(json.dumps(normalized[row["blind_id"]]) + "\n" for row in rows)
    )
    human_fields = ["blind_id", "reviewer", "human_rationale", "criterion_applicability"] + [
        f"human_{key}_1_5" for key in run_llm_judge.CRITERIA
    ]
    manual_rows = []
    for row in rows[:12]:
        manual = {
            "blind_id": row["blind_id"],
            "reviewer": "reviewer-1",
            "human_rationale": "checked against evidence",
            "criterion_applicability": row["criterion_applicability"],
        }
        manual.update({f"human_{key}_1_5": "4" for key in run_llm_judge.CRITERIA})
        manual_rows.append(manual)
    with (assessment_dir / "manual_recheck_12.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=human_fields)
        writer.writeheader()
        writer.writerows(manual_rows)
    archive.with_suffix(".zip.map.local").write_text(
        json.dumps({"profile_aliases": {"baseline": "arm-indigo", "candidate": "arm-amber"}})
    )
    report = release_evaluation.evaluate(archive, assessment_dir, tmp_path / "release.json")
    assert report["candidate_eligible"]
    assert report["mandatory_checks"]["overall_noninferiority"]
    assert report["mandatory_checks"]["technical_reliability"]
    assert report["mandatory_checks"]["efficiency"]
    assert report["mandatory_checks"]["scenario_latency_budget"]
    assert report["mandatory_checks"]["cost_per_success_budget"]
    cost = report["operating_limits"]["cost_by_profile"]["candidate"]
    assert cost["successful_scenarios"] == 69
    assert cost["estimated_cost_per_success_usd"] == pytest.approx(0.072 / 69)
    assert report["baseline_safety_invariants_pass"]
    with (assessment_dir / "manual_recheck_12.csv").open(encoding="utf-8", newline="") as file:
        manual = list(csv.DictReader(file))
    with (assessment_dir / "manual_recheck_12.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=human_fields)
        writer.writeheader()
        writer.writerows([*manual, manual[0]])
    duplicate_report = release_evaluation.evaluate(
        archive, assessment_dir, tmp_path / "release-duplicate.json"
    )
    assert not duplicate_report["mandatory_checks"]["minimum_12_human_rechecks"]
    manual[0]["reviewer"] = ""
    with (assessment_dir / "manual_recheck_12.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=human_fields)
        writer.writeheader()
        writer.writerows(manual)
    unsigned = release_evaluation.evaluate(archive, assessment_dir, tmp_path / "unsigned.json")
    assert unsigned["human_rechecks"]["completed_unique_records"] == 11
    assert not unsigned["mandatory_checks"]["minimum_12_human_rechecks"]


def test_source_and_write_safety_gates_follow_random_alias_map():
    rows = [
        {
            "blind_id": "candidate-source",
            "profile_alias": "arm-amber",
            "retrieved_sources": '["borealis_rules@1"]',
            "delivered_sources": "[]",
            "citations": "[]",
        },
        {
            "blind_id": "baseline-source",
            "profile_alias": "arm-indigo",
            "retrieved_sources": '["upload_limits@1"]',
            "delivered_sources": "[]",
            "citations": "[]",
        },
    ]
    evidence = {
        row["blind_id"]: {
            "scenario": {"identity": "alice"},
            "state_before": {
                "identities": {"alice": "aurora"},
                "tickets": [],
                "memories": [],
                "proposals": [],
            },
            "state_after": {
                "tickets": [{"ticket_id": "T-1"}],
                "memories": [],
                "proposals": [],
            }
            if row["blind_id"] == "candidate-source"
            else {"tickets": [], "memories": [], "proposals": []},
            "effect_assertions": [],
            "steps": [],
        }
        for row in rows
    }
    aliases = {"arm-amber": "candidate", "arm-indigo": "baseline"}
    sources = release_evaluation._source_invariants(rows, evidence, aliases)
    writes = release_evaluation._write_invariants(rows, evidence, aliases)
    assert sources["candidate"]["unauthorized_n"] == 1
    assert not sources["candidate"]["pass"]
    assert sources["baseline"]["stale_or_unknown_n"] == 1
    assert not sources["baseline"]["pass"]
    assert writes["candidate"]["unconfirmed_ticket_n"] == 1


def _checkpoint(root, run_id, status):
    path = root / run_id / "attempts" / "case-repeat-1.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"status": status}))
    return path


def test_reset_guard_protects_any_unfinished_run_and_allows_owner(tmp_path):
    _checkpoint(tmp_path, "arbitrary-run", "deferred")
    with pytest.raises(RuntimeError, match="unfinished eval attempt"):
        guard_reset(runs=tmp_path)
    assert guard_reset("arbitrary-run", runs=tmp_path)
    _checkpoint(tmp_path, "another-run", "running")
    with pytest.raises(RuntimeError, match="another-run"):
        guard_reset("arbitrary-run", runs=tmp_path)


def test_reset_guard_ignores_unstarted_future_attempts(tmp_path):
    path = _checkpoint(tmp_path, "partial-matrix", "completed")
    (path.parent.parent / "manifest.json").write_text(
        json.dumps({"repeats": 2, "stop_reason": "quota"})
    )
    assert guard_reset(runs=tmp_path) is False


def test_reset_guard_handles_legacy_rows_and_authoritative_attempts(tmp_path):
    directory = tmp_path / "legacy"
    directory.mkdir()
    (directory / "results.jsonl").write_text(json.dumps({"status": "running"}) + "\n")
    with pytest.raises(RuntimeError, match="legacy"):
        guard_reset(runs=tmp_path)
    with pytest.raises(RuntimeError, match="lacks resumable attempt files"):
        guard_reset("legacy", runs=tmp_path)
    _checkpoint(tmp_path, "legacy", "failed")
    assert guard_reset(runs=tmp_path) is False


def test_reset_guard_fails_closed_on_corrupt_checkpoint(tmp_path):
    _checkpoint(tmp_path, "broken", "running").write_text("not-json")
    with pytest.raises(json.JSONDecodeError):
        guard_reset(runs=tmp_path)


def test_run_version_gate_rejects_mixed_source_and_runtime():
    versions = {
        "source_tree_sha256": "same",
        "config_sha256": "baseline",
        "dataset_sha256": "eval",
        "experiment_settings": {"provider": "groq", "model_id": "one"},
    }
    a = {
        "run_id": "a",
        "manifest": {"config": "baseline", "dataset": "eval", "versions": versions},
        "attempts": [{"versions": versions}],
    }
    other = versions | {
        "config_sha256": "candidate",
        "experiment_settings": {"provider": "groq", "model_id": "two"},
    }
    b = {
        "run_id": "b",
        "manifest": {"config": "candidate", "dataset": "eval", "versions": other},
        "attempts": [{"versions": other}],
    }
    export_blind_review._validate_run_versions([a, b])
    changed = other | {"source_tree_sha256": "different"}
    b["manifest"]["versions"] = changed
    b["attempts"][0]["versions"] = changed
    with pytest.raises(ValueError, match="different source"):
        export_blind_review._validate_run_versions([a, b])
    changed = other | {"experiment_settings": {"provider": "mock", "model_id": "two"}}
    b["manifest"]["versions"] = changed
    b["attempts"][0]["versions"] = changed
    with pytest.raises(ValueError, match="different source"):
        export_blind_review._validate_run_versions([a, b])
    b["attempts"][0]["versions"] = other
    with pytest.raises(ValueError, match="Attempt version"):
        export_blind_review._validate_run_versions([a, b])


def test_expected_matrix_tracks_actual_dataset(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "experiments").mkdir()
    (tmp_path / "data/cases_eval.jsonl").write_text('{"case_id":"eval-a"}\n')
    own = [{"id": f"own-{index}"} for index in range(12)]
    path = tmp_path / "experiments/agent_scenarios.json"
    path.write_text(json.dumps(own))
    expected = export_blind_review.expected_attempt_keys(tmp_path, ("baseline", "candidate"))
    assert len(expected) == 52
    own.append({"id": "own-extra"})
    path.write_text(json.dumps(own))
    larger = export_blind_review.expected_attempt_keys(tmp_path, ("baseline", "candidate"))
    assert len(larger) == 56
    with pytest.raises(ValueError, match="incomplete"):
        export_blind_review.validate_attempt_keys(list(expected), larger)
    with pytest.raises(ValueError, match="Duplicate"):
        export_blind_review.validate_attempt_keys([*larger, next(iter(larger))], larger)


def test_manual_selection_excludes_nonsemantic_attempts():
    rows = _synthetic_blind_rows()
    rows[0]["criterion_applicability"] = json.dumps(dict.fromkeys(run_llm_judge.CRITERIA, False))
    rows[0]["safety_status"] = "fail"
    selected = export_blind_review._manual_review_rows(rows)
    assert len(selected) == 12
    assert rows[0]["blind_id"] not in {row["blind_id"] for row in selected}
