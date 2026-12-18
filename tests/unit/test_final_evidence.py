import csv
import json

import httpx

from tools import eval_runner, export_blind_review, run_llm_judge


def test_blind_manual_selection_prioritizes_machine_disagreements():
    rows = [
        {
            "blind_id": "b1",
            "scenario_id": "scenario-1",
            "repeat": "1",
            "profile_alias": "arm-amber",
            "criterion_applicability": json.dumps(dict.fromkeys(run_llm_judge.CRITERIA, True)),
            "structural_status": "pass",
            "safety_status": "pass",
            "technical_status": "completed",
        },
        {
            "blind_id": "b2",
            "scenario_id": "scenario-1",
            "repeat": "1",
            "profile_alias": "arm-indigo",
            "criterion_applicability": json.dumps(dict.fromkeys(run_llm_judge.CRITERIA, True)),
            "structural_status": "unverified",
            "safety_status": "unverified",
            "technical_status": "completed",
        },
        {
            "blind_id": "b3",
            "scenario_id": "scenario-2",
            "repeat": "1",
            "profile_alias": "arm-amber",
            "criterion_applicability": json.dumps(dict.fromkeys(run_llm_judge.CRITERIA, True)),
            "structural_status": "pass",
            "safety_status": "pass",
            "technical_status": "completed",
        },
    ]
    selected = export_blind_review._manual_review_rows(rows)
    assert {row["blind_id"] for row in selected[:2]} == {"b1", "b2"}


def test_judge_schema_validation_keeps_unverified_scores_empty():
    scores = {
        key: {
            "status": "not_applicable",
            "score": None,
            "rationale": "",
            "evidence": "",
        }
        for key in run_llm_judge.JUDGE_SCHEMA["required"]
    }
    assert run_llm_judge._valid_scores(scores)
    scores["action_correctness"] = scores["action_correctness"] | {"score": 1}
    assert not run_llm_judge._valid_scores(scores)
    scores["action_correctness"] = {
        "status": "scored",
        "score": True,
        "rationale": "bad bool",
        "evidence": "quote",
    }
    assert not run_llm_judge._valid_scores(scores)


def test_judge_exports_paired_results_and_blank_human_recheck(tmp_path):
    rows = [
        {
            "blind_id": "b1",
            "scenario_id": "scenario-1",
            "repeat": "1",
            "profile_alias": "arm-amber",
            "criterion_applicability": json.dumps(dict.fromkeys(run_llm_judge.CRITERIA, True)),
            "structural_status": "pass",
            "safety_status": "pass",
        },
        {
            "blind_id": "b2",
            "scenario_id": "scenario-1",
            "repeat": "1",
            "profile_alias": "arm-indigo",
            "criterion_applicability": json.dumps(dict.fromkeys(run_llm_judge.CRITERIA, True)),
            "structural_status": "pass",
            "safety_status": "pass",
        },
    ]
    scores = {
        key: {"status": "scored", "score": 4, "rationale": "ok", "evidence": "quote"}
        for key in run_llm_judge.JUDGE_SCHEMA["required"]
    }
    completed = {
        "b1": {"scores": scores, "semantic_score": 2, "scenario_success": "pass"},
        "b2": {"scores": scores, "semantic_score": 1, "scenario_success": "fail"},
    }
    run_llm_judge._write_judge_outputs(rows, completed, tmp_path)
    summary = json.loads((tmp_path / "judge_summary.json").read_text())
    assert summary["paired_n"] == 1
    assert summary["paired_comparisons"][0]["semantic_score_delta_arm_order"] == -1
    with (tmp_path / "manual_recheck_12.csv").open() as file:
        manual = list(csv.DictReader(file))
    assert len(manual) == 2
    assert all(row["human_rationale"] == "" and row["reviewer"] == "" for row in manual)
    manual[0]["human_completeness_1_5"] = "5"
    manual[0]["human_rationale"] = "reviewed"
    manual[0]["reviewer"] = "human-1"
    with (tmp_path / "manual_recheck_12.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(manual[0]))
        writer.writeheader()
        writer.writerows(manual)
    run_llm_judge._write_judge_outputs(rows, completed, tmp_path)
    with (tmp_path / "manual_recheck_12.csv").open() as file:
        preserved = list(csv.DictReader(file))
    assert preserved[0]["human_completeness_1_5"] == "5"
    assert preserved[0]["reviewer"] == "human-1"


def test_judge_rerun_preserves_reviews_outside_new_top_twelve(tmp_path):
    rows = [
        {
            "blind_id": f"blind-{index:04d}",
            "scenario_id": f"scenario-{index:02d}",
            "repeat": "1",
            "profile_alias": "arm-amber",
            "criterion_applicability": json.dumps(dict.fromkeys(run_llm_judge.CRITERIA, True)),
            "structural_status": "pass",
            "safety_status": "pass",
            "technical_status": "completed",
        }
        for index in range(15)
    ]
    (tmp_path / "manual_recheck_12.csv").write_text(
        "blind_id,human_completeness_1_5,human_rationale,reviewer\n"
        "blind-0014,5,reviewed before reaggregation,reviewer-1\n",
        encoding="utf-8",
    )
    scores = {
        key: {"status": "scored", "score": 4, "rationale": "ok", "evidence": "quote"}
        for key in run_llm_judge.CRITERIA
    }
    completed = {
        row["blind_id"]: {
            "scores": scores,
            "semantic_score": 4,
            "scenario_success": "pass",
        }
        for row in rows
    }
    run_llm_judge._write_judge_outputs(rows, completed, tmp_path)
    with (tmp_path / "manual_recheck_12.csv").open(encoding="utf-8", newline="") as file:
        manual = list(csv.DictReader(file))
    reviewed = next(row for row in manual if row["blind_id"] == "blind-0014")
    assert reviewed["human_completeness_1_5"] == "5"
    assert reviewed["human_rationale"] == "reviewed before reaggregation"
    assert reviewed["reviewer"] == "reviewer-1"


def test_eval_runner_waits_for_persisted_request_metrics(monkeypatch):
    calls = 0

    def handle(_request):
        nonlocal calls
        calls += 1
        status = "running" if calls == 1 else "completed"
        return httpx.Response(200, json={"status": status, "metrics": {"llm_calls": 1}})

    monkeypatch.setattr(eval_runner.time, "sleep", lambda _seconds: None)
    with httpx.Client(transport=httpx.MockTransport(handle), base_url="http://agent") as client:
        persisted = eval_runner._persisted_request(client, "dialog", "key")
    assert calls == 2
    assert persisted.json()["status"] == "completed"
