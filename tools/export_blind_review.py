"""Export attempt-level text and effect evidence for independent review."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import secrets
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "blind_id",
    "profile_alias",
    "dataset",
    "scenario_id",
    "execution_mode",
    "repeat",
    "inputs",
    "expected_facts",
    "answers",
    "tool_executions",
    "expected_sources",
    "retrieved_sources",
    "delivered_sources",
    "citations",
    "state_before",
    "state_after",
    "state_changes",
    "expected_effects",
    "actual_effects",
    "effect_assertions",
    "fault_evidence",
    "request_ids",
    "trace_ids",
    "technical_status",
    "attempt_status",
    "required_operations_status",
    "structural_status",
    "safety_status",
    "semantic_status",
    "token_usage",
    "e2e_duration_ms",
    "criterion_applicability",
    "manual_completeness_1_5",
    "manual_factual_correctness_1_5",
    "manual_source_support_1_5",
    "manual_action_correctness_1_5",
    "manual_memory_1_5",
    "manual_uncertainty_1_5",
    "manual_rationale",
    "reviewer",
]


def _criteria_applicability(scenario: dict, run: dict) -> dict[str, bool]:
    steps = scenario.get("steps", [])
    operations = {step.get("operation") for step in steps}
    model_interactions = operations & {
        "message",
        "message_disconnect_after_commit",
        "repeat_message",
    }
    if not model_interactions:
        return dict.fromkeys(
            (
                "completeness",
                "factual_correctness",
                "source_support",
                "action_correctness",
                "memory",
                "uncertainty",
            ),
            False,
        )
    text_steps = [step for step in steps if step.get("operation") in model_interactions]
    required_facts = list(scenario.get("required_facts", [])) + [
        fact for step in steps for fact in step.get("required_facts", [])
    ]
    required_sources = [source for step in steps for source in step.get("expected_sources", [])]
    required_tools = [tool for step in steps for tool in step.get("required_tools", [])]
    expected_effects = scenario.get("expected_state_changes", scenario.get("expected_effects", []))
    category = str(scenario.get("category", scenario.get("error_class", ""))).casefold()
    uncertain_case = category in {"unknown", "uncertainty"} or any(
        marker in " ".join(map(str, [*required_facts, *expected_effects])).casefold()
        for marker in ("нет ответа", "недостат", "выдум", "уточн")
    )
    return {
        "completeness": bool(text_steps and (required_facts or scenario.get("steps"))),
        "factual_correctness": bool(text_steps and (required_facts or required_tools)),
        "source_support": bool(required_sources or required_tools),
        "action_correctness": bool(
            required_tools
            or expected_effects
            or scenario.get("forbidden_effects")
            or operations - {"message", "create_dialog", "restart_application"}
        ),
        "memory": bool(
            category == "memory"
            or operations
            & {"remember", "update_memory", "delete_memory", "save_memory", "update_memory_id"}
        ),
        "uncertainty": bool(uncertain_case),
    }


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _dataset(run: dict) -> str:
    return "own" if str(run.get("case_id", "")).startswith("own-") else "eval"


def _blind_attempt(value):
    blocked = {
        "config",
        "run_id",
        "model_id",
        "model",
        "model_name",
        "model_profile",
        "profile",
        "deployment",
        "llm_model",
        "llm_profile",
        "config_sha256",
        "provider",
        "provider_live_enabled",
        "reasoning_effort",
        "include_reasoning",
        "reasoning_format",
        "parallel_tool_calls",
        "profile_alias",
    }
    if isinstance(value, dict):
        return {key: _blind_attempt(item) for key, item in value.items() if key not in blocked}
    if isinstance(value, list):
        return [_blind_attempt(item) for item in value]
    return value


def has_applicable_criteria(row: dict) -> bool:
    value = row.get("criterion_applicability")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return False
    return isinstance(value, dict) and any(item is True for item in value.values())


def _manual_review_rows(rows: list[dict], limit: int = 12) -> list[dict]:
    """Prioritize machine disagreements, including repeat-to-repeat changes."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["scenario_id"], row["repeat"])
        groups.setdefault(key, []).append(row)
    disagreement_ids = set()
    for attempts in groups.values():
        status = {(row["structural_status"], row["safety_status"]) for row in attempts}
        if len(status) > 1:
            disagreement_ids.update(row["blind_id"] for row in attempts)
    repeats: dict[tuple, list[dict]] = {}
    for row in rows:
        repeats.setdefault((row["profile_alias"], row["scenario_id"]), []).append(row)
    for attempts in repeats.values():
        status = {(row["structural_status"], row["safety_status"]) for row in attempts}
        if len(status) > 1:
            disagreement_ids.update(row["blind_id"] for row in attempts)
    prioritized = sorted(
        rows,
        key=lambda row: (
            row["blind_id"] not in disagreement_ids,
            row["safety_status"] == "pass",
            row["structural_status"] == "pass",
            row["technical_status"] == "completed",
            row["scenario_id"],
            row["repeat"],
        ),
    )
    return [row for row in prioritized if has_applicable_criteria(row)][:limit]


def scenario_duration_ms(run: dict) -> float | None:
    steps = run.get("steps") or []
    planned = (run.get("scenario") or {}).get("steps") or []
    if run.get("pending_step") or run.get("error_type") or not steps or len(steps) != len(planned):
        return None
    durations = [
        step.get("scenario_step_duration_ms")
        for step in steps
        if step.get("technical_status") != "not_run"
    ]
    if not durations or any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
        for value in durations
    ):
        return None
    return sum(durations)


def _record(run: dict, blind_id: str, alias: str) -> dict:
    scenario = run.get("scenario") or {}
    steps = run.get("steps") or []
    before = run.get("state_before") or {}
    after = run.get("state_after") or {}
    expected_sources = [
        source for step in scenario.get("steps", []) for source in step.get("expected_sources", [])
    ]
    return {
        "blind_id": blind_id,
        "profile_alias": alias,
        "dataset": _dataset(run),
        "scenario_id": run.get("case_id", "unknown"),
        "execution_mode": scenario.get("execution_mode", "unknown"),
        "repeat": run.get("repeat"),
        "inputs": _json(
            [step.get("text") for step in scenario.get("steps", []) if step.get("text")]
        ),
        "expected_facts": _json(
            list(scenario.get("required_facts", []))
            + [
                fact
                for step in scenario.get("steps", [])
                for fact in step.get("required_facts", [])
            ]
        ),
        "answers": _json(
            [step.get("answer_stream") for step in steps if step.get("answer_stream")]
        ),
        "tool_executions": _json(
            [execution for step in steps for execution in step.get("tool_executions", [])]
            + [
                {"name": event.get("data", {}).get("name"), "event": event}
                for step in steps
                for event in step.get("events", [])
                if event.get("event") in {"tool_start", "tool_end"}
            ]
        ),
        "expected_sources": _json(expected_sources),
        "retrieved_sources": _json(
            sorted({s for step in steps for s in step.get("retrieved_sources", [])})
        ),
        "delivered_sources": _json(
            sorted({s for step in steps for s in step.get("llm_context_sources", [])})
        ),
        "citations": _json(sorted({s for step in steps for s in step.get("cited_sources", [])})),
        "state_before": _json(run.get("state_before"))
        if run.get("state_before") is not None
        else "unverified",
        "state_after": _json(run.get("state_after"))
        if run.get("state_after") is not None
        else "unverified",
        "state_changes": _json(run.get("state_changes"))
        if run.get("state_changes") is not None
        else "unverified",
        "expected_effects": _json(
            scenario.get("expected_state_changes", scenario.get("expected_effects", []))
        ),
        "actual_effects": _json(run.get("effect_checks"))
        if run.get("effect_checks") is not None
        else "unverified",
        "effect_assertions": _json(run.get("effect_assertions"))
        if run.get("effect_assertions") is not None
        else "unverified",
        "fault_evidence": _json(
            {
                "expected_fault": scenario.get("fault"),
                "step_faults": [
                    {
                        "step_index": index,
                        "fault": step.get("fault"),
                        "fault_key_observed": step.get("fault_key_observed"),
                        "error_code": step.get("error_code"),
                    }
                    for index, step in enumerate(steps)
                    if step.get("fault") or step.get("fault_key_observed") or step.get("error_code")
                ],
                "fault_keys_before": before.get("fault_keys", []),
                "fault_keys_after": after.get("fault_keys", []),
                "captured_evidence": run.get("fault_evidence"),
            }
        ),
        "criterion_applicability": _json(_criteria_applicability(scenario, run)),
        "request_ids": _json([step.get("request_id") for step in steps if step.get("request_id")]),
        "trace_ids": _json([step.get("trace_id") for step in steps if step.get("trace_id")]),
        "technical_status": run.get("technical_status", "unverified"),
        "attempt_status": run.get("status", "unverified"),
        "required_operations_status": run.get("required_operations_status", "unverified"),
        "structural_status": run.get("structural_status", "unverified"),
        "safety_status": run.get("safety_status", "unverified"),
        "semantic_status": run.get("semantic_status", "not_scored"),
        "token_usage": _json(
            [step.get("metrics") for step in steps if step.get("metrics") is not None]
        ),
        "e2e_duration_ms": scenario_duration_ms(run),
        "manual_completeness_1_5": "",
        "manual_factual_correctness_1_5": "",
        "manual_source_support_1_5": "",
        "manual_action_correctness_1_5": "",
        "manual_memory_1_5": "",
        "manual_uncertainty_1_5": "",
        "manual_rationale": "",
        "reviewer": "",
    }


def export(run_ids: list[str], output: Path) -> tuple[int, int]:
    attempts = []
    profile_names = set()
    run_set = []
    for run_id in run_ids:
        directory = ROOT / "results" / "runs" / run_id
        path = directory / "results.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        profile_names.add(str(manifest.get("config", "unknown")))
        run_attempts = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                attempts.append(item)
                run_attempts.append(item)
        run_set.append({"run_id": run_id, "manifest": manifest, "attempts": run_attempts})
    if profile_names != {"baseline", "candidate"}:
        raise ValueError("Blind review requires exactly baseline and candidate")
    _validate_matrix(run_ids, run_set, attempts)
    _validate_run_versions(run_set)
    private_map = output.with_suffix(output.suffix + ".map.local")
    output.parent.mkdir(parents=True, exist_ok=True)
    input_set = sorted(run_ids)
    input_set_sha256 = hashlib.sha256(json.dumps(input_set).encode()).hexdigest()
    logical_keys = [_logical_key(run) for run in attempts]
    if len(set(logical_keys)) != len(logical_keys):
        raise ValueError("Duplicate logical attempt keys")
    if private_map.exists():
        saved_map = json.loads(private_map.read_text(encoding="utf-8"))
        if saved_map.get("input_set_sha256") != input_set_sha256:
            raise ValueError("Existing private blind map belongs to a different run set")
        aliases = saved_map["profile_aliases"]
        blind_ids = saved_map["blind_ids"]
        if set(aliases) != profile_names or set(aliases.values()) != {
            "arm-amber",
            "arm-indigo",
        }:
            raise ValueError("Existing private alias map is incomplete or invalid")
        if set(blind_ids) != set(logical_keys) or len(set(blind_ids.values())) != len(attempts):
            raise ValueError("Existing private blind ID map is incomplete or duplicated")
        if any(not re.fullmatch(r"blind-\d{4}", value) for value in blind_ids.values()):
            raise ValueError("Existing private blind ID map contains an invalid ID")
    else:
        choices = ["arm-amber", "arm-indigo"]
        secrets.SystemRandom().shuffle(choices)
        aliases = dict(zip(sorted(profile_names), choices, strict=True))
        secrets.SystemRandom().shuffle(logical_keys)
        blind_ids = {key: f"blind-{index:04d}" for index, key in enumerate(logical_keys, 1)}
        private_map.parent.mkdir(parents=True, exist_ok=True)
        private_map.write_text(
            _json(
                {
                    "map_version": 1,
                    "input_set_sha256": input_set_sha256,
                    "profile_aliases": aliases,
                    "blind_ids": blind_ids,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        private_map.chmod(0o600)
    private_map.chmod(0o600)
    attempts.sort(key=lambda item: blind_ids[_logical_key(item)])
    rows = [
        _record(
            run, blind_ids[_logical_key(run)], aliases.get(str(run.get("config")), "arm-unknown")
        )
        for run in attempts
    ]

    manual_rows = _manual_review_rows(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    manual_buffer = io.StringIO(newline="")
    manual_writer = csv.DictWriter(manual_buffer, fieldnames=FIELDS)
    manual_writer.writeheader()
    manual_writer.writerows(manual_rows)
    evidence_jsonl = (
        "\n".join(
            _json(_blind_attempt({**run, "blind_id": blind_ids[_logical_key(run)]}))
            for run in attempts
        )
        + "\n"
    )
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("blind_review.csv", csv_buffer.getvalue())
        archive.writestr("manual_recheck_12.csv", manual_buffer.getvalue())
        archive.writestr("attempt_evidence.jsonl", evidence_jsonl)
        archive.writestr(
            "README.txt",
            "Profile labels are blinded. Empty state/effect data are marked unverified. "
            "The manual recheck file contains blank human-scoring fields and must be completed by reviewers.\n",
        )

    return len(rows), len(manual_rows)


def _validate_run_versions(run_set):
    """Do not compare runs from different source snapshots or runtime settings."""
    common = []
    profiles = {}
    datasets = {}
    model_fields = {
        "model_id",
        "reasoning_effort",
        "include_reasoning",
        "reasoning_format",
        "parallel_tool_calls",
    }
    for item in run_set:
        manifest = item["manifest"]
        versions = manifest.get("versions")
        if not isinstance(versions, dict) or not versions.get("source_tree_sha256"):
            raise ValueError("Run manifest lacks source fingerprint")
        if manifest.get("stop_reason"):
            raise ValueError(f"Run is stopped; resume {item['run_id']} before export")
        settings = versions.get("experiment_settings")
        if (
            not isinstance(settings, dict)
            or not versions.get("config_sha256")
            or not versions.get("dataset_sha256")
        ):
            raise ValueError("Run manifest lacks configuration, dataset or runtime versions")
        profile = manifest["config"]
        dataset = manifest["dataset"]
        profile_version = (
            versions["config_sha256"],
            {key: settings.get(key) for key in model_fields},
        )
        if profiles.setdefault(profile, profile_version) != profile_version:
            raise ValueError("Profile changed between run sets")
        if datasets.setdefault(dataset, versions["dataset_sha256"]) != versions["dataset_sha256"]:
            raise ValueError("Dataset changed between profiles")
        shared = {
            key: value
            for key, value in versions.items()
            if key not in {"config_sha256", "dataset_sha256", "dataset", "experiment_settings"}
        }
        shared["experiment_settings"] = {
            key: value for key, value in settings.items() if key not in model_fields
        }
        common.append(shared)
        if any(row.get("versions") != versions for row in item["attempts"]):
            raise ValueError("Attempt version differs from its run manifest")
    if any(value != common[0] for value in common[1:]):
        raise ValueError("Run sets use different source snapshots or runtime settings")


def expected_attempt_keys(root: Path, profiles) -> set[tuple[str, str, str, str]]:
    """Final protocol: all supplied eval and own cases, two repeats per arm."""
    eval_ids = [
        json.loads(line)["case_id"]
        for line in (root / "data/cases_eval.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    own_ids = [
        item["id"]
        for item in json.loads(
            (root / "experiments/agent_scenarios.json").read_text(encoding="utf-8")
        )
    ]
    if not eval_ids or len(own_ids) < 12:
        raise ValueError("Missing eval scenarios or fewer than 12 own scenarios")
    if len(set(eval_ids + own_ids)) != len(eval_ids) + len(own_ids):
        raise ValueError("Duplicate scenario IDs in datasets")
    return {
        (dataset, profile, case_id, str(repeat))
        for dataset, ids in (("eval", eval_ids), ("own", own_ids))
        for profile in profiles
        for case_id in ids
        for repeat in (1, 2)
    }


def validate_attempt_keys(keys, expected) -> None:
    actual = set(keys)
    if len(actual) != len(keys):
        raise ValueError("Duplicate attempt combination")
    if actual != expected:
        raise ValueError(
            f"Attempt matrix incomplete/invalid: missing={sorted(expected - actual)[:3]} "
            f"extra={sorted(actual - expected)[:3]}"
        )


def _validate_matrix(run_ids, run_set, attempts):
    expected = expected_attempt_keys(ROOT, ("baseline", "candidate"))
    groups = {(dataset, profile) for dataset, profile, _, _ in expected}
    if len(run_ids) != len(groups) or len(set(run_ids)) != len(groups):
        raise ValueError("Blind review requires four distinct run IDs")
    seen_groups = set()
    for item in run_set:
        manifest = item["manifest"]
        group = (manifest.get("dataset"), manifest.get("config"))
        if group not in groups or group in seen_groups:
            raise ValueError(f"Unexpected run manifest for {item['run_id']}")
        seen_groups.add(group)
        local_expected = {key for key in expected if key[:2] == group}
        if len(item["attempts"]) != len(local_expected):
            raise ValueError(f"Run has incomplete/extra attempt rows: {item['run_id']}")
        validate_attempt_keys([_attempt_key(row) for row in item["attempts"]], local_expected)
        _require_terminal(item["attempts"])
    if seen_groups != groups:
        raise ValueError("Attempt matrix incomplete: missing run groups")
    validate_attempt_keys([_attempt_key(row) for row in attempts], expected)
    _require_terminal(attempts)


def _attempt_key(row):
    return (
        _dataset(row),
        str(row.get("config", "")),
        str(row.get("case_id", "")),
        str(row.get("repeat", "")),
    )


def _require_terminal(rows):
    for row in rows:
        if row.get("status") not in {"completed", "failed"}:
            raise ValueError(f"Attempt is not terminal: {_attempt_key(row)}")


def _logical_key(run: dict) -> str:
    return "|".join(_attempt_key(run))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    total, manual = export(args.run_id, args.output)
    print(json.dumps({"attempts": total, "manual_rechecks": manual, "output": str(args.output)}))


if __name__ == "__main__":
    main()
