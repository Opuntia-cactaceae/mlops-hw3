"""Shared generation/terminal fixtures for CLI, evaluation and load clients."""

import json

START = ("start", {"request_id": "r"})
DELTA = ("delta", {"generation_id": "g", "text": "answer"})
COMMIT = ("commit", {"generation_id": "g"})
DONE = ("done", {"request_id": "r", "status": "completed", "committed": True})
CASES = [
    ("completed", [START, DELTA, COMMIT, DONE], True),
    ("commit_without_done", [START, DELTA, COMMIT], False),
    (
        "discard_wrong_commit",
        [
            START,
            DELTA,
            ("discard", {"generation_id": "g"}),
            ("commit", {"generation_id": "other"}),
            DONE,
        ],
        False,
    ),
    ("empty_commit", [START, COMMIT, DONE], False),
    ("duplicate_done", [START, DELTA, COMMIT, DONE, DONE], False),
    ("late_error", [START, DELTA, COMMIT, ("error", {"code": "late_failure"}), DONE], False),
    (
        "wrong_request",
        [START, DELTA, COMMIT, ("done", {"request_id": "other", "status": "completed"})],
        False,
    ),
    ("done_before_commit", [START, DELTA, DONE], False),
    ("delta_after_commit", [START, DELTA, COMMIT, DELTA, DONE], False),
    (
        "done_denies_commit",
        [
            START,
            DELTA,
            COMMIT,
            ("done", {"request_id": "r", "status": "completed", "committed": False}),
        ],
        False,
    ),
    (
        "discard_then_new_generation",
        [
            START,
            DELTA,
            ("discard", {"generation_id": "g"}),
            ("delta", {"generation_id": "new", "text": "replacement"}),
            ("commit", {"generation_id": "new"}),
            DONE,
        ],
        True,
    ),
    (
        "limit",
        [
            START,
            DELTA,
            COMMIT,
            ("done", {"request_id": "r", "status": "limit_reached", "committed": True}),
        ],
        False,
    ),
]


def serialize(events):
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)
