"""Non-blocking project/database lock for stateful evaluation processes."""

import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def experiment_lock(database_url: str):
    # A host process owns this lock throughout reset and execution. Different run
    # ids still share the same mutable database and must not reset each other.
    from urllib.parse import urlsplit

    parts = urlsplit(database_url)
    host = "loopback" if parts.hostname in {"localhost", "127.0.0.1", "::1"} else parts.hostname
    namespace = f"{host}:{parts.port}:{parts.path}"
    key = hashlib.sha256(namespace.encode()).hexdigest()
    path = Path(tempfile.gettempdir()) / ("hw3-experiment-" + key + ".lock")
    inherited = os.getenv("HW3_EXPERIMENT_LOCK_TOKEN")
    if inherited and path.exists():
        metadata = json.loads(path.read_text() or "{}")
        if metadata.get("token") == inherited:
            os.kill(metadata["pid"], 0)
            yield
            return
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another run owns this experimental database") from error
        token = uuid.uuid4().hex
        lock.seek(0)
        lock.truncate()
        lock.write(json.dumps({"pid": os.getpid(), "token": token}))
        lock.flush()
        prior = os.environ.get("HW3_EXPERIMENT_LOCK_TOKEN")
        os.environ["HW3_EXPERIMENT_LOCK_TOKEN"] = token
        try:
            yield
        finally:
            if prior is None:
                os.environ.pop("HW3_EXPERIMENT_LOCK_TOKEN", None)
            else:
                os.environ["HW3_EXPERIMENT_LOCK_TOKEN"] = prior
            fcntl.flock(lock, fcntl.LOCK_UN)


RUNS = Path(__file__).resolve().parents[1] / "results" / "runs"


def guard_reset(owner_run_id: str | None = None, *, runs: Path | None = None) -> bool:
    """Return whether owner has a resumable attempt; reject another run's unfinished state.

    Called under the experimental DB lock. Attempt files are authoritative; older
    runs without attempt files can fall back to their results.jsonl. A missing
    *future* attempt does not depend on the current database state.
    """
    root = RUNS if runs is None else runs
    resuming = False
    for directory in sorted(root.glob("*")):
        if not directory.is_dir():
            continue
        files = sorted((directory / "attempts").glob("*.json"))
        records = [json.loads(path.read_text(encoding="utf-8")) for path in files]
        results = directory / "results.jsonl"
        if not files and results.exists():
            records = [
                json.loads(line)
                for line in results.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        if any(row.get("status") not in {"completed", "failed"} for row in records):
            if not files:
                raise RuntimeError(
                    f"Legacy run {directory.name} lacks resumable attempt files; "
                    "archive it explicitly before resetting the test DB."
                )
            if directory.name != owner_run_id:
                raise RuntimeError(
                    f"Refusing test DB reset: unfinished eval attempt in {directory.name}. "
                    "Resume the same run ID or explicitly archive the abandoned run first."
                )
            resuming = True
    return resuming


def reset_experimental_state(owner_run_id: str = "") -> None:
    """Run the existing guarded reset; only eval may name its checkpoint owner."""
    result = subprocess.run(
        ["uv", "run", "python", "-m", "tools.reset_eval_state"],
        env=os.environ | {"HW3_RESET_OWNER_RUN_ID": owner_run_id},
        check=False,
        timeout=180,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            "isolated_state_reset_failed: " + (result.stderr or result.stdout)[-300:]
        )


if __name__ == "__main__":
    import sys

    port = os.getenv("HW3_TEST_DB_PORT", "15433")
    database = f"postgresql+psycopg://mlops:mlops@localhost:{port}/mlops_hw3_test"
    with experiment_lock(database):
        if sys.argv[1:2] == ["--guard-reset"]:
            if len(sys.argv) > 3:
                raise SystemExit("Usage: --guard-reset [owner_run_id]")
            owner = sys.argv[2] if len(sys.argv) == 3 else None
            print("resume" if guard_reset(owner) else "clear")
            raise SystemExit(0)
        environment = dict(os.environ, HW3_LAUNCH_LOCK_HELD="true")
        raise SystemExit(subprocess.call(["sh", *sys.argv[1:]], env=environment))
