"""Result record schema, validation and crash-safe JSONL persistence."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .config import SCHEMA_VERSION

KINDS = {"load", "perf", "quality", "sustained", "event"}
STATUSES = {"ok", "error", "skipped", "interrupted", "timeout", "resource_abort"}

REQUIRED = {
    "load": {"load_time_s", "active_memory_gb"},
    "perf": {"context_target", "prompt_tokens", "gen_tokens", "target_tokens", "ttft_s",
             "prefill_tps", "decode_tps", "e2e_latency_s", "peak_mlx_memory_gb",
             "finish_reason", "phase", "rep"},
    "quality": {"task_id", "category", "correct", "response", "gen_tokens", "finish_reason"},
    "sustained": {"elapsed_s", "iteration", "decode_tps", "ttft_s", "e2e_latency_s"},
    "event": {"message"},
}


class SchemaError(ValueError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_record(kind: str, run_id: str, model: str | None, status: str = "ok", **fields) -> dict:
    rec = {"schema_version": SCHEMA_VERSION, "kind": kind, "run_id": run_id, "model": model,
           "status": status, "timestamp": now_iso(), **fields}
    validate_record(rec)
    return rec


def validate_record(rec: dict) -> dict:
    for key in ("schema_version", "kind", "run_id", "status", "timestamp"):
        if key not in rec:
            raise SchemaError(f"record missing '{key}'")
    if rec["kind"] not in KINDS:
        raise SchemaError(f"unknown kind {rec['kind']!r}")
    if rec["status"] not in STATUSES:
        raise SchemaError(f"unknown status {rec['status']!r}")
    if rec["schema_version"] != SCHEMA_VERSION:
        raise SchemaError(f"unsupported schema_version {rec['schema_version']}")
    # Failed/skipped records only need a message; successful ones need full metrics.
    if rec["status"] == "ok":
        missing = REQUIRED[rec["kind"]] - rec.keys()
        if missing:
            raise SchemaError(f"{rec['kind']} record missing {sorted(missing)}")
    elif "message" not in rec:
        raise SchemaError("non-ok record needs a 'message'")
    return rec


class RecordWriter:
    """Append-only JSONL; each record is flushed and fsynced so partial runs survive crashes."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, rec: dict) -> None:
        validate_record(rec)
        with self.path.open("a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            os.fsync(f.fileno())


def read_records(path: Path) -> tuple[list[dict], list[str]]:
    """Read records, tolerating a truncated final line. Returns (records, warnings)."""
    recs, warnings = [], []
    p = Path(path)
    if not p.exists():
        return recs, [f"{p.name} not found"]
    for i, line in enumerate(p.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            recs.append(validate_record(json.loads(line)))
        except (json.JSONDecodeError, SchemaError) as e:
            warnings.append(f"{p.name}:{i}: skipped unreadable record ({e})")
    return recs, warnings
