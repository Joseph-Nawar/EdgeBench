import json

import pytest

from edgebench.records import RecordWriter, SchemaError, make_record, read_records, validate_record


def test_make_valid_perf_record():
    r = make_record("perf", "run", "4bit", context_target=256, prompt_tokens=256, gen_tokens=128, target_tokens=128,
                    ttft_s=0.1, prefill_tps=2560, decode_tps=40, e2e_latency_s=3.3, peak_mlx_memory_gb=2.5,
                    finish_reason="length", phase="measured", rep=0)
    assert r["schema_version"] == 1 and r["status"] == "ok"


def test_ok_record_requires_metrics():
    with pytest.raises(SchemaError):
        make_record("perf", "run", "4bit", ttft_s=0.1)


def test_failed_record_requires_message_only():
    r = make_record("event", "run", "8bit", "error", message="boom")
    assert r["status"] == "error"
    with pytest.raises(SchemaError):
        make_record("perf", "run", "8bit", "error")


@pytest.mark.parametrize("bad", [{"kind": "nope"}, {"status": "great"}, {"schema_version": 99}])
def test_rejects_bad_fields(bad):
    r = make_record("event", "run", None, "skipped", message="x") | bad
    with pytest.raises(SchemaError):
        validate_record(r)


def test_writer_reader_roundtrip_and_truncated_tail(tmp_path):
    p = tmp_path / "records.jsonl"
    w = RecordWriter(p)
    for i in range(3):
        w.write(make_record("event", "run", None, "skipped", message=f"m{i}"))
    with p.open("a") as f:
        f.write('{"schema_version": 1, "kind": "perf", "run_')  # simulated crash mid-write
    recs, warns = read_records(p)
    assert [r["message"] for r in recs] == ["m0", "m1", "m2"]
    assert len(warns) == 1


def test_missing_file_is_warning(tmp_path):
    recs, warns = read_records(tmp_path / "none.jsonl")
    assert recs == [] and warns


def test_redact_home_removes_username():
    from pathlib import Path
    from edgebench.system import redact_home
    p = str(Path.home() / ".cache" / "x")
    assert redact_home(p) == "~/.cache/x" and str(Path.home()) not in redact_home(p)
