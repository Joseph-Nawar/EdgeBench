"""Runner/worker control flow: cancellation, timeouts, errors, resource skips (no real inference)."""

import json
import subprocess

import pytest

from edgebench import runner, worker
from edgebench.config import MODELS, resolve_profile
from edgebench.records import RecordWriter, make_record, read_records
from edgebench.system import check_resources_for_model


def _job(tmp_path):
    return {"run_id": "r", "model": "4bit", "repo": "x", "revision": "y" * 40, "local_path": str(tmp_path),
            "records_path": str(tmp_path / "records.jsonl"), "profile": {}}


@pytest.mark.parametrize("exc,code,status", [
    (KeyboardInterrupt(), 130, "interrupted"), (worker.ResourceAbort("low mem"), 3, "resource_abort"),
    (RuntimeError("kaboom"), 1, "error")])
def test_worker_failure_modes_persist_record(tmp_path, monkeypatch, exc, code, status):
    job = _job(tmp_path)
    jp = tmp_path / "job.json"
    jp.write_text(json.dumps(job))
    # A measurement already written before the failure must survive.
    RecordWriter(tmp_path / "records.jsonl").write(make_record("load", "r", "4bit", load_time_s=1, active_memory_gb=2))

    def boom(_job):
        raise exc
    monkeypatch.setattr(worker, "run_job", boom)
    assert worker.main([str(jp)]) == code
    recs, _ = read_records(tmp_path / "records.jsonl")
    assert recs[0]["kind"] == "load" and recs[-1]["status"] == status


def test_worker_guard_trips(monkeypatch):
    monkeypatch.setattr(worker, "memory_snapshot", lambda: {"sys_mem_available_gb": 0.2, "swap_used_gb": 0})
    with pytest.raises(worker.ResourceAbort):
        worker._guard(0)
    monkeypatch.setattr(worker, "memory_snapshot", lambda: {"sys_mem_available_gb": 8, "swap_used_gb": 5})
    with pytest.raises(worker.ResourceAbort):
        worker._guard(0)


def test_resource_check():
    mem = {"sys_mem_available_gb": 6.0, "sys_mem_total_gb": 16.0}
    assert check_resources_for_model(MODELS["4bit"], False, mem, 100) == []
    assert check_resources_for_model(MODELS["8bit"], False, mem, 100)  # 4.29*1.3+2 = 7.6 > 6
    assert check_resources_for_model(MODELS["4bit"], True, mem, 3.0)  # disk
    big = {"sys_mem_available_gb": 15.0, "sys_mem_total_gb": 16.0}
    assert any("75%" in p for p in check_resources_for_model(MODELS["bf16"], False, big, 100))


class FakeProc:
    def __init__(self, rc=0, hang=False, on_start=None):
        self.rc, self.hang, self.signals = rc, hang, []
        if on_start:
            on_start()

    def wait(self, timeout=None):
        if self.hang and not self.signals:
            raise subprocess.TimeoutExpired("worker", timeout)
        return self.rc

    def poll(self):
        return None if self.hang and not self.signals else self.rc

    def send_signal(self, s):
        self.signals.append(s)

    def kill(self):
        self.signals.append("kill")


@pytest.fixture
def fake_env(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "system_info", lambda: {"chip": "Sim", "unified_memory_gb": 16, "macos": "x",
                                                         "power_source": "AC", "mlx": {"metal": True}})
    monkeypatch.setattr(runner, "cached_models", lambda keys: set(keys))
    monkeypatch.setattr(runner, "cached_snapshot", lambda spec: tmp_path)
    monkeypatch.setattr(runner, "model_dir_size_gb", lambda p: 1.0)
    monkeypatch.setattr(runner, "check_resources_for_model", lambda spec, need_download: [])
    return tmp_path


def _profile(models=("4bit", "8bit")):
    return resolve_profile("smoke", models=list(models), cooldown_seconds=0)


def _manifest(run_dir):
    return json.loads((run_dir / "manifest.json").read_text())


def test_runner_interrupt_keeps_partial(fake_env, monkeypatch):
    calls = []

    def popen(cmd):
        calls.append(cmd)
        return FakeProc(rc=130)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    run_dir = runner.run_profile(_profile(), fake_env / "runs", 10)
    m = _manifest(run_dir)
    assert m["status"] == "interrupted" and m["model_status"]["4bit"] == "interrupted"
    assert len(calls) == 1  # 8bit never started after interruption
    assert (run_dir / "summary.json").exists()


def test_runner_timeout_records_event(fake_env, monkeypatch):
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd: FakeProc(hang=True))
    run_dir = runner.run_profile(_profile(("4bit",)), fake_env / "runs", 10)
    m = _manifest(run_dir)
    assert m["model_status"]["4bit"] == "timeout" and m["status"] == "partial"
    recs, _ = read_records(run_dir / "records.jsonl")
    assert any(r["status"] == "timeout" for r in recs)


def test_runner_error_then_continue(fake_env, monkeypatch):
    rcs = iter([1, 0])
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd: FakeProc(rc=next(rcs)))
    run_dir = runner.run_profile(_profile(), fake_env / "runs", 10)
    m = _manifest(run_dir)
    assert m["model_status"] == {"4bit": "error", "8bit": "ok"} and m["status"] == "partial"


def test_runner_skips_on_resources(fake_env, monkeypatch):
    monkeypatch.setattr(runner, "check_resources_for_model", lambda spec, need_download: ["too little memory"])
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd: pytest.fail("should not start a worker"))
    run_dir = runner.run_profile(_profile(), fake_env / "runs", 10)
    assert set(_manifest(run_dir)["model_status"].values()) == {"skipped"}
    recs, _ = read_records(run_dir / "records.jsonl")
    assert all(r["status"] == "skipped" for r in recs)


def test_runner_budget_skip_recorded(fake_env, monkeypatch):
    monkeypatch.setattr(runner, "cached_models", lambda keys: set())
    monkeypatch.setattr(runner.subprocess, "Popen", lambda cmd: FakeProc(rc=0))
    run_dir = runner.run_profile(resolve_profile("standard", cooldown_seconds=0), fake_env / "runs", 7.0)
    m = _manifest(run_dir)
    assert m["model_status"]["6bit"] == "skipped" and "6bit" in m["download_plan"]["skipped"]
    assert m["execution_order"] == ["4bit", "8bit"]
