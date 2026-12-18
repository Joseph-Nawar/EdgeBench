"""Orchestrates a profile: preflight, budgeted downloads, one isolated subprocess per model."""

from __future__ import annotations

import json
import random
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .analysis import load_runs, summarize_runs, write_exports
from .config import MODELS, Profile, plan_downloads
from .records import RecordWriter, make_record, now_iso
from .system import redact_home, cached_models, cached_snapshot, check_resources_for_model, model_dir_size_gb, system_info

EXIT_STATUS = {0: "ok", 1: "error", 3: "resource_abort", 130: "interrupted", -2: "interrupted"}


def _say(msg: str) -> None:
    print(msg, flush=True)


def _write_manifest(run_dir: Path, manifest: dict) -> None:
    tmp = run_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, default=str))
    tmp.replace(run_dir / "manifest.json")


def _download(key: str) -> Path:
    from huggingface_hub import snapshot_download
    spec = MODELS[key]
    return Path(snapshot_download(spec.repo, revision=spec.revision))


def _stop_child(proc: subprocess.Popen, grace: float = 20.0, settle: float = 0.0) -> None:
    """Graceful stop: let the child finish (it may already have received Ctrl-C), then SIGINT, then kill."""
    if settle:
        try:
            proc.wait(timeout=settle)
        except subprocess.TimeoutExpired:
            pass
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_profile(profile: Profile, out_root: Path, budget_gb: float, explicit_models: bool = False,
                shuffle: bool = False) -> Path:
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{profile.name}"
    run_dir = Path(out_root) / run_id
    (run_dir / "jobs").mkdir(parents=True, exist_ok=True)
    records = RecordWriter(run_dir / "records.jsonl")
    event = lambda model, status, msg, **kw: records.write(  # noqa: E731
        make_record("event", run_id, model, status, message=msg, **kw))

    _say(f"EdgeBench run {run_id}  ->  {run_dir}")
    sysinfo = system_info()
    _say(f"  {sysinfo['chip']} | {sysinfo['unified_memory_gb']:.0f} GB unified memory | macOS {sysinfo['macos']}"
         f" | power: {sysinfo['power_source']}")
    if not sysinfo["mlx"].get("metal"):
        raise SystemExit("MLX Metal acceleration is not available on this machine; aborting.")

    cached = cached_models(profile.models)
    plan = plan_downloads(profile.models, cached, budget_gb, explicit=explicit_models)
    order = list(plan.selected)
    if shuffle:
        random.Random(profile.seed).shuffle(order)
    manifest = {
        "run_id": run_id, "simulated": False, "started_at": now_iso(), "finished_at": None,
        "status": "running", "profile": profile.to_dict(), "system": sysinfo,
        "download_plan": {"budget_gb": budget_gb, "cached_before": sorted(cached),
                          "to_download": plan.to_download, "download_gb": round(plan.download_gb, 3),
                          "skipped": plan.skipped},
        "execution_order": order, "order_policy": "shuffled (seeded)" if shuffle else "profile order (low to high bits)",
        "model_status": {}, "model_files": {},
        "models": {k: {"repo": MODELS[k].repo, "revision": MODELS[k].revision, "bits": MODELS[k].bits,
                       "group_size": MODELS[k].group_size, "base_model": MODELS[k].base_model,
                       "license": MODELS[k].license} for k in profile.models},
    }
    _write_manifest(run_dir, manifest)
    for k, why in plan.skipped.items():
        _say(f"  skip {k}: {why}")
        event(k, "skipped", why)
        manifest["model_status"][k] = "skipped"
    _say(f"  plan: run {order}; download {plan.download_gb:.2f} GB (budget {budget_gb:.1f} GB)")

    proc = None
    try:
        for i, key in enumerate(order):
            spec = MODELS[key]
            _say(f"\n[{i + 1}/{len(order)}] {key}  ({spec.repo})")
            problems = check_resources_for_model(spec, need_download=key not in cached)
            if problems:
                for p in problems:
                    _say(f"  skip: {p}")
                event(key, "skipped", "; ".join(problems))
                manifest["model_status"][key] = "skipped"
                _write_manifest(run_dir, manifest)
                continue
            path = cached_snapshot(spec)
            if path is None:
                _say(f"  downloading {spec.size_gb:.2f} GB (pinned revision {spec.revision[:8]})")
                path = _download(key)
            manifest["model_files"][key] = {"local_path": redact_home(str(path)), "size_gb": round(model_dir_size_gb(path), 3)}
            job = {"run_id": run_id, "model": key, "repo": spec.repo, "revision": spec.revision,
                   "local_path": str(path), "records_path": str(run_dir / "records.jsonl"),
                   "profile": profile.to_dict()}
            job_path = run_dir / "jobs" / f"{key}.json"
            job_path.write_text(json.dumps(job, indent=2))
            manifest["model_status"][key] = "running"
            _write_manifest(run_dir, manifest)

            proc = subprocess.Popen([sys.executable, "-m", "edgebench.worker", str(job_path)])
            try:
                rc = proc.wait(timeout=profile.model_timeout_seconds)
            except subprocess.TimeoutExpired:
                _stop_child(proc)
                rc = None
                event(key, "timeout", f"model subprocess exceeded {profile.model_timeout_seconds}s; partial records kept")
            status = "timeout" if rc is None else EXIT_STATUS.get(rc, "error")
            manifest["model_status"][key] = status
            _write_manifest(run_dir, manifest)
            proc = None
            _say(f"  {key}: {status}")
            if status == "interrupted":
                raise KeyboardInterrupt
            if i < len(order) - 1 and profile.cooldown_seconds:
                _say(f"  cooling down {profile.cooldown_seconds}s before next model")
                time.sleep(profile.cooldown_seconds)
        manifest["status"] = "complete" if all(
            v == "ok" for v in manifest["model_status"].values() if v != "skipped") else "partial"
    except KeyboardInterrupt:
        _say("\nInterrupted: stopping worker and saving partial results...")
        if proc is not None:
            _stop_child(proc, settle=10.0)
        manifest["status"] = "interrupted"
        for k, v in manifest["model_status"].items():
            if v == "running":
                manifest["model_status"][k] = "interrupted"
    finally:
        manifest["finished_at"] = now_iso()
        _write_manifest(run_dir, manifest)
        try:
            data = load_runs([run_dir])
            write_exports(run_dir, data, summarize_runs(data))
        except Exception as e:  # never lose the run because an export failed
            _say(f"  (summary export failed: {e})")
    _say(f"\nRun {manifest['status']}. Results: {run_dir}")
    return run_dir
