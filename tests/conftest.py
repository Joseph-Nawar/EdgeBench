"""Shared fixtures. Everything built here is SIMULATED (manifest['simulated'] = True)."""

import json
import random

import pytest

from edgebench.config import MODELS, PROFILES
from edgebench.evalsuite import select_tasks
from edgebench.records import RecordWriter, make_record


def make_simulated_run(run_dir, models=("4bit", "8bit"), contexts=(256, 1024), failed_model=None,
                       with_quality=True, with_sustained=False, status="complete"):
    """Write a synthetic run with the real schema. Values are made up and flagged as simulated."""
    rng = random.Random(0)
    run_dir.mkdir(parents=True, exist_ok=True)
    prof = PROFILES["standard"].to_dict() | {"context_lengths": list(contexts), "models": list(models)}
    manifest = {
        "run_id": run_dir.name, "simulated": True, "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": "2026-01-01T00:10:00+00:00", "status": status, "profile": prof,
        "system": {"chip": "Simulated M-series", "unified_memory_gb": 16, "macos": "0.0", "power_source": "AC Power",
                   "perf_cores": 4, "efficiency_cores": 6, "mlx": {"default_device": "Device(gpu, 0)"},
                   "versions": {"mlx": "0", "mlx-lm": "0", "python": "3.12"}},
        "execution_order": list(models), "order_policy": "profile order", "model_status": {},
        "model_files": {}, "models": {k: {"repo": MODELS[k].repo, "revision": MODELS[k].revision, "bits": MODELS[k].bits,
                                          "group_size": 64, "base_model": MODELS[k].base_model, "license": "apache-2.0"}
                                      for k in models},
    }
    w = RecordWriter(run_dir / "records.jsonl")
    for m in models:
        if m == failed_model:
            w.write(make_record("event", run_dir.name, m, "error", message="RuntimeError: simulated failure"))
            manifest["model_status"][m] = "error"
            continue
        manifest["model_status"][m] = "ok"
        bits = MODELS[m].bits
        w.write(make_record("load", run_dir.name, m, load_time_s=1.0 + bits / 10, active_memory_gb=MODELS[m].size_gb))
        for ctx in contexts:
            for i in range(4):
                phase = "warmup" if i == 0 else "measured"
                dec = 80 / bits * (1 + rng.uniform(-0.03, 0.03))
                ttft = ctx / 900 * (bits / 4) ** 0.3
                w.write(make_record("perf", run_dir.name, m, context_target=ctx, prompt_tokens=ctx, gen_tokens=128,
                                    target_tokens=128, reached_target=True, ttft_s=ttft, prefill_tps=ctx / ttft,
                                    decode_tps=dec, e2e_latency_s=ttft + 127 / dec,
                                    peak_mlx_memory_gb=MODELS[m].size_gb + ctx / 4000, finish_reason="length",
                                    phase=phase, rep=i - 1 if phase == "measured" else i))
        if with_quality:
            for t in select_tasks():
                ok = rng.random() < 0.6 + bits / 40
                w.write(make_record("quality", run_dir.name, m, task_id=t["id"], category=t["category"], correct=ok,
                                    response=t["reference_response"] if ok else t["wrong_response"], gen_tokens=20,
                                    finish_reason="stop", extracted=None, grade_detail="simulated"))
        if with_sustained:
            for it in range(10):
                w.write(make_record("sustained", run_dir.name, m, elapsed_s=it * 30.0, iteration=it,
                                    decode_tps=80 / bits - it * 0.1, ttft_s=0.4, e2e_latency_s=4.0))
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    return run_dir


@pytest.fixture
def sim_run(tmp_path):
    return make_simulated_run(tmp_path / "20260101-000000_standard")


class FakeTokenizer:
    """Whitespace tokenizer with a Qwen-like chat template, for workload tests."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert tokenize is False
        s = "".join(f"<|im_start|> {m['role']} {m['content']} <|im_end|> " for m in messages)
        return s + ("<|im_start|> assistant " if add_generation_prompt else "")

    def encode(self, text, add_special_tokens=False):
        return [hash(w) % 50000 for w in text.split()]
