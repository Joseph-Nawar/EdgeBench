"""Load persisted runs and compute summaries (shared by CLI, CSV export and report)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from .config import MODELS
from .metrics import accuracy, summarize
from .records import read_records

PERF_METRICS = ["ttft_s", "prefill_tps", "decode_tps", "e2e_latency_s", "peak_mlx_memory_gb"]


def load_runs(run_dirs: list[Path]) -> dict:
    """Merge one or more run directories. The first manifest provides the environment."""
    manifests, records, warnings = [], [], []
    for d in run_dirs:
        d = Path(d)
        mpath = d / "manifest.json"
        if not mpath.exists():
            warnings.append(f"{d}: no manifest.json")
            continue
        manifests.append(json.loads(mpath.read_text()))
        recs, w = read_records(d / "records.jsonl")
        records += recs
        warnings += w
        cc = d / "crosscheck.json"
        if cc.exists():
            manifests[-1]["crosscheck"] = json.loads(cc.read_text())
    if not manifests:
        raise FileNotFoundError("no readable runs found")
    return {"manifests": manifests, "records": records, "warnings": warnings}


def model_order(data: dict) -> list[str]:
    seen = []
    for m in data["manifests"]:
        for k in m.get("profile", {}).get("models", []):
            if k not in seen:
                seen.append(k)
    for r in data["records"]:
        if r.get("model") and r["model"] not in seen:
            seen.append(r["model"])
    return sorted(seen, key=lambda k: MODELS[k].bits if k in MODELS else 99)


def summarize_runs(data: dict) -> dict:
    recs = data["records"]
    perf = defaultdict(lambda: defaultdict(list))
    statuses = defaultdict(lambda: defaultdict(int))
    for r in recs:
        statuses[r.get("model") or "-"][f"{r['kind']}:{r['status']}"] += 1
        if r["kind"] == "perf" and r["status"] == "ok" and r["phase"] == "measured":
            perf[(r["model"], r["context_target"])]["_prompt_tokens"].append(r["prompt_tokens"])
            perf[(r["model"], r["context_target"])]["_gen_tokens"].append(r["gen_tokens"])
            perf[(r["model"], r["context_target"])]["_short"].append(not r.get("reached_target", True))
            for m in PERF_METRICS:
                perf[(r["model"], r["context_target"])][m].append(r.get(m))

    perf_rows = []
    for (model, ctx), vals in sorted(perf.items(), key=lambda kv: (MODELS.get(kv[0][0]).bits if kv[0][0] in MODELS else 99, kv[0][1])):
        row = {"model": model, "context_target": ctx,
               "prompt_tokens": sorted(set(vals["_prompt_tokens"])),
               "gen_tokens_median": summarize(vals["_gen_tokens"])["median"],
               "runs_short_of_target": sum(vals["_short"]), "n": len(vals["ttft_s"])}
        for m in PERF_METRICS:
            row[m] = summarize(vals[m])
        perf_rows.append(row)

    loads = {r["model"]: r for r in recs if r["kind"] == "load" and r["status"] == "ok"}
    quality = defaultdict(lambda: defaultdict(list))
    truncated = defaultdict(list)
    for r in recs:
        if r["kind"] == "quality" and r["status"] == "ok":
            quality[r["model"]][r["category"]].append(bool(r["correct"]))
            if r["finish_reason"] == "length":
                truncated[r["model"]].append(r["task_id"])
    quality_rows = {}
    for model, cats in quality.items():
        allr = [x for v in cats.values() for x in v]
        quality_rows[model] = {"overall": accuracy(allr), "n": len(allr), "correct": sum(allr),
                               "truncated": truncated.get(model, []),
                               "by_category": {c: {"accuracy": accuracy(v), "n": len(v), "correct": sum(v)}
                                               for c, v in sorted(cats.items())}}
    sustained = defaultdict(list)
    for r in recs:
        if r["kind"] == "sustained" and r["status"] == "ok":
            sustained[r["model"]].append(r)

    models = model_order(data)
    per_model = {}
    for k in models:
        spec = MODELS.get(k)
        dec = [r["decode_tps"]["median"] for r in perf_rows if r["model"] == k and r["decode_tps"]["median"]]
        mem = [r["peak_mlx_memory_gb"]["max"] for r in perf_rows if r["model"] == k and r["peak_mlx_memory_gb"]["max"]]
        short_ctx = [r for r in perf_rows if r["model"] == k]
        per_model[k] = {
            "repo": spec.repo if spec else None, "revision": spec.revision if spec else None,
            "bits": spec.bits if spec else None, "group_size": spec.group_size if spec else None,
            "size_gb": next((m.get("model_files", {}).get(k, {}).get("size_gb") for m in data["manifests"]
                             if m.get("model_files", {}).get(k)), spec.size_gb if spec else None),
            "load_time_s": loads[k]["load_time_s"] if k in loads else None,
            "resident_memory_gb": loads[k]["active_memory_gb"] if k in loads else None,
            "decode_tps_shortest_ctx": short_ctx[0]["decode_tps"]["median"] if short_ctx else None,
            "ttft_shortest_ctx_s": short_ctx[0]["ttft_s"]["median"] if short_ctx else None,
            "decode_tps_best": max(dec) if dec else None,
            "peak_mlx_memory_max_gb": max(mem) if mem else None,
            "accuracy": quality_rows.get(k, {}).get("overall"),
            "status_counts": dict(statuses.get(k, {})),
        }
    return {"models": models, "per_model": per_model, "perf": perf_rows, "quality": quality_rows,
            "sustained": {k: sorted(v, key=lambda r: r["elapsed_s"]) for k, v in sustained.items()},
            "statuses": {k: dict(v) for k, v in statuses.items()}}


def write_exports(run_dir: Path, data: dict, summary: dict) -> None:
    run_dir = Path(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    with (run_dir / "perf_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "context_target", "prompt_tokens", "n", "runs_short_of_target"] +
                   [f"{m}_{s}" for m in PERF_METRICS for s in ("median", "p25", "p75", "stdev")])
        for r in summary["perf"]:
            w.writerow([r["model"], r["context_target"], "/".join(map(str, r["prompt_tokens"])), r["n"],
                        r["runs_short_of_target"]] +
                       [r[m][s] for m in PERF_METRICS for s in ("median", "p25", "p75", "stdev")])
    with (run_dir / "quality_results.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "task_id", "category", "correct", "finish_reason", "gen_tokens", "grade_detail", "response"])
        for r in data["records"]:
            if r["kind"] == "quality" and r["status"] == "ok":
                w.writerow([r["model"], r["task_id"], r["category"], r["correct"], r["finish_reason"],
                            r["gen_tokens"], r.get("grade_detail", ""), r["response"]])
