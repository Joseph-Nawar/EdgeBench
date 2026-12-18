"""Benchmark worker: runs every experiment for ONE model in an isolated subprocess.

Invoked by the runner as `python -m edgebench.worker <job.json>`. Each measurement
is appended to records.jsonl immediately, so interruption keeps partial results.
Exit codes: 0 ok, 1 error, 3 resource abort, 130 interrupted.
"""

from __future__ import annotations

import hashlib
import json
import signal
import sys
import time
import traceback
from pathlib import Path

from .records import RecordWriter, make_record
from .system import memory_snapshot, thermal_state

MIN_AVAILABLE_GB = 1.0  # abort the model if system memory falls below this
MAX_SWAP_GROWTH_GB = 2.0  # or if swap grows by more than this during the job


class ResourceAbort(RuntimeError):
    pass


def _log(msg: str) -> None:
    print(f"    {msg}", flush=True)


def generate_once(model, tokenizer, prompt_ids: list[int], max_tokens: int, ignore_eos: bool) -> dict:
    """One generation with precise timing. Timer starts right before generation (not loading)."""
    import mlx.core as mx
    from mlx_lm import stream_generate

    from .metrics import decode_tps, prefill_tps

    saved_eos = set(tokenizer.eos_token_ids)
    if ignore_eos:  # same approach as mlx_lm.benchmark: force exactly max_tokens
        tokenizer.eos_token_ids = set()
    try:
        mx.clear_cache()
        mx.reset_peak_memory()
        pieces, t_first, last = [], None, None
        t0 = time.perf_counter()
        for resp in stream_generate(model, tokenizer, mx.array(prompt_ids), max_tokens=max_tokens):
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            pieces.append(resp.text)
            last, t_last = resp, now
        t_end = time.perf_counter()
    finally:
        tokenizer.eos_token_ids = saved_eos
    ttft = t_first - t0
    n = last.generation_tokens
    return {
        "prompt_tokens": last.prompt_tokens,
        "gen_tokens": n,
        "target_tokens": max_tokens,
        "reached_target": n >= max_tokens,
        "finish_reason": last.finish_reason,
        "ttft_s": ttft,
        "prefill_tps": prefill_tps(last.prompt_tokens, ttft),
        "decode_tps": decode_tps(n, t_first, t_last),
        "e2e_latency_s": t_end - t0,
        "peak_mlx_memory_gb": mx.get_peak_memory() / 1e9,
        "mlx_prompt_tps": last.prompt_tps,
        "mlx_generation_tps": last.generation_tps,
        "mlx_peak_memory_gb": last.peak_memory,
        "text": "".join(pieces),
    }


def _guard(baseline_swap: float) -> dict:
    mem = memory_snapshot()
    if mem["sys_mem_available_gb"] < MIN_AVAILABLE_GB:
        raise ResourceAbort(f"available memory {mem['sys_mem_available_gb']:.2f} GB < {MIN_AVAILABLE_GB} GB")
    if mem["swap_used_gb"] - baseline_swap > MAX_SWAP_GROWTH_GB:
        raise ResourceAbort(f"swap grew by {mem['swap_used_gb'] - baseline_swap:.2f} GB")
    return mem


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else None


def run_job(job: dict) -> int:
    import mlx.core as mx
    from mlx_lm import load

    from .evalsuite import build_prompt, grade, select_tasks
    from .workload import build_context_prompt, encode_chat

    run_id, key, prof = job["run_id"], job["model"], job["profile"]
    out = RecordWriter(Path(job["records_path"]))
    rec = lambda kind, status="ok", **kw: out.write(make_record(kind, run_id, key, status, **kw))  # noqa: E731
    swap0 = memory_snapshot()["swap_used_gb"]

    mx.random.seed(prof["seed"])
    mx.reset_peak_memory()
    _log(f"loading {job['repo']}@{job['revision'][:8]}")
    t0 = time.perf_counter()
    model, tokenizer = load(job["local_path"])
    mx.eval(model.parameters())
    load_time = time.perf_counter() - t0
    rec("load", load_time_s=load_time, active_memory_gb=mx.get_active_memory() / 1e9,
        load_peak_memory_gb=mx.get_peak_memory() / 1e9,
        tokenizer_sha256=_sha256(Path(job["local_path"]) / "tokenizer.json"), **memory_snapshot())
    _log(f"loaded in {load_time:.2f}s, resident {mx.get_active_memory() / 1e9:.2f} GB")

    # A. + B. Throughput / latency / memory across context lengths.
    for ctx in prof["context_lengths"]:
        ids = build_context_prompt(tokenizer, ctx)
        total = prof["warmup_runs"] + prof["measured_runs"]
        for i in range(total):
            mem = _guard(swap0)
            phase = "warmup" if i < prof["warmup_runs"] else "measured"
            r = generate_once(model, tokenizer, ids, prof["gen_tokens"], ignore_eos=True)
            r.pop("text")
            rec("perf", context_target=ctx, phase=phase, rep=i - prof["warmup_runs"] if phase == "measured" else i,
                ignore_eos=True, **r, **{f"pre_{k}": v for k, v in mem.items()})
            _log(f"ctx {ctx:>5} {phase:<8} #{i + 1}/{total}: prompt {r['prompt_tokens']} tok, "
                 f"TTFT {r['ttft_s'] * 1000:7.1f} ms, prefill {r['prefill_tps']:7.1f} tok/s, "
                 f"decode {r['decode_tps']:6.2f} tok/s, peak {r['peak_mlx_memory_gb']:.2f} GB")

    # C. Quality: greedy decoding (argmax), EOS respected.
    tasks = select_tasks(prof["quality_limit"])
    correct = 0
    for j, task in enumerate(tasks, 1):
        _guard(swap0)
        r = generate_once(model, tokenizer, encode_chat(tokenizer, build_prompt(task)),
                          prof["quality_max_tokens"], ignore_eos=False)
        g = grade(task, r["text"])
        correct += g["correct"]
        rec("quality", task_id=task["id"], category=task["category"], correct=g["correct"],
            extracted=g["extracted"], grade_detail=g["detail"], response=r["text"],
            gen_tokens=r["gen_tokens"], finish_reason=r["finish_reason"], ttft_s=r["ttft_s"],
            decode_tps=r["decode_tps"], e2e_latency_s=r["e2e_latency_s"],
            decoding="greedy", max_tokens=prof["quality_max_tokens"])
        _log(f"quality {j:>2}/{len(tasks)} {task['id']:<9} {'PASS' if g['correct'] else 'fail'}"
             f"  ({correct}/{j} correct)")

    # D. Optional sustained workload.
    if prof["sustained_seconds"] > 0:
        ids = build_context_prompt(tokenizer, prof["sustained_context"])
        start, it = time.perf_counter(), 0
        _log(f"sustained workload for {prof['sustained_seconds']} s (Ctrl-C to stop early; data is kept)")
        while time.perf_counter() - start < prof["sustained_seconds"]:
            mem = _guard(swap0)
            r = generate_once(model, tokenizer, ids, prof["sustained_gen_tokens"], ignore_eos=True)
            r.pop("text")
            elapsed = time.perf_counter() - start
            rec("sustained", elapsed_s=elapsed, iteration=it, thermal=thermal_state(), **r, **mem)
            if it % 5 == 0:
                _log(f"sustained t={elapsed:6.1f}s iter {it}: decode {r['decode_tps']:.2f} tok/s")
            it += 1
    return 0


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    job = json.loads(Path(argv[0]).read_text())
    out = RecordWriter(Path(job["records_path"]))
    # Treat SIGTERM like Ctrl-C so the runner can stop us gracefully.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        return run_job(job)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # finish writing even if Ctrl-C is pressed again
        out.write(make_record("event", job["run_id"], job["model"], "interrupted",
                              message="interrupted by user/runner; records written so far are kept"))
        return 130
    except ResourceAbort as e:
        out.write(make_record("event", job["run_id"], job["model"], "resource_abort", message=str(e)))
        _log(f"resource guard stopped this model: {e}")
        return 3
    except Exception as e:
        out.write(make_record("event", job["run_id"], job["model"], "error",
                              message=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()))
        _log(f"ERROR: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
