"""Metric definitions and summary statistics (pure functions, unit-tested)."""

from __future__ import annotations

import math
import statistics


def decode_tps(gen_tokens: int, t_first: float, t_last: float) -> float | None:
    """Steady-state generation rate: tokens after the first, over the time after the first.

    The first token is produced by the prefill pass, so it is attributed to
    time-to-first-token, not to decoding. Returns None when undefined.
    """
    if gen_tokens < 2 or t_last <= t_first:
        return None
    return (gen_tokens - 1) / (t_last - t_first)


def prefill_tps(prompt_tokens: int, ttft_s: float) -> float | None:
    """Prompt tokens per second of time-to-first-token (same definition as mlx-lm prompt_tps)."""
    if prompt_tokens <= 0 or ttft_s <= 0:
        return None
    return prompt_tokens / ttft_s


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        raise ValueError("percentile of empty list")
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(values) -> dict:
    """Median, IQR, min/max, mean, stdev and coefficient of variation; ignores None."""
    xs = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not xs:
        return {"n": 0, "median": None, "p25": None, "p75": None, "iqr": None,
                "min": None, "max": None, "mean": None, "stdev": None, "cv": None}
    mean = statistics.fmean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    p25, p75 = percentile(xs, 25), percentile(xs, 75)
    return {"n": len(xs), "median": statistics.median(xs), "p25": p25, "p75": p75,
            "iqr": p75 - p25, "min": min(xs), "max": max(xs), "mean": mean,
            "stdev": sd, "cv": (sd / mean) if mean else None}


def accuracy(results: list[bool]) -> float | None:
    return (sum(1 for r in results if r) / len(results)) if results else None


def pct_change(new: float | None, ref: float | None) -> float | None:
    if new is None or ref in (None, 0):
        return None
    return (new - ref) / ref * 100.0
