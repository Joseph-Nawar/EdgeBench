# LinkedIn demo: 45-second shot list

Every number below comes from `runs/20261218-200334_standard/`. Record at 1440×900 or larger in a dark browser, with the bookmarks bar and other clutter hidden. Open `runs/20261218-200334_standard/report.html`.

| # | Time | Shot | On-screen / voice-over |
|---|---|---|---|
| 1 | 0–4 s | Terminal: `uv run edgebench run --profile smoke`, with log lines streaming (TTFT, prefill, decode, quality PASS) | "I benchmarked LLM quantisation fully on-device on a fanless M5 MacBook Air. Zero cloud, zero cost." |
| 2 | 4–10 s | Report header + hardware strip + headline sentence | "Same model, Qwen3-4B, at 4-, 6- and 8-bit with MLX." |
| 3 | 10–17 s | Slow scroll over the three KPI cards (49.4 / 33.5 / 28.2 tok/s) | "4-bit generates 1.75× faster than 8-bit and uses 38% less peak memory." |
| 4 | 17–25 s | Hover the *Generation throughput* bars, then the *TTFT* lines | "But time-to-first-token barely changes. That fits the textbook picture: decoding is memory-bandwidth-bound, prefill is compute-bound." |
| 5 | 25–32 s | Memory charts, hovering the 3.20 / 5.13 GB bars | "At 2k context, peak memory sits about 0.9 GB above the weights for every variant, most likely the KV cache." |
| 6 | 32–39 s | Accuracy-vs-throughput bubble chart, then the per-question grid (hover a red cell to show the raw answer) | "Accuracy: 31 vs 33 of 36 custom tasks. That's a small suite with no significance test, so I don't draw quality conclusions from it. Every answer is graded by code, not by another LLM." |
| 7 | 39–45 s | Cross-check table (−0.7% vs the official `mlx_lm.benchmark`), then the methodology panel | "Validated against the official MLX benchmark. Open source, reproducible with three commands." |

Caption idea, adapt freely:

> How much does quantisation actually buy you on a laptop? I built EdgeBench, a reproducible local benchmark for Apple Silicon (MLX), and ran Qwen3-4B at 4/6/8-bit on a fanless M5 MacBook Air.
> • 4-bit: 49 tok/s vs 28 tok/s at 8-bit (1.75×), 38% less peak memory
> • Time-to-first-token is almost unchanged, consistent with decode being bandwidth-bound and prefill compute-bound
> • Accuracy on a 36-question custom suite: 31 vs 33. Small suite, no significance test, so no quality verdict
> Pinned model revisions, warm-ups excluded, medians + IQR, cross-checked against mlx_lm.benchmark within 1–3.5%.

Avoid claiming more than the data shows. No "4-bit is as smart as 8-bit" (the suite is small and custom) and no "thermal throttling" (not measured).
