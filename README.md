# EdgeBench

**How does weight quantisation change speed, latency, memory and task accuracy for a local LLM on a fanless Apple Silicon laptop?**

EdgeBench is a small, reproducible benchmark that answers that question with real measurements. It runs one model, **Qwen3-4B-Instruct-2507**, at three MLX quantisation levels (4-, 6- and 8-bit) entirely on-device with [Apple MLX](https://github.com/ml-explore/mlx) / [mlx-lm](https://github.com/ml-explore/mlx-lm). It records every measurement to JSONL/CSV and renders a self-contained interactive HTML report.

- Zero cost. There are no API keys, cloud services or paid dependencies, and everything runs locally.
- Scientific hygiene: pinned model revisions, token-exact identical prompts, warm-ups excluded, repeated runs, medians with IQR, failed and partial runs kept, no fabricated values.
- Isolation: each model runs in its own subprocess, so memory is released between variants.
- A shareable report. It is one HTML file with Plotly inlined, works offline, and needs no model weights to view.

![EdgeBench dashboard: real results for Qwen3-4B at 4/6/8-bit on an Apple M5 MacBook Air](docs/dashboard.png)

*Screenshot of the real dashboard for run `20261218-200334_standard`. To explore it interactively, download [`runs/20261218-200334_standard/report.html`](runs/20261218-200334_standard/report.html) and open it in any browser (fully offline). GitHub shows .html files as source, not as a page.*

<!-- RESULTS:START -->
## Results (Apple M5 MacBook Air, 16 GB, macOS 26.7.3, AC power)

Real measurements from `runs/20261218-200334_standard/` (MLX 0.33.0, mlx-lm 0.32.2). The interactive report is `runs/20261218-200334_standard/report.html`. Values are medians of 5 measured runs after 1 warm-up. Every request generates exactly 128 tokens.

| | 4-bit | 6-bit | 8-bit |
|---|---|---|---|
| Weights on disk | 2.28 GB | 3.29 GB | 4.29 GB |
| Generation throughput @ 256 / 1k / 2k ctx (tok/s) | **49.4** / 47.1 / 44.0 | 33.5 / 32.1 / 32.0 | 28.2 / 27.3 / 26.3 |
| Time to first token @ 256 / 1k / 2k ctx | 218 / 759 / 1546 ms | 235 / 804 / 1630 ms | 231 / 772 / 1582 ms |
| Prefill throughput @ 2k ctx | 1,325 tok/s | 1,257 tok/s | 1,295 tok/s |
| End-to-end latency @ 2k ctx | **4.45 s** | 5.61 s | 6.42 s |
| Peak MLX memory @ 2k ctx | **3.20 GB** | 4.13 GB | 5.13 GB |
| Load time (warm file cache) | 1.12 s | 0.97 s | 1.29 s |
| Task accuracy (36 custom tasks) | 31/36 (86.1%) | 33/36 (91.7%) | 33/36 (91.7%) |

### Measured (arithmetic on the recorded values only)

- 4-bit generation throughput is 1.75× the 8-bit value at a 256-token prompt (49.4 vs 28.2 tok/s) and 1.67× at 2,048 tokens (44.0 vs 26.3 tok/s).
- Time to first token differs by at most 7.8% between variants at each prompt length (largest gap: 218 vs 235 ms at 256 tokens).
- 4-bit peak MLX memory is 38% below 8-bit at a 2,048-token prompt (3.20 vs 5.13 GB). Peak minus resident-after-load is 0.94 GB (4-bit), 0.86 GB (6-bit) and 0.86 GB (8-bit) at 2,048 tokens.
- From 256 to 2,048 prompt tokens, generation throughput falls 10.9% (4-bit), 4.5% (6-bit) and 6.5% (8-bit).
- Run-to-run coefficient of variation is ≤ 2.1% for generation throughput and ≤ 1.3% for TTFT across all 9 model × context cells (5 measured runs each).
- Quality: 4-bit answered 31/36 correctly, 6-bit and 8-bit 33/36 each. All three scored 9/9 on arithmetic. Questions failed by 4-bit only: `logic-05` (cut off at the 384-token cap) and `instr-01` (two words instead of three). Failed by all three: `logic-08` (cut off at the cap for every variant), `json-04`, `instr-07`.
- Official `mlx_lm.benchmark -p 2048 -g 128 -n 5` on 4-bit, run separately: 1,333 prefill tok/s, 45.5 generation tok/s, 3.205 GB peak. EdgeBench at the same prompt length: 1,325 tok/s (−0.7%), 44.0 tok/s (−3.4%), 3.204 GB.

### Interpretation (explanations, not measurements)

- **Why quantisation speeds up decoding but not prefill.** Decoding produces one token at a time and must read every weight for each token, so it should be limited by memory bandwidth. That makes fewer bytes per weight translate into more tokens per second. Supporting this, decode rate × resident weight size comes out at a similar 110–120 GB/s for all three variants. Prefill processes many prompt tokens per weight read and is expected to be compute-bound, which fits the nearly identical TTFTs. This explanation is consistent with the data but was not directly tested, for example by profiling.
- **Memory.** The roughly 0.9 GB that peak memory adds on top of the weights is plausibly the KV cache plus activations, which would explain why it is similar across bit-widths.
- **Longer context.** The throughput drop at longer prompts is consistent with each new token also having to read a growing KV cache.
- **Accuracy.** The 4-bit variant answered 2 fewer questions correctly than the other two. No statistical test was performed, so these results neither establish nor rule out a real quality difference between quantisations. One of those two extra misses was a truncated answer, not a wrong one. A larger, standard evaluation would be needed to draw conclusions.
- **Cross-check gap.** About 0.8 points of the −3.4% generation gap come from a definitional difference: mlx-lm counts the first token in its generation rate and EdgeBench does not. The remainder is unexplained. Likely contributors are the different prompt content (random tokens vs text) and machine state, since the cross-check ran right after the 8-bit run.

### Known evaluation issues (results preserved as measured)

1. **Generation-limit truncation.** Quality answers are capped at 384 tokens. Reasoning was cut off before a final answer (`finish_reason = length`) on `logic-08` for all three variants and on `logic-05` for 4-bit. These count as failures. They reflect the cap and the model's verbosity as much as its reasoning, and the report lists them under the quality charts.
2. **Ambiguous gold answer.** `json-04` asks for the "product" and expects `"Aurora X2"`. All three variants answered `"Aurora X2 headphones"`, which is a defensible reading. It is graded as a failure for every variant, so it does not change the comparison.

Neither item was re-graded or re-run after seeing the results. Fixes (a higher cap, a clearer prompt) are candidates for a future suite version, which would need a fresh run.

<!-- RESULTS:END -->

## Quick start

Requires an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), and roughly 10 GB of free disk for the three models.

```bash
uv sync                                   # install (Python 3.12 venv, MLX, mlx-lm, Plotly)
uv run edgebench doctor                   # hardware, memory, caches, download budget
uv run edgebench run --profile smoke      # ~1 min after the 2.3 GB 4-bit download
uv run edgebench run --profile standard   # recommended comparison, ~15-25 min
uv run edgebench report                   # rebuild the report from saved results (no inference)
open runs/<run-id>/report.html
uv run pytest                             # test suite (no model needed)
```

Optional:

```bash
uv run edgebench run --profile extended --yes        # longer: 10 reps, 4k context, ~6 min sustained per model
uv run edgebench crosscheck --model 4bit             # official mlx_lm.benchmark for comparison
uv run edgebench report --run runs/A --run runs/B    # merge runs (e.g. standard + extended) into one report
uv run edgebench run --profile standard --models 4bit 8bit --reps 3 --shuffle
uv run edgebench runs                                # list saved runs
```

Press **Ctrl-C** at any time. The current model's worker stops cleanly, every measurement already taken stays on disk, and the run is marked `interrupted`. You can still build a report from it.

## Profiles

| Profile | Models | Contexts (tokens) | Output tokens | Warm-up / measured | Quality | Sustained |
|---|---|---|---|---|---|---|
| `smoke` | 4bit | 256 | 32 | 1 / 2 | 4 tasks (1 per category) | off |
| `standard` | 4bit, 6bit, 8bit | 256, 1024, 2048 | 128 | 1 / 5 | all 36 | off |
| `extended` (explicit `--yes`) | 4bit, 6bit, 8bit | 256 … 4096 | 256 | 2 / 10 | all 36 | 6 min per model |

## Models & licences

| Key | Repository | Revision | Quantisation | Size |
|---|---|---|---|---|
| 4bit | `mlx-community/Qwen3-4B-Instruct-2507-4bit` | `50d42775…` | 4-bit affine, group 64 | 2.28 GB |
| 6bit | `mlx-community/Qwen3-4B-Instruct-2507-6bit` | `783506c0…` | 6-bit affine, group 64 | 3.29 GB |
| 8bit | `mlx-community/Qwen3-4B-Instruct-2507-8bit` | `0e42af58…` | 8-bit affine, group 64 | 4.29 GB |
| bf16 (optional, never automatic) | `Qwen/Qwen3-4B-Instruct-2507` | `main` | none | ~8 GB |

All three are conversions of the same base model, [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). Revisions, sizes and `config.json` quantisation settings were verified against the Hugging Face API. The weights are **Apache-2.0** (Qwen) and are downloaded into your normal Hugging Face cache, never into this repo. EdgeBench's own code is MIT (see `LICENSE`).

**Download budget.** By default EdgeBench will download at most **10 GB** of new weights; already-cached models cost nothing. Primary models (4-bit, 8-bit) are planned first. The optional 6-bit variant is skipped, with the reason recorded, if it would exceed the budget (`--budget-gb` to change). The bf16 baseline (~8 GB) is never fetched unless you pass `--models bf16`. Even then, the memory guard refuses it on a 16 GB machine, because its estimated footprint exceeds 75% of unified memory.

## Architecture

```
src/edgebench/
  config.py     model registry (pinned revisions), profiles, validation, download-budget planner
  system.py     hardware/OS/power/thermal introspection (unprivileged), HF cache, resource guards
  workload.py   token-exact prompt construction (same token ids for every quantisation)
  worker.py     ONE model per subprocess: load -> perf sweep -> quality suite -> optional sustained
  runner.py     orchestration: preflight, budgeted download, subprocess per model, timeouts, Ctrl-C
  records.py    versioned record schema + crash-safe (fsync'd) JSONL writer/reader
  metrics.py    metric definitions + medians / IQR / CV
  evalsuite.py  36-task custom suite + deterministic graders (no LLM judge, no code execution)
  analysis.py   summaries + CSV/JSON export
  report.py     self-contained Plotly HTML dashboard
  cli.py        doctor | run | report | crosscheck | runs
  data/tasks.json   version-controlled task suite with gold + negative reference answers
```

Each run writes `runs/<timestamp>_<profile>/`:

| File | Contents |
|---|---|
| `manifest.json` | system info, package versions, profile, download plan, execution order, per-model status |
| `records.jsonl` | every load / perf (incl. warm-ups) / quality / sustained / error record, appended as it happens |
| `perf_summary.csv`, `summary.json` | medians, IQR, stdev per model × context |
| `quality_results.csv` | every question, model answer, verdict |
| `crosscheck.json` | optional `mlx_lm.benchmark` output |
| `report.html` | the dashboard |

## Metric definitions

| Metric | Definition |
|---|---|
| **Model load time** | Wall time of `mlx_lm.load()` plus materialising all weights, in a fresh subprocess. The OS file cache may already be warm. |
| **Time to first token (TTFT)** | `time.perf_counter()` from the call to `stream_generate` (prompt already tokenised) to the first generated token. Covers prefill plus the first sampling step. Excludes model loading and tokenisation. |
| **Prefill throughput** | actual prompt tokens ÷ TTFT. The same definition as mlx-lm's `prompt_tps` (verified in `mlx_lm/generate.py`, v0.32.2). |
| **Generation (decode) throughput** | (generated tokens − 1) ÷ (time of last token − time of first token). The first token belongs to TTFT. mlx-lm's own `generation_tps` counts the first token over the post-first-token window, so it reads slightly higher. Both are stored. |
| **End-to-end latency** | Generation call to last token, for the stated prompt length and output length. |
| **Peak MLX memory** | `mx.get_peak_memory()` after `mx.reset_peak_memory()` before each request: weights, KV cache and activations allocated by MLX. This is **not** total system memory, which is recorded separately (`sys_mem_*`, `swap_used_gb`, the kernel free percentage). |
| **Resident after load** | `mx.get_active_memory()` immediately after loading, roughly the weights in memory. |
| **Completion reason** | `length` or `stop` (EOS). Perf runs ignore EOS, so they always produce exactly N tokens (`reached_target` is recorded). Quality runs respect EOS. |
| **Accuracy** | Share of custom tasks passed by deterministic graders. |

All sizes are in GB = 10⁹ bytes, except unified memory, which is reported in GiB to match Apple's marketing number.

## Methodology

1. **Same workload everywhere.** Perf prompts are built at token level: chat template prefix + deterministic synthetic text trimmed to the exact budget + an instruction suffix. That gives exactly 256 / 1,024 / 2,048 prompt tokens. All variants share one tokenizer, and its hash is recorded per model. Each request generates a fixed number of tokens with EOS ignored (the same approach as `mlx_lm.benchmark`), so "longer context" never means "longer output".
2. **Warm-up separated.** One warm-up per (model, context) is recorded but excluded from statistics.
3. **Repeats and robust stats.** Five measured runs per cell. The report shows medians, and error bars are the interquartile range. CV is shown on hover.
4. **Deterministic quality.** Greedy (argmax) decoding with EOS respected. Seed 0 is recorded, though greedy decoding is deterministic anyway.
5. **Isolation and ordering.** One model loaded at a time, one subprocess per model, no concurrent inference. Order runs from low to high bits, with a 20 s cooldown between models. Both are recorded (`--shuffle` gives a seeded random order).
6. **Guards.** Before each model: available memory must be at least weights × 1.3 + 2 GB, and the footprint must be ≤ 75% of RAM. During runs, the worker stops if available memory falls below 1 GB or swap grows by more than 2 GB. A per-model timeout applies. Every skip, abort, timeout and error becomes a record and shows up in the report.
7. **Nothing invented.** Charts are built only from `records.jsonl`. Missing data renders as "Unavailable: <reason>". Test fixtures carry `simulated: true` and the report then shows a red **SIMULATED** banner.

### Quality suite

`src/edgebench/data/tasks.json` holds 36 hand-written tasks, nine each of arithmetic, logical reasoning, JSON extraction and instruction following. Every item has a programmatic grader (numeric match, choice match, JSON field match or rule checks such as word count and line structure), a gold reference answer that must pass and a wrong answer that must fail. The tests check this for all 36 items, and arithmetic answers are re-derived by a safe expression evaluator. **This is a small custom sanity suite, not a standard academic benchmark and not a measure of general capability.** With 36 items, one question is worth 2.8 points. No significance testing is performed, so small accuracy differences should not be read as evidence that one variant is better or that the variants are equivalent.

### Sustained inference (extended profile)

The extended profile repeats a 512-token-context / 128-token-output request for about 6 minutes per model and logs throughput and TTFT against elapsed time. It also logs whatever `pmset -g therm` reports, which is unprivileged; on many Macs it reports nothing. EdgeBench does **not** read temperatures and does **not** claim that a slowdown proves thermal throttling.

## Reproducing on another Mac

```bash
git clone <this repo> && cd edgebench
uv sync && uv run edgebench doctor
uv run edgebench run --profile standard
```

Plug in to AC power, close heavy apps, and let the machine idle for a minute first. Expect different absolute numbers on different chips, memory bandwidths and thermal designs. The relative comparison between quantisations is the point.

## Adding a model

Add a `ModelSpec` to `MODELS` in `src/edgebench/config.py`. Give it the repo, the **exact commit sha** (from `https://huggingface.co/api/models/<repo>`), the bits, the group size and the total size in GB. Then run it with `--models <key>`, or add it to a profile. Compare only models that share a base model and tokenizer, otherwise prompts are no longer token-identical.

## Limitations

- One machine, one session. Absolute numbers depend on chip, memory bandwidth, thermals, power source and background load.
- Fanless chassis: models run in a fixed order, so later models may start warmer. A cooldown reduces this but does not remove it. Use `--shuffle`, or the extended profile's sustained test, to probe it.
- Load time includes a possibly warm OS file cache. It is not a cold-disk measurement.
- The quality suite is small and custom (see above). Greedy decoding only.
- Batch size 1 only. No speculative decoding, KV-cache quantisation or prompt caching.

## Testing

`uv run pytest` runs without any model. It covers profile and config validation, the download-budget planner, metric maths, all 36 graders against gold and negative answers, the record schema and truncated-file recovery, token-exact prompts, report generation (self-contained, simulated banner, missing and failed data marked "unavailable"), and runner/worker behaviour on Ctrl-C, timeout, error and resource abort, using a fake subprocess.
