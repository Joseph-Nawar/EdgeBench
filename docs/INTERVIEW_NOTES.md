# EdgeBench: engineering notes for interviews

## 30-second pitch
I built a reproducible benchmark that measures what weight quantisation does to a local LLM on a fanless MacBook Air: throughput, latency, memory and task accuracy. It runs Qwen3-4B at 4-, 6- and 8-bit with Apple MLX, isolates each model in its own process, persists every measurement, and produces a self-contained interactive report. Result: 4-bit decodes 1.75× faster with 38% less memory, TTFT barely changes, and 4-bit answered 2 fewer of 36 questions correctly, which I don't treat as conclusive either way. I validated the numbers against the official mlx-lm benchmark.

## Concepts you should be able to explain

**Prefill vs decode.** Prefill runs the whole prompt through the model in large matrix-matrix multiplies, so it is *compute-bound*. Decode generates one token at a time and does matrix-vector work that reads every weight once per token, so it is *memory-bandwidth-bound*. That is why quantisation (fewer bytes per weight) raised decode speed 1.75× but left TTFT within ~8% across variants. Back-of-envelope check: tok/s × weight bytes ≈ 49.4 × 2.27 GB ≈ 112 GB/s, and 8-bit gives about 120 GB/s. All variants land near the same effective bandwidth, which is the signature of a bandwidth-bound workload.

**Why 4-bit prefill isn't faster.** The weights have to be dequantised inside the matmul kernels, and prefill is limited by arithmetic rather than bytes, so reading fewer bytes doesn't help much.

**MLX affine quantisation.** Weights are split into groups of 64. Each group stores low-bit integers plus a per-group scale and bias (fp16). The effective bits per weight are therefore a bit above nominal: 4-bit is about 4.5 bits per weight.

**KV cache.** Every generated token appends keys and values for each layer, so memory grows linearly with context (about 0.5 GB from 256 to 2,048 tokens here), and each decode step reads more data (4-bit decode drops 11% at 2k context).

**Unified memory.** CPU and GPU share one pool. `mx.get_peak_memory()` measures MLX allocations only, which is not the same as system memory pressure, so I record both separately.

## Measurement decisions (and why)
- **Token-exact prompts**, built at token level, are identical across variants, and I hash the tokenizer to prove it. Measuring "the same text" isn't enough if token counts drift.
- **Fixed output length with EOS ignored** (as `mlx_lm.benchmark` does). Otherwise a model that stops early looks faster per request, and context length gets confused with output length.
- **TTFT timed by me** with `perf_counter` around `stream_generate`, starting after tokenisation and model load. I read mlx-lm's source to confirm that its `prompt_tps` is prompt tokens ÷ time to first token, and that its `generation_tps` counts the first token over the post-first-token window. My decode rate excludes the first token. Both values are stored.
- **Warm-ups excluded.** The first call compiles Metal kernels: the smoke run's warm-up TTFT was 1.4 s vs 0.21 s afterwards.
- **Medians + IQR, 5 repeats.** The CV was ≤ 2.1%, so the differences between quantisations are far larger than the noise.
- **One subprocess per model.** Memory is fully released between variants and a crash can't contaminate the next one. Records are fsync'd line by line, so Ctrl-C or a crash keeps everything measured so far. I tested this with a real SIGINT mid-run.
- **Graders, not an LLM judge.** The graders are deterministic: numeric, choice, JSON field and rule checks. Each task has a gold answer that must pass and a wrong answer that must fail, and the arithmetic answers are re-derived by a safe evaluator in the tests.
- **Honest failures.** One question was truncated at the token cap, and another (`json-04`) has an ambiguous gold answer. Both are reported, not tuned away after seeing results.

## Likely questions
- *Is 4-bit "as good" as 8-bit?* On this 36-item suite it's 31 vs 33. I ran no significance test, so I can't claim either a real difference or equivalence. I'd need a much larger standard benchmark (for example MMLU-Pro via `mlx_lm.evaluate`) or perplexity measurements to claim more.
- *What would you add next?* A perplexity comparison on a held-out corpus, KV-cache quantisation (`kv_bits`), batch sizes above 1, randomised interleaved model order to remove ordering effects, and the bf16 baseline on a 24 GB+ machine.
- *Did the laptop throttle?* I can't say. Temperatures aren't readable without privileges, so the sustained test reports observed throughput over time without attributing causes.
- *How do you know your numbers are right?* Cross-check against the official tool: prefill −0.7%, generation −3.4% (mostly a definitional difference), peak memory identical.

## Cost
$0. Open-source tools, free Hugging Face downloads (9.85 GB), local compute only. No API keys or paid services.
