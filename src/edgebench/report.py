"""Self-contained interactive HTML report (Plotly inlined, no CDN, no network at view time)."""

from __future__ import annotations

import html
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from .analysis import load_runs, summarize_runs
from .metrics import pct_change

BG, PANEL, GRID, TEXT, MUTED = "#0b0d10", "#111419", "#1d222a", "#e7e9ec", "#8b94a1"
MODEL_COLORS = {"4bit": "#2dd4bf", "6bit": "#60a5fa", "8bit": "#f5a524", "bf16": "#c4c9d1"}
FALLBACK = ["#2dd4bf", "#60a5fa", "#f5a524", "#c4c9d1", "#94a3b8"]
CAT_LABEL = {"arithmetic": "Arithmetic", "logic": "Logic", "json_extraction": "JSON extraction",
             "instruction_following": "Instruction following"}

esc = lambda s: html.escape(str(s))  # noqa: E731


def color(model: str, i: int = 0) -> str:
    return MODEL_COLORS.get(model, FALLBACK[i % len(FALLBACK)])


def fmt(v, digits=1, unit="", none="n/a"):
    if v is None:
        return none
    if round(v, digits) == 0:
        v = 0.0  # avoid "-0.0"
    return f"{v:,.{digits}f}{unit}"


def _layout(fig: go.Figure, title: str, xt: str = "", yt: str = "", height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.01, y=0.97, font=dict(size=14, color=TEXT)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
        font=dict(family="-apple-system, 'SF Pro Text', Inter, 'Helvetica Neue', sans-serif", color=MUTED, size=12),
        margin=dict(l=56, r=18, t=48, b=48), hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(color=TEXT),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=GRID, font=dict(color=TEXT, family="ui-monospace, 'SF Mono', Menlo")),
        bargap=0.25, bargroupgap=0.08,
    )
    axis = dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickcolor=GRID, title_font=dict(size=12))
    fig.update_xaxes(title_text=xt, **axis)
    fig.update_yaxes(title_text=yt, **axis)
    return fig


def _div(fig: go.Figure, div_id: str) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id=div_id,
                       config={"displayModeBar": False, "responsive": True})


def _empty(title: str, reason: str) -> str:
    return (f'<div class="empty"><div class="empty-title">{esc(title)}</div>'
            f'<div class="empty-msg">Unavailable: {esc(reason)}</div></div>')


def _err(stat: dict) -> dict:
    if stat["median"] is None or stat["p25"] is None:
        return {}
    return {"array": [stat["p75"] - stat["median"]], "arrayminus": [stat["median"] - stat["p25"]]}


# ------------------------------------------------------------------ charts

def chart_metric_by_context(summary, metric, title, ytitle, scale=1.0, kind="bar", div_id="c"):
    rows = summary["perf"]
    if not rows:
        return _empty(title, "no successful measured performance runs")
    fig = go.Figure()
    for i, m in enumerate(summary["models"]):
        mr = [r for r in rows if r["model"] == m and r[metric]["median"] is not None]
        if not mr:
            continue
        x = [f"{r['context_target']:,}" for r in mr]
        y = [r[metric]["median"] * scale for r in mr]
        ep = [(r[metric]["p75"] - r[metric]["median"]) * scale for r in mr]
        em = [(r[metric]["median"] - r[metric]["p25"]) * scale for r in mr]
        custom = [[r["n"], "/".join(map(str, r["prompt_tokens"])), r[metric]["cv"] or 0] for r in mr]
        hover = (f"<b>{m}</b> · ctx %{{x}}<br>median %{{y:,.2f}} {ytitle.split('(')[-1].rstrip(')')}"
                 "<br>actual prompt tokens %{customdata[1]}<br>n=%{customdata[0]}, CV %{customdata[2]:.1%}<extra></extra>")
        kw = dict(name=m, x=x, y=y, customdata=custom, hovertemplate=hover,
                  error_y=dict(type="data", array=ep, arrayminus=em, color=MUTED, thickness=1.2, width=4))
        if kind == "bar":
            fig.add_bar(marker=dict(color=color(m, i), line=dict(width=0)), **kw)
        else:
            fig.add_scatter(mode="lines+markers", line=dict(color=color(m, i), width=2.5),
                            marker=dict(size=8, color=color(m, i)), **kw)
    _layout(fig, title, "Prompt length (target tokens)", ytitle)
    fig.update_xaxes(type="category")
    return _div(fig, div_id)


def chart_memory(summary):
    pm = summary["per_model"]
    models = [m for m in summary["models"] if pm[m]["size_gb"] or pm[m]["resident_memory_gb"]]
    if not models:
        return _empty("Memory footprint", "no model files or load records")
    series = [("Weights on disk", "size_gb", "#3b4350"), ("Resident after load (MLX active)", "resident_memory_gb", "#5b6676"),
              ("Peak MLX memory (largest context)", "peak_mlx_memory_max_gb", None)]
    fig = go.Figure()
    for name, key, col in series:
        fig.add_bar(name=name, x=models, y=[pm[m][key] for m in models],
                    marker=dict(color=[col or color(m, i) for i, m in enumerate(models)]),
                    text=[fmt(pm[m][key], 2, "", "") if col is None else "" for m in models], textposition="outside",
                    textfont=dict(color=TEXT, size=11), hovertemplate=f"%{{x}} · {name}: %{{y:.2f}} GB<extra></extra>")
    _layout(fig, "Memory footprint", "", "GB (10⁹ bytes)")
    fig.update_layout(barmode="group", legend=dict(y=-0.32, yanchor="top", x=0, xanchor="left"), margin=dict(b=80))
    return _div(fig, "c_mem")


def chart_quality(summary):
    q = summary["quality"]
    if not q:
        return _empty("Task accuracy by category", "no quality results recorded")
    fig = go.Figure()
    cats = sorted({c for v in q.values() for c in v["by_category"]})
    for i, m in enumerate([m for m in summary["models"] if m in q]):
        bc = q[m]["by_category"]
        fig.add_bar(name=m, x=[CAT_LABEL.get(c, c) for c in cats],
                    y=[(bc[c]["accuracy"] * 100) if c in bc else None for c in cats],
                    customdata=[[bc[c]["correct"], bc[c]["n"]] if c in bc else [0, 0] for c in cats],
                    marker=dict(color=color(m, i)),
                    hovertemplate=f"<b>{m}</b> · %{{x}}<br>%{{y:.0f}}%% (%{{customdata[0]}}/%{{customdata[1]}})<extra></extra>")
    _layout(fig, "Task accuracy by category (greedy decoding)", "", "Accuracy (%)")
    fig.update_yaxes(range=[0, 108])
    return _div(fig, "c_quality")


def chart_tradeoff(summary):
    pm = summary["per_model"]
    pts = [m for m in summary["models"] if pm[m]["accuracy"] is not None and pm[m]["decode_tps_shortest_ctx"]]
    if not pts:
        return _empty("Accuracy vs throughput", "needs both quality and performance results for a model")
    fig = go.Figure()
    for i, m in enumerate(pts):
        size = pm[m]["size_gb"] or 2
        fig.add_scatter(
            x=[pm[m]["decode_tps_shortest_ctx"]], y=[pm[m]["accuracy"] * 100], name=m, mode="markers+text",
            text=[m], textposition="top center", textfont=dict(color=TEXT, size=13),
            marker=dict(size=14 + size * 9, color=color(m, i), opacity=0.85, line=dict(color=BG, width=2)),
            hovertemplate=(f"<b>{m}</b><br>decode %{{x:.1f}} tok/s<br>accuracy %{{y:.1f}}%"
                           f"<br>weights {size:.2f} GB<extra></extra>"))
    _layout(fig, "Accuracy vs generation throughput (bubble = weights size)",
            "Generation throughput, shortest context (tok/s)", "Task accuracy (%)")
    xs = [pm[m]["decode_tps_shortest_ctx"] for m in pts]
    ys = [pm[m]["accuracy"] * 100 for m in pts]
    fig.update_xaxes(range=[min(xs) * 0.8, max(xs) * 1.18])
    fig.update_yaxes(range=[max(0, min(ys) - 15), min(108, max(ys) + 12)])
    fig.update_layout(showlegend=False)
    return _div(fig, "c_tradeoff")


def chart_distribution(data, summary):
    recs = [r for r in data["records"] if r["kind"] == "perf" and r["status"] == "ok"]
    if not recs:
        return _empty("Run-to-run variability", "no performance runs")
    fig = go.Figure()
    for i, m in enumerate(summary["models"]):
        for phase, sym, op in (("measured", "circle", 0.9), ("warmup", "x", 0.45)):
            rr = [r for r in recs if r["model"] == m and r["phase"] == phase and r["decode_tps"]]
            if not rr:
                continue
            fig.add_scatter(x=[f"{r['context_target']:,}" for r in rr], y=[r["decode_tps"] for r in rr],
                            mode="markers", name=f"{m} {phase}", legendgroup=m, showlegend=phase == "measured",
                            marker=dict(color=color(m, i), symbol=sym, size=8, opacity=op),
                            offsetgroup=m, hovertemplate=f"{m} {phase} · ctx %{{x}}: %{{y:.2f}} tok/s<extra></extra>")
    _layout(fig, "Every run: generation throughput (× = warm-up, excluded)", "Prompt length (target tokens)", "tok/s")
    fig.update_layout(scattermode="group")
    fig.update_xaxes(type="category")
    return _div(fig, "c_dist")


def chart_sustained(summary):
    s = summary["sustained"]
    if not s:
        return _empty("Sustained inference", "not collected in this run (run `edgebench run --profile extended`)")
    fig = go.Figure()
    for i, m in enumerate([m for m in summary["models"] if m in s]):
        rr = s[m]
        fig.add_scatter(x=[r["elapsed_s"] / 60 for r in rr], y=[r["decode_tps"] for r in rr], name=f"{m} decode",
                        mode="lines+markers", line=dict(color=color(m, i), width=2), marker=dict(size=4),
                        hovertemplate=f"{m} · t=%{{x:.1f}} min<br>%{{y:.2f}} tok/s<extra></extra>")
        fig.add_scatter(x=[r["elapsed_s"] / 60 for r in rr], y=[r["ttft_s"] * 1000 for r in rr], name=f"{m} TTFT",
                        yaxis="y2", mode="lines", line=dict(color=color(m, i), width=1, dash="dot"),
                        hovertemplate=f"{m} · t=%{{x:.1f}} min<br>TTFT %{{y:.0f}} ms<extra></extra>")
    _layout(fig, "Sustained inference: throughput and TTFT over time", "Elapsed (minutes)", "Generation (tok/s)", 380)
    fig.update_layout(yaxis2=dict(title="TTFT (ms, dotted)", overlaying="y", side="right", gridcolor="rgba(0,0,0,0)",
                                  color=MUTED), legend=dict(y=-0.25, yanchor="top", x=0, xanchor="left"),
                      margin=dict(b=90, r=60))
    return _div(fig, "c_sustained")


# ------------------------------------------------------------------ html pieces

def _kpis(summary) -> str:
    pm, q = summary["per_model"], summary["quality"]
    cards = []
    for i, m in enumerate(summary["models"]):
        p = pm[m]
        c = color(m, i)
        status = p["status_counts"]
        bad = sum(v for k, v in status.items() if not k.endswith(":ok"))
        cards.append(f"""
        <div class="kpi" style="--accent:{c}">
          <div class="kpi-head"><span class="dot"></span><span class="kpi-model">{esc(m)}</span>
            <span class="kpi-sub">{esc(p['bits'])}-bit · g{esc(p['group_size'] or '-')}</span>
            {'<span class="pill warn">' + str(bad) + ' issues</span>' if bad else ''}</div>
          <div class="kpi-big">{fmt(p['decode_tps_shortest_ctx'], 1)}<span class="unit">tok/s</span></div>
          <div class="kpi-cap">generation throughput · shortest context · median</div>
          <div class="kpi-grid">
            <div><b>{fmt(p['ttft_shortest_ctx_s'] and p['ttft_shortest_ctx_s'] * 1000, 0)}</b><span>ms TTFT</span></div>
            <div><b>{fmt(p['peak_mlx_memory_max_gb'], 2)}</b><span>GB peak MLX</span></div>
            <div><b>{fmt(p['accuracy'] and p['accuracy'] * 100, 1, '%')}</b><span>accuracy{(' (' + str(q[m]['correct']) + '/' + str(q[m]['n']) + ')') if m in q else ''}</span></div>
            <div><b>{fmt(p['size_gb'], 2)}</b><span>GB weights</span></div>
            <div><b>{fmt(p['load_time_s'], 2)}</b><span>s load</span></div>
            <div><b>{fmt(p['resident_memory_gb'], 2)}</b><span>GB resident</span></div>
          </div>
        </div>""")
    return "\n".join(cards) or _empty("Models", "no model results")


def _headline(summary) -> str:
    pm = summary["per_model"]
    lo, hi = ("4bit", "8bit") if {"4bit", "8bit"} <= set(pm) else (None, None)
    if not lo or not pm[lo]["decode_tps_shortest_ctx"] or not pm[hi]["decode_tps_shortest_ctx"]:
        return ""
    speed = pm[lo]["decode_tps_shortest_ctx"] / pm[hi]["decode_tps_shortest_ctx"]
    mem = pct_change(pm[lo]["peak_mlx_memory_max_gb"], pm[hi]["peak_mlx_memory_max_gb"])
    acc = ""
    if pm[lo]["accuracy"] is not None and pm[hi]["accuracy"] is not None:
        d = (pm[lo]["accuracy"] - pm[hi]["accuracy"]) * 100
        q = summary["quality"]
        dq = abs(q[lo]["correct"] - q[hi]["correct"]) if lo in q and hi in q else None
        nq = f" ({dq} of {q[lo]['n']} questions)" if dq is not None else ""
        word = "gain" if d > 0 else "drop" if d < 0 else "difference"
        acc = f", with a {abs(d):.1f}-point accuracy {word}{nq} on the small task suite"
    mem_s = f" and needs {abs(mem):.0f}% less peak MLX memory" if mem is not None else ""
    return (f"<p class='headline'>On this machine, <b style='color:{color(lo)}'>4-bit</b> generates "
            f"<b>{speed:.2f}×</b> faster than <b style='color:{color(hi)}'>8-bit</b>{mem_s}{esc(acc)}.</p>")


def _env(manifest) -> str:
    s, v = manifest["system"], manifest["system"].get("versions", {})
    items = [("Chip", s.get("chip")), ("Unified memory", fmt(s.get("unified_memory_gb"), 0, " GB")),
             ("Cores", f"{s.get('perf_cores') or '?'}P + {s.get('efficiency_cores') or '?'}E"),
             ("macOS", s.get("macos")), ("Power", s.get("power_source")),
             ("MLX", v.get("mlx")), ("mlx-lm", v.get("mlx-lm")), ("Python", v.get("python")),
             ("Device", s.get("mlx", {}).get("default_device"))]
    return "".join(f'<div class="env-item"><span>{esc(k)}</span><b>{esc(val)}</b></div>' for k, val in items)


def _quality_matrix(data, summary) -> str:
    """Compact heatmap grid: one row per model, one cell per task, grouped by category."""
    recs = [r for r in data["records"] if r["kind"] == "quality" and r["status"] == "ok"]
    if not recs:
        return _empty("Per-question results", "no quality results")
    models = [m for m in summary["models"] if any(r["model"] == m for r in recs)]
    cats: dict[str, list[str]] = {}
    for r in recs:
        ids = cats.setdefault(r["category"], [])
        if r["task_id"] not in ids:
            ids.append(r["task_id"])
    by = {(r["model"], r["task_id"]): r for r in recs}
    head = "".join(f"<div class='qg-cat' style='grid-column:span {len(ids)}'>{esc(CAT_LABEL.get(c, c))}</div>"
                   for c, ids in cats.items())
    rows = []
    for i, m in enumerate(models):
        cells = []
        for c, ids in cats.items():
            for tid in ids:
                r = by.get((m, tid))
                if r is None:
                    cells.append("<div class='qc na' title='not run'></div>")
                    continue
                tip = esc(f"{m} · {tid}: {'PASS' if r['correct'] else 'FAIL'} ({r.get('grade_detail', '')})\n"
                          f"finish: {r['finish_reason']}, {r['gen_tokens']} tokens\n\n{r['response'][:500]}")
                cells.append(f"<div class='qc {'ok' if r['correct'] else 'bad'}' title=\"{tip}\">{esc(tid.split('-')[1])}</div>")
        q = summary["quality"].get(m, {})
        rows.append(f"<div class='qg-model' style='color:{color(m, i)}'>{esc(m)}<span>{q.get('correct', 0)}/{q.get('n', 0)}</span></div>"
                    + "".join(cells))
    ncols = sum(len(v) for v in cats.values())
    return (f"<div class='qg' style='grid-template-columns:90px repeat({ncols},1fr)'><div></div>{head}{''.join(rows)}</div>"
            "<p class='note'>Each cell is one task: teal = pass, red = fail. Hover a cell for the model's raw answer and the grader's verdict. "
            "Full answers are in <code>quality_results.csv</code>.</p>" + _known_issues(cats))


def _known_issues(cats) -> str:
    from .evalsuite import load_suite
    shown = {tid for ids in cats.values() for tid in ids}
    notes = [f"<code>{esc(t['id'])}</code>: {esc(t['known_issue'])}" for t in load_suite()["tasks"]
             if t.get("known_issue") and t["id"] in shown]
    return f"<p class='note'>Known issue: {'; '.join(notes)}</p>" if notes else ""


def _truncation_note(summary, manifest) -> str:
    parts = [f"{m}: {', '.join(v['truncated'])}" for m, v in summary["quality"].items() if v.get("truncated")]
    if not parts:
        return ""
    return (f"<p class='note'>Answers cut off at the {manifest['profile']['quality_max_tokens']}-token cap (counted as fail, "
            f"finish reason <code>length</code>): {esc('; '.join(parts))}.</p>")


def _runs_table(data) -> str:
    rows = []
    for r in data["records"]:
        if r["kind"] == "perf":
            if r["status"] == "ok":
                rows.append(
                    f"<tr><td>{esc(r['model'])}</td><td>perf</td><td>{r['context_target']:,}</td><td>{esc(r['phase'])} #{r['rep']}</td>"
                    f"<td>{r['prompt_tokens']}</td><td>{r['gen_tokens']}/{r['target_tokens']}</td>"
                    f"<td>{r['ttft_s'] * 1000:.1f}</td><td>{fmt(r['prefill_tps'], 1)}</td><td>{fmt(r['decode_tps'], 2)}</td>"
                    f"<td>{r['e2e_latency_s']:.2f}</td><td>{r['peak_mlx_memory_gb']:.2f}</td><td>{esc(r['finish_reason'])}</td>"
                    f"<td class='ok'>ok</td></tr>")
        elif r["kind"] in ("event",) or r["status"] != "ok":
            rows.append(f"<tr class='evt'><td>{esc(r.get('model') or '-')}</td><td>{esc(r['kind'])}</td>"
                        f"<td colspan='10' class='muted'>{esc(r.get('message', ''))}</td><td class='bad'>{esc(r['status'])}</td></tr>")
    if not rows:
        return _empty("Per-run details", "no records")
    return ("<div class='scroll'><table class='tbl runs'><thead><tr><th>Model</th><th>Kind</th><th>Ctx</th><th>Phase</th>"
            "<th>Prompt tok</th><th>Gen tok</th><th>TTFT ms</th><th>Prefill tok/s</th><th>Decode tok/s</th>"
            "<th>E2E s</th><th>Peak GB</th><th>Finish</th><th>Status</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div>")


def _crosscheck(manifests, summary) -> str:
    ccs = [m["crosscheck"] for m in manifests if m.get("crosscheck")]
    if not ccs:
        return ""
    rows = []
    for cc in ccs:
        ours = next((r for r in summary["perf"] if r["model"] == cc["model"] and r["context_target"] == cc["prompt_tokens"]), None)
        for label, key, okey in (("Prompt processing (tok/s)", "prompt_tps", "prefill_tps"),
                                 ("Generation (tok/s)", "generation_tps", "decode_tps"),
                                 ("Peak memory (GB)", "peak_memory", "peak_mlx_memory_gb")):
            o = ours[okey]["median"] if ours else None
            d = pct_change(o, cc["averages"].get(key))
            rows.append(f"<tr><td>{esc(cc['model'])}</td><td>{esc(label)}</td><td>{fmt(cc['averages'].get(key), 2)}</td>"
                        f"<td>{fmt(o, 2)}</td><td>{fmt(d, 1, '%')}</td></tr>")
        cfg = f"-p {cc['prompt_tokens']} -g {cc['generation_tokens']} -n {cc['num_trials']}"
    return (f"<section><h2>Cross-check vs official <code>mlx_lm.benchmark</code></h2>"
            f"<p class='note'>Same model and prompt length, run separately (<code>{esc(cfg)}</code>). The official tool uses random token prompts, "
            f"reports means, and counts the first token in its generation rate; EdgeBench uses medians and excludes the first token. "
            f"Small differences are expected.</p>"
            f"<table class='tbl'><thead><tr><th>Model</th><th>Metric</th><th>mlx_lm.benchmark (mean)</th>"
            f"<th>EdgeBench (median)</th><th>Δ</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section>")


def _methodology(manifest) -> str:
    p = manifest["profile"]
    order = ", ".join(manifest.get("execution_order", []))
    return f"""
    <div class="cols">
      <div><h3>Metric definitions</h3><dl>
        <dt>Model load time</dt><dd>Wall time of <code>mlx_lm.load()</code> plus materialising weights, in a fresh subprocess. OS file cache may be warm.</dd>
        <dt>Time to first token (TTFT)</dt><dd>Monotonic <code>perf_counter</code> from the generation call (prompt already tokenised) to the first generated token. Includes prefill and the first sampling step.</dd>
        <dt>Prefill throughput</dt><dd>Actual prompt tokens ÷ TTFT (the same definition as mlx-lm's <code>prompt_tps</code>).</dd>
        <dt>Generation throughput</dt><dd>(generated tokens − 1) ÷ time from first to last token: steady-state decoding, with the first token counted under TTFT.</dd>
        <dt>End-to-end latency</dt><dd>Generation call to final token, for the stated prompt and output lengths.</dd>
        <dt>Peak MLX memory</dt><dd><code>mx.get_peak_memory()</code> after a reset before each run: weights, KV cache and activations allocated by MLX. It is <i>not</i> total system memory use.</dd>
        <dt>Accuracy</dt><dd>Fraction of the custom tasks ({'all 36' if not p.get('quality_limit') else str(p['quality_limit']) + ' per category'}) passed by deterministic programmatic graders.</dd>
      </dl></div>
      <div><h3>Protocol</h3><ul>
        <li>One model at a time, each in an isolated subprocess, so memory is released between variants. No concurrent inference.</li>
        <li>Identical token-exact prompts across quantisations (same tokenizer, verified by hash). Target contexts {esc(list(p['context_lengths']))}; actual counts recorded.</li>
        <li>Perf runs generate exactly {p['gen_tokens']} tokens with EOS ignored (same approach as <code>mlx_lm.benchmark</code>), so longer context is not confused with longer output.</li>
        <li>{p['warmup_runs']} warm-up run(s) per (model, context), excluded; {p['measured_runs']} measured runs. Medians shown; error bars are the interquartile range.</li>
        <li>Quality uses greedy (argmax) decoding, EOS respected, max {p['quality_max_tokens']} tokens. Seed {p['seed']}.</li>
        <li>Execution order: {esc(order)} ({esc(manifest.get('order_policy', ''))}); {p['cooldown_seconds']} s idle between models.</li>
      </ul>
      <h3>Limitations</h3><ul>
        <li>A single machine and a single session. Fanless thermals, background load and power source affect results, so the numbers are not universal.</li>
        <li>The quality suite is a small custom task set ({'36' if not p.get('quality_limit') else 'subset of 36'} items). It is <b>not</b> a standard academic benchmark or a measure of general intelligence, and no significance test is applied, so small accuracy differences are not evidence of a real quality gap (or of equivalence).</li>
        <li>Fixed order means later models may run on a warmer chassis. The cooldown reduces this but does not remove it.</li>
        <li>Any slowdown over time is reported as observed. It is not attributed to thermal throttling, because temperatures are not read without privileges.</li>
      </ul></div>
    </div>"""


CSS = f"""
:root {{ --bg:{BG}; --panel:{PANEL}; --grid:{GRID}; --text:{TEXT}; --muted:{MUTED}; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text); font:14px/1.5 -apple-system,'SF Pro Text',Inter,'Helvetica Neue',sans-serif;
  -webkit-font-smoothing:antialiased; background-image:linear-gradient(rgba(255,255,255,.018) 1px,transparent 1px),
  linear-gradient(90deg,rgba(255,255,255,.018) 1px,transparent 1px); background-size:32px 32px; }}
.wrap {{ max-width:1320px; margin:0 auto; padding:36px 32px 64px; }}
code,.mono {{ font-family:ui-monospace,'SF Mono','JetBrains Mono',Menlo,monospace; font-size:.92em; }}
header {{ display:flex; justify-content:space-between; align-items:flex-end; gap:24px; border-bottom:1px solid var(--grid); padding-bottom:22px; }}
.brand {{ font:600 12px/1 ui-monospace,'SF Mono',Menlo,monospace; letter-spacing:.32em; color:#2dd4bf; }}
.brand i {{ color:var(--muted); font-style:normal; letter-spacing:.12em; }}
h1 {{ font-size:34px; line-height:1.15; margin:12px 0 6px; font-weight:650; letter-spacing:-.02em; }}
.sub {{ color:var(--muted); }}
.meta {{ text-align:right; color:var(--muted); font-size:12px; font-family:ui-monospace,'SF Mono',Menlo,monospace; line-height:1.8; }}
.pill {{ display:inline-block; padding:2px 9px; border-radius:99px; font:600 11px/1.6 ui-monospace,Menlo,monospace; letter-spacing:.06em;
  border:1px solid currentColor; text-transform:uppercase; }}
.pill.ok {{ color:#2dd4bf; }} .pill.warn {{ color:#f5a524; }} .pill.sim {{ color:#ff6b6b; }}
.banner {{ margin:18px 0 0; padding:12px 16px; border:1px solid #ff6b6b; color:#ffb4b4; border-radius:8px; font-weight:600; }}
.env {{ display:grid; grid-template-columns:repeat(9,1fr); gap:1px; background:var(--grid); border:1px solid var(--grid); border-radius:10px;
  overflow:hidden; margin:22px 0; }}
.env-item {{ background:var(--panel); padding:10px 14px; }}
.env-item span {{ display:block; font-size:10.5px; color:var(--muted); text-transform:uppercase; letter-spacing:.1em; }}
.env-item b {{ font-weight:600; font-size:13px; white-space:nowrap; }}
.headline {{ font-size:19px; margin:26px 0 18px; color:#cfd4da; letter-spacing:-.01em; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:16px; }}
.kpi {{ background:var(--panel); border:1px solid var(--grid); border-top:2px solid var(--accent); border-radius:10px; padding:18px 20px;
  animation:rise .6s ease both; }}
.kpi:nth-child(2) {{ animation-delay:.12s; }} .kpi:nth-child(3) {{ animation-delay:.24s; }} .kpi:nth-child(4) {{ animation-delay:.36s; }}
@keyframes rise {{ from {{ opacity:0; transform:translateY(10px); }} to {{ opacity:1; transform:none; }} }}
.kpi-head {{ display:flex; align-items:center; gap:10px; }}
.dot {{ width:9px; height:9px; border-radius:50%; background:var(--accent); box-shadow:0 0 12px var(--accent); }}
.kpi-model {{ font:700 15px ui-monospace,'SF Mono',Menlo,monospace; color:var(--accent); }}
.kpi-sub {{ color:var(--muted); font-size:12px; flex:1; }}
.kpi-big {{ font-size:54px; font-weight:650; letter-spacing:-.035em; line-height:1; margin:16px 0 4px; font-variant-numeric:tabular-nums; }}
.kpi-big .unit {{ font-size:16px; color:var(--muted); font-weight:500; margin-left:8px; letter-spacing:0; }}
.kpi-cap {{ color:var(--muted); font-size:11.5px; }}
.kpi-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px 10px; margin-top:16px; padding-top:14px; border-top:1px solid var(--grid); }}
.kpi-grid b {{ display:block; font-size:18px; font-weight:600; font-variant-numeric:tabular-nums; }}
.kpi-grid span {{ font-size:11px; color:var(--muted); }}
section {{ margin-top:34px; }}
h2 {{ font-size:13px; text-transform:uppercase; letter-spacing:.16em; color:var(--muted); font-weight:600; margin:0 0 14px;
  display:flex; align-items:center; gap:12px; }}
h2::after {{ content:''; flex:1; height:1px; background:var(--grid); }}
h3 {{ font-size:14px; margin:0 0 8px; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
.card {{ background:var(--panel); border:1px solid var(--grid); border-radius:10px; padding:8px 10px 4px; min-height:200px; }}
.full {{ grid-column:1/-1; }}
.empty {{ height:100%; min-height:200px; display:flex; flex-direction:column; justify-content:center; align-items:center; text-align:center;
  border:1px dashed var(--grid); border-radius:8px; color:var(--muted); padding:24px; }}
.empty-title {{ color:var(--text); font-weight:600; margin-bottom:6px; }}
.tbl {{ width:100%; border-collapse:collapse; font-size:12.5px; font-variant-numeric:tabular-nums; }}
.tbl th {{ text-align:left; color:var(--muted); font-weight:600; font-size:11px; text-transform:uppercase; letter-spacing:.06em;
  border-bottom:1px solid var(--grid); padding:8px 10px; position:sticky; top:0; background:var(--panel); }}
.tbl td {{ padding:6px 10px; border-bottom:1px solid #161a20; }}
.tbl tr:hover td {{ background:#151920; }}
.qg {{ display:grid; gap:4px; align-items:center; }}
.qg-cat {{ font-size:10.5px; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; border-bottom:1px solid var(--grid);
  padding-bottom:4px; margin-right:6px; }}
.qg-model {{ font:700 13px ui-monospace,'SF Mono',Menlo,monospace; }}
.qg-model span {{ display:block; color:var(--muted); font-weight:500; font-size:11px; }}
.qc {{ height:30px; border-radius:4px; display:flex; align-items:center; justify-content:center; font:600 10px ui-monospace,Menlo,monospace;
  cursor:help; transition:transform .1s; }}
.qc:hover {{ transform:scale(1.12); }}
.qc.ok {{ background:rgba(45,212,191,.22); color:#7eeadb; border:1px solid rgba(45,212,191,.45); }}
.qc.bad {{ background:rgba(255,107,107,.16); color:#ff9b9b; border:1px solid rgba(255,107,107,.4); }}
.qc.na {{ background:#15181d; border:1px dashed var(--grid); }}
td.ok {{ color:#2dd4bf; }} td.bad {{ color:#ff7a7a; }} td.na {{ color:var(--muted); text-align:center; }}
.muted {{ color:var(--muted); }}
.scroll {{ max-height:420px; overflow:auto; border:1px solid var(--grid); border-radius:10px; background:var(--panel); }}
.panel {{ background:var(--panel); border:1px solid var(--grid); border-radius:10px; padding:18px 22px; }}
.cols {{ display:grid; grid-template-columns:1fr 1fr; gap:32px; }}
dl {{ margin:0; }} dt {{ font-weight:600; margin-top:10px; }} dd {{ margin:2px 0 0; color:#b5bcc6; }}
ul {{ margin:0 0 14px; padding-left:18px; color:#b5bcc6; }} li {{ margin:5px 0; }}
.note {{ color:var(--muted); font-size:12px; }}
footer {{ margin-top:40px; color:var(--muted); font-size:12px; border-top:1px solid var(--grid); padding-top:16px; display:flex; justify-content:space-between; }}
@media (max-width:1000px) {{ .grid,.cols {{ grid-template-columns:1fr; }} .env {{ grid-template-columns:repeat(3,1fr); }} }}
"""


def build_report(run_dirs: list[Path], out_path: Path) -> Path:
    data = load_runs(run_dirs)
    summary = summarize_runs(data)
    m0 = data["manifests"][0]
    simulated = any(m.get("simulated") for m in data["manifests"])
    statuses = {m["status"] for m in data["manifests"]}
    status = "simulated" if simulated else ("complete" if statuses == {"complete"} else "/".join(sorted(statuses)))
    pill = "sim" if simulated else ("ok" if status == "complete" else "warn")
    run_ids = ", ".join(m["run_id"] for m in data["manifests"])
    base = next(iter(m0.get("models", {}).values()), {}).get("base_model", "")

    charts = {
        "decode": chart_metric_by_context(summary, "decode_tps", "Generation throughput by context length",
                                          "Generation (tok/s)", div_id="c_decode"),
        "ttft": chart_metric_by_context(summary, "ttft_s", "Time to first token vs context length", "TTFT (ms)",
                                        scale=1000, kind="line", div_id="c_ttft"),
        "prefill": chart_metric_by_context(summary, "prefill_tps", "Prefill (prompt processing) throughput",
                                           "Prefill (tok/s)", kind="line", div_id="c_prefill"),
        "e2e": chart_metric_by_context(summary, "e2e_latency_s", "End-to-end latency per request",
                                       "Latency (s)", div_id="c_e2e"),
        "mem_ctx": chart_metric_by_context(summary, "peak_mlx_memory_gb", "Peak MLX memory vs context length",
                                           "Peak MLX memory (GB)", kind="line", div_id="c_memctx"),
        "mem": chart_memory(summary), "quality": chart_quality(summary), "tradeoff": chart_tradeoff(summary),
        "dist": chart_distribution(data, summary), "sustained": chart_sustained(summary),
    }
    gen_tokens = m0["profile"]["gen_tokens"]
    warn_html = "".join(f"<li>{esc(w)}</li>" for w in data["warnings"])
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EdgeBench · {esc(base)} quantisation on {esc(m0['system'].get('chip'))}</title>
<style>{CSS}</style>
<script>{get_plotlyjs()}</script>
</head><body><div class="wrap">
<header>
  <div><div class="brand">EDGEBENCH <i>/ LOCAL INFERENCE LAB</i></div>
    <h1>Quantisation on a fanless Apple Silicon laptop</h1>
    <div class="sub">{esc(base)} at {esc(', '.join(summary['models']))} with MLX, measured locally. Speed, latency, memory and task accuracy.</div></div>
  <div class="meta"><span class="pill {pill}">{esc(status)}</span><br>run {esc(run_ids)}<br>profile {esc(m0['profile']['name'])} ·
    started {esc(m0['started_at'])}</div>
</header>
{'<div class="banner">SIMULATED FIXTURE DATA: these numbers are synthetic test fixtures, not measurements.</div>' if simulated else ''}
<div class="env">{_env(m0)}</div>
{_headline(summary)}
<div class="kpis">{_kpis(summary)}</div>

<section><h2>Throughput &amp; latency</h2><div class="grid">
  <div class="card">{charts['decode']}</div><div class="card">{charts['ttft']}</div>
  <div class="card">{charts['prefill']}</div><div class="card">{charts['e2e']}</div>
</div><p class="note">Each request generates exactly {gen_tokens} tokens. Bars and points are medians; whiskers show the interquartile range. Hover to see the actual prompt token counts.</p></section>

<section><h2>Memory</h2><div class="grid">
  <div class="card">{charts['mem']}</div><div class="card">{charts['mem_ctx']}</div>
</div></section>

<section><h2>Quality &amp; trade-off</h2><div class="grid">
  <div class="card">{charts['quality']}</div><div class="card">{charts['tradeoff']}</div>
</div>{_truncation_note(summary, m0)}</section>

<section><h2>Stability</h2><div class="grid">
  <div class="card">{charts['dist']}</div><div class="card">{charts['sustained']}</div>
</div></section>

{_crosscheck(data['manifests'], summary)}

<section><h2>Per-question results</h2><div class="panel">{_quality_matrix(data, summary)}</div></section>

<section><h2>Methodology &amp; limitations</h2><div class="panel">{_methodology(m0)}</div></section>

<section><h2>Models</h2><div class="panel"><table class="tbl"><thead><tr><th>Key</th><th>Repository</th><th>Revision</th>
<th>Quantisation</th><th>Weights</th><th>Licence</th><th>Status</th></tr></thead><tbody>
{''.join(f"<tr><td style='color:{color(k, i)}' class='mono'>{esc(k)}</td><td class='mono'>{esc(v['repo'])}</td><td class='mono'>{esc(str(v['revision'])[:12])}</td><td>{esc(v['bits'])}-bit, group {esc(v['group_size'])}</td><td>{fmt(summary['per_model'].get(k, {}).get('size_gb'), 2, ' GB')}</td><td>{esc(v['license'])}</td><td>{esc(m0['model_status'].get(k, 'not run'))}</td></tr>" for i, (k, v) in enumerate(m0.get('models', {}).items()))}
</tbody></table></div></section>

<section><h2>Per-run details &amp; errors</h2>{_runs_table(data)}
{('<ul class="note">' + warn_html + '</ul>') if warn_html else ''}</section>

<footer><span>Generated by EdgeBench from persisted results ({esc(run_ids)}). No model weights are needed to view this file.</span>
<span>Base model licence: Apache-2.0 (Qwen). Report code: MIT.</span></footer>
</div></body></html>"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc)
    return out_path
