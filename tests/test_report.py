import re

from conftest import make_simulated_run
from edgebench.analysis import load_runs, summarize_runs, write_exports
from edgebench.report import build_report


def test_report_is_self_contained(sim_run, tmp_path):
    out = build_report([sim_run], tmp_path / "r.html")
    html = out.read_text()
    assert "SIMULATED FIXTURE DATA" in html
    assert not re.search(r"<script[^>]+src=", html)  # no CDN / external scripts
    assert not re.search(r"<(script|link|img)[^>]+(src|href)=[\"']https?://", html)  # nothing fetched at view time
    assert "Plotly.newPlot" in html and "c_decode" in html and "c_quality" in html
    assert "4bit" in html and "8bit" in html


def test_missing_sections_marked_unavailable(tmp_path):
    run = make_simulated_run(tmp_path / "r1_smoke", models=("4bit",), with_quality=False)
    html = build_report([run], tmp_path / "r.html").read_text()
    assert "Unavailable: no quality results recorded" in html
    assert "Unavailable: not collected in this run" in html  # sustained


def test_failed_model_shown_and_not_invented(tmp_path):
    run = make_simulated_run(tmp_path / "r2_standard", models=("4bit", "6bit", "8bit"), failed_model="6bit",
                             status="partial")
    data = load_runs([run])
    s = summarize_runs(data)
    assert s["per_model"]["6bit"]["decode_tps_best"] is None
    assert s["per_model"]["6bit"]["status_counts"] == {"event:error": 1}
    assert not any(r["model"] == "6bit" for r in s["perf"])
    html = build_report([run], tmp_path / "r.html").read_text()
    assert "simulated failure" in html


def test_sustained_chart_when_present(tmp_path):
    run = make_simulated_run(tmp_path / "r3_extended", with_sustained=True)
    html = build_report([run], tmp_path / "r.html").read_text()
    assert "c_sustained" in html


def test_summary_excludes_warmups_and_exports(sim_run):
    data = load_runs([sim_run])
    s = summarize_runs(data)
    row = next(r for r in s["perf"] if r["model"] == "4bit" and r["context_target"] == 256)
    assert row["n"] == 3  # 1 warmup + 3 measured -> 3
    write_exports(sim_run, data, s)
    assert (sim_run / "perf_summary.csv").read_text().count("\n") == 1 + len(s["perf"])
    assert (sim_run / "quality_results.csv").exists() and (sim_run / "summary.json").exists()


def test_merge_runs(tmp_path):
    a = make_simulated_run(tmp_path / "a_standard", models=("4bit",))
    b = make_simulated_run(tmp_path / "b_extended", models=("8bit",), with_sustained=True)
    s = summarize_runs(load_runs([a, b]))
    assert s["models"] == ["4bit", "8bit"] and "8bit" in s["sustained"]
