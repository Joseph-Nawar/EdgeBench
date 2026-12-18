"""edgebench CLI: doctor | run | report | crosscheck | runs"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from .config import DEFAULT_DOWNLOAD_BUDGET_GB, MODELS, PROFILES, ConfigError, plan_downloads, resolve_profile

RUNS_DIR = Path("runs")


def _runs(root: Path) -> list[Path]:
    return sorted((p for p in root.glob("*/manifest.json")), key=lambda p: p.parent.name)


def _latest_run(root: Path, prefer: str | None = None) -> Path:
    runs = [p.parent for p in _runs(root)]
    if prefer:
        pref = [r for r in runs if r.name.endswith("_" + prefer)]
        runs = pref or runs
    if not runs:
        raise SystemExit(f"No runs found under {root}/. Run `edgebench run --profile smoke` first.")
    return runs[-1]


def cmd_doctor(args) -> int:
    from .system import cached_models, check_resources_for_model, system_info
    s = system_info()
    ok = True
    print("EdgeBench doctor\n")
    print(f"  chip            {s['chip']} ({s['arch']}, {s['perf_cores']}P+{s['efficiency_cores']}E cores)")
    print(f"  unified memory  {s['unified_memory_gb']:.0f} GB total, {s['sys_mem_available_gb']:.1f} GB available, "
          f"swap used {s['swap_used_gb']:.2f} GB")
    print(f"  macOS           {s['macos']}   python {s['versions']['python']}")
    print(f"  disk free       {s['disk_free_gb']:.0f} GB")
    print(f"  power           {s['power_source']} (battery {s['battery_percent']}%)  low-power mode: {s['low_power_mode']}")
    print(f"  thermal (pmset) {s['thermal']['raw'] or 'n/a'}")
    print(f"  MLX             {s['versions']['mlx']} / mlx-lm {s['versions']['mlx-lm']}  device {s['mlx'].get('default_device')}"
          f"  metal={s['mlx'].get('metal')}")
    if s["arch"] != "arm64" or not s["mlx"].get("metal"):
        print("\n  ✗ MLX GPU acceleration unavailable: EdgeBench requires Apple Silicon.")
        ok = False
    cached = cached_models()
    print("\n  models (pinned revisions):")
    for k, m in MODELS.items():
        probs = check_resources_for_model(m, need_download=k not in cached)
        flag = "cached" if k in cached else f"not cached, {m.size_gb:.2f} GB"
        auto = "" if m.auto else "  [optional, never automatic]"
        print(f"    {k:<5} {m.repo}@{m.revision[:8]}  {flag}{auto}")
        for p in probs:
            print(f"          ! {p}")
    for name, prof in PROFILES.items():
        plan = plan_downloads(prof.models, cached, args.budget_gb)
        print(f"\n  profile {name:<9} runs {plan.selected}  downloads {plan.download_gb:.2f} GB / budget {args.budget_gb:.1f} GB")
        for k, why in plan.skipped.items():
            print(f"          skip {k}: {why}")
    if s["power_source"] == "Battery Power":
        print("\n  note: on battery. Plug in for steadier, more comparable numbers.")
    print("\n  ✓ ready" if ok else "\n  ✗ not ready")
    return 0 if ok else 1


def cmd_run(args) -> int:
    from .runner import run_profile
    try:
        prof = resolve_profile(args.profile, models=args.models, measured_runs=args.reps,
                               sustained_seconds=args.sustained_seconds, cooldown_seconds=args.cooldown)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if prof.name == "extended" and not args.yes:
        est = len(prof.models) * (prof.sustained_seconds / 60 + 12)
        print(f"The extended profile takes roughly {est:.0f}+ minutes. Re-run with --yes to start it.")
        return 2
    run_dir = run_profile(prof, Path(args.out), args.budget_gb, explicit_models=bool(args.models),
                          shuffle=args.shuffle)
    if not args.no_report:
        from .report import build_report
        out = build_report([run_dir], run_dir / "report.html")
        print(f"Report: {out.resolve()}")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    return 0 if manifest["status"] == "complete" else (130 if manifest["status"] == "interrupted" else 1)


def cmd_report(args) -> int:
    from .report import build_report
    root = Path(args.runs_dir)
    run_dirs = [Path(r) for r in args.run] if args.run else [_latest_run(root, prefer="standard")]
    out = Path(args.out) if args.out else run_dirs[0] / "report.html"
    build_report(run_dirs, out)
    print(f"Report written: {out.resolve()}\nOpen it with:  open {out}")
    return 0


def cmd_crosscheck(args) -> int:
    """Run the official mlx_lm.benchmark for one model and store its output next to a run."""
    from .system import cached_snapshot, redact_home
    spec = MODELS[args.model]
    path = cached_snapshot(spec)
    if path is None:
        raise SystemExit(f"{args.model} is not cached; run a profile that includes it first.")
    run_dir = Path(args.run) if args.run else _latest_run(Path(args.runs_dir), prefer="standard")
    cmd = [sys.executable, "-m", "mlx_lm.benchmark", "--model", str(path), "-p", str(args.prompt_tokens),
           "-g", str(args.gen_tokens), "-n", str(args.trials)]
    print("running:", " ".join(cmd))
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    print(out.stdout[-2000:])
    m = re.search(r"Averages: (.*)", out.stdout)
    if out.returncode != 0 or not m:
        print(out.stderr[-2000:], file=sys.stderr)
        return 1
    averages = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", m.group(1))}
    trials = [dict(re.findall(r"(\w+)=([\d.]+)", ln)) for ln in out.stdout.splitlines() if ln.startswith("Trial")]
    result = {"model": args.model, "repo": spec.repo, "revision": spec.revision, "prompt_tokens": args.prompt_tokens,
              "generation_tokens": args.gen_tokens, "num_trials": args.trials, "averages": averages,
              "trials": trials, "command": redact_home("mlx_lm.benchmark " + " ".join(cmd[3:]))}
    (run_dir / "crosscheck.json").write_text(json.dumps(result, indent=2))
    print(f"saved {run_dir / 'crosscheck.json'}  (regenerate the report to include it)")
    return 0


def cmd_runs(args) -> int:
    for p in _runs(Path(args.runs_dir)):
        m = json.loads(p.read_text())
        print(f"{m['run_id']:<32} {m['status']:<12} models={m.get('execution_order')} simulated={m.get('simulated')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="edgebench", description="Local LLM quantisation benchmark for Apple Silicon (MLX).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="inspect hardware, caches and resource budget")
    d.add_argument("--budget-gb", type=float, default=DEFAULT_DOWNLOAD_BUDGET_GB)
    d.set_defaults(func=cmd_doctor)

    r = sub.add_parser("run", help="run a benchmark profile")
    r.add_argument("--profile", choices=list(PROFILES), default="smoke")
    r.add_argument("--models", nargs="+", choices=list(MODELS), help="override the profile's model list")
    r.add_argument("--reps", type=int, help="override measured repetitions")
    r.add_argument("--sustained-seconds", type=int, help="override sustained workload duration (0 disables)")
    r.add_argument("--cooldown", type=int, help="seconds idle between models")
    r.add_argument("--budget-gb", type=float, default=DEFAULT_DOWNLOAD_BUDGET_GB, help="max new download (GB)")
    r.add_argument("--shuffle", action="store_true", help="seeded random model order instead of low->high bits")
    r.add_argument("--out", default=str(RUNS_DIR))
    r.add_argument("--no-report", action="store_true")
    r.add_argument("--yes", action="store_true", help="confirm long-running profiles")
    r.set_defaults(func=cmd_run)

    rp = sub.add_parser("report", help="(re)generate the HTML report from saved results (no inference)")
    rp.add_argument("--run", action="append", help="run directory (repeat to merge runs); default: latest")
    rp.add_argument("--runs-dir", default=str(RUNS_DIR))
    rp.add_argument("--out", help="output HTML path (default: <run>/report.html)")
    rp.set_defaults(func=cmd_report)

    c = sub.add_parser("crosscheck", help="compare against the official mlx_lm.benchmark")
    c.add_argument("--model", default="4bit", choices=list(MODELS))
    c.add_argument("--run", help="run directory to attach results to (default: latest)")
    c.add_argument("--runs-dir", default=str(RUNS_DIR))
    c.add_argument("--prompt-tokens", type=int, default=2048)
    c.add_argument("--gen-tokens", type=int, default=128)
    c.add_argument("--trials", type=int, default=5)
    c.set_defaults(func=cmd_crosscheck)

    ls = sub.add_parser("runs", help="list saved runs")
    ls.add_argument("--runs-dir", default=str(RUNS_DIR))
    ls.set_defaults(func=cmd_runs)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
