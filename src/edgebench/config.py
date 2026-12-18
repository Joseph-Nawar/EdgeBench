"""Model registry, execution profiles and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

SCHEMA_VERSION = 1
DEFAULT_DOWNLOAD_BUDGET_GB = 10.0


@dataclass(frozen=True)
class ModelSpec:
    key: str  # short label used everywhere ("4bit")
    repo: str  # Hugging Face repo id
    revision: str  # pinned commit sha
    bits: int  # weight bits (16 = unquantised)
    group_size: int | None  # quantisation group size
    size_gb: float  # verified total repo size (GB, 1e9 bytes)
    base_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    license: str = "apache-2.0"
    primary: bool = True  # primary models are never skipped for budget reasons
    auto: bool = True  # False => never downloaded/run unless explicitly requested


# Revisions, sizes and quantisation settings verified against the Hugging Face
# API (model_info + config.json) on 2026-12-18.
MODELS: dict[str, ModelSpec] = {
    m.key: m
    for m in [
        ModelSpec("4bit", "mlx-community/Qwen3-4B-Instruct-2507-4bit",
                  "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b", 4, 64, 2.279),
        ModelSpec("6bit", "mlx-community/Qwen3-4B-Instruct-2507-6bit",
                  "783506c0297bb0e37d9f53ba10e4f821a4c0c76a", 6, 64, 3.285, primary=False),
        ModelSpec("8bit", "mlx-community/Qwen3-4B-Instruct-2507-8bit",
                  "0e42af58449718de7931ee04f28191fbe6c43a56", 8, 64, 4.290),
        # Optional unquantised baseline: ~8 GB, never fetched automatically.
        ModelSpec("bf16", "Qwen/Qwen3-4B-Instruct-2507", "main", 16, None, 8.05,
                  primary=False, auto=False),
    ]
}


@dataclass(frozen=True)
class Profile:
    name: str
    models: tuple[str, ...]
    context_lengths: tuple[int, ...]  # target prompt tokens for perf runs
    gen_tokens: int  # tokens generated per perf run (EOS ignored)
    warmup_runs: int  # per (model, context), discarded
    measured_runs: int  # per (model, context)
    quality_limit: int | None  # None = full suite; N = first N per category
    quality_max_tokens: int
    sustained_seconds: int  # 0 disables the sustained workload
    sustained_context: int = 512
    sustained_gen_tokens: int = 128
    cooldown_seconds: int = 20  # idle time between model subprocesses
    model_timeout_seconds: int = 1800  # hard cap per model subprocess
    seed: int = 0
    description: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


PROFILES: dict[str, Profile] = {
    "smoke": Profile(
        name="smoke", models=("4bit",), context_lengths=(256,), gen_tokens=32,
        warmup_runs=1, measured_runs=2, quality_limit=1, quality_max_tokens=192,
        sustained_seconds=0, cooldown_seconds=0, model_timeout_seconds=600,
        description="Tiny real-inference run that exercises the whole pipeline.",
    ),
    "standard": Profile(
        name="standard", models=("4bit", "6bit", "8bit"), context_lengths=(256, 1024, 2048),
        gen_tokens=128, warmup_runs=1, measured_runs=5, quality_limit=None,
        quality_max_tokens=384, sustained_seconds=0,
        description="Recommended comparison: all quantisations, 3 contexts, 5 reps, full quality suite.",
    ),
    "extended": Profile(
        name="extended", models=("4bit", "6bit", "8bit"), context_lengths=(256, 1024, 2048, 4096),
        gen_tokens=256, warmup_runs=2, measured_runs=10, quality_limit=None,
        quality_max_tokens=384, sustained_seconds=360, cooldown_seconds=60,
        model_timeout_seconds=3600,
        description="Long run: more reps, 4k context and a ~6 min sustained workload per model.",
    ),
}


class ConfigError(ValueError):
    pass


def validate_profile(p: Profile) -> Profile:
    errors = []
    if not p.models:
        errors.append("profile must list at least one model")
    for m in p.models:
        if m not in MODELS:
            errors.append(f"unknown model '{m}' (known: {', '.join(MODELS)})")
    if len(set(p.models)) != len(p.models):
        errors.append("duplicate models in profile")
    if not p.context_lengths or any(c < 64 or c > 32768 for c in p.context_lengths):
        errors.append("context lengths must be within 64..32768 tokens")
    if p.gen_tokens < 2:
        errors.append("gen_tokens must be >= 2 (decode rate needs at least two tokens)")
    if p.measured_runs < 1:
        errors.append("measured_runs must be >= 1")
    if p.warmup_runs < 0:
        errors.append("warmup_runs must be >= 0")
    if p.quality_limit is not None and p.quality_limit < 0:
        errors.append("quality_limit must be >= 0 or None")
    if p.sustained_seconds < 0 or p.sustained_seconds > 3600:
        errors.append("sustained_seconds must be within 0..3600")
    if p.model_timeout_seconds < 60:
        errors.append("model_timeout_seconds must be >= 60")
    if errors:
        raise ConfigError("; ".join(errors))
    return p


def resolve_profile(name: str, models: list[str] | None = None, **overrides) -> Profile:
    if name not in PROFILES:
        raise ConfigError(f"unknown profile '{name}' (choose from {', '.join(PROFILES)})")
    p = PROFILES[name]
    if models:
        p = replace(p, models=tuple(models))
    clean = {k: v for k, v in overrides.items() if v is not None}
    if clean:
        p = replace(p, **clean)
    return validate_profile(p)


@dataclass
class DownloadPlan:
    selected: list[str] = field(default_factory=list)
    to_download: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    download_gb: float = 0.0
    budget_gb: float = DEFAULT_DOWNLOAD_BUDGET_GB


def plan_downloads(model_keys, cached: set[str], budget_gb: float = DEFAULT_DOWNLOAD_BUDGET_GB,
                   explicit: bool = False) -> DownloadPlan:
    """Decide which models to run given what is cached and the download budget.

    Primary models are planned first; optional models are added only if they fit.
    Models with auto=False are skipped unless explicitly requested.
    If a primary model alone does not fit, it is skipped too (never exceed budget).
    """
    plan = DownloadPlan(budget_gb=budget_gb)
    specs = [MODELS[k] for k in model_keys]
    ordered = [s for s in specs if s.primary] + [s for s in specs if not s.primary]
    for s in ordered:
        if not s.auto and not explicit:
            plan.skipped[s.key] = "optional baseline; request explicitly with --models"
            continue
        need = 0.0 if s.key in cached else s.size_gb
        if plan.download_gb + need > budget_gb + 1e-9:
            plan.skipped[s.key] = (
                f"download budget: needs {need:.2f} GB, "
                f"{budget_gb - plan.download_gb:.2f} GB of {budget_gb:.1f} GB left"
            )
            continue
        plan.download_gb += need
        if need:
            plan.to_download.append(s.key)
        plan.selected.append(s.key)
    plan.selected = [k for k in model_keys if k in plan.selected]  # keep profile order
    return plan
