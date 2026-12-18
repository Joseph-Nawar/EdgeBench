import pytest

from edgebench.config import MODELS, PROFILES, ConfigError, plan_downloads, resolve_profile, validate_profile
from dataclasses import replace


def test_builtin_profiles_valid():
    for p in PROFILES.values():
        validate_profile(p)


def test_extended_not_default_and_bf16_never_in_profiles():
    for p in PROFILES.values():
        assert "bf16" not in p.models
    assert PROFILES["smoke"].sustained_seconds == 0 and PROFILES["standard"].sustained_seconds == 0


def test_models_pinned_and_same_base():
    for m in MODELS.values():
        assert m.base_model == "Qwen/Qwen3-4B-Instruct-2507"
        if m.auto:
            assert len(m.revision) == 40  # exact commit sha
            assert m.group_size == 64


@pytest.mark.parametrize("bad", [
    dict(models=("nope",)), dict(models=()), dict(context_lengths=(10,)), dict(gen_tokens=1),
    dict(measured_runs=0), dict(warmup_runs=-1), dict(sustained_seconds=99999), dict(models=("4bit", "4bit")),
    dict(model_timeout_seconds=5),
])
def test_invalid_profiles_rejected(bad):
    with pytest.raises(ConfigError):
        validate_profile(replace(PROFILES["standard"], **bad))


def test_resolve_overrides():
    p = resolve_profile("standard", models=["4bit"], measured_runs=2, sustained_seconds=None)
    assert p.models == ("4bit",) and p.measured_runs == 2 and p.sustained_seconds == 0
    with pytest.raises(ConfigError):
        resolve_profile("turbo")


def test_plan_fits_budget_all_three():
    plan = plan_downloads(["4bit", "6bit", "8bit"], cached=set(), budget_gb=10)
    assert plan.selected == ["4bit", "6bit", "8bit"]
    assert plan.download_gb == pytest.approx(2.279 + 3.285 + 4.29)


def test_plan_skips_optional_first_when_over_budget():
    plan = plan_downloads(["4bit", "6bit", "8bit"], cached=set(), budget_gb=7)
    assert plan.selected == ["4bit", "8bit"] and "6bit" in plan.skipped
    assert plan.download_gb <= 7


def test_plan_cached_models_cost_nothing():
    plan = plan_downloads(["4bit", "6bit", "8bit"], cached={"8bit", "6bit"}, budget_gb=3)
    assert plan.selected == ["4bit", "6bit", "8bit"] and plan.to_download == ["4bit"]


def test_plan_never_exceeds_budget_even_for_primary():
    plan = plan_downloads(["8bit"], cached=set(), budget_gb=1)
    assert plan.selected == [] and "8bit" in plan.skipped and plan.download_gb == 0


def test_bf16_requires_explicit_request():
    assert "bf16" in plan_downloads(["bf16"], cached=set(), budget_gb=100).skipped
    assert plan_downloads(["bf16"], cached=set(), budget_gb=100, explicit=True).selected == ["bf16"]
