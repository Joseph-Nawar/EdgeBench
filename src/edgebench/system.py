"""Hardware/environment introspection and resource guards (unprivileged interfaces only)."""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import psutil

from .config import MODELS, ModelSpec

GB = 1e9


def redact_home(value: str) -> str:
    """Replace the user's home directory with '~' so saved results carry no username."""
    home = str(Path.home())
    return value.replace(home, "~") if isinstance(value, str) else value


def _run(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""


def _sysctl(name: str) -> str:
    return _run(["sysctl", "-n", name])


def power_source() -> str:
    out = _run(["pmset", "-g", "batt"])
    m = re.search(r"Now drawing from '([^']+)'", out)
    return m.group(1) if m else "unknown"


def battery_percent() -> int | None:
    m = re.search(r"(\d+)%", _run(["pmset", "-g", "batt"]))
    return int(m.group(1)) if m else None


def thermal_state() -> dict:
    """Parse `pmset -g therm` (unprivileged). Returns only what macOS reports; never inferred."""
    out = _run(["pmset", "-g", "therm"])
    res: dict = {"raw": " | ".join(ln.strip() for ln in out.splitlines() if ln.strip())}
    for key, pat in [("cpu_speed_limit", r"CPU_Speed_Limit\s*=\s*(\d+)"),
                     ("thermal_warning_level", r"[Tt]hermal [Ww]arning [Ll]evel\s*[=:]?\s*(\d+)"),
                     ("performance_warning_level", r"[Pp]erformance [Ww]arning [Ll]evel\s*[=:]?\s*(\d+)")]:
        m = re.search(pat, out)
        res[key] = int(m.group(1)) if m else None
    return res


def memory_snapshot() -> dict:
    """System memory. On macOS psutil's `available` (free + inactive) excludes reclaimable file
    cache, so we also read the kernel's own free percentage (kern.memorystatus_level, the value
    behind `memory_pressure`) and use the larger of the two estimates."""
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    level = _sysctl("kern.memorystatus_level")
    kernel_avail = vm.total * int(level) / 100 if level.isdigit() else 0.0
    return {"sys_mem_total_gb": vm.total / GB, "sys_mem_available_gb": max(vm.available, kernel_avail) / GB,
            "psutil_available_gb": vm.available / GB, "kernel_free_pct": int(level) if level.isdigit() else None,
            "sys_mem_used_pct": vm.percent, "swap_used_gb": sw.used / GB}


def disk_free_gb(path: Path | None = None) -> float:
    return shutil.disk_usage(path or Path.home()).free / GB


def package_versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ["mlx", "mlx-metal", "mlx-lm", "transformers", "huggingface-hub", "plotly", "psutil"]:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def mlx_status() -> dict:
    try:
        import mlx.core as mx
        return {"available": True, "metal": bool(mx.metal.is_available()),
                "default_device": str(mx.default_device())}
    except Exception as e:  # pragma: no cover - only on unsupported machines
        return {"available": False, "metal": False, "error": repr(e)}


def system_info() -> dict:
    mem = memory_snapshot()
    return {
        "chip": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "model_identifier": _sysctl("hw.model"),
        "arch": platform.machine(),
        "cpu_cores": psutil.cpu_count(logical=True),
        "perf_cores": int(_sysctl("hw.perflevel0.physicalcpu") or 0) or None,
        "efficiency_cores": int(_sysctl("hw.perflevel1.physicalcpu") or 0) or None,
        "unified_memory_gb": (int(_sysctl("hw.memsize") or 0) or psutil.virtual_memory().total) / 2**30,  # GiB
        "macos": platform.mac_ver()[0],
        "kernel": platform.release(),
        "python_executable": redact_home(sys.executable),
        "disk_free_gb": disk_free_gb(),
        "power_source": power_source(),
        "battery_percent": battery_percent(),
        "low_power_mode": _run(["pmset", "-g"]).find("lowpowermode         1") >= 0,
        "thermal": thermal_state(),
        "mlx": mlx_status(),
        "versions": package_versions(),
        **mem,
    }


# ---------------------------------------------------------------- HF cache

def cached_snapshot(spec: ModelSpec) -> Path | None:
    """Local snapshot dir if *all* weights for the pinned revision are present."""
    try:
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(spec.repo, revision=spec.revision, local_files_only=True))
    except Exception:
        return None
    return p if any(p.glob("*.safetensors")) else None


def cached_models(keys=None) -> set[str]:
    return {k for k in (keys or MODELS) if cached_snapshot(MODELS[k]) is not None}


def model_dir_size_gb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / GB


# ---------------------------------------------------------------- guards

def check_resources_for_model(spec: ModelSpec, need_download: bool,
                              mem: dict | None = None, disk_gb: float | None = None) -> list[str]:
    """Return a list of blocking problems (empty list = OK). Conservative heuristics:

    - available memory must exceed weights x 1.3 + 2 GB (KV cache, activations, headroom)
    - free disk must exceed download size + 5 GB when a download is needed
    """
    mem = mem or memory_snapshot()
    disk_gb = disk_free_gb() if disk_gb is None else disk_gb
    problems = []
    need_mem = spec.size_gb * 1.3 + 2.0
    if mem["sys_mem_available_gb"] < need_mem:
        problems.append(f"{spec.key}: needs ~{need_mem:.1f} GB available memory, "
                        f"only {mem['sys_mem_available_gb']:.1f} GB available")
    if need_mem > mem["sys_mem_total_gb"] * 0.75:
        problems.append(f"{spec.key}: estimated footprint {need_mem:.1f} GB exceeds 75% of "
                        f"{mem['sys_mem_total_gb']:.0f} GB unified memory")
    if need_download and disk_gb < spec.size_gb + 5.0:
        problems.append(f"{spec.key}: needs {spec.size_gb + 5:.1f} GB free disk, {disk_gb:.1f} GB free")
    return problems
