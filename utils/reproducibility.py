"""Reproducibility and environment metadata utilities."""

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil


def set_random_seed(seed: int) -> None:
    """Set random seeds for supported numerical libraries."""

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch_runtime(
    cpu_threads: int,
    interop_threads: int,
    deterministic: bool = True,
) -> None:
    """Configure PyTorch before model execution begins."""

    import torch

    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(interop_threads)
    torch.use_deterministic_algorithms(deterministic)


def sha256_file(path: str | Path) -> str:
    """Calculate a file SHA-256 checksum."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def git_commit() -> str | None:
    """Return the current Git commit when available."""

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def package_version(package: str) -> str | None:
    """Return an installed package version."""

    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def cpu_model() -> str:
    """Return the CPU model where available."""

    cpuinfo = Path("/proc/cpuinfo")

    if cpuinfo.is_file():
        for line in cpuinfo.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()

    return platform.processor() or platform.machine()


def collect_environment() -> dict[str, Any]:
    """Collect experiment environment metadata."""

    packages = (
        "torch",
        "transformers",
        "accelerate",
        "huggingface-hub",
        "numpy",
        "pandas",
        "scipy",
        "simpy",
        "psutil",
        "PyYAML",
    )

    memory = psutil.virtual_memory()

    try:
        available_cpu_count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        available_cpu_count = os.cpu_count()

    return {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "git_commit": git_commit(),
        "platform": platform.platform(),
        "operating_system": platform.system(),
        "architecture": platform.machine(),
        "cpu_model": cpu_model(),
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "available_cpu_count": available_cpu_count,
        "system_memory_bytes": memory.total,
        "available_memory_bytes": memory.available,
        "python_version": sys.version,
        "packages": {
            name: package_version(name)
            for name in packages
        },
        "github_actions": (
            os.environ.get("GITHUB_ACTIONS") == "true"
        ),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_run_attempt": os.environ.get(
            "GITHUB_RUN_ATTEMPT"
        ),
    }


def write_json(
    path: str | Path,
    data: Any,
) -> Path:
    """Write structured research records as strict JSON."""

    output_path = Path(path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")

        temporary_path.replace(output_path)

    finally:
        temporary_path.unlink(missing_ok=True)

    return output_path
