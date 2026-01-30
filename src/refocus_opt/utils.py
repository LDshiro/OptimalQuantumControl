from __future__ import annotations

import importlib.metadata as metadata
import json
import secrets
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import RefocusConfig


def split_x(x: np.ndarray, nt_pulse: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    expected = 2 * nt_pulse
    if x.size != expected:
        raise ValueError(f"x must have length {expected}, got {x.size}.")
    return x[:nt_pulse], x[nt_pulse:]


def pack_x(r: np.ndarray, theta: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    theta = np.asarray(theta, dtype=float)
    return np.concatenate([r, theta])


def initial_guess(config: RefocusConfig) -> np.ndarray:
    r_init = np.full(
        config.nt_pulse,
        config.init_r_value + config.init_r_add,
        dtype=float,
    )
    theta_init = np.full(config.nt_pulse, config.init_theta_value, dtype=float)
    return pack_x(r_init, theta_init)


def build_bounds(config: RefocusConfig) -> list[tuple[float, float]]:
    bounds: list[tuple[float, float]] = []
    for _ in range(config.nt_pulse):
        bounds.append((config.bound_r_min, config.bound_r_max))
    for _ in range(config.nt_pulse):
        bounds.append((config.bound_theta_min, config.bound_theta_max))
    return bounds


def rf_power(r: np.ndarray, dt: float = 1.0) -> float:
    r = np.asarray(r, dtype=float)
    if r.size == 0:
        return 0.0
    return float(dt * np.sum(r * r))


def make_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = secrets.token_hex(3)
    return f"{timestamp}-{suffix}"


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def get_git_hash(cwd: str | Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if result.returncode != 0:
        return None
    sha = result.stdout.strip()
    return sha or None


def get_package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def config_to_dict(config: RefocusConfig) -> dict[str, Any]:
    data = asdict(config)
    data["target"] = list(config.target)
    return data
