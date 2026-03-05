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


def pack_x(ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    ux = np.asarray(ux, dtype=float)
    uy = np.asarray(uy, dtype=float)
    return np.concatenate([ux, uy])


def ux_uy_to_r_theta(ux: np.ndarray, uy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ux = np.asarray(ux, dtype=float)
    uy = np.asarray(uy, dtype=float)
    r = np.sqrt(ux * ux + uy * uy)
    theta = np.arctan2(uy, ux)
    return r, theta


def initial_guess(config: RefocusConfig) -> np.ndarray:
    nt = int(config.nt_pulse)
    if nt <= 0:
        return pack_x(np.zeros(0, dtype=float), np.zeros(0, dtype=float))
    center = 0.5 * (nt - 1)
    scale = center if center > 0.0 else 1.0
    x = (np.arange(nt, dtype=float) - center) / scale
    # np.sinc uses sin(pi * x) / (pi * x)
    ux_init = config.init_ux_add + config.init_ux_value * np.sinc(x)
    uy_init = config.init_uy_add + config.init_uy_value * np.sinc(x)
    return pack_x(ux_init, uy_init)


def build_bounds(config: RefocusConfig) -> list[tuple[float, float]]:
    bounds: list[tuple[float, float]] = []
    for _ in range(config.nt_pulse):
        bounds.append((config.bound_ux_min, config.bound_ux_max))
    for _ in range(config.nt_pulse):
        bounds.append((config.bound_uy_min, config.bound_uy_max))
    return bounds


def rf_power(ux: np.ndarray, uy: np.ndarray | None = None, dt: float = 1.0) -> float:
    ux = np.asarray(ux, dtype=float)
    if ux.size == 0:
        return 0.0
    if uy is None:
        return float(dt * np.sum(ux * ux))
    uy = np.asarray(uy, dtype=float)
    return float(dt * np.sum(ux * ux + uy * uy))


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
