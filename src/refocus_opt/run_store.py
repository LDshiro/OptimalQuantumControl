from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import RefocusConfig
from .optimize import OptimizationResult
from .utils import (
    config_to_dict,
    get_git_hash,
    get_package_version,
    make_run_id,
    rf_power,
    ux_uy_to_r_theta,
    write_json,
)


def save_run(
    config: RefocusConfig,
    result: OptimizationResult,
    runs_root: str | Path = "runs",
    run_id: str | None = None,
) -> str:
    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    if run_id is None:
        run_id = make_run_id()
        run_dir = root / run_id
        while run_dir.exists():
            run_id = make_run_id()
            run_dir = root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
    else:
        run_dir = root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

    write_json(run_dir / "config.json", config_to_dict(config))

    ux_opt = result.ux_opt
    uy_opt = result.uy_opt
    r_opt, theta_opt = ux_uy_to_r_theta(ux_opt, uy_opt)

    summary = {
        "success": result.success,
        "message": result.message,
        "n_iter": result.n_iter,
        "j_final": result.j_final,
        "rf_power": rf_power(ux_opt, uy_opt, config.dt),
    }
    write_json(run_dir / "summary.json", summary)

    np.savez_compressed(
        run_dir / "history.npz",
        x_hist=result.history_x,
        j_hist=result.history_j,
        iter_hist=result.history_iter,
    )
    np.savez_compressed(
        run_dir / "final.npz",
        x_opt=result.x_opt,
        ux_opt=ux_opt,
        uy_opt=uy_opt,
        r_opt=r_opt,
        theta_opt=theta_opt,
    )

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "numpy": get_package_version("numpy"),
        "scipy": get_package_version("scipy"),
        "numba": get_package_version("numba"),
        "git_commit": get_git_hash(Path.cwd()),
    }
    write_json(run_dir / "meta.json", meta)

    return run_id


@dataclass
class RunRecord:
    run_id: str
    created_at: str | None
    success: bool | None
    j_final: float | None
    n_iter: int | None
    nt_pulse: int | None
    offsets_n: int | None
    b1_n: int | None
    path: Path


@dataclass
class LoadedRun:
    run_id: str
    config: dict[str, Any]
    summary: dict[str, Any]
    meta: dict[str, Any]
    history: dict[str, np.ndarray]
    final: dict[str, np.ndarray]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return _read_json(path)
    except (OSError, json.JSONDecodeError):
        return {}


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def _coerce_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
    return bool(value)


def _coerce_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def list_runs(runs_root: str | Path = "runs") -> list[RunRecord]:
    root = Path(runs_root)
    if not root.exists():
        return []

    records: list[RunRecord] = []
    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir():
            continue
        summary = _safe_read_json(run_dir / "summary.json")
        config = _safe_read_json(run_dir / "config.json")
        meta = _safe_read_json(run_dir / "meta.json")
        if not summary and not config and not meta:
            continue

        record = RunRecord(
            run_id=run_dir.name,
            created_at=meta.get("created_utc"),
            success=_coerce_bool(summary.get("success")),
            j_final=_coerce_float(summary.get("j_final")),
            n_iter=_coerce_int(summary.get("n_iter")),
            nt_pulse=_coerce_int(config.get("nt_pulse")),
            offsets_n=_coerce_int(config.get("offsets_n")),
            b1_n=_coerce_int(config.get("b1_n")),
            path=run_dir,
        )
        records.append(record)

    return records


def load_run(runs_root: str | Path, run_id: str) -> LoadedRun:
    run_dir = Path(runs_root) / run_id
    config = _read_json(run_dir / "config.json")
    summary = _read_json(run_dir / "summary.json")
    meta = _read_json(run_dir / "meta.json")
    history = _load_npz(run_dir / "history.npz")
    final = _load_npz(run_dir / "final.npz")
    return LoadedRun(
        run_id=run_id,
        config=config,
        summary=summary,
        meta=meta,
        history=history,
        final=final,
    )
