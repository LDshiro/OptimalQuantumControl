from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def test_save_run_creates_files(tmp_path: Path) -> None:
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    from refocus_opt import RefocusConfig
    from refocus_opt.optimize import OptimizationResult
    from refocus_opt.run_store import list_runs, load_run, save_run

    config = RefocusConfig(
        nt_pulse=4,
        dt=0.01,
        t_dephase=0.02,
        offsets_min=-1.0,
        offsets_max=1.0,
        offsets_n=2,
        b1_min=0.9,
        b1_max=1.1,
        b1_n=2,
        lam_rf=1e-3,
        lam_s=0.0,
        target=(-1.0, 0.0, 0.0),
        init_ux_value=1.0,
        init_ux_add=0.0,
        init_uy_value=0.0,
        init_uy_add=0.0,
        bound_ux_min=-2.0,
        bound_ux_max=2.0,
        bound_uy_min=-2.0,
        bound_uy_max=2.0,
        solver_maxiter=2,
        solver_ftol=1e-6,
        history_stride=1,
    )

    nt = config.nt_pulse
    x_opt = np.zeros(2 * nt, dtype=float)
    history_x = np.zeros((2, 2 * nt), dtype=float)
    history_j = np.array([1.0, 0.5], dtype=float)
    history_iter = np.array([1, 2], dtype=int)

    result = OptimizationResult(
        x_opt=x_opt,
        success=True,
        message="ok",
        n_iter=2,
        j_final=0.5,
        history_x=history_x,
        history_j=history_j,
        history_iter=history_iter,
    )

    run_id = save_run(config, result, runs_root=tmp_path)
    run_dir = tmp_path / run_id
    assert run_dir.is_dir()

    expected = {"config.json", "summary.json", "history.npz", "final.npz", "meta.json"}
    files = {path.name for path in run_dir.iterdir()}
    assert expected.issubset(files)

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    for key in ("success", "message", "n_iter", "j_final", "rf_power"):
        assert key in summary

    records = list_runs(tmp_path)
    assert any(record.run_id == run_id for record in records)

    loaded = load_run(tmp_path, run_id)
    assert loaded.config
    assert loaded.summary
    assert loaded.meta
    assert loaded.history
    assert loaded.final
    assert "ux_opt" in loaded.final
    assert "uy_opt" in loaded.final
    assert "r_opt" in loaded.final
    assert "theta_opt" in loaded.final
