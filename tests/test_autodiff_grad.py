from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


def _make_inputs() -> (
    tuple[int, float, float, np.ndarray, np.ndarray, float, float, np.ndarray]
):
    nt_pulse = 20
    dt = 0.02
    t_dephase = 0.1
    offsets = np.linspace(-1.0, 1.0, 3, dtype=float)
    b1_scales = np.linspace(0.9, 1.1, 2, dtype=float)
    offsets_all = np.repeat(offsets, b1_scales.size)
    b1_all = np.tile(b1_scales, offsets.size)
    lam_rf = 1e-3
    lam_s = 1e-4
    target = np.array([-1.0, 0.0, 0.0], dtype=float)
    return nt_pulse, dt, t_dephase, offsets_all, b1_all, lam_rf, lam_s, target


def test_autodiff_matches_analytic() -> None:
    pytest.importorskip("jax")
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    from refocus_opt.autodiff import objective_and_grad_autodiff
    from refocus_opt.numba_kernels import objective_grad_nb

    nt_pulse, dt, t_dephase, offsets_all, b1_all, lam_rf, lam_s, target = _make_inputs()
    rng = np.random.default_rng(1)
    x = rng.normal(scale=0.5, size=2 * nt_pulse)

    value_ad, grad_ad = objective_and_grad_autodiff(
        x, offsets_all, b1_all, dt, t_dephase, lam_rf, lam_s, target
    )
    value_an, grad_an = objective_grad_nb(
        x, offsets_all, b1_all, dt, t_dephase, lam_rf, lam_s, target
    )

    denom = max(1.0, abs(value_ad), abs(value_an))
    rel_err = abs(value_ad - value_an) / denom
    assert rel_err < 1e-6

    idxs = rng.choice(x.size, size=8, replace=False)
    for idx in idxs:
        denom = max(1.0, abs(grad_ad[idx]), abs(grad_an[idx]))
        rel_err = abs(grad_ad[idx] - grad_an[idx]) / denom
        assert rel_err < 1e-4
