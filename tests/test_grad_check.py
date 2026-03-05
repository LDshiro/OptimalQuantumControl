from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def _make_inputs() -> (
    tuple[int, float, float, np.ndarray, np.ndarray, float, float, np.ndarray]
):
    nt_pulse = 40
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


def test_objective_grad_matches_fd() -> None:
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    from refocus_opt.numba_kernels import objective_grad_nb

    nt_pulse, dt, t_dephase, offsets_all, b1_all, lam_rf, lam_s, target = _make_inputs()
    rng = np.random.default_rng(0)
    x = rng.normal(scale=0.5, size=2 * nt_pulse)

    objective_grad_nb(x, offsets_all, b1_all, dt, t_dephase, lam_rf, lam_s, target)
    _value, grad = objective_grad_nb(
        x, offsets_all, b1_all, dt, t_dephase, lam_rf, lam_s, target
    )

    eps = 1e-6
    idxs = rng.choice(x.size, size=6, replace=False)
    for idx in idxs:
        x_p = x.copy()
        x_m = x.copy()
        x_p[idx] += eps
        x_m[idx] -= eps
        f_p, _ = objective_grad_nb(
            x_p, offsets_all, b1_all, dt, t_dephase, lam_rf, lam_s, target
        )
        f_m, _ = objective_grad_nb(
            x_m, offsets_all, b1_all, dt, t_dephase, lam_rf, lam_s, target
        )
        fd = (f_p - f_m) / (2.0 * eps)
        denom = max(1.0, abs(fd), abs(grad[idx]))
        rel_err = abs(fd - grad[idx]) / denom
        assert rel_err < 1e-3


def test_taylor_remainder_scales_quadratically() -> None:
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    from refocus_opt.numba_kernels import objective_grad_nb

    nt_pulse, dt, t_dephase, offsets_all, b1_all, lam_rf, lam_s, target = _make_inputs()
    rng = np.random.default_rng(42)
    x = rng.normal(scale=0.5, size=2 * nt_pulse)
    p = rng.normal(scale=0.5, size=x.size)
    p = p / max(1e-12, np.linalg.norm(p))

    j0, grad = objective_grad_nb(
        x, offsets_all, b1_all, dt, t_dephase, lam_rf, lam_s, target
    )
    alphas = np.array([1e-1, 5e-2, 2e-2, 1e-2], dtype=float)
    remainders = []
    for alpha in alphas:
        j_alpha, _ = objective_grad_nb(
            x + alpha * p,
            offsets_all,
            b1_all,
            dt,
            t_dephase,
            lam_rf,
            lam_s,
            target,
        )
        linear = j0 + alpha * float(np.dot(grad, p))
        remainders.append(abs(j_alpha - linear))
    remainders = np.asarray(remainders, dtype=float)
    scaled = remainders / (alphas * alphas)
    ratio = float(np.max(scaled) / np.max([np.min(scaled), 1e-12]))
    assert ratio < 8.0
