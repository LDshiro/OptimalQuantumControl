from __future__ import annotations

from typing import Any

import numpy as np

from .numba_kernels import forward_bloch_refocus_nb, objective_grad_nb


def build_spin_ensemble(
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    offsets_min = float(config["offsets_min"])
    offsets_max = float(config["offsets_max"])
    offsets_n = int(config["offsets_n"])
    b1_min = float(config["b1_min"])
    b1_max = float(config["b1_max"])
    b1_n = int(config["b1_n"])

    offsets = np.linspace(offsets_min, offsets_max, offsets_n, dtype=float)
    b1_scales = np.linspace(b1_min, b1_max, b1_n, dtype=float)
    offsets_all = np.repeat(offsets, b1_n)
    b1_all = np.tile(b1_scales, offsets_n)
    return offsets_all, b1_all, offsets, b1_scales


def _split_x(x_opt: np.ndarray, nt_pulse: int) -> tuple[np.ndarray, np.ndarray]:
    x_opt = np.asarray(x_opt, dtype=float)
    expected = 2 * nt_pulse
    if x_opt.size != expected:
        raise ValueError(f"x_opt must have length {expected}, got {x_opt.size}.")
    return x_opt[:nt_pulse], x_opt[nt_pulse:]


def _simulate_traj_subset(
    r: np.ndarray,
    theta: np.ndarray,
    offsets_all: np.ndarray,
    b1_all: np.ndarray,
    dt: float,
    t_dephase: float,
    max_traj_spins: int,
) -> tuple[np.ndarray, np.ndarray]:
    ns_total = offsets_all.size
    k = int(max(0, min(max_traj_spins, ns_total)))
    if k == 0:
        n_free = int(t_dephase / dt + 0.5)
        nt_total = r.size + n_free
        return (
            np.zeros((0, nt_total + 1, 3), dtype=float),
            np.zeros((0, 2), dtype=float),
        )

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    n_free = int(t_dephase / dt + 0.5)
    nt_total = r.size + n_free
    traj = np.zeros((k, nt_total + 1, 3), dtype=float)
    params = np.zeros((k, 2), dtype=float)
    bx_base = np.zeros(nt_total, dtype=float)
    by_base = np.zeros(nt_total, dtype=float)
    for t in range(r.size):
        bx_base[t] = r[t] * cos_t[t]
        by_base[t] = r[t] * sin_t[t]

    for i in range(k):
        offset = offsets_all[i]
        b1 = b1_all[i]
        params[i, 0] = offset
        params[i, 1] = b1

        angle = offset * t_dephase
        mx = np.cos(angle)
        my = np.sin(angle)
        mz = 0.0
        traj[i, 0, 0] = mx
        traj[i, 0, 1] = my
        traj[i, 0, 2] = mz

        for t in range(nt_total):
            bx = b1 * bx_base[t]
            by = b1 * by_base[t]
            bz = offset
            cx = by * mz - bz * my
            cy = bz * mx - bx * mz
            cz = bx * my - by * mx
            mx = mx + dt * cx
            my = my + dt * cy
            mz = mz + dt * cz
            traj[i, t + 1, 0] = mx
            traj[i, t + 1, 1] = my
            traj[i, t + 1, 2] = mz

    return traj, params


def simulate_final_and_traj(
    config: dict[str, Any],
    x_opt: np.ndarray,
    max_traj_spins: int = 15,
    traj_offsets_min: float | None = None,
    traj_offsets_max: float | None = None,
    traj_offsets_n: int | None = None,
    traj_b1_min: float | None = None,
    traj_b1_max: float | None = None,
    traj_b1_n: int | None = None,
) -> dict[str, np.ndarray]:
    offsets_all, b1_all, offsets, b1_scales = build_spin_ensemble(config)
    nt_pulse = int(config["nt_pulse"])
    dt = float(config["dt"])
    t_dephase = float(config["t_dephase"])

    r, theta = _split_x(x_opt, nt_pulse)
    m_final = forward_bloch_refocus_nb(
        r,
        theta,
        offsets_all,
        b1_all,
        dt,
        t_dephase,
    )
    traj_config = {
        "offsets_min": float(
            config["offsets_min"] if traj_offsets_min is None else traj_offsets_min
        ),
        "offsets_max": float(
            config["offsets_max"] if traj_offsets_max is None else traj_offsets_max
        ),
        "offsets_n": int(
            config["offsets_n"] if traj_offsets_n is None else traj_offsets_n
        ),
        "b1_min": float(config["b1_min"] if traj_b1_min is None else traj_b1_min),
        "b1_max": float(config["b1_max"] if traj_b1_max is None else traj_b1_max),
        "b1_n": int(config["b1_n"] if traj_b1_n is None else traj_b1_n),
    }
    traj_offsets_all, traj_b1_all, traj_offsets, traj_b1_scales = build_spin_ensemble(
        traj_config
    )
    traj_subset, traj_params = _simulate_traj_subset(
        r,
        theta,
        traj_offsets_all,
        traj_b1_all,
        dt,
        t_dephase,
        max_traj_spins,
    )
    return {
        "M_final": m_final,
        "offsets_all": offsets_all,
        "b1_all": b1_all,
        "offsets": offsets,
        "b1_scales": b1_scales,
        "traj_subset": traj_subset,
        "traj_subset_params": traj_params,
        "traj_offsets": traj_offsets,
        "traj_b1_scales": traj_b1_scales,
    }


def warmup() -> None:
    config = {
        "nt_pulse": 2,
        "dt": 0.01,
        "t_dephase": 0.02,
        "offsets_min": -0.1,
        "offsets_max": 0.1,
        "offsets_n": 2,
        "b1_min": 0.9,
        "b1_max": 1.1,
        "b1_n": 2,
    }
    offsets_all, b1_all, _offsets, _b1_scales = build_spin_ensemble(config)
    x = np.zeros(2 * int(config["nt_pulse"]), dtype=float)
    target = np.array([-1.0, 0.0, 0.0], dtype=float)
    objective_grad_nb(
        x,
        offsets_all,
        b1_all,
        float(config["dt"]),
        float(config["t_dephase"]),
        0.0,
        target,
    )
