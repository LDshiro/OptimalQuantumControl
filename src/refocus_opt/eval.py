from __future__ import annotations

from typing import Any

import numpy as np

from .numba_kernels import forward_bloch_refocus_nb, objective_grad_nb
from .utils import ux_uy_to_r_theta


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


def build_spin_ensemble_from_config_dict(
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    offsets_all, b1_all, offsets, b1_scales = build_spin_ensemble(config)
    return {
        "offsets": offsets,
        "b1_scales": b1_scales,
        "offsets_all": offsets_all,
        "b1_all": b1_all,
    }


def parse_control_from_x(
    config: dict[str, Any],
    x: np.ndarray,
    *,
    mode_hint: str | None = None,
) -> dict[str, np.ndarray]:
    nt_pulse = int(config["nt_pulse"])
    x = np.asarray(x, dtype=float)
    expected = 2 * nt_pulse
    if x.size != expected:
        raise ValueError(f"x must have length {expected}, got {x.size}.")

    mode = str(config.get("control_mode", "")).strip().lower()
    if not mode and mode_hint is not None:
        mode = str(mode_hint).strip().lower()
    if not mode:
        mode = "polar"
    if mode not in {"polar", "cartesian"}:
        raise ValueError(f"Unknown control_mode: {mode}")

    first = x[:nt_pulse]
    second = x[nt_pulse:]
    if mode == "polar":
        r = first
        theta = second
        b1x_base_pulse = r * np.cos(theta)
        b1y_base_pulse = r * np.sin(theta)
    else:
        b1x_base_pulse = first
        b1y_base_pulse = second
        r, theta = ux_uy_to_r_theta(b1x_base_pulse, b1y_base_pulse)

    return {
        "b1x_base_pulse": b1x_base_pulse,
        "b1y_base_pulse": b1y_base_pulse,
        "r": r,
        "theta": theta,
    }


def _split_x(x_opt: np.ndarray, nt_pulse: int) -> tuple[np.ndarray, np.ndarray]:
    x_opt = np.asarray(x_opt, dtype=float)
    expected = 2 * nt_pulse
    if x_opt.size != expected:
        raise ValueError(f"x_opt must have length {expected}, got {x_opt.size}.")
    return x_opt[:nt_pulse], x_opt[nt_pulse:]


def _simulate_traj_subset(
    ux: np.ndarray,
    uy: np.ndarray,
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
        nt_total = ux.size + n_free
        return (
            np.zeros((0, nt_total + 1, 3), dtype=float),
            np.zeros((0, 2), dtype=float),
        )

    n_free = int(t_dephase / dt + 0.5)
    nt_total = ux.size + n_free
    traj = np.zeros((k, nt_total + 1, 3), dtype=float)
    params = np.zeros((k, 2), dtype=float)
    bx_base = np.zeros(nt_total, dtype=float)
    by_base = np.zeros(nt_total, dtype=float)
    for t in range(ux.size):
        bx_base[t] = ux[t]
        by_base[t] = uy[t]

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

    ux, uy = _split_x(x_opt, nt_pulse)
    m_final = forward_bloch_refocus_nb(
        ux,
        uy,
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
        ux,
        uy,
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


def _select_spin_indices(
    offsets_all: np.ndarray,
    b1_all: np.ndarray,
    max_spins: int,
    spin_strategy: str,
) -> np.ndarray:
    ns_total = int(offsets_all.size)
    if ns_total == 0 or max_spins <= 0:
        return np.zeros((0,), dtype=int)

    if spin_strategy == "first":
        return np.arange(min(max_spins, ns_total), dtype=int)

    if spin_strategy != "grid_corners":
        raise ValueError(f"Unknown spin_strategy: {spin_strategy}")

    offsets = np.unique(offsets_all)
    b1_scales = np.unique(b1_all)
    if offsets.size == 0 or b1_scales.size == 0:
        return np.zeros((0,), dtype=int)

    def _pick_values(values: np.ndarray) -> list[float]:
        if values.size == 1:
            return [float(values[0])]
        mid = int(values.size // 2)
        indices = [0, mid, values.size - 1]
        return [float(values[i]) for i in dict.fromkeys(indices)]

    offset_vals = _pick_values(offsets)
    b1_vals = _pick_values(b1_scales)

    indices: list[int] = []
    seen = set()
    for off in offset_vals:
        for b1 in b1_vals:
            mask = (offsets_all == off) & (b1_all == b1)
            hits = np.flatnonzero(mask)
            if hits.size == 0:
                continue
            idx = int(hits[0])
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
            if len(indices) >= max_spins:
                break
        if len(indices) >= max_spins:
            break

    if len(indices) < min(max_spins, ns_total):
        for idx in range(ns_total):
            if idx in seen:
                continue
            indices.append(int(idx))
            if len(indices) >= max_spins:
                break

    return np.asarray(indices, dtype=int)


def _simulate_traj_subset_base(
    b1x_base_pulse: np.ndarray,
    b1y_base_pulse: np.ndarray,
    offsets_sub: np.ndarray,
    b1_sub: np.ndarray,
    dt: float,
    t_dephase: float,
) -> tuple[np.ndarray, np.ndarray]:
    k = int(offsets_sub.size)
    if k == 0:
        n_free = int(t_dephase / dt + 0.5)
        nt_total = int(b1x_base_pulse.size) + n_free
        return (
            np.zeros((0, nt_total + 1, 3), dtype=float),
            np.zeros((0, 2), dtype=float),
        )

    n_free = int(t_dephase / dt + 0.5)
    nt_total = int(b1x_base_pulse.size) + n_free
    traj = np.zeros((k, nt_total + 1, 3), dtype=float)
    params = np.zeros((k, 2), dtype=float)
    bx_base = np.zeros(nt_total, dtype=float)
    by_base = np.zeros(nt_total, dtype=float)
    bx_base[: b1x_base_pulse.size] = b1x_base_pulse
    by_base[: b1y_base_pulse.size] = b1y_base_pulse

    for i in range(k):
        offset = float(offsets_sub[i])
        b1 = float(b1_sub[i])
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


def simulate_traj_subset(
    config: dict[str, Any],
    b1x_base_pulse: np.ndarray,
    b1y_base_pulse: np.ndarray,
    offsets_all: np.ndarray,
    b1_all: np.ndarray,
    *,
    max_spins: int = 15,
    time_downsample: int = 5,
    spin_strategy: str = "grid_corners",
) -> dict[str, np.ndarray]:
    dt = float(config["dt"])
    t_dephase = float(config["t_dephase"])
    max_spins = int(max_spins)
    time_downsample = max(1, int(time_downsample))

    spin_indices = _select_spin_indices(
        offsets_all, b1_all, max_spins=max_spins, spin_strategy=spin_strategy
    )
    offsets_sub = offsets_all[spin_indices]
    b1_sub = b1_all[spin_indices]

    traj_full, traj_params = _simulate_traj_subset_base(
        b1x_base_pulse,
        b1y_base_pulse,
        offsets_sub,
        b1_sub,
        dt,
        t_dephase,
    )
    traj = traj_full[:, ::time_downsample, :]

    m_final = forward_bloch_refocus_nb(
        b1x_base_pulse,
        b1y_base_pulse,
        offsets_sub,
        b1_sub,
        dt,
        t_dephase,
    )
    nt_total = traj_full.shape[1] - 1
    time_indices = np.arange(0, nt_total + 1, time_downsample, dtype=int)

    return {
        "traj": traj,
        "traj_params": traj_params,
        "time_index_map": {"stride": time_downsample, "indices": time_indices},
        "M_final": m_final,
        "spin_indices": spin_indices,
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
        0.0,
        target,
    )
