from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def initial_dephased_states_nb(offsets_all: np.ndarray, t_dephase: float) -> np.ndarray:
    n = offsets_all.size
    states = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        angle = offsets_all[i] * t_dephase
        states[i, 0] = np.cos(angle)
        states[i, 1] = np.sin(angle)
        states[i, 2] = 0.0
    return states


@njit(cache=True, fastmath=True)
def forward_bloch_refocus_nb(
    ux: np.ndarray,
    uy: np.ndarray,
    offsets_all: np.ndarray,
    b1_all: np.ndarray,
    dt: float,
    t_dephase: float,
) -> np.ndarray:
    nt = ux.size
    n = offsets_all.size
    n_free = int(t_dephase / dt + 0.5)
    nt_total = nt + n_free
    final_states = np.zeros((n, 3), dtype=np.float64)
    bx_base = np.zeros(nt_total, dtype=np.float64)
    by_base = np.zeros(nt_total, dtype=np.float64)
    for k in range(nt):
        bx_base[k] = ux[k]
        by_base[k] = uy[k]
    for i in range(n):
        angle = offsets_all[i] * t_dephase
        mx = np.cos(angle)
        my = np.sin(angle)
        mz = 0.0
        b1 = b1_all[i]
        bz = offsets_all[i]
        for k in range(nt_total):
            bx = b1 * bx_base[k]
            by = b1 * by_base[k]
            cx = by * mz - bz * my
            cy = bz * mx - bx * mz
            cz = bx * my - by * mx
            mx = mx + dt * cx
            my = my + dt * cy
            mz = mz + dt * cz
        final_states[i, 0] = mx
        final_states[i, 1] = my
        final_states[i, 2] = mz
    return final_states


@njit(cache=True, fastmath=True)
def objective_grad_nb(
    x: np.ndarray,
    offsets_all: np.ndarray,
    b1_all: np.ndarray,
    dt: float,
    t_dephase: float,
    lam_rf: float,
    lam_s: float,
    target: np.ndarray,
) -> tuple[float, np.ndarray]:
    nt = x.size // 2
    ux = x[:nt]
    uy = x[nt:]
    n = offsets_all.size
    n_free = int(t_dephase / dt + 0.5)
    nt_total = nt + n_free
    bx_base = np.zeros(nt_total, dtype=np.float64)
    by_base = np.zeros(nt_total, dtype=np.float64)
    for k in range(nt):
        bx_base[k] = ux[k]
        by_base[k] = uy[k]
    m = np.empty((nt_total + 1, 3), dtype=np.float64)
    g_b1x = np.zeros(nt_total, dtype=np.float64)
    g_b1y = np.zeros(nt_total, dtype=np.float64)
    j_total = 0.0

    for i in range(n):
        angle = offsets_all[i] * t_dephase
        m[0, 0] = np.cos(angle)
        m[0, 1] = np.sin(angle)
        m[0, 2] = 0.0
        b1 = b1_all[i]
        bz = offsets_all[i]
        for k in range(nt_total):
            bx = b1 * bx_base[k]
            by = b1 * by_base[k]
            mx = m[k, 0]
            my = m[k, 1]
            mz = m[k, 2]
            cx = by * mz - bz * my
            cy = bz * mx - bx * mz
            cz = bx * my - by * mx
            m[k + 1, 0] = mx + dt * cx
            m[k + 1, 1] = my + dt * cy
            m[k + 1, 2] = mz + dt * cz

        dx = m[nt_total, 0] - target[0]
        dy = m[nt_total, 1] - target[1]
        dz = m[nt_total, 2] - target[2]
        j_total += 0.5 * (dx * dx + dy * dy + dz * dz)

        lamx = dx
        lamy = dy
        lamz = dz
        for k in range(nt_total - 1, -1, -1):
            mx = m[k, 0]
            my = m[k, 1]
            mz = m[k, 2]

            g_b1x[k] += b1 * dt * (lamz * my - lamy * mz)
            g_b1y[k] += b1 * dt * (lamx * mz - lamz * mx)

            bx = b1 * bx_base[k]
            by = b1 * by_base[k]

            cbx = by * lamz - bz * lamy
            cby = bz * lamx - bx * lamz
            cbz = bx * lamy - by * lamx

            lamx = lamx - dt * cbx
            lamy = lamy - dt * cby
            lamz = lamz - dt * cbz

    if lam_rf != 0.0 and nt > 0:
        rf_acc = 0.0
        for k in range(nt):
            rf_acc += ux[k] * ux[k] + uy[k] * uy[k]
        j_total += lam_rf * dt * rf_acc
        scale = 2.0 * lam_rf * dt
        for k in range(nt):
            g_b1x[k] += scale * ux[k]
            g_b1y[k] += scale * uy[k]

    if lam_s != 0.0 and nt > 1:
        smooth_acc = 0.0
        coef = 2.0 * lam_s / dt
        for k in range(nt - 1):
            dx = ux[k + 1] - ux[k]
            dy = uy[k + 1] - uy[k]
            smooth_acc += dx * dx + dy * dy
            g_b1x[k] += -coef * dx
            g_b1x[k + 1] += coef * dx
            g_b1y[k] += -coef * dy
            g_b1y[k + 1] += coef * dy
        j_total += (lam_s / dt) * smooth_acc

    grad = np.empty(x.size, dtype=np.float64)
    for k in range(nt):
        grad[k] = g_b1x[k]
        grad[nt + k] = g_b1y[k]
    return j_total, grad
