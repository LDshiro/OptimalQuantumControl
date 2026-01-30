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
    r: np.ndarray,
    theta: np.ndarray,
    offsets_all: np.ndarray,
    b1_all: np.ndarray,
    dt: float,
    t_dephase: float,
) -> np.ndarray:
    nt = r.size
    n = offsets_all.size
    n_free = int(t_dephase / dt + 0.5)
    nt_total = nt + n_free
    final_states = np.zeros((n, 3), dtype=np.float64)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    bx_base = np.zeros(nt_total, dtype=np.float64)
    by_base = np.zeros(nt_total, dtype=np.float64)
    for k in range(nt):
        bx_base[k] = r[k] * cos_t[k]
        by_base[k] = r[k] * sin_t[k]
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
    target: np.ndarray,
) -> tuple[float, np.ndarray]:
    nt = x.size // 2
    r = x[:nt]
    theta = x[nt:]
    n = offsets_all.size
    n_free = int(t_dephase / dt + 0.5)
    nt_total = nt + n_free
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    bx_base = np.zeros(nt_total, dtype=np.float64)
    by_base = np.zeros(nt_total, dtype=np.float64)
    for k in range(nt):
        bx_base[k] = r[k] * cos_t[k]
        by_base[k] = r[k] * sin_t[k]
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
            rf_acc += r[k] * r[k]
        j_total += lam_rf * dt * rf_acc
    grad_r = np.zeros(nt, dtype=np.float64)
    grad_theta = np.zeros(nt, dtype=np.float64)
    scale = 2.0 * lam_rf * dt
    for k in range(nt):
        gm_bx = g_b1x[k]
        gm_by = g_b1y[k]
        c = cos_t[k]
        s = sin_t[k]
        rm = r[k]
        grad_r[k] = gm_bx * c + gm_by * s + scale * rm
        grad_theta[k] = -gm_bx * rm * s + gm_by * rm * c

    grad = np.empty(x.size, dtype=np.float64)
    for k in range(nt):
        grad[k] = grad_r[k]
        grad[nt + k] = grad_theta[k]
    return j_total, grad
