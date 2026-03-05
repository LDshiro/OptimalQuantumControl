from __future__ import annotations

import numpy as np

from .config import RefocusConfig
from .grid import make_grid, RefocusGrid
from .numba_kernels import (
    forward_bloch_refocus_nb,
    initial_dephased_states_nb,
    objective_grad_nb,
)
from .utils import split_x


def objective_and_grad(
    x: np.ndarray,
    config: RefocusConfig,
    grid: RefocusGrid | None = None,
) -> tuple[float, np.ndarray]:
    if grid is None:
        grid = make_grid(config)
    x = np.asarray(x, dtype=float)
    target = np.asarray(config.target, dtype=float)
    return objective_grad_nb(
        x,
        grid.offsets_all,
        grid.b1_all,
        config.dt,
        config.t_dephase,
        config.lam_rf,
        config.lam_s,
        target,
    )


def objective_value(
    x: np.ndarray,
    config: RefocusConfig,
    grid: RefocusGrid | None = None,
) -> float:
    value, _grad = objective_and_grad(x, config, grid)
    return float(value)


def forward_bloch_refocus(
    x: np.ndarray,
    config: RefocusConfig,
    grid: RefocusGrid | None = None,
) -> np.ndarray:
    if grid is None:
        grid = make_grid(config)
    x = np.asarray(x, dtype=float)
    ux, uy = split_x(x, config.nt_pulse)
    return forward_bloch_refocus_nb(
        ux,
        uy,
        grid.offsets_all,
        grid.b1_all,
        config.dt,
        config.t_dephase,
    )


def initial_dephased_states(offsets_all: np.ndarray, t_dephase: float) -> np.ndarray:
    offsets_all = np.asarray(offsets_all, dtype=float)
    return initial_dephased_states_nb(offsets_all, t_dephase)
