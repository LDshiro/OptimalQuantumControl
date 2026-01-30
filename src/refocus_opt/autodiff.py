from __future__ import annotations

from typing import Any

import numpy as np

from .config import RefocusConfig
from .grid import make_grid, RefocusGrid

_JAX_READY = False


def _ensure_jax() -> tuple[Any, Any]:
    global _JAX_READY
    import jax

    if not _JAX_READY:
        jax.config.update("jax_enable_x64", True)
        _JAX_READY = True
    import jax.numpy as jnp

    return jax, jnp


def _objective_value_jax(
    x: Any,
    offsets_all: Any,
    b1_all: Any,
    dt: float,
    t_dephase: float,
    lam_rf: float,
    target: Any,
) -> Any:
    _jax, jnp = _ensure_jax()
    x = jnp.asarray(x, dtype=jnp.float64)
    offsets_all = jnp.asarray(offsets_all, dtype=jnp.float64)
    b1_all = jnp.asarray(b1_all, dtype=jnp.float64)
    target = jnp.asarray(target, dtype=jnp.float64)

    nt = x.shape[0] // 2
    r = x[:nt]
    theta = x[nt:]
    cos_t = jnp.cos(theta)
    sin_t = jnp.sin(theta)

    n_free = int(t_dephase / dt + 0.5)
    nt_total = int(nt) + n_free

    bx_base = jnp.zeros((nt_total,), dtype=jnp.float64)
    by_base = jnp.zeros((nt_total,), dtype=jnp.float64)
    bx_base = bx_base.at[:nt].set(r * cos_t)
    by_base = by_base.at[:nt].set(r * sin_t)

    angle = offsets_all * t_dephase
    mx = jnp.cos(angle)
    my = jnp.sin(angle)
    mz = jnp.zeros_like(mx)

    for k in range(nt_total):
        bx = b1_all * bx_base[k]
        by = b1_all * by_base[k]
        bz = offsets_all
        cx = by * mz - bz * my
        cy = bz * mx - bx * mz
        cz = bx * my - by * mx
        mx = mx + dt * cx
        my = my + dt * cy
        mz = mz + dt * cz

    dx = mx - target[0]
    dy = my - target[1]
    dz = mz - target[2]
    j_state = 0.5 * jnp.sum(dx * dx + dy * dy + dz * dz)
    j_rf = lam_rf * dt * jnp.sum(r * r)
    return j_state + j_rf


def objective_and_grad_autodiff(
    x: np.ndarray,
    offsets_all: np.ndarray,
    b1_all: np.ndarray,
    dt: float,
    t_dephase: float,
    lam_rf: float,
    target: np.ndarray,
    *,
    jit: bool = False,
) -> tuple[float, np.ndarray]:
    jax, jnp = _ensure_jax()
    x_jax = jnp.asarray(x, dtype=jnp.float64)

    def objective(x_var: Any) -> Any:
        return _objective_value_jax(
            x_var, offsets_all, b1_all, dt, t_dephase, lam_rf, target
        )

    if jit:
        objective = jax.jit(objective)
        grad_fn = jax.jit(jax.grad(objective))
    else:
        grad_fn = jax.grad(objective)

    value = objective(x_jax)
    grad = grad_fn(x_jax)
    return float(value), np.asarray(grad)


def objective_and_grad_autodiff_config(
    x: np.ndarray,
    config: RefocusConfig,
    grid: RefocusGrid | None = None,
    *,
    jit: bool = False,
) -> tuple[float, np.ndarray]:
    if grid is None:
        grid = make_grid(config)
    target = np.asarray(config.target, dtype=float)
    return objective_and_grad_autodiff(
        x,
        grid.offsets_all,
        grid.b1_all,
        config.dt,
        config.t_dephase,
        config.lam_rf,
        target,
        jit=jit,
    )
