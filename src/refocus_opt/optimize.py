from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .autodiff import objective_and_grad_autodiff
from .config import RefocusConfig
from .grid import make_grid
from .numba_kernels import objective_grad_nb
from .progress import ProgressLogger, utc_now
from .utils import build_bounds, initial_guess, rf_power, split_x, ux_uy_to_r_theta


@dataclass
class OptimizationResult:
    x_opt: np.ndarray
    success: bool
    message: str
    n_iter: int
    j_final: float
    history_x: np.ndarray
    history_j: np.ndarray
    history_iter: np.ndarray

    @property
    def ux_opt(self) -> np.ndarray:
        return split_x(self.x_opt, self.x_opt.size // 2)[0]

    @property
    def uy_opt(self) -> np.ndarray:
        return split_x(self.x_opt, self.x_opt.size // 2)[1]

    @property
    def r_opt(self) -> np.ndarray:
        ux, uy = split_x(self.x_opt, self.x_opt.size // 2)
        return ux_uy_to_r_theta(ux, uy)[0]

    @property
    def theta_opt(self) -> np.ndarray:
        ux, uy = split_x(self.x_opt, self.x_opt.size // 2)
        return ux_uy_to_r_theta(ux, uy)[1]


def run_optimization(
    config: RefocusConfig,
    progress_logger: ProgressLogger | None = None,
    grad_method: str = "analytic",
    autodiff_jit: bool = False,
    opt_method: str = "L-BFGS",
) -> OptimizationResult:
    grid = make_grid(config)
    x0 = initial_guess(config)
    bounds = build_bounds(config)
    target = np.asarray(config.target, dtype=float)

    history_x: list[np.ndarray] = []
    history_j: list[float] = []
    history_iter: list[int] = []
    stride = max(1, config.history_stride)
    iter_count = 0
    last_x: np.ndarray | None = None
    last_j: float | None = None

    if grad_method == "analytic":

        def objective_fn(x: np.ndarray) -> tuple[float, np.ndarray]:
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

    elif grad_method == "autodiff":

        def objective_fn(x: np.ndarray) -> tuple[float, np.ndarray]:
            return objective_and_grad_autodiff(
                x,
                grid.offsets_all,
                grid.b1_all,
                config.dt,
                config.t_dephase,
                config.lam_rf,
                config.lam_s,
                target,
                jit=autodiff_jit,
            )

    else:
        raise ValueError(f"Unknown grad_method: {grad_method}")

    def callback(xk: np.ndarray) -> None:
        nonlocal iter_count, last_j, last_x
        iter_count += 1
        if progress_logger is not None and progress_logger.cancel_requested():
            raise RuntimeError("canceled")
        if iter_count % stride != 0:
            return
        if last_x is not None and last_j is not None and np.allclose(xk, last_x):
            value = last_j
        else:
            value, _grad = objective_fn(xk)
            last_x = np.asarray(xk, dtype=float).copy()
            last_j = float(value)
        xk_copy = np.asarray(xk, dtype=float).copy()
        history_x.append(xk_copy)
        history_j.append(float(value))
        history_iter.append(iter_count)
        if progress_logger is not None:
            ux_k, uy_k = split_x(xk_copy, config.nt_pulse)
            rf = rf_power(ux_k, uy_k, config.dt)
            progress_logger.append_progress(
                {
                    "iter": iter_count,
                    "j": float(value),
                    "rf_power": rf,
                    "timestamp": utc_now(),
                }
            )
            progress_logger.write_status(
                state="running",
                iter=iter_count,
                j=float(value),
            )
            print(
                f"[iter {iter_count}] J={float(value):.6g} rf_power={rf:.6g}",
                flush=True,
            )

    def fun(x: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal last_j, last_x
        value, grad = objective_fn(x)
        last_x = np.asarray(x, dtype=float).copy()
        last_j = float(value)
        return value, grad

    method = opt_method.strip().upper()
    if method not in {"L-BFGS", "BFGS"}:
        raise ValueError(f"Unknown opt_method: {opt_method}")
    scipy_method = "L-BFGS-B" if method == "L-BFGS" else "BFGS"
    use_bounds = scipy_method == "L-BFGS-B"

    result = minimize(
        fun,
        x0,
        method=scipy_method,
        jac=True,
        bounds=bounds if use_bounds else None,
        options={
            "maxiter": config.solver_maxiter,
            "ftol": config.solver_ftol,
            "gtol": 1e-12,
        },
        callback=callback,
    )

    if history_x:
        history_x_arr = np.stack(history_x, axis=0)
    else:
        history_x_arr = np.empty((0, x0.size), dtype=float)
    history_j_arr = np.asarray(history_j, dtype=float)
    history_iter_arr = np.asarray(history_iter, dtype=int)

    x_opt = np.asarray(result.x, dtype=float)
    j_final = float(result.fun) if result.fun is not None else float("nan")
    n_iter = int(getattr(result, "nit", iter_count))
    return OptimizationResult(
        x_opt=x_opt,
        success=bool(result.success),
        message=str(result.message),
        n_iter=n_iter,
        j_final=j_final,
        history_x=history_x_arr,
        history_j=history_j_arr,
        history_iter=history_iter_arr,
    )
