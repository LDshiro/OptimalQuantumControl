from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from refocus_opt.autodiff import objective_and_grad_autodiff  # noqa: E402
from refocus_opt.numba_kernels import objective_grad_nb  # noqa: E402


@dataclass(frozen=True)
class Case:
    name: str
    nt_pulse: int
    dt: float
    t_dephase: float
    offsets_min: float
    offsets_max: float
    offsets_n: int
    b1_min: float
    b1_max: float
    b1_n: int
    lam_rf: float
    lam_s: float
    target: tuple[float, float, float]
    seed: int = 0
    x_scale: float = 0.5


def _build_grid(case: Case) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.linspace(case.offsets_min, case.offsets_max, case.offsets_n)
    b1_scales = np.linspace(case.b1_min, case.b1_max, case.b1_n)
    offsets_all = np.repeat(offsets, b1_scales.size)
    b1_all = np.tile(b1_scales, offsets.size)
    return offsets_all, b1_all


def _compare_case(case: Case) -> dict[str, float]:
    offsets_all, b1_all = _build_grid(case)
    rng = np.random.default_rng(case.seed)
    x = rng.normal(scale=case.x_scale, size=2 * case.nt_pulse)
    target = np.array(case.target, dtype=float)

    objective_grad_nb(
        x,
        offsets_all,
        b1_all,
        case.dt,
        case.t_dephase,
        case.lam_rf,
        case.lam_s,
        target,
    )
    objective_and_grad_autodiff(
        x,
        offsets_all,
        b1_all,
        case.dt,
        case.t_dephase,
        case.lam_rf,
        case.lam_s,
        target,
    )

    j_an, g_an = objective_grad_nb(
        x,
        offsets_all,
        b1_all,
        case.dt,
        case.t_dephase,
        case.lam_rf,
        case.lam_s,
        target,
    )
    j_ad, g_ad = objective_and_grad_autodiff(
        x,
        offsets_all,
        b1_all,
        case.dt,
        case.t_dephase,
        case.lam_rf,
        case.lam_s,
        target,
    )

    g_diff = g_ad - g_an
    g_norm_ad = float(np.linalg.norm(g_ad))
    g_norm_an = float(np.linalg.norm(g_an))
    denom = max(1.0, g_norm_ad, g_norm_an)
    rel_l2 = float(np.linalg.norm(g_diff) / denom)
    max_abs = float(np.max(np.abs(g_diff)))
    max_rel = float(
        np.max(np.abs(g_diff) / np.maximum(1.0, np.abs(g_ad), np.abs(g_an)))
    )

    j_denom = max(1.0, abs(j_ad), abs(j_an))
    j_rel = float(abs(j_ad - j_an) / j_denom)

    return {
        "j_ad": float(j_ad),
        "j_an": float(j_an),
        "j_rel": j_rel,
        "g_rel_l2": rel_l2,
        "g_max_abs": max_abs,
        "g_max_rel": max_rel,
    }


def main() -> int:
    cases = [
        Case(
            name="small_default",
            nt_pulse=20,
            dt=0.02,
            t_dephase=0.1,
            offsets_min=-1.0,
            offsets_max=1.0,
            offsets_n=3,
            b1_min=0.9,
            b1_max=1.1,
            b1_n=2,
            lam_rf=1e-3,
            lam_s=0.0,
            target=(-1.0, 0.0, 0.0),
            seed=0,
        ),
        Case(
            name="more_offsets",
            nt_pulse=30,
            dt=0.01,
            t_dephase=0.08,
            offsets_min=-1.5,
            offsets_max=1.5,
            offsets_n=5,
            b1_min=0.85,
            b1_max=1.15,
            b1_n=3,
            lam_rf=1e-4,
            lam_s=0.0,
            target=(-1.0, 0.0, 0.0),
            seed=1,
        ),
        Case(
            name="target_tilted",
            nt_pulse=24,
            dt=0.015,
            t_dephase=0.05,
            offsets_min=-0.8,
            offsets_max=0.8,
            offsets_n=4,
            b1_min=0.9,
            b1_max=1.1,
            b1_n=3,
            lam_rf=0.0,
            lam_s=0.0,
            target=(-0.5, 0.2, 0.1),
            seed=2,
        ),
        Case(
            name="longer_pulse",
            nt_pulse=60,
            dt=0.005,
            t_dephase=0.05,
            offsets_min=-2.0,
            offsets_max=2.0,
            offsets_n=5,
            b1_min=0.9,
            b1_max=1.1,
            b1_n=3,
            lam_rf=1e-6,
            lam_s=0.0,
            target=(-1.0, 0.0, 0.0),
            seed=3,
        ),
        Case(
            name="wider_b1",
            nt_pulse=40,
            dt=0.008,
            t_dephase=0.06,
            offsets_min=-1.2,
            offsets_max=1.2,
            offsets_n=4,
            b1_min=0.8,
            b1_max=1.2,
            b1_n=4,
            lam_rf=1e-5,
            lam_s=0.0,
            target=(-1.0, 0.0, 0.0),
            seed=4,
        ),
        Case(
            name="tiny_dt",
            nt_pulse=50,
            dt=0.003,
            t_dephase=0.03,
            offsets_min=-1.0,
            offsets_max=1.0,
            offsets_n=3,
            b1_min=0.9,
            b1_max=1.1,
            b1_n=2,
            lam_rf=1e-4,
            lam_s=0.0,
            target=(-1.0, 0.0, 0.0),
            seed=5,
        ),
    ]

    print("case,j_rel,g_rel_l2,g_max_rel,g_max_abs")
    for case in cases:
        stats = _compare_case(case)
        print(
            f"{case.name},"
            f"{stats['j_rel']:.3e},"
            f"{stats['g_rel_l2']:.3e},"
            f"{stats['g_max_rel']:.3e},"
            f"{stats['g_max_abs']:.3e}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
