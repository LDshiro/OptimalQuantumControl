from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def test_build_bloch_figure_smoke() -> None:
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    from refocus_opt.viz_plotly import build_bloch_figure

    traj = np.zeros((2, 4, 3), dtype=float)
    traj[0, :, 0] = np.linspace(0.0, 1.0, 4)
    traj[1, :, 1] = np.linspace(0.0, -1.0, 4)

    fig = build_bloch_figure(traj, t_idx=0, vector_spin=0, downsample=1)
    assert fig is not None
