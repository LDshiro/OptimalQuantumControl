from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def test_parse_control_polar() -> None:
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    from refocus_opt.eval import parse_control_from_x

    nt = 5
    r = np.linspace(0.1, 1.0, nt)
    theta = np.linspace(-np.pi, np.pi, nt)
    x = np.concatenate([r, theta])
    config = {"nt_pulse": nt, "control_mode": "polar"}

    control = parse_control_from_x(config, x)
    b1x = control["b1x_base_pulse"]
    b1y = control["b1y_base_pulse"]

    assert b1x.shape == (nt,)
    assert b1y.shape == (nt,)
    assert np.allclose(b1x, r * np.cos(theta))
    assert np.allclose(b1y, r * np.sin(theta))


def test_parse_control_cartesian_reconstructs_r_theta() -> None:
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    from refocus_opt.eval import parse_control_from_x

    nt = 6
    ux = np.linspace(-0.5, 0.5, nt)
    uy = np.linspace(0.2, -0.2, nt)
    x = np.concatenate([ux, uy])
    config = {"nt_pulse": nt, "control_mode": "cartesian"}

    control = parse_control_from_x(config, x)
    b1x = control["b1x_base_pulse"]
    b1y = control["b1y_base_pulse"]
    r = control["r"]
    theta = control["theta"]

    assert b1x.shape == (nt,)
    assert b1y.shape == (nt,)
    assert r.shape == (nt,)
    assert theta.shape == (nt,)
    assert np.all(r >= 0.0)
    assert np.allclose(r, np.sqrt(ux * ux + uy * uy))
    assert np.allclose(b1x, ux)
    assert np.allclose(b1y, uy)
