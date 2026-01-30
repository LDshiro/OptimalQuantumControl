from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RefocusConfig


@dataclass(frozen=True)
class RefocusGrid:
    offsets: np.ndarray
    b1_scales: np.ndarray
    offsets_all: np.ndarray
    b1_all: np.ndarray


def make_grid(config: RefocusConfig) -> RefocusGrid:
    offsets = np.linspace(
        config.offsets_min,
        config.offsets_max,
        config.offsets_n,
        dtype=float,
    )
    b1_scales = np.linspace(
        config.b1_min,
        config.b1_max,
        config.b1_n,
        dtype=float,
    )
    offsets_all = np.repeat(offsets, config.b1_n)
    b1_all = np.tile(b1_scales, config.offsets_n)
    return RefocusGrid(
        offsets=offsets,
        b1_scales=b1_scales,
        offsets_all=offsets_all,
        b1_all=b1_all,
    )
