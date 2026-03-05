from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def test_history_bundle_iter_defaults_to_arange() -> None:
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    from refocus_opt.history import load_history_from_loaded_run
    from refocus_opt.run_store import LoadedRun

    x_hist = np.zeros((3, 4), dtype=float)
    loaded = LoadedRun(
        run_id="test",
        config={},
        summary={},
        meta={},
        history={"x_hist": x_hist},
        final={},
    )

    bundle = load_history_from_loaded_run(loaded)
    assert bundle.x_hist.shape == (3, 4)
    assert np.array_equal(bundle.iter_hist, np.arange(3, dtype=int))
    assert bundle.j_hist is None
