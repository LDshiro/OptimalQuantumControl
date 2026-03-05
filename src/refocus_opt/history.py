from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .run_store import LoadedRun


@dataclass(frozen=True)
class HistoryBundle:
    x_hist: np.ndarray
    iter_hist: np.ndarray
    j_hist: np.ndarray | None = None

    @property
    def n_frames(self) -> int:
        return int(self.x_hist.shape[0])

    def get_frame(self, index: int) -> tuple[int, np.ndarray]:
        if self.n_frames == 0:
            raise IndexError("HistoryBundle is empty.")
        idx = int(index)
        if idx < 0:
            idx = self.n_frames + idx
        if idx < 0 or idx >= self.n_frames:
            raise IndexError(f"index {index} out of range for {self.n_frames} frames.")
        iter_val = idx
        if self.iter_hist.size > idx:
            iter_val = int(self.iter_hist[idx])
        return iter_val, np.asarray(self.x_hist[idx], dtype=float)


def load_history_from_loaded_run(loaded_run: LoadedRun) -> HistoryBundle:
    history = loaded_run.history or {}
    x_hist = history.get("x_hist")
    if x_hist is None:
        x_hist = history.get("x_k")
    if x_hist is None:
        x_hist = history.get("x")
    if x_hist is None:
        x_hist = np.zeros((0, 0), dtype=float)
    x_hist = np.asarray(x_hist, dtype=float)
    if x_hist.ndim == 1:
        x_hist = x_hist.reshape(1, -1)

    k = int(x_hist.shape[0])
    iter_hist = history.get("iter_hist")
    if iter_hist is None:
        iter_hist = history.get("iter")
    if iter_hist is None:
        iter_hist = history.get("iters")
    if iter_hist is None:
        iter_hist_arr = np.arange(k, dtype=int)
    else:
        iter_hist_arr = np.asarray(iter_hist, dtype=int)
        if iter_hist_arr.size != k:
            iter_hist_arr = np.arange(k, dtype=int)

    j_hist = history.get("j_hist")
    if j_hist is None:
        j_hist_arr: np.ndarray | None = None
    else:
        j_hist_arr = np.asarray(j_hist, dtype=float)
        if j_hist_arr.size != k:
            j_hist_arr = None

    return HistoryBundle(
        x_hist=x_hist,
        iter_hist=iter_hist_arr,
        j_hist=j_hist_arr,
    )
