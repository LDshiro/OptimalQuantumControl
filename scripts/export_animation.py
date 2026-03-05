from __future__ import annotations

import argparse
import sys
from pathlib import Path
from shutil import which
from typing import Iterable

import matplotlib
import numpy as np

# isort: off
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

# isort: on

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from refocus_opt import (  # noqa: E402
    build_spin_ensemble_from_config_dict,
    load_history_from_loaded_run,
    load_run,
    parse_control_from_x,
    simulate_traj_subset,
)
from refocus_opt.numba_kernels import forward_bloch_refocus_nb  # noqa: E402

BASE_TITLE = "Optimization process for refocusing pulses"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export optimization animations.")
    parser.add_argument("--runs-root", default="runs")
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--mode",
        choices=("rf", "bloch", "both"),
        default="both",
        help="Animation mode (default: both).",
    )
    parser.add_argument(
        "--control-mode",
        choices=("polar", "cartesian"),
        default="polar",
        help="Control mode hint (default: polar).",
    )
    parser.add_argument("--max-frames", type=int, default=80)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--max-spins", type=int, default=10)
    parser.add_argument("--time-downsample", type=int, default=10)
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (default: runs/<run_id>/artifacts).",
    )
    parser.add_argument(
        "--format",
        choices=("gif", "mp4"),
        default="gif",
        help="Output format (default: gif).",
    )
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument(
        "--bloch-trajectory",
        action="store_true",
        help="Show trajectories instead of only final points (heavy).",
    )
    return parser.parse_args()


def _build_frame_indices(n_frames: int, max_frames: int, frame_step: int) -> np.ndarray:
    if n_frames <= 0:
        return np.zeros((0,), dtype=int)
    step = max(1, int(frame_step))
    indices = np.arange(0, n_frames, step, dtype=int)
    if max_frames > 0 and indices.size > max_frames:
        pick = np.linspace(0, indices.size - 1, max_frames, dtype=int)
        indices = indices[pick]
    return np.unique(indices)


def _select_spin_indices(
    offsets_all: np.ndarray,
    b1_all: np.ndarray,
    max_spins: int,
    strategy: str = "grid_corners",
) -> np.ndarray:
    ns_total = int(offsets_all.size)
    if ns_total == 0 or max_spins <= 0:
        return np.zeros((0,), dtype=int)

    if strategy == "first":
        return np.arange(min(max_spins, ns_total), dtype=int)

    offsets = np.unique(offsets_all)
    b1_scales = np.unique(b1_all)
    if offsets.size == 0 or b1_scales.size == 0:
        return np.zeros((0,), dtype=int)

    def _pick(values: np.ndarray) -> list[float]:
        if values.size == 1:
            return [float(values[0])]
        mid = int(values.size // 2)
        return [float(values[0]), float(values[mid]), float(values[-1])]

    offset_vals = _pick(offsets)
    b1_vals = _pick(b1_scales)

    indices: list[int] = []
    seen = set()
    for off in offset_vals:
        for b1 in b1_vals:
            hits = np.flatnonzero((offsets_all == off) & (b1_all == b1))
            if hits.size == 0:
                continue
            idx = int(hits[0])
            if idx not in seen:
                indices.append(idx)
                seen.add(idx)
            if len(indices) >= max_spins:
                break
        if len(indices) >= max_spins:
            break

    if len(indices) < min(max_spins, ns_total):
        for idx in range(ns_total):
            if idx in seen:
                continue
            indices.append(int(idx))
            if len(indices) >= max_spins:
                break

    return np.asarray(indices, dtype=int)


def _setup_bloch_axes(
    ax: plt.Axes,
    *,
    elev: float = 20.0,
    azim: float = 35.0,
    dist: float = 2.5,
    view_lim: float = 1.02,
) -> None:
    ax.set_xlim(-view_lim, view_lim)
    ax.set_ylim(-view_lim, view_lim)
    ax.set_zlim(-view_lim, view_lim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    try:
        ax.set_box_aspect([1, 1, 1])
    except Exception:
        pass
    try:
        ax.view_init(elev=elev, azim=azim)
    except Exception:
        pass
    try:
        ax.dist = dist
    except Exception:
        pass

    u = np.linspace(0.0, 2.0 * np.pi, 60)
    latitudes = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 6)
    for lat in latitudes:
        r_xy = np.cos(lat)
        z = np.sin(lat)
        x = r_xy * np.cos(u)
        y = r_xy * np.sin(u)
        ax.plot(x, y, z, color="0.6", linewidth=0.8)

    v = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 60)
    longitudes = np.linspace(0.0, 2.0 * np.pi, 9, endpoint=False)
    for lon in longitudes:
        x = np.cos(v) * np.cos(lon)
        y = np.cos(v) * np.sin(lon)
        z = np.sin(v)
        ax.plot(x, y, z, color="0.6", linewidth=0.8)

    ax.plot([-1.1, 1.1], [0, 0], [0, 0], color="0.4", linewidth=1.0)
    ax.plot([0, 0], [-1.1, 1.1], [0, 0], color="0.4", linewidth=1.0)
    ax.plot([0, 0], [0, 0], [-1.1, 1.1], color="0.4", linewidth=1.0)


def _format_iter_title(iter_val: int, j_val: float | None) -> str:
    if j_val is None:
        return f"{BASE_TITLE}\niter={iter_val}"
    return f"{BASE_TITLE}\niter={iter_val}, Objective={j_val:.6g}"


def _resolve_format(fmt: str) -> str:
    if fmt == "mp4" and which("ffmpeg") is None:
        print("ffmpeg not found; falling back to gif.", flush=True)
        return "gif"
    return fmt


def _iterable(seq: Iterable[int]) -> list[int]:
    return [int(x) for x in seq]


def export_rf_animation(
    loaded,
    history,
    frame_indices: np.ndarray,
    control_mode: str,
    out_path: Path,
    fmt: str,
    fps: int,
) -> None:
    config = loaded.config
    dt = float(config.get("dt", 1.0))
    nt_pulse = int(config.get("nt_pulse", 0))
    t = np.arange(nt_pulse) * dt

    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    (line_x,) = axes[0].plot([], [], color="tab:blue")
    (line_y,) = axes[1].plot([], [], color="tab:orange")
    axes[0].set_ylabel("B1x")
    axes[1].set_ylabel("B1y")
    axes[1].set_xlabel("time")

    def update(frame_idx: int):
        iter_val, x_frame = history.get_frame(frame_idx)
        control = parse_control_from_x(config, x_frame, mode_hint=control_mode)
        b1x = control["b1x_base_pulse"]
        b1y = control["b1y_base_pulse"]

        line_x.set_data(t, b1x)
        line_y.set_data(t, b1y)
        for ax, series in zip(axes, (b1x, b1y)):
            ax.set_xlim(t[0], t[-1] if t.size else 1.0)
            if series.size:
                y_min = float(np.min(series))
                y_max = float(np.max(series))
                pad = max(1e-6, 0.05 * max(abs(y_min), abs(y_max), 1.0))
                ax.set_ylim(y_min - pad, y_max + pad)

        j_val = None
        if history.j_hist is not None and history.j_hist.size > frame_idx:
            j_val = float(history.j_hist[frame_idx])
        fig.suptitle(_format_iter_title(iter_val, j_val))
        print(
            f"[rf] frame {frame_idx + 1}/{frame_indices.size} iter={iter_val}",
            flush=True,
        )
        return line_x, line_y

    ani = FuncAnimation(
        fig,
        update,
        frames=_iterable(frame_indices),
        blit=False,
        repeat=False,
    )
    writer = PillowWriter(fps=fps) if fmt == "gif" else FFMpegWriter(fps=fps)
    ani.save(out_path, writer=writer)
    plt.close(fig)


def export_bloch_animation(
    loaded,
    history,
    frame_indices: np.ndarray,
    control_mode: str,
    max_spins: int,
    time_downsample: int,
    out_path: Path,
    fmt: str,
    fps: int,
    show_trajectory: bool,
) -> None:
    config = loaded.config
    dt = float(config.get("dt", 1.0))
    t_dephase = float(config.get("t_dephase", 0.0))

    ensemble = build_spin_ensemble_from_config_dict(config)
    offsets_all = ensemble["offsets_all"]
    b1_all = ensemble["b1_all"]
    spin_indices = _select_spin_indices(offsets_all, b1_all, max_spins=max_spins)
    offsets_sub = offsets_all[spin_indices]
    b1_sub = b1_all[spin_indices]

    fig = plt.figure(figsize=(8.5, 8.5))
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    try:
        ax.set_position([0.0, 0.0, 1.0, 1.0])
    except Exception:
        pass
    _setup_bloch_axes(ax)
    points = ax.scatter([], [], [], s=20, color="tab:blue")
    (vec_line,) = ax.plot([0, 0], [0, 0], [0, 0], color="tab:red", linewidth=2.0)

    traj_lines: list[plt.Line2D] = []
    traj_colors: list[tuple[float, float, float, float]] = []
    if show_trajectory:
        k_lines = max(1, int(spin_indices.size))
        cmap = plt.cm.get_cmap("tab10", k_lines)
        traj_colors = [cmap(i) for i in range(k_lines)]
        for color in traj_colors:
            (line,) = ax.plot([], [], [], color=color, linewidth=1.2, alpha=0.8)
            traj_lines.append(line)

    def update(frame_idx: int):
        iter_val, x_frame = history.get_frame(frame_idx)
        control = parse_control_from_x(config, x_frame, mode_hint=control_mode)
        b1x = control["b1x_base_pulse"]
        b1y = control["b1y_base_pulse"]

        if show_trajectory:
            sim = simulate_traj_subset(
                config,
                b1x,
                b1y,
                offsets_all,
                b1_all,
                max_spins=max_spins,
                time_downsample=time_downsample,
                spin_strategy="grid_corners",
            )
            traj = sim["traj"]
            k = traj.shape[0]
            for i in range(len(traj_lines)):
                if i >= k:
                    traj_lines[i].set_data([], [])
                    traj_lines[i].set_3d_properties([])
                    continue
                line = traj[i]
                if traj_colors and i < len(traj_colors):
                    traj_lines[i].set_color(traj_colors[i])
                traj_lines[i].set_data(line[:, 0], line[:, 1])
                traj_lines[i].set_3d_properties(line[:, 2])
            m_final = traj[:, -1, :] if k > 0 else np.zeros((0, 3))
        else:
            m_final = forward_bloch_refocus_nb(
                b1x,
                b1y,
                offsets_sub,
                b1_sub,
                dt,
                t_dephase,
            )

        if m_final.size:
            points._offsets3d = (
                m_final[:, 0],
                m_final[:, 1],
                m_final[:, 2],
            )
            vec = m_final[0]
            vec_line.set_data([0, vec[0]], [0, vec[1]])
            vec_line.set_3d_properties([0, vec[2]])
        else:
            points._offsets3d = ([], [], [])
            vec_line.set_data([0, 0], [0, 0])
            vec_line.set_3d_properties([0, 0])

        j_val = None
        if history.j_hist is not None and history.j_hist.size > frame_idx:
            j_val = float(history.j_hist[frame_idx])
        fig.suptitle(_format_iter_title(iter_val, j_val))
        print(
            f"[bloch] frame {frame_idx + 1}/{frame_indices.size} iter={iter_val}",
            flush=True,
        )
        return points, vec_line

    ani = FuncAnimation(
        fig,
        update,
        frames=_iterable(frame_indices),
        blit=False,
        repeat=False,
    )
    writer = PillowWriter(fps=fps) if fmt == "gif" else FFMpegWriter(fps=fps)
    ani.save(out_path, writer=writer)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    runs_root = Path(args.runs_root)
    run_id = args.run_id
    out_dir = (
        Path(args.out_dir)
        if args.out_dir is not None
        else runs_root / run_id / "artifacts"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_run(runs_root, run_id)
    history = load_history_from_loaded_run(loaded)
    if history.n_frames == 0:
        print("history.npz not found or empty.", flush=True)
        return 1

    frame_indices = _build_frame_indices(
        history.n_frames, args.max_frames, args.frame_step
    )
    if frame_indices.size == 0:
        print("No frames to export.", flush=True)
        return 1

    control_mode = str(loaded.config.get("control_mode", "")).strip().lower()
    if not control_mode:
        control_mode = args.control_mode
    fmt = _resolve_format(args.format)

    try:
        if args.mode in {"rf", "both"}:
            rf_path = out_dir / f"rf_evolution.{fmt}"
            export_rf_animation(
                loaded,
                history,
                frame_indices,
                control_mode,
                rf_path,
                fmt,
                args.fps,
            )

        if args.mode in {"bloch", "both"}:
            bloch_path = out_dir / f"bloch_evolution.{fmt}"
            export_bloch_animation(
                loaded,
                history,
                frame_indices,
                control_mode,
                args.max_spins,
                args.time_downsample,
                bloch_path,
                fmt,
                args.fps,
                args.bloch_trajectory,
            )
    except Exception as exc:
        print(f"Export failed: {exc}", flush=True)
        return 1

    print(f"Saved animations to: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
