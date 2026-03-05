from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from refocus_opt import (  # noqa: E402
    build_spin_ensemble_from_config_dict,
    list_runs,
    load_history_from_loaded_run,
    load_run,
    parse_control_from_x,
    simulate_traj_subset,
)
from refocus_opt.viz_plotly import build_bloch_figure  # noqa: E402


def _init_session_state() -> None:
    if "runs_root" not in st.session_state:
        st.session_state["runs_root"] = "runs"
    if "use_custom_runs_root" not in st.session_state:
        st.session_state["use_custom_runs_root"] = False
    if "selected_run_id" not in st.session_state:
        st.session_state["selected_run_id"] = None
    if "anim_frame_idx" not in st.session_state:
        st.session_state["anim_frame_idx"] = 0
    if "anim_t_idx" not in st.session_state:
        st.session_state["anim_t_idx"] = 0
    if "export_pid" not in st.session_state:
        st.session_state["export_pid"] = None


def _resolve_runs_root(runs_root: str) -> Path:
    runs_root_path = Path(runs_root)
    if runs_root_path.is_absolute():
        return runs_root_path
    return ROOT / runs_root_path


def _build_frame_indices(n_frames: int, max_frames: int, frame_step: int) -> np.ndarray:
    if n_frames <= 0:
        return np.zeros((0,), dtype=int)
    step = max(1, int(frame_step))
    indices = np.arange(0, n_frames, step, dtype=int)
    if max_frames > 0 and indices.size > max_frames:
        pick = np.linspace(0, indices.size - 1, max_frames, dtype=int)
        indices = indices[pick]
    return np.unique(indices)


def _safe_read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def _cached_load_run(runs_root: str, run_id: str):
    return load_run(runs_root, run_id)


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_simulate(
    runs_root: str,
    run_id: str,
    frame_idx: int,
    control_mode: str,
    max_spins: int,
    time_downsample: int,
    spin_strategy: str,
) -> dict[str, np.ndarray]:
    loaded = load_run(runs_root, run_id)
    history = load_history_from_loaded_run(loaded)
    _iter_val, x_frame = history.get_frame(frame_idx)
    control = parse_control_from_x(loaded.config, x_frame, mode_hint=control_mode)
    ensemble = build_spin_ensemble_from_config_dict(loaded.config)
    return simulate_traj_subset(
        loaded.config,
        control["b1x_base_pulse"],
        control["b1y_base_pulse"],
        ensemble["offsets_all"],
        ensemble["b1_all"],
        max_spins=max_spins,
        time_downsample=time_downsample,
        spin_strategy=spin_strategy,
    )


_init_session_state()

st.title("Animate Optimization")

st.sidebar.header("Settings")
use_custom = st.sidebar.checkbox("custom runs_root", key="use_custom_runs_root")
if use_custom:
    st.sidebar.text_input("runs_root", key="runs_root")
else:
    if st.session_state.get("runs_root") != "runs":
        st.session_state["runs_root"] = "runs"
    st.sidebar.text_input("runs_root", key="runs_root", disabled=True)
runs_root = st.session_state.get("runs_root", "runs")
runs_root_path = _resolve_runs_root(runs_root)

run_id = st.session_state.get("selected_run_id")
if not run_id:
    try:
        records = list_runs(runs_root_path)
    except Exception as exc:
        st.error(f"Failed to list runs: {exc}")
        st.stop()
    run_ids = [record.run_id for record in records]
    if not run_ids:
        st.info("No runs found.")
        st.stop()
    run_id = st.selectbox("Select run_id", run_ids, index=0)
    st.session_state["selected_run_id"] = run_id
else:
    st.write(f"Selected run_id: {run_id}")

try:
    loaded = _cached_load_run(str(runs_root_path), run_id)
except Exception as exc:
    st.error(f"Failed to load run: {exc}")
    st.stop()

history = load_history_from_loaded_run(loaded)
if history.n_frames == 0:
    st.warning("history.npz が見つからない、または履歴が空です。")
    st.stop()

preview_col1, preview_col2 = st.columns(2)
with preview_col1:
    preview_max_frames = st.number_input(
        "preview max_frames",
        value=int(history.n_frames),
        min_value=1,
        step=1,
        key="anim_max_frames",
    )
with preview_col2:
    preview_frame_step = st.number_input(
        "preview frame_step",
        value=1,
        min_value=1,
        step=1,
        key="anim_frame_step",
    )

frame_indices = _build_frame_indices(
    history.n_frames, int(preview_max_frames), int(preview_frame_step)
)
if frame_indices.size == 0:
    st.warning("No frames to display with the current sampling settings.")
    st.stop()

st.write(f"History frames: {history.n_frames} (preview: {frame_indices.size})")

frame_sel = st.slider(
    "frame_idx (sampled)",
    min_value=0,
    max_value=int(frame_indices.size - 1),
    value=min(st.session_state.get("anim_frame_idx", 0), int(frame_indices.size - 1)),
    key="anim_frame_idx",
)
frame_idx = int(frame_indices[int(frame_sel)])
iter_val, x_frame = history.get_frame(frame_idx)
st.markdown(f"**iter={iter_val}**")

config = loaded.config
control_mode_default = str(config.get("control_mode", "")).strip().lower()
mode_labels = ["polar (r, theta)", "cartesian (B1x, B1y)"]
if control_mode_default == "cartesian":
    mode_index = 1
else:
    mode_index = 0
mode_label = st.selectbox(
    "control mode",
    mode_labels,
    index=mode_index,
)
control_mode = "cartesian" if mode_label.startswith("cartesian") else "polar"

control = parse_control_from_x(config, x_frame, mode_hint=control_mode)
b1x_base = control["b1x_base_pulse"]
b1y_base = control["b1y_base_pulse"]
r = control["r"]
theta = control["theta"]

dt = float(config.get("dt", 1.0))
t = np.arange(b1x_base.size) * dt

tabs = st.tabs(["B1x/B1y", "r/theta", "Δu"])
with tabs[0]:
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    axes[0].plot(t, b1x_base)
    axes[0].set_ylabel("B1x")
    axes[1].plot(t, b1y_base)
    axes[1].set_ylabel("B1y")
    axes[1].set_xlabel("time")
    st.pyplot(fig)

with tabs[1]:
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    axes[0].plot(t, r)
    axes[0].set_ylabel("r(t)")
    axes[1].plot(t, theta)
    axes[1].set_ylabel("theta(t)")
    axes[1].set_xlabel("time")
    st.pyplot(fig)

with tabs[2]:
    if b1x_base.size > 1:
        t_du = t[:-1]
        du_x = np.diff(b1x_base)
        du_y = np.diff(b1y_base)
        fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
        axes[0].plot(t_du, du_x)
        axes[0].set_ylabel("ΔB1x")
        axes[1].plot(t_du, du_y)
        axes[1].set_ylabel("ΔB1y")
        axes[1].set_xlabel("time")
        st.pyplot(fig)
    else:
        st.info("Δu を表示するには N_pulse >= 2 が必要です。")

st.divider()
st.subheader("Bloch Trajectories")

settings_col, view_col = st.columns([1, 2])

with settings_col:
    max_spins = st.number_input("max_spins", value=9, min_value=1, step=1)
    time_downsample = st.selectbox("time_downsample", [1, 2, 5, 10, 20], index=2)
    spin_strategy = st.selectbox(
        "spin_strategy",
        ["grid_corners", "first"],
        index=0,
    )
    play_time = st.checkbox("Play time", value=False)
    play_iter = st.checkbox("Play iteration (slow)", value=False)

sim = None
try:
    sim = _cached_simulate(
        str(runs_root_path),
        run_id,
        int(frame_idx),
        control_mode,
        int(max_spins),
        int(time_downsample),
        str(spin_strategy),
    )
except Exception as exc:
    st.error(f"Simulation failed: {exc}")

if sim is not None:
    traj = sim.get("traj")
    if traj is None or traj.size == 0:
        st.info("No trajectories to display.")
    else:
        k_spin = int(traj.shape[0])
        t_max = int(traj.shape[1] - 1)
        if "anim_t_idx" not in st.session_state:
            st.session_state["anim_t_idx"] = t_max
        t_idx = st.slider(
            "t_idx",
            min_value=0,
            max_value=t_max,
            value=min(st.session_state.get("anim_t_idx", t_max), t_max),
            key="anim_t_idx",
        )
        vector_spin = st.selectbox(
            "vector_spin",
            options=list(range(k_spin)),
            index=0,
        )

        with view_col:
            fig = build_bloch_figure(
                traj,
                t_idx=t_idx,
                vector_spin=int(vector_spin),
                downsample=1,
            )
            st.plotly_chart(fig, use_container_width=True)

        if play_time:
            st.session_state["anim_t_idx"] = (int(t_idx) + 1) % (t_max + 1)
            time.sleep(0.1)
            st.rerun()

if play_iter:
    st.session_state["anim_frame_idx"] = (int(frame_sel) + 1) % int(frame_indices.size)
    time.sleep(0.2)
    st.rerun()

st.divider()
st.subheader("Export animation")

export_col, preview_col = st.columns([1, 2])
with export_col:
    export_format = st.selectbox("format", ["gif", "mp4"], index=0)
    export_mode = st.selectbox("mode", ["rf", "bloch", "both"], index=2)
    export_control_mode = st.selectbox(
        "export control mode",
        ["polar", "cartesian"],
        index=0 if control_mode != "cartesian" else 1,
    )
    export_max_frames = st.number_input("max_frames", value=80, min_value=1, step=1)
    export_frame_step = st.number_input("frame_step", value=1, min_value=1, step=1)
    export_max_spins = st.number_input("max_spins", value=10, min_value=1, step=1)
    export_time_downsample = st.number_input(
        "time_downsample", value=10, min_value=1, step=1
    )
    export_fps = st.number_input("fps", value=10, min_value=1, step=1)
    export_traj = st.checkbox("bloch trajectory (heavy)", value=False)

    run_dir = runs_root_path / run_id
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    log_path = artifacts_dir / "export_log.txt"

    if st.button("Export"):
        cmd = [
            sys.executable,
            "scripts/export_animation.py",
            "--runs-root",
            runs_root,
            "--run-id",
            run_id,
            "--mode",
            export_mode,
            "--control-mode",
            export_control_mode,
            "--max-frames",
            str(int(export_max_frames)),
            "--frame-step",
            str(int(export_frame_step)),
            "--max-spins",
            str(int(export_max_spins)),
            "--time-downsample",
            str(int(export_time_downsample)),
            "--format",
            export_format,
            "--fps",
            str(int(export_fps)),
        ]
        if export_traj:
            cmd.append("--bloch-trajectory")
        try:
            log_handle = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            st.session_state["export_pid"] = proc.pid
            st.success(f"Export started (pid={proc.pid})")
        except Exception as exc:
            st.error(f"Failed to start export: {exc}")

    if log_path.exists():
        st.caption("export_log.txt")
        st.code(log_path.read_text(encoding="utf-8", errors="replace")[-4000:])

with preview_col:
    if artifacts_dir.exists():
        gifs = sorted(artifacts_dir.glob("*.gif"))
        mp4s = sorted(artifacts_dir.glob("*.mp4"))
        if not gifs and not mp4s:
            st.info("No artifacts yet.")
        for gif in gifs:
            try:
                gif_bytes = _safe_read_bytes(gif)
                if gif_bytes is None:
                    raise UnidentifiedImageError("gif read failed")
                st.image(gif_bytes, caption=gif.name)
                st.download_button(
                    f"Download {gif.name}",
                    data=gif_bytes,
                    file_name=gif.name,
                    mime="image/gif",
                )
            except UnidentifiedImageError:
                st.warning(
                    f"{gif.name} を読み込めませんでした。書き込み中の可能性があります。"
                )
            except Exception as exc:
                st.warning(f"{gif.name} の表示に失敗しました: {exc}")
        for mp4 in mp4s:
            try:
                mp4_bytes = _safe_read_bytes(mp4)
                if mp4_bytes is None:
                    raise ValueError("mp4 read failed")
                st.video(mp4_bytes)
            except Exception as exc:
                st.warning(f"{mp4.name} の表示に失敗しました: {exc}")
