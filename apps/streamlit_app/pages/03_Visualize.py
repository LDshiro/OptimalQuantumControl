from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from refocus_opt import load_run, simulate_final_and_traj  # noqa: E402
from refocus_opt.viz_plotly import build_bloch_figure  # noqa: E402


def _init_session_state() -> None:
    if "runs_root" not in st.session_state:
        st.session_state["runs_root"] = "runs"
    if "selected_run_id" not in st.session_state:
        st.session_state["selected_run_id"] = None


@st.cache_data(show_spinner=False)
def _cached_load_run(runs_root: str, run_id: str) -> Any:
    return load_run(runs_root, run_id)


@st.cache_data(show_spinner=False)
def _cached_simulate(
    runs_root: str,
    run_id: str,
    max_traj_spins: int,
    traj_offsets_min: float,
    traj_offsets_max: float,
    traj_offsets_n: int,
    traj_b1_min: float,
    traj_b1_max: float,
    traj_b1_n: int,
) -> dict[str, np.ndarray]:
    loaded = load_run(runs_root, run_id)
    x_opt = loaded.final["x_opt"]
    return simulate_final_and_traj(
        loaded.config,
        x_opt,
        max_traj_spins=max_traj_spins,
        traj_offsets_min=traj_offsets_min,
        traj_offsets_max=traj_offsets_max,
        traj_offsets_n=traj_offsets_n,
        traj_b1_min=traj_b1_min,
        traj_b1_max=traj_b1_max,
        traj_b1_n=traj_b1_n,
    )


def _plot_component(
    offsets_all: np.ndarray,
    b1_all: np.ndarray,
    b1_scales: np.ndarray,
    m_final: np.ndarray,
    component_index: int,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots()
    for scale in b1_scales:
        mask = b1_all == scale
        offs = offsets_all[mask]
        vals = m_final[mask, component_index]
        order = np.argsort(offs)
        ax.plot(offs[order], vals[order], label=f"B1={scale:.3f}")
    ax.set_xlabel("B0 offset")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs B0 offset")
    ax.legend()
    st.pyplot(fig)


def _plot_rf(r_opt: np.ndarray, theta_opt: np.ndarray, dt: float) -> None:
    t = np.arange(r_opt.size) * dt
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(t, r_opt)
    axes[0].set_ylabel("r(t)")
    axes[0].set_title("RF amplitude")
    axes[1].plot(t, theta_opt)
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("theta(t)")
    axes[1].set_title("RF phase")
    st.pyplot(fig)


def _build_rf_plotly(r_opt: np.ndarray, theta_opt: np.ndarray, dt: float) -> go.Figure:
    t = np.arange(r_opt.size) * dt
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    fig.add_trace(
        go.Scatter(x=t, y=r_opt, mode="lines", name="r(t)"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=t, y=theta_opt, mode="lines", name="theta(t)"),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Amplitude[%]", row=1, col=1, title_font={"size": 20})
    fig.update_yaxes(title_text="Phase[rad]", row=2, col=1, title_font={"size": 20})
    fig.update_xaxes(title_text="Time", row=2, col=1, title_font={"size": 20})
    fig.update_xaxes(
        showgrid=True,
        griddash="dot",
        gridcolor="rgba(160, 160, 160, 0.5)",
        minor=dict(
            showgrid=True, griddash="dot", gridcolor="rgba(160, 160, 160, 0.25)"
        ),
    )
    fig.update_yaxes(
        showgrid=True,
        griddash="dot",
        gridcolor="rgba(160, 160, 160, 0.5)",
        minor=dict(
            showgrid=True, griddash="dot", gridcolor="rgba(160, 160, 160, 0.25)"
        ),
    )
    fig.update_layout(height=700, margin={"l": 30, "r": 10, "t": 20, "b": 30})
    fig.update_layout(showlegend=False)
    return fig


def _plot_trajectories_plotly(
    traj_subset: np.ndarray,
    t_idx: int,
    vector_spin: int,
    downsample: int,
) -> None:
    fig = build_bloch_figure(
        traj_subset,
        t_idx=t_idx,
        vector_spin=vector_spin,
        downsample=downsample,
    )
    st.plotly_chart(fig, use_container_width=True)


_init_session_state()

st.title("Visualize Run")

run_id = st.session_state.get("selected_run_id")
runs_root = st.session_state.get("runs_root", "runs")

if not run_id:
    st.info("Select a run_id in Browse Runs first.")
    st.stop()

try:
    loaded = _cached_load_run(runs_root, run_id)
except Exception as exc:
    st.error(f"Failed to load run: {exc}")
    st.stop()

with st.expander("config.json", expanded=False):
    st.json(loaded.config)
with st.expander("summary.json", expanded=False):
    st.json(loaded.summary)
with st.expander("meta.json", expanded=False):
    st.json(loaded.meta)

r_opt = loaded.final.get("r_opt")
theta_opt = loaded.final.get("theta_opt")
if r_opt is None or theta_opt is None:
    st.warning("r_opt or theta_opt not found in final.npz.")
    st.stop()

dt = float(loaded.config.get("dt", 1.0))

show_traj = st.checkbox("Show 3D trajectories", value=True)
show_traj_settings = st.checkbox("Show 3D settings", value=False)
traj_offsets_min = float(loaded.config.get("offsets_min", -1.0))
traj_offsets_max = float(loaded.config.get("offsets_max", 1.0))
traj_offsets_n = int(loaded.config.get("offsets_n", 5))
traj_b1_min = float(loaded.config.get("b1_min", 0.9))
traj_b1_max = float(loaded.config.get("b1_max", 1.1))
traj_b1_n = int(loaded.config.get("b1_n", 3))

if show_traj_settings:
    traj_offsets_min = st.number_input(
        "traj_offsets_min",
        value=traj_offsets_min,
    )
    traj_offsets_max = st.number_input(
        "traj_offsets_max",
        value=traj_offsets_max,
    )
    traj_offsets_n = st.number_input(
        "traj_offsets_n",
        value=traj_offsets_n,
        min_value=1,
        step=1,
    )
    traj_b1_min = st.number_input(
        "traj_b1_min",
        value=traj_b1_min,
    )
    traj_b1_max = st.number_input(
        "traj_b1_max",
        value=traj_b1_max,
    )
    traj_b1_n = st.number_input(
        "traj_b1_n",
        value=traj_b1_n,
        min_value=1,
        step=1,
    )
traj_total = int(traj_offsets_n) * int(traj_b1_n)
traj_count = traj_total if show_traj else 0

sim = _cached_simulate(
    runs_root,
    run_id,
    traj_count,
    float(traj_offsets_min),
    float(traj_offsets_max),
    int(traj_offsets_n),
    float(traj_b1_min),
    float(traj_b1_max),
    int(traj_b1_n),
)
m_final = sim["M_final"]
offsets_all = sim["offsets_all"]
b1_all = sim["b1_all"]
b1_scales = sim["b1_scales"]

_plot_component(offsets_all, b1_all, b1_scales, m_final, 0, "M_x")
_plot_component(offsets_all, b1_all, b1_scales, m_final, 1, "M_y")
_plot_component(offsets_all, b1_all, b1_scales, m_final, 2, "M_z")

if show_traj:
    traj_subset = sim["traj_subset"]
    if traj_subset.size == 0:
        st.info("No trajectories to display.")
    else:
        t_max = int(traj_subset.shape[1] - 1)
        t_idx = t_max
        vector_spin = 0
        downsample = 1
        if show_traj_settings:
            t_idx = st.slider("t_idx", min_value=0, max_value=t_max, value=t_max)
            vector_spin = st.selectbox(
                "vector_spin",
                options=list(range(traj_subset.shape[0])),
                index=0,
            )
            downsample = st.selectbox(
                "downsample",
                options=[1, 2, 5, 10, 20],
                index=0,
            )
        left_col, right_col = st.columns([1, 1])
        with left_col:
            _plot_trajectories_plotly(traj_subset, t_idx, vector_spin, downsample)
        with right_col:
            rf_fig = _build_rf_plotly(r_opt, theta_opt, dt)
            st.plotly_chart(rf_fig, use_container_width=True)
