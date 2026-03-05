from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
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

from refocus_opt import list_runs, load_run, simulate_final_and_traj  # noqa: E402
from refocus_opt.progress import read_progress, read_status  # noqa: E402
from refocus_opt.utils import (  # noqa: E402
    make_run_id,  # noqa: E402
    write_json,  # noqa: E402
)
from refocus_opt.viz_plotly import build_bloch_figure  # noqa: E402


def _init_session_state() -> None:
    if "runs_root" not in st.session_state:
        st.session_state["runs_root"] = "runs"
    if "use_custom_runs_root" not in st.session_state:
        st.session_state["use_custom_runs_root"] = False
    if "selected_run_id" not in st.session_state:
        st.session_state["selected_run_id"] = None
    if "active_run_id" not in st.session_state:
        st.session_state["active_run_id"] = None
    if "current_config" not in st.session_state:
        st.session_state["current_config"] = None
    if "config_source" not in st.session_state:
        st.session_state["config_source"] = None
    if "grad_method" not in st.session_state:
        st.session_state["grad_method"] = "analytic"
    if "autodiff_jit" not in st.session_state:
        st.session_state["autodiff_jit"] = False
    if "opt_method" not in st.session_state:
        st.session_state["opt_method"] = "L-BFGS"


def _example_paths() -> list[Path]:
    return [
        ROOT / "examples" / "config_default.json",
        ROOT / "examples" / "config_user_like.json",
    ]


def _default_config() -> dict[str, Any]:
    return {
        "nt_pulse": 2000,
        "dt": 0.0005,
        "t_dephase": 0.1,
        "offsets_min": -1.2,
        "offsets_max": 1.2,
        "offsets_n": 10,
        "b1_min": 0.9,
        "b1_max": 1.1,
        "b1_n": 10,
        "lam_rf": 0.0001,
        "lam_s": 0.0,
        "target": [-1.0, 0.0, 0.0],
        "init_ux_value": 5.0,
        "init_ux_add": 0.0,
        "init_uy_value": 5.0,
        "init_uy_add": 0.0,
        "bound_ux_min": -120.0,
        "bound_ux_max": 120.0,
        "bound_uy_min": -120.0,
        "bound_uy_max": 120.0,
        "solver_maxiter": 2000,
        "solver_ftol": 1e-12,
        "history_stride": 1,
    }


def _normalize_config(config: dict[str, Any]) -> dict[str, Any]:
    normalized = _default_config()
    normalized.update(config)
    if "lam_s" not in normalized:
        normalized["lam_s"] = 0.0
    if "init_ux_value" not in normalized or "init_uy_value" not in normalized:
        r_value = float(normalized.get("init_r_value", 0.0))
        r_add = float(normalized.get("init_r_add", 0.0))
        theta_value = float(normalized.get("init_theta_value", 0.0))
        c = np.cos(theta_value)
        s = np.sin(theta_value)
        normalized.setdefault("init_ux_value", r_value * c)
        normalized.setdefault("init_ux_add", r_add * c)
        normalized.setdefault("init_uy_value", r_value * s)
        normalized.setdefault("init_uy_add", r_add * s)
    if "bound_ux_min" not in normalized or "bound_uy_min" not in normalized:
        bound_r_min = float(normalized.get("bound_r_min", -1.0))
        bound_r_max = float(normalized.get("bound_r_max", 1.0))
        normalized.setdefault("bound_ux_min", bound_r_min)
        normalized.setdefault("bound_ux_max", bound_r_max)
        normalized.setdefault("bound_uy_min", bound_r_min)
        normalized.setdefault("bound_uy_max", bound_r_max)
    target = normalized.get("target", [-1.0, 0.0, 0.0])
    if not isinstance(target, (list, tuple)) or len(target) != 3:
        target = [-1.0, 0.0, 0.0]
    normalized["target"] = [float(target[0]), float(target[1]), float(target[2])]
    return normalized


def _load_config(path: Path) -> dict[str, Any]:
    return _normalize_config(json.loads(path.read_text(encoding="utf-8")))


def _save_config(path: Path, config: dict[str, Any]) -> None:
    write_json(path, config)


def _resolve_runs_root(runs_root: str) -> Path:
    runs_root_path = Path(runs_root)
    if runs_root_path.is_absolute():
        return runs_root_path
    return ROOT / runs_root_path


def _rerun() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        st.experimental_rerun()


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


def _parse_created_at(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _latest_run_id(runs_root: str) -> str | None:
    try:
        records = list_runs(runs_root)
    except Exception:
        return None
    candidates = []
    for record in records:
        if not (record.path / "final.npz").exists():
            continue
        created = _parse_created_at(record.created_at)
        if created is None:
            created = datetime.min.replace(tzinfo=timezone.utc)
        candidates.append((created, record.run_id))
    if not candidates:
        return None
    candidates.sort()
    return candidates[-1][1]


@st.cache_data(show_spinner=False)
def _cached_load_run(runs_root: str, run_id: str):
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


_init_session_state()

st.title("Run Optimization")

st.sidebar.header("Run Settings")
use_custom = st.sidebar.checkbox("custom runs_root", key="use_custom_runs_root")
if use_custom:
    st.sidebar.text_input("runs_root", key="runs_root")
else:
    if st.session_state.get("runs_root") != "runs":
        st.session_state["runs_root"] = "runs"
    st.sidebar.text_input("runs_root", key="runs_root", disabled=True)
st.sidebar.selectbox(
    "grad_method",
    ("analytic", "autodiff"),
    key="grad_method",
)
st.sidebar.checkbox("autodiff_jit", key="autodiff_jit")
st.sidebar.selectbox(
    "opt_method",
    ("L-BFGS", "BFGS"),
    key="opt_method",
)

example_paths = _example_paths()
example_names = [path.name for path in example_paths]
selected_example = st.sidebar.selectbox(
    "Example config",
    example_names,
    index=0,
)

if st.sidebar.button("Load"):
    config_path = example_paths[example_names.index(selected_example)]
    if not config_path.exists():
        st.sidebar.error(f"Config not found: {config_path}")
    else:
        st.session_state["current_config"] = _load_config(config_path)
        st.session_state["config_source"] = config_path.name
        st.sidebar.success(f"Loaded {config_path.name}")

if st.session_state["current_config"] is None:
    st.session_state["current_config"] = _default_config()

current = _normalize_config(st.session_state["current_config"])

st.sidebar.subheader("Optimization Config")
st.sidebar.caption("Config updates automatically.")
nt_pulse = st.sidebar.number_input("nt_pulse", value=int(current["nt_pulse"]), step=1)
dt = st.sidebar.number_input(
    "dt",
    value=float(current["dt"]),
    min_value=1e-4,
    format="%.6g",
)
t_dephase = st.sidebar.number_input("t_dephase", value=float(current["t_dephase"]))

st.sidebar.markdown("**Offsets**")
offsets_min = st.sidebar.number_input(
    "offsets_min", value=float(current["offsets_min"])
)
offsets_max = st.sidebar.number_input(
    "offsets_max", value=float(current["offsets_max"])
)
offsets_n = st.sidebar.number_input(
    "offsets_n",
    value=int(current["offsets_n"]),
    step=1,
)

st.sidebar.markdown("**B1 scales**")
b1_min = st.sidebar.number_input("b1_min", value=float(current["b1_min"]))
b1_max = st.sidebar.number_input("b1_max", value=float(current["b1_max"]))
b1_n = st.sidebar.number_input("b1_n", value=int(current["b1_n"]), step=1)

st.sidebar.markdown("**Target**")
target_mx = st.sidebar.number_input("target_mx", value=float(current["target"][0]))
target_my = st.sidebar.number_input("target_my", value=float(current["target"][1]))
target_mz = st.sidebar.number_input("target_mz", value=float(current["target"][2]))

lam_rf = st.sidebar.number_input(
    "lam_rf",
    value=float(current["lam_rf"]),
    max_value=10.0,
    format="%.6g",
)
lam_s = st.sidebar.number_input(
    "lam_s",
    value=float(current["lam_s"]),
    format="%.6g",
)

st.sidebar.markdown("**Initial guess**")
init_ux_value = st.sidebar.number_input(
    "init_ux_value (sinc amplitude)",
    value=float(current["init_ux_value"]),
)
init_ux_add = st.sidebar.number_input(
    "init_ux_add (offset)",
    value=float(current["init_ux_add"]),
)
init_uy_value = st.sidebar.number_input(
    "init_uy_value (sinc amplitude)",
    value=float(current["init_uy_value"]),
)
init_uy_add = st.sidebar.number_input(
    "init_uy_add (offset)",
    value=float(current["init_uy_add"]),
)

st.sidebar.markdown("**Bounds**")
bound_ux_min = st.sidebar.number_input(
    "bound_ux_min",
    value=float(current["bound_ux_min"]),
)
bound_ux_max = st.sidebar.number_input(
    "bound_ux_max",
    value=float(current["bound_ux_max"]),
)
bound_uy_min = st.sidebar.number_input(
    "bound_uy_min",
    value=float(current["bound_uy_min"]),
)
bound_uy_max = st.sidebar.number_input(
    "bound_uy_max",
    value=float(current["bound_uy_max"]),
)

st.sidebar.markdown("**Solver**")
solver_maxiter = st.sidebar.number_input(
    "solver_maxiter",
    value=int(current["solver_maxiter"]),
    step=1,
)
solver_ftol = st.sidebar.number_input(
    "solver_ftol",
    value=float(current["solver_ftol"]),
    format="%.6g",
)
history_stride = st.sidebar.number_input(
    "history_stride",
    value=int(current["history_stride"]),
    step=1,
)

st.session_state["current_config"] = {
    "nt_pulse": int(nt_pulse),
    "dt": float(dt),
    "t_dephase": float(t_dephase),
    "offsets_min": float(offsets_min),
    "offsets_max": float(offsets_max),
    "offsets_n": int(offsets_n),
    "b1_min": float(b1_min),
    "b1_max": float(b1_max),
    "b1_n": int(b1_n),
    "lam_rf": float(lam_rf),
    "lam_s": float(lam_s),
    "target": [float(target_mx), float(target_my), float(target_mz)],
    "init_ux_value": float(init_ux_value),
    "init_ux_add": float(init_ux_add),
    "init_uy_value": float(init_uy_value),
    "init_uy_add": float(init_uy_add),
    "bound_ux_min": float(bound_ux_min),
    "bound_ux_max": float(bound_ux_max),
    "bound_uy_min": float(bound_uy_min),
    "bound_uy_max": float(bound_uy_max),
    "solver_maxiter": int(solver_maxiter),
    "solver_ftol": float(solver_ftol),
    "history_stride": int(history_stride),
}

st.divider()

run_col, status_col = st.columns([1, 2])

with run_col:
    st.subheader("Run")
    runs_root = st.session_state["runs_root"]
    if st.button("Run"):
        run_id = make_run_id()
        runs_root_path = _resolve_runs_root(runs_root)
        run_dir = runs_root_path / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path = run_dir / "config.json"
        _save_config(config_path, st.session_state["current_config"])
        grad_method = st.session_state.get("grad_method", "analytic")
        autodiff_jit = bool(st.session_state.get("autodiff_jit", False))
        opt_method = st.session_state.get("opt_method", "L-BFGS")
        if grad_method == "autodiff":
            try:
                import jax  # noqa: F401
            except Exception as exc:
                st.error(f"JAX not available: {exc}")
                st.stop()
        cmd = [
            sys.executable,
            "scripts/run_opt.py",
            "--config",
            str(config_path),
            "--runs-root",
            runs_root,
            "--run-id",
            run_id,
            "--grad-method",
            grad_method,
            "--opt-method",
            opt_method,
        ]
        if autodiff_jit:
            cmd.append("--autodiff-jit")
        st.session_state["active_run_id"] = run_id
        st.session_state["selected_run_id"] = run_id
        st.session_state["last_cmd"] = cmd
        try:
            import subprocess

            subprocess.Popen(cmd, cwd=ROOT)
            st.success(f"Started run: {run_id}")
        except Exception as exc:
            st.error(f"Failed to start run: {exc}")

    if st.button("Cancel"):
        active_id = st.session_state.get("active_run_id")
        if active_id:
            runs_root_path = _resolve_runs_root(runs_root)
            cancel_path = runs_root_path / active_id / "cancel.txt"
            cancel_path.write_text("cancel", encoding="utf-8")
            st.info("Cancel requested.")
        else:
            st.info("No active run.")

with status_col:
    st.subheader("Status")
    active_id = st.session_state.get("active_run_id")
    if not active_id:
        st.info("No active run.")
    else:
        runs_root_path = _resolve_runs_root(runs_root)
        run_dir = runs_root_path / active_id
        status = read_status(run_dir)
        progress = read_progress(run_dir, max_lines=500)

        st.write(f"run_id: {active_id}")
        if status:
            st.json(status)
        else:
            st.info("status.json not found.")

        if progress:
            iters = [
                row["iter"]
                for row in progress
                if isinstance(row, dict) and "iter" in row and "j" in row
            ]
            js = [
                row["j"]
                for row in progress
                if isinstance(row, dict) and "iter" in row and "j" in row
            ]
            if iters and js:
                fig, ax = plt.subplots()
                ax.plot(iters, js)
                ax.set_xlabel("iter")
                ax.set_ylabel("J")
                ax.set_title("J vs iter")
                st.pyplot(fig)
        else:
            st.info("progress.jsonl not found or empty.")

        state = str(status.get("state", "")).lower()
        if state in {"done", "failed", "canceled"}:
            st.success(f"Run finished with state: {state}")
            st.info("Go to Browse Runs / Visualize to inspect results.")
        else:
            auto_refresh = st.checkbox("Auto refresh", value=False)
            if auto_refresh:
                time.sleep(1)
                _rerun()

st.divider()
st.subheader("3D Trajectories")

runs_root = st.session_state["runs_root"]
latest_run_id = _latest_run_id(runs_root)
if latest_run_id:
    st.session_state["selected_run_id"] = latest_run_id
run_id_for_viz = latest_run_id or st.session_state.get("active_run_id")
if not run_id_for_viz:
    st.info("No run selected.")
else:
    runs_root_path = _resolve_runs_root(runs_root)
    run_dir = runs_root_path / run_id_for_viz
    final_path = run_dir / "final.npz"
    if not final_path.exists():
        st.info("Run not finished yet.")
    else:
        loaded = _cached_load_run(runs_root, run_id_for_viz)
        show_traj = st.checkbox("Show 3D trajectories", value=True, key="show_traj")
        show_traj_settings = st.checkbox(
            "Show 3D settings",
            value=False,
            key="show_traj_settings",
        )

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
                key="traj_offsets_min",
            )
            traj_offsets_max = st.number_input(
                "traj_offsets_max",
                value=traj_offsets_max,
                key="traj_offsets_max",
            )
            traj_offsets_n = st.number_input(
                "traj_offsets_n",
                value=traj_offsets_n,
                min_value=1,
                step=1,
                key="traj_offsets_n",
            )
            traj_b1_min = st.number_input(
                "traj_b1_min",
                value=traj_b1_min,
                key="traj_b1_min",
            )
            traj_b1_max = st.number_input(
                "traj_b1_max",
                value=traj_b1_max,
                key="traj_b1_max",
            )
            traj_b1_n = st.number_input(
                "traj_b1_n",
                value=traj_b1_n,
                min_value=1,
                step=1,
                key="traj_b1_n",
            )

        if show_traj:
            traj_total = int(traj_offsets_n) * int(traj_b1_n)
            sim = _cached_simulate(
                runs_root,
                run_id_for_viz,
                traj_total,
                float(traj_offsets_min),
                float(traj_offsets_max),
                int(traj_offsets_n),
                float(traj_b1_min),
                float(traj_b1_max),
                int(traj_b1_n),
            )
            traj_subset = sim["traj_subset"]
            if traj_subset.size == 0:
                st.info("No trajectories to display.")
            else:
                t_max = int(traj_subset.shape[1] - 1)
                t_idx = t_max
                vector_spin = 0
                downsample = 1
                if show_traj_settings:
                    t_idx = st.slider(
                        "t_idx",
                        min_value=0,
                        max_value=t_max,
                        value=t_max,
                        key="traj_t_idx",
                    )
                    vector_spin = st.selectbox(
                        "vector_spin",
                        options=list(range(traj_subset.shape[0])),
                        index=0,
                        key="traj_vector_spin",
                    )
                    downsample = st.selectbox(
                        "downsample",
                        options=[1, 2, 5, 10, 20],
                        index=0,
                        key="traj_downsample",
                    )

                left_col, right_col = st.columns([1, 1])
                with left_col:
                    fig = build_bloch_figure(
                        traj_subset,
                        t_idx=t_idx,
                        vector_spin=int(vector_spin),
                        downsample=int(downsample),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with right_col:
                    r_opt = loaded.final.get("r_opt")
                    theta_opt = loaded.final.get("theta_opt")
                    if r_opt is None or theta_opt is None:
                        st.info("r_opt/theta_opt not found.")
                    else:
                        dt = float(loaded.config.get("dt", 1.0))
                        rf_fig = _build_rf_plotly(r_opt, theta_opt, dt)
                        st.plotly_chart(rf_fig, use_container_width=True)

st.divider()
st.subheader("Browse Runs")

try:
    records = list_runs(runs_root)
except Exception as exc:
    st.error(f"Failed to list runs: {exc}")
    records = []

if st.button("Refresh"):
    _rerun()

if latest_run_id:
    st.write(f"Latest run_id: {latest_run_id}")
else:
    st.info("No completed runs found.")

rows = [
    {
        "run_id": record.run_id,
        "created_at": record.created_at,
        "success": record.success,
        "j_final": record.j_final,
        "n_iter": record.n_iter,
        "nt_pulse": record.nt_pulse,
        "offsets_n": record.offsets_n,
        "b1_n": record.b1_n,
        "latest": record.run_id == latest_run_id,
    }
    for record in records
]

if rows:
    st.dataframe(rows, use_container_width=True)
