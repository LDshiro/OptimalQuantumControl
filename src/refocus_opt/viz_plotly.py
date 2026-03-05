from __future__ import annotations

from typing import Iterable

import numpy as np
import plotly.graph_objects as go


def _wireframe_traces(
    *,
    radius: float = 1.0,
    n_lat: int = 6,
    n_lon: int = 9,
    color: str = "rgba(80, 80, 80, 0.5)",
) -> list[go.Scatter3d]:
    traces: list[go.Scatter3d] = []
    u = np.linspace(0.0, 2.0 * np.pi, 72)

    latitudes = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_lat)
    for lat in latitudes:
        r_xy = radius * np.cos(lat)
        z = radius * np.sin(lat)
        x = r_xy * np.cos(u)
        y = r_xy * np.sin(u)
        traces.append(
            go.Scatter3d(
                x=x,
                y=y,
                z=np.full_like(x, z),
                mode="lines",
                line={"color": color, "width": 2},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    v = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 72)
    longitudes = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    for lon in longitudes:
        x = radius * np.cos(v) * np.cos(lon)
        y = radius * np.cos(v) * np.sin(lon)
        z = radius * np.sin(v)
        traces.append(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="lines",
                line={"color": color, "width": 2},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    return traces


def _axis_traces(
    *,
    axis_extent: float = 1.1,
    color: str = "rgba(50, 50, 50, 0.6)",
) -> list[go.Scatter3d]:
    return [
        go.Scatter3d(
            x=[-axis_extent, axis_extent],
            y=[0.0, 0.0],
            z=[0.0, 0.0],
            mode="lines",
            line={"color": color, "width": 4},
            hoverinfo="skip",
            showlegend=False,
        ),
        go.Scatter3d(
            x=[0.0, 0.0],
            y=[-axis_extent, axis_extent],
            z=[0.0, 0.0],
            mode="lines",
            line={"color": color, "width": 4},
            hoverinfo="skip",
            showlegend=False,
        ),
        go.Scatter3d(
            x=[0.0, 0.0],
            y=[0.0, 0.0],
            z=[-axis_extent, axis_extent],
            mode="lines",
            line={"color": color, "width": 4},
            hoverinfo="skip",
            showlegend=False,
        ),
    ]


def _downsample_traj(
    traj: np.ndarray, downsample: int
) -> tuple[np.ndarray, np.ndarray]:
    downsample = max(1, int(downsample))
    k, t_total, _ = traj.shape
    indices = np.arange(0, t_total, downsample, dtype=int)
    return traj[:, indices, :], indices


def _as_list(values: Iterable[int]) -> list[int]:
    return [int(v) for v in values]


def build_bloch_figure(
    traj: np.ndarray,
    t_idx: int,
    vector_spin: int,
    downsample: int,
    *,
    radius: float = 1.0,
    extent: float = 1.15,
    axis_extent: float = 1.1,
    height: int | None = 700,
    show_endpoints: bool = True,
) -> go.Figure:
    if traj.ndim != 3 or traj.shape[2] != 3:
        raise ValueError("traj must have shape (K, T, 3).")

    k, t_total, _ = traj.shape
    data: list[go.Scatter3d] = []
    data.extend(_wireframe_traces(radius=radius))
    data.extend(_axis_traces(axis_extent=axis_extent))

    if k == 0:
        fig = go.Figure(data=data)
        fig.update_layout(
            scene={
                "aspectmode": "cube",
                "xaxis": {"range": [-extent, extent]},
                "yaxis": {"range": [-extent, extent]},
                "zaxis": {"range": [-extent, extent]},
            },
            height=height,
            margin={"l": 0, "r": 0, "t": 0, "b": 0},
        )
        return fig

    t_idx = int(np.clip(t_idx, 0, t_total - 1))
    vector_spin = int(np.clip(vector_spin, 0, k - 1))

    traj_ds, ds_idx = _downsample_traj(traj, downsample)

    starts = traj_ds[:, 0, :]
    ends = traj_ds[:, -1, :]
    for i in range(k):
        line = traj_ds[i]
        data.append(
            go.Scatter3d(
                x=line[:, 0],
                y=line[:, 1],
                z=line[:, 2],
                mode="lines",
                line={"width": 3},
                name=f"spin {i}",
                showlegend=False,
            )
        )

    if show_endpoints:
        data.append(
            go.Scatter3d(
                x=starts[:, 0],
                y=starts[:, 1],
                z=starts[:, 2],
                mode="markers",
                marker={"size": 3, "color": "rgba(60, 60, 60, 0.8)"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        data.append(
            go.Scatter3d(
                x=ends[:, 0],
                y=ends[:, 1],
                z=ends[:, 2],
                mode="markers",
                marker={"size": 3, "color": "rgba(30, 30, 30, 0.9)"},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    vec = traj[vector_spin, t_idx]
    data.append(
        go.Scatter3d(
            x=[0.0, float(vec[0])],
            y=[0.0, float(vec[1])],
            z=[0.0, float(vec[2])],
            mode="lines+markers",
            line={"color": "rgba(200, 50, 50, 0.9)", "width": 6},
            marker={"size": 4},
            name="M(t)",
            showlegend=False,
        )
    )

    fig = go.Figure(data=data)
    fig.update_layout(
        scene={
            "aspectmode": "cube",
            "xaxis": {"range": [-extent, extent]},
            "yaxis": {"range": [-extent, extent]},
            "zaxis": {"range": [-extent, extent]},
        },
        height=height,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
    )
    fig.update_traces(hoverinfo="skip", selector={"mode": "lines"})
    fig.update_layout(
        scene_camera={
            "eye": {"x": 1.6, "y": 1.6, "z": 0.8},
        }
    )
    fig.layout.meta = {"time_index_map": _as_list(ds_idx)}
    return fig
