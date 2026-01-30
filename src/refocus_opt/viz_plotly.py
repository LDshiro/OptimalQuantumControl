from __future__ import annotations

import numpy as np
import plotly.graph_objects as go


def _wireframe_traces(
    radius: float = 1.0,
    n_lat: int = 7,
    n_lon: int = 12,
    color: str = "rgba(90, 90, 90, 0.5)",
) -> list[go.Scatter3d]:
    traces: list[go.Scatter3d] = []
    u = np.linspace(0.0, 2.0 * np.pi, 80)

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

    v = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 80)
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
    extent: float = 1.1,
    color: str = "rgba(50, 50, 50, 0.6)",
) -> list[go.Scatter3d]:
    return [
        go.Scatter3d(
            x=[-extent, extent],
            y=[0.0, 0.0],
            z=[0.0, 0.0],
            mode="lines",
            line={"color": color, "width": 4},
            hoverinfo="skip",
            showlegend=False,
        ),
        go.Scatter3d(
            x=[0.0, 0.0],
            y=[-extent, extent],
            z=[0.0, 0.0],
            mode="lines",
            line={"color": color, "width": 4},
            hoverinfo="skip",
            showlegend=False,
        ),
        go.Scatter3d(
            x=[0.0, 0.0],
            y=[0.0, 0.0],
            z=[-extent, extent],
            mode="lines",
            line={"color": color, "width": 4},
            hoverinfo="skip",
            showlegend=False,
        ),
    ]


def _axis_label_traces(
    extent: float = 1.1,
    color: str = "rgba(30, 30, 30, 0.85)",
    label_scale: float = 0.95,
) -> list[go.Scatter3d]:
    e = extent * label_scale
    labels = [
        (e, 0.0, 0.0, "|+⟩"),
        (-e, 0.0, 0.0, "|-⟩"),
        (0.0, e, 0.0, "|+i⟩"),
        (0.0, -e, 0.0, "|-i⟩"),
        (0.0, 0.0, e, "|0⟩"),
        (0.0, 0.0, -e, "|1⟩"),
    ]
    traces: list[go.Scatter3d] = []
    for x, y, z, text in labels:
        traces.append(
            go.Scatter3d(
                x=[x],
                y=[y],
                z=[z],
                mode="text",
                text=[text],
                textfont={"color": color, "size": 32},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    return traces


def build_bloch_figure(
    traj_subset: np.ndarray,
    t_idx: int,
    vector_spin: int,
    downsample: int,
    *,
    radius: float = 1.0,
    extent: float = 1.1,
    height: int | None = 700,
) -> go.Figure:
    if traj_subset.ndim != 3 or traj_subset.shape[2] != 3:
        raise ValueError("traj_subset must have shape (K, T, 3).")

    downsample = max(1, int(downsample))
    k, t_total, _ = traj_subset.shape
    if k == 0:
        data = _wireframe_traces(radius=radius) + _axis_traces(extent=extent)
        data.extend(_axis_label_traces(extent=extent))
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

    data: list[go.Scatter3d] = []
    data.extend(_wireframe_traces(radius=radius))
    data.extend(_axis_traces(extent=extent))
    data.extend(_axis_label_traces(extent=extent))

    traj_ds = traj_subset[:, ::downsample, :]
    for i in range(k):
        traj = traj_ds[i]
        data.append(
            go.Scatter3d(
                x=traj[:, 0],
                y=traj[:, 1],
                z=traj[:, 2],
                mode="lines",
                line={"width": 3},
                name=f"spin {i}",
                showlegend=False,
            )
        )

    vec = traj_subset[vector_spin, t_idx]
    data.append(
        go.Scatter3d(
            x=[0.0, vec[0]],
            y=[0.0, vec[1]],
            z=[0.0, vec[2]],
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
    return fig
