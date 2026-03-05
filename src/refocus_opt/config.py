from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .grid import RefocusGrid


@dataclass
class RefocusConfig:
    nt_pulse: int
    dt: float
    t_dephase: float
    offsets_min: float
    offsets_max: float
    offsets_n: int
    b1_min: float
    b1_max: float
    b1_n: int
    lam_rf: float
    lam_s: float
    target: tuple[float, float, float]
    init_ux_value: float
    init_ux_add: float
    init_uy_value: float
    init_uy_add: float
    bound_ux_min: float
    bound_ux_max: float
    bound_uy_min: float
    bound_uy_max: float
    solver_maxiter: int
    solver_ftol: float
    history_stride: int

    def __post_init__(self) -> None:
        self.nt_pulse = int(self.nt_pulse)
        self.offsets_n = int(self.offsets_n)
        self.b1_n = int(self.b1_n)
        self.solver_maxiter = int(self.solver_maxiter)
        self.history_stride = int(self.history_stride)
        self.lam_rf = float(self.lam_rf)
        self.lam_s = float(self.lam_s)
        if len(self.target) != 3:
            raise ValueError("target must have length 3.")
        self.target = (
            float(self.target[0]),
            float(self.target[1]),
            float(self.target[2]),
        )
        self.init_ux_value = float(self.init_ux_value)
        self.init_ux_add = float(self.init_ux_add)
        self.init_uy_value = float(self.init_uy_value)
        self.init_uy_add = float(self.init_uy_add)
        self.bound_ux_min = float(self.bound_ux_min)
        self.bound_ux_max = float(self.bound_ux_max)
        self.bound_uy_min = float(self.bound_uy_min)
        self.bound_uy_max = float(self.bound_uy_max)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["target"] = list(self.target)
        return data

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RefocusConfig":
        field_names = {field.name for field in fields(cls)}
        filtered = {key: value for key, value in data.items() if key in field_names}
        target = filtered.get("target")
        if target is not None:
            filtered["target"] = (
                float(target[0]),
                float(target[1]),
                float(target[2]),
            )
        if "lam_s" not in filtered:
            filtered["lam_s"] = float(data.get("lam_s", 0.0))
        if "init_ux_value" not in filtered or "init_uy_value" not in filtered:
            r_value = float(data.get("init_r_value", 0.0))
            r_add = float(data.get("init_r_add", 0.0))
            theta_value = float(data.get("init_theta_value", 0.0))
            c = float(np.cos(theta_value))
            s = float(np.sin(theta_value))
            filtered.setdefault("init_ux_value", r_value * c)
            filtered.setdefault("init_ux_add", r_add * c)
            filtered.setdefault("init_uy_value", r_value * s)
            filtered.setdefault("init_uy_add", r_add * s)
        else:
            filtered.setdefault("init_ux_add", float(data.get("init_ux_add", 0.0)))
            filtered.setdefault("init_uy_add", float(data.get("init_uy_add", 0.0)))
        if "bound_ux_min" not in filtered or "bound_uy_min" not in filtered:
            bound_r_min = float(data.get("bound_r_min", -1.0))
            bound_r_max = float(data.get("bound_r_max", 1.0))
            filtered.setdefault("bound_ux_min", bound_r_min)
            filtered.setdefault("bound_ux_max", bound_r_max)
            filtered.setdefault("bound_uy_min", bound_r_min)
            filtered.setdefault("bound_uy_max", bound_r_max)
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path) -> "RefocusConfig":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def make_grid(self) -> "RefocusGrid":
        from .grid import make_grid

        return make_grid(self)


RefocusConfigLike = RefocusConfig | dict[str, Any]
