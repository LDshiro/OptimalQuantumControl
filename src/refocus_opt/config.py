from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, TYPE_CHECKING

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
    target: tuple[float, float, float]
    init_r_value: float
    init_r_add: float
    init_theta_value: float
    bound_r_min: float
    bound_r_max: float
    bound_theta_min: float
    bound_theta_max: float
    solver_maxiter: int
    solver_ftol: float
    history_stride: int

    def __post_init__(self) -> None:
        self.nt_pulse = int(self.nt_pulse)
        self.offsets_n = int(self.offsets_n)
        self.b1_n = int(self.b1_n)
        self.solver_maxiter = int(self.solver_maxiter)
        self.history_stride = int(self.history_stride)
        if len(self.target) != 3:
            raise ValueError("target must have length 3.")
        self.target = (
            float(self.target[0]),
            float(self.target[1]),
            float(self.target[2]),
        )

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
