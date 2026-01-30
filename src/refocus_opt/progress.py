from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class RunStatus:
    run_id: str | None = None
    state: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    iter: int | None = None
    j: float | None = None
    message: str | None = None
    pid: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProgressLogger:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.run_dir / "status.json"
        self.progress_path = self.run_dir / "progress.jsonl"
        self.cancel_path = self.run_dir / "cancel.txt"

    def write_status(self, **fields: Any) -> None:
        payload = self._load_status()
        payload.update(fields)
        self.status_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    def append_progress(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self.progress_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def mark_running(self, pid: int, started_at: str) -> None:
        self.write_status(state="running", pid=pid, started_at=started_at)

    def mark_done(self, finished_at: str, message: str = "") -> None:
        self.write_status(state="done", finished_at=finished_at, message=message)

    def mark_failed(self, finished_at: str, message: str) -> None:
        self.write_status(state="failed", finished_at=finished_at, message=message)

    def mark_canceled(self, finished_at: str, message: str = "Canceled") -> None:
        self.write_status(state="canceled", finished_at=finished_at, message=message)

    def cancel_requested(self) -> bool:
        return self.cancel_path.exists()

    def _load_status(self) -> dict[str, Any]:
        if not self.status_path.exists():
            return {}
        try:
            return json.loads(self.status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}


def read_status(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir) / "status.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def read_progress(run_dir: str | Path, max_lines: int = 500) -> list[dict[str, Any]]:
    path = Path(run_dir) / "progress.jsonl"
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines[-max_lines:]:
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            records.append(data)
    return records


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
