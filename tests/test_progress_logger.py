from __future__ import annotations

import sys
from pathlib import Path


def test_progress_logger_roundtrip(tmp_path: Path) -> None:
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
    from refocus_opt.progress import ProgressLogger, read_progress, read_status

    run_dir = tmp_path / "run-1"
    logger = ProgressLogger(run_dir)

    logger.mark_running(pid=1234, started_at="2026-01-30T00:00:00Z")
    status_path = run_dir / "status.json"
    assert status_path.exists()

    logger.append_progress({"iter": 1, "j": 1.0})
    logger.append_progress({"iter": 2, "j": 0.5})
    progress_path = run_dir / "progress.jsonl"
    assert progress_path.exists()
    lines = progress_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    status = read_status(run_dir)
    progress = read_progress(run_dir)
    assert status.get("state") == "running"
    assert len(progress) == 2

    cancel_path = run_dir / "cancel.txt"
    cancel_path.write_text("cancel", encoding="utf-8")
    assert logger.cancel_requested()
