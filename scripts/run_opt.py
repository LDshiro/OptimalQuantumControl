from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from refocus_opt import (  # noqa: E402
    ProgressLogger,
    RefocusConfig,
    run_optimization,
    save_run,
    utc_now,
)
from refocus_opt.utils import make_run_id  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run refocus optimization.")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to JSON config (e.g., examples/config_default.json).",
    )
    parser.add_argument(
        "--runs-root",
        default="runs",
        help="Root directory for saved runs (default: runs).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run ID. If omitted, a new ID will be generated.",
    )
    parser.add_argument(
        "--grad-method",
        choices=("analytic", "autodiff"),
        default="analytic",
        help="Gradient method: analytic or autodiff (default: analytic).",
    )
    parser.add_argument(
        "--autodiff-jit",
        action="store_true",
        help="Enable JAX JIT for autodiff (optional).",
    )
    parser.add_argument(
        "--opt-method",
        choices=("L-BFGS", "BFGS"),
        default="L-BFGS",
        help="Optimization method: L-BFGS or BFGS (default: L-BFGS).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    progress_logger = None
    run_id = args.run_id or make_run_id()
    run_dir = Path(args.runs_root) / run_id
    exit_code = 1
    error_message = ""
    try:
        config_path = Path(args.config)
        run_dir.mkdir(parents=True, exist_ok=True)
        config_text = config_path.read_text(encoding="utf-8")
        (run_dir / "config.json").write_text(config_text, encoding="utf-8")
        config = RefocusConfig.from_json(run_dir / "config.json")
        progress_logger = ProgressLogger(run_dir)
        progress_logger.write_status(
            run_id=run_id,
            state="running",
            started_at=utc_now(),
            pid=os.getpid(),
        )
        result = run_optimization(
            config,
            progress_logger=progress_logger,
            grad_method=args.grad_method,
            autodiff_jit=args.autodiff_jit,
            opt_method=args.opt_method,
        )
        if progress_logger is not None:
            progress_logger.mark_done(utc_now())
        save_run(config, result, runs_root=args.runs_root, run_id=run_id)
        exit_code = 0
    except RuntimeError as exc:
        message = str(exc)
        if "canceled" in message.lower():
            if progress_logger is not None:
                progress_logger.mark_canceled(utc_now())
            error_message = "Canceled."
        else:
            if progress_logger is not None:
                progress_logger.mark_failed(utc_now(), message=message)
            error_message = f"Error: {message}"
    except Exception as exc:
        message = str(exc)
        if progress_logger is not None:
            progress_logger.mark_failed(utc_now(), message=message)
        error_message = f"Error: {message}"
    finally:
        print(f"RUN_ID={run_id}")
        print(f"RUN_DIR={run_dir}")
        if error_message:
            print(error_message, file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
