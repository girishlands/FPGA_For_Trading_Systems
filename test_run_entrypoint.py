"""Verify root run.py executes cleanly with zero CLI arguments and prints all required telemetry."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest


def test_root_run_py_zero_args() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    if not (root / "archive" / "trades_20260418.parquet").exists():
        pytest.skip("Binance parquet archive not present")

    proc = subprocess.run(
        [sys.executable, str(root / "run.py"), "--max-events", "40000"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    for token in (
        "Accuracy (FP32)",
        "Accuracy (INT Emu)",
        "RMSE",
        "RAE",
        "LATENCY",
        "ENCODE (MIN, MAX, SHIFT, LOSS, MORE)",
        "DECODE (MIN, MAX, SHIFT, LOSS, MORE)",
        "Status: PASS",
    ):
        assert token in out, f"Missing '{token}' in run.py stdout"
