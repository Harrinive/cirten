"""Shared JSON output and timing utilities for ``cirten`` benchmark scripts."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_result(name: str, payload: dict[str, Any]) -> Path:
    """Write a structured benchmark result JSON atomically into ``benchmarks/results/``."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "benchmark": name,
        "os": platform.system(),
        "arch": platform.machine(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "omp_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        **payload,
    }
    path = RESULTS_DIR / f"{name}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(out, indent=2, sort_keys=True, default=_json_default), encoding="utf-8"
    )
    tmp.replace(path)
    status = "PASS" if out.get("passed", False) else "FAIL"
    print(f"[{status}] {name} -> {path} ({out.get('wall_s', 0.0):.2f}s)", flush=True)
    return path
