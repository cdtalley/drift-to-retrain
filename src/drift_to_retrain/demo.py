"""End-to-end demo: benchmark detectors and policies, then write charts, log and results."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .benchmark import (
    aggregate_lifecycle,
    detector_benchmark,
    lifecycle_benchmark,
    summarize_detectors,
)
from .gate import GateConfig
from .plots import plot_detectors, plot_timeline
from .report import run_log
from .simulate import SimConfig
from .stream import WINDOWS_PER_DAY, StreamConfig


def gate_for_fleet(n_devices: int) -> GateConfig:
    """Require three days of labeled shadow traffic, capped at 6,000 rows."""
    return GateConfig(min_labeled=min(6000, n_devices * WINDOWS_PER_DAY * 3))


def run_demo(
    out: str | Path = "docs",
    seeds: list[int] | None = None,
    n_devices: int = 500,
    days: int = 150,
) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = seeds or [42, 7, 11, 23, 99]
    base = StreamConfig(n_devices=n_devices, days=days)
    cfg = SimConfig(gate=gate_for_fleet(n_devices))
    t0 = time.perf_counter()

    det_df = detector_benchmark(seeds, base, cfg)
    det_summary = summarize_detectors(det_df)
    summaries, first = lifecycle_benchmark(seeds, base, cfg)
    assert first is not None
    agg = aggregate_lifecycle(summaries)

    plot_timeline(first, out / "timeline.png")
    plot_detectors(det_summary, out / "detectors.png")
    (out / "run_log.md").write_text(run_log(first["managed"]))

    results: dict[str, Any] = {
        "data": "synthetic",
        "stream": {**base.__dict__, "seeds": seeds},
        "sim_config": {k: v for k, v in cfg.__dict__.items() if k not in ("gate", "retrain")},
        "gate": cfg.gate.__dict__,
        "retrain": {**cfg.retrain.__dict__},
        "detectors": det_summary,
        "lifecycle": agg,
        "lifecycle_per_seed": summaries,
        "demo_seed_events": [
            {k: v for k, v in e.items() if k != "steps"} for e in first["managed"].events
        ],
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    return results
