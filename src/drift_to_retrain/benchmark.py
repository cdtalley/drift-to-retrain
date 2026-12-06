"""Multi-seed measurement: detection delay, false alarms, and model quality by policy.

Two experiments:

**Detector benchmark.** Each detector runs against a fixed reference (the initial champion's
training data) on three streams per seed: covariate drift only, concept drift only, and a
drift-free control. Single-drift streams keep the delays clean: a detector that is still
alarming about the heat wave cannot claim credit for spotting the firmware rollout.

* *detection delay* - days from onset to the first alarm on the single-drift stream
* *false alarms* - alarms before onset on the drift streams plus every alarm on the control

**Lifecycle benchmark.** The ``static``, ``scheduled`` and ``managed`` policies serve the full
two-drift stream; ``managed`` also serves the control to count needless model swaps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .detectors import KSDetector, PerformanceDetector, PSIDetector
from .model import excess_log_loss, train_model
from .simulate import SimConfig, SimResult, simulate
from .stream import MONITORED, TARGET, FleetStream, StreamConfig, make_stream

DETECTORS = ("psi", "ks", "ks_no_floor", "performance")


@dataclass
class DetectorRun:
    fired: dict[str, list[int]] = field(default_factory=dict)


def detector_pass(stream: FleetStream, cfg: SimConfig) -> DetectorRun:
    """Run every detector over the stream with a fixed reference and the initial champion."""
    start, delay = cfg.serve_start, cfg.label_delay
    split = start - cfg.initial_holdout_days
    train0 = stream.days(0, split)
    champion = train_model(train0, (0, split), seed=cfg.seed)
    ref = train0.sample(n=min(cfg.reference_rows, len(train0)), random_state=cfg.seed)
    dets: dict[str, Any] = {
        "psi": PSIDetector(ref, MONITORED, cfg.psi_threshold, cfg.patience),
        "ks": KSDetector(ref, MONITORED, cfg.ks_alpha, cfg.ks_min_statistic, cfg.patience),
        "ks_no_floor": KSDetector(ref, MONITORED, cfg.ks_alpha, 0.0, cfg.patience),
    }
    hold = [
        excess_log_loss(g[TARGET].to_numpy(), champion.predict_proba(g))
        for _, g in stream.days(split, start).groupby("day")
    ]
    perf = PerformanceDetector(hold, cfg.cusum_k, cfg.cusum_h)
    out = DetectorRun({name: [] for name in DETECTORS})
    served: dict[int, np.ndarray] = {}
    for d in range(start, stream.config.days):
        batch = stream.day(d)
        served[d] = champion.predict_proba(batch)
        for name, det in dets.items():
            if det.update(d, batch).fired:
                out.fired[name].append(d)
        ld = d - delay
        if ld >= start:
            y = stream.day(ld)[TARGET].to_numpy()
            if perf.update(d, y, served[ld]).fired:
                out.fired["performance"].append(d)
    return out


def _first_after(days: list[int], onset: int) -> int | None:
    later = [d for d in days if d >= onset]
    return later[0] - onset if later else None


def detector_benchmark(seeds: list[int], base: StreamConfig, cfg: SimConfig) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        streams = {
            "covariate": StreamConfig(**{**base.__dict__, "seed": seed, "concept_onset": None}),
            "concept": StreamConfig(**{**base.__dict__, "seed": seed, "covariate_onset": None}),
            "control": StreamConfig(**{**base.__dict__, "seed": seed, "drift_free": True}),
        }
        for kind, scfg in streams.items():
            run = detector_pass(make_stream(scfg), cfg)
            onset = (
                scfg.covariate_onset
                if kind == "covariate"
                else scfg.concept_onset
                if kind == "concept"
                else None
            )
            for det in DETECTORS:
                fired = run.fired[det]
                if onset is None:
                    false_alarms, delay = len(fired), None
                else:
                    false_alarms = len([d for d in fired if d < onset])
                    delay = _first_after(fired, onset)
                rows.append(
                    {
                        "seed": seed,
                        "stream": kind,
                        "detector": det,
                        "delay_days": delay,
                        "false_alarms": false_alarms,
                        "monitored_days": scfg.days - cfg.serve_start
                        if onset is None
                        else onset - cfg.serve_start,
                    }
                )
    return pd.DataFrame(rows)


def summarize_detectors(df: pd.DataFrame) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    n_seeds = df["seed"].nunique()
    for det in DETECTORS:
        sub = df[df["detector"] == det]
        row: dict[str, Any] = {"detector": det}
        for kind in ("covariate", "concept"):
            s = sub[sub["stream"] == kind]["delay_days"].dropna()
            row[f"{kind}_detected"] = f"{len(s)}/{n_seeds}"
            row[f"{kind}_median_delay"] = float(s.median()) if len(s) else None
        fa = sub["false_alarms"].sum()
        days = sub["monitored_days"].sum()
        row["false_alarms"] = int(fa)
        row["false_alarms_per_100_days"] = round(100 * fa / days, 2)
        row["control_false_alarms"] = int(sub[sub["stream"] == "control"]["false_alarms"].sum())
        out.append(row)
    return out


def phase_auc(result: SimResult, start: int, end: int) -> float:
    d = result.daily
    return float(d[(d["day"] >= start) & (d["day"] < end)]["auc"].mean())


def promotion_effects(
    managed: SimResult, static: SimResult, window: int = 7
) -> list[dict[str, Any]]:
    """Served AUC in the week before vs after each promotion, plus the static counterfactual."""
    out = []
    for e in managed.events:
        if e["event"] != "promoted":
            continue
        day = e["day"]
        before = phase_auc(managed, day - window + 1, day + 1)
        after = phase_auc(managed, day + 1, day + 1 + window)
        static_after = phase_auc(static, day + 1, day + 1 + window)
        out.append(
            {
                "day": day,
                "trigger": e["trigger"],
                "auc_before": before,
                "auc_after": after,
                "static_auc_after": static_after,
                "shadow_auc_diff": e.get("auc_diff"),
            }
        )
    return out


def lifecycle_summary(results: dict[str, SimResult], control: SimResult) -> dict[str, Any]:
    stream = results["static"].stream
    cfg = stream.config
    cov, con = cfg.covariate_onset or cfg.days, cfg.concept_onset or cfg.days
    settled = con + cfg.rollout_days
    phases = {
        "pre_drift": (results["static"].daily["day"].min(), cov),
        "heat_wave": (cov, con),
        "firmware_rollout": (con, settled),
        "after_rollout": (settled, cfg.days),
    }
    out: dict[str, Any] = {"phases": {k: list(map(int, v)) for k, v in phases.items()}}
    for name, res in results.items():
        ev = res.events
        out[name] = {
            "auc": {k: phase_auc(res, *v) for k, v in phases.items()},
            "promotions": sum(e["event"] == "promoted" for e in ev),
            "retrains": sum(e["event"] in ("retrain", "retrain_failed") for e in ev)
            if name == "managed"
            else sum(e["event"] == "promoted" for e in ev),
            "rejected": sum(e["event"] == "rejected" for e in ev),
            "failed_offline": sum(e["event"] == "retrain_failed" for e in ev),
        }
    out["promotion_effects"] = promotion_effects(results["managed"], results["static"])
    out["control"] = {
        "retrains": sum(e["event"] in ("retrain", "retrain_failed") for e in control.events),
        "promotions": sum(e["event"] == "promoted" for e in control.events),
        "rejected": sum(e["event"] == "rejected" for e in control.events),
    }
    return out


def lifecycle_benchmark(
    seeds: list[int], base: StreamConfig, cfg: SimConfig
) -> tuple[list[dict[str, Any]], dict[str, SimResult] | None]:
    """Run all policies per seed. Returns per-seed summaries and the first seed's results."""
    summaries: list[dict[str, Any]] = []
    first: dict[str, SimResult] | None = None
    for seed in seeds:
        scfg = StreamConfig(**{**base.__dict__, "seed": seed})
        stream = make_stream(scfg)
        results = {
            p: simulate(stream, SimConfig(**{**cfg.__dict__, "policy": p}))
            for p in ("static", "scheduled", "managed")
        }
        control_stream = make_stream(StreamConfig(**{**scfg.__dict__, "drift_free": True}))
        control = simulate(control_stream, SimConfig(**{**cfg.__dict__, "policy": "managed"}))
        summary = lifecycle_summary(results, control)
        summary["seed"] = seed
        summaries.append(summary)
        if first is None:
            first = results
    return summaries, first


def aggregate_lifecycle(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    policies = ("static", "scheduled", "managed")
    phases = list(summaries[0]["phases"])
    agg: dict[str, Any] = {"seeds": len(summaries), "phases": summaries[0]["phases"]}
    for p in policies:
        agg[p] = {
            "auc": {ph: float(np.mean([s[p]["auc"][ph] for s in summaries])) for ph in phases},
            "mean_promotions": float(np.mean([s[p]["promotions"] for s in summaries])),
            "mean_retrains": float(np.mean([s[p]["retrains"] for s in summaries])),
        }
    agg["managed"]["mean_rejected"] = float(np.mean([s["managed"]["rejected"] for s in summaries]))
    agg["managed"]["mean_failed_offline"] = float(
        np.mean([s["managed"]["failed_offline"] for s in summaries])
    )
    effects = [e for s in summaries for e in s["promotion_effects"]]
    agg["promotions_total"] = len(effects)
    if effects:
        agg["promotion_auc_before"] = float(np.mean([e["auc_before"] for e in effects]))
        agg["promotion_auc_after"] = float(np.mean([e["auc_after"] for e in effects]))
        agg["promotion_static_after"] = float(np.mean([e["static_auc_after"] for e in effects]))
        agg["promotions_with_gain"] = int(sum(e["auc_after"] > e["auc_before"] for e in effects))
    agg["control"] = {
        k: int(sum(s["control"][k] for s in summaries))
        for k in ("retrains", "promotions", "rejected")
    }
    return agg
