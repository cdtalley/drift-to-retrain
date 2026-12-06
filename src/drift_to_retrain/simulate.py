"""End-to-end lifecycle simulation on the synthetic fleet stream.

Three policies serve the same stream so they can be compared day by day:

* ``static``    - train once, never touch the model again (what silently happens in many fleets).
* ``scheduled`` - retrain every ``schedule_every`` days and promote blindly, no gate.
* ``managed``   - drift detectors trigger the retrain pipeline, the candidate runs in shadow,
  and the champion/challenger gate decides. This is the system this repo is about.

The system only ever sees labels ``label_delay`` days after a prediction is served; the daily
AUC used for reporting is computed from ground truth the policy cannot see.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from .detectors import DriftSignal, KSDetector, PerformanceDetector, PSIDetector
from .gate import GateConfig, evaluate_gate
from .model import auc, excess_log_loss, train_model
from .pipeline import PipelineRun, RetrainConfig, run_retrain
from .registry import FileModelRegistry
from .shadow import ShadowScorer
from .stream import MONITORED, TARGET, FleetStream, StreamConfig, make_stream

Policy = Literal["static", "scheduled", "managed"]
DATA_DETECTORS = ("psi", "ks")


@dataclass(frozen=True)
class SimConfig:
    policy: Policy = "managed"
    serve_start: int = 28
    initial_holdout_days: int = 7
    label_delay: int = 3
    cooldown_days: int = 7
    schedule_every: int = 14
    reference_rows: int = 20_000
    psi_threshold: float = 0.2
    ks_alpha: float = 0.01
    ks_min_statistic: float = 0.12
    rebase_days: int = 14
    patience: int = 3
    cusum_k: float = 1.0
    cusum_h: float = 5.0
    gate: GateConfig = field(default_factory=GateConfig)
    retrain: RetrainConfig = field(default_factory=RetrainConfig)
    seed: int = 0


@dataclass
class SimResult:
    policy: Policy
    stream: FleetStream
    daily: pd.DataFrame
    trace: pd.DataFrame
    alarms: list[DriftSignal] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    runs: list[PipelineRun] = field(default_factory=list)
    registry_events: list[dict[str, Any]] = field(default_factory=list)

    def promotions(self) -> list[int]:
        return [e["day"] for e in self.events if e["event"] == "promoted"]


def _reference_sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(frame) <= n:
        return frame
    return frame.sample(n=n, random_state=seed)


def simulate(
    stream: FleetStream,
    config: SimConfig | None = None,
    registry_root: str | Path | None = None,
) -> SimResult:
    cfg = config or SimConfig()
    tmp = None
    if registry_root is None:
        tmp = tempfile.TemporaryDirectory()
        registry_root = tmp.name
    registry = FileModelRegistry(registry_root)
    try:
        return _run(stream, cfg, registry)
    finally:
        if tmp is not None:
            tmp.cleanup()


def _run(stream: FleetStream, cfg: SimConfig, registry: FileModelRegistry) -> SimResult:
    start, delay = cfg.serve_start, cfg.label_delay
    split = start - cfg.initial_holdout_days
    train0 = stream.days(0, split)
    champion = train_model(train0, (0, split), seed=cfg.seed)
    version = registry.register(champion, start - 1, {"trigger": "initial"})
    registry.set_stage(version, "champion", start - 1, reason="initial")

    hold_excess = [
        excess_log_loss(g[TARGET].to_numpy(), champion.predict_proba(g))
        for _, g in stream.days(split, start).groupby("day")
    ]
    psi_det = PSIDetector(
        _reference_sample(train0, cfg.reference_rows, cfg.seed),
        MONITORED,
        cfg.psi_threshold,
        cfg.patience,
    )
    ks_det = KSDetector(
        _reference_sample(train0, cfg.reference_rows, cfg.seed),
        MONITORED,
        cfg.ks_alpha,
        cfg.ks_min_statistic,
        cfg.patience,
    )
    perf_det = PerformanceDetector(hold_excess, cfg.cusum_k, cfg.cusum_h)

    served: dict[int, np.ndarray] = {}
    perf_from = start
    shadow: ShadowScorer | None = None
    shadow_run: PipelineRun | None = None
    last_action = -(10**9)
    daily_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    alarms: list[DriftSignal] = []
    events: list[dict[str, Any]] = []
    runs: list[PipelineRun] = []

    for d in range(start, stream.config.days):
        batch = stream.day(d)
        p = champion.predict_proba(batch)
        served[d] = p
        if shadow is not None:
            shadow.score(d, batch, p)
        daily_rows.append(
            {
                "day": d,
                "auc": auc(batch[TARGET].to_numpy(), p),
                "version": version,
                "positive_rate": float(batch[TARGET].mean()),
            }
        )
        if cfg.policy == "static":
            continue

        if cfg.policy == "scheduled":
            if (d - start) % cfg.schedule_every == 0 and d > start:
                last = d - delay
                window = stream.days(last - cfg.retrain.window_days, last)
                champion = train_model(window, (last - cfg.retrain.window_days, last), cfg.seed)
                version = registry.register(champion, d, {"trigger": "schedule"})
                registry.set_stage(version, "champion", d, reason="schedule")
                events.append({"day": d, "event": "promoted", "version": version})
            continue

        # managed policy -------------------------------------------------------------------
        sig_psi = psi_det.update(d, batch)
        sig_ks = ks_det.update(d, batch)
        sig_perf: DriftSignal | None = None
        labeled_day = d - delay
        if labeled_day >= start:
            labeled = stream.day(labeled_day)
            if labeled_day >= perf_from:
                sig_perf = perf_det.update(d, labeled[TARGET].to_numpy(), served[labeled_day])
            if shadow is not None:
                shadow.labels_arrived(labeled_day, labeled)
        trace_rows.append(
            {
                "day": d,
                "psi_max": sig_psi.statistic,
                "psi_feature": sig_psi.worst_feature,
                "ks_max": sig_ks.statistic,
                "cusum": sig_perf.statistic if sig_perf else np.nan,
            }
        )
        fired = [s for s in (sig_psi, sig_ks, sig_perf) if s is not None and s.fired]
        alarms.extend(fired)

        if shadow is not None and shadow_run is not None and shadow_run.model is not None:
            y, p_champ, p_chal = shadow.paired()
            decision = evaluate_gate(
                y,
                p_champ,
                p_chal,
                shadow.shadow_days(d),
                cfg.gate,
            )
            if decision.action != "continue":
                event = {
                    "day": d,
                    "event": "promoted" if decision.action == "promote" else "rejected",
                    "version": shadow.version,
                    "trigger": shadow_run.trigger,
                    "reasons": decision.reasons,
                    **{k: round(v, 4) for k, v in decision.metrics.items()},
                }
                events.append(event)
                if decision.action == "promote":
                    champion = shadow_run.model
                    version = shadow.version
                    registry.set_stage(version, "champion", d, reason="; ".join(decision.reasons))
                    first, last = champion.train_days
                    ref = stream.days(first, last)
                    psi_det.rebase(_reference_sample(ref, cfg.reference_rows, cfg.seed))
                    ks_det.rebase(_reference_sample(ref, cfg.reference_rows, cfg.seed))
                    shadow_excess = [
                        excess_log_loss(yy, pp)
                        for yy, pp in zip(shadow.log.y, shadow.log.challenger, strict=True)
                    ]
                    perf_det.rebase(shadow_run.holdout_excess + shadow_excess)
                    perf_from = d + 1
                else:
                    registry.set_stage(
                        shadow.version, "rejected", d, reason="; ".join(decision.reasons)
                    )
                    if shadow_run.trigger.startswith("data"):
                        _acknowledge(stream, d, cfg, psi_det, ks_det, events)
                shadow, shadow_run, last_action = None, None, d
            continue

        if d - last_action < cfg.cooldown_days:
            continue
        trigger = None
        if sig_perf is not None and sig_perf.fired:
            trigger = "performance (CUSUM on excess log loss)"
        else:
            data_fired = [s for s in (sig_psi, sig_ks) if s.fired]
            if data_fired:
                s = data_fired[0]
                trigger = f"data drift ({s.detector}: {s.worst_feature})"
        if trigger is None:
            continue
        available = stream.days(0, d - delay)  # only labels that exist today
        run = run_retrain(available, d, delay, champion, registry, trigger, cfg.retrain, cfg.seed)
        runs.append(run)
        events.append(
            {
                "day": d,
                "event": "retrain" if run.ok else "retrain_failed",
                "trigger": trigger,
                "version": run.version,
                "steps": [f"{s.name}: {s.status} ({s.note})" for s in run.steps],
            }
        )
        last_action = d
        if run.ok and run.model is not None and run.version is not None:
            shadow = ShadowScorer(run.model, run.version, d + 1)
            shadow_run = run
        elif trigger.startswith("data"):
            _acknowledge(stream, d, cfg, psi_det, ks_det, events)

    return SimResult(
        policy=cfg.policy,
        stream=stream,
        daily=pd.DataFrame(daily_rows),
        trace=pd.DataFrame(trace_rows),
        alarms=alarms,
        events=events,
        runs=runs,
        registry_events=registry.events(),
    )


def _acknowledge(
    stream: FleetStream,
    d: int,
    cfg: SimConfig,
    psi_det: PSIDetector,
    ks_det: KSDetector,
    events: list[dict[str, Any]],
) -> None:
    """The inputs moved but a new model did not help: accept the new normal as reference.

    The window is whole weeks so the weekday/weekend mix matches the original reference.
    """
    first = max(0, d + 1 - cfg.rebase_days)
    recent = stream.days(first, d + 1)
    psi_det.rebase(_reference_sample(recent, cfg.reference_rows, cfg.seed))
    ks_det.rebase(_reference_sample(recent, cfg.reference_rows, cfg.seed))
    events.append({"day": d, "event": "reference_rebased", "window": [first, d]})


def run_policies(
    stream_config: StreamConfig,
    policies: tuple[Policy, ...] = ("static", "scheduled", "managed"),
    sim_config: SimConfig | None = None,
) -> dict[str, SimResult]:
    stream = make_stream(stream_config)
    base = sim_config or SimConfig()
    out: dict[str, SimResult] = {}
    for policy in policies:
        cfg = SimConfig(**{**base.__dict__, "policy": policy})
        out[policy] = simulate(stream, cfg)
    return out
