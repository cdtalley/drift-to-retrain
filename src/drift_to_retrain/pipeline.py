"""Retraining orchestration as an explicit, inspectable pipeline of steps.

    select_window -> validate_data -> train -> offline_eval -> register

Each step is a plain function over a shared context and records its status, duration and a
note, so a run can be audited after the fact. A failing step stops the run and nothing is
registered. The steps map one to one onto Prefect or Airflow tasks if a scheduler is wanted;
running them in-process keeps the simulation deterministic and dependency-free.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .model import TrainedModel, auc, excess_log_loss, train_model
from .registry import FileModelRegistry
from .stream import FEATURES, TARGET


class StepFailed(RuntimeError):
    pass


@dataclass(frozen=True)
class RetrainConfig:
    window_days: int = 21
    holdout_days: int = 4
    min_rows: int = 10_000
    label_rate_bounds: tuple[float, float] = (0.01, 0.5)
    max_offline_auc_drop: float = 0.01


@dataclass
class StepRecord:
    name: str
    status: str
    seconds: float
    note: str


@dataclass
class PipelineRun:
    day: int
    trigger: str
    steps: list[StepRecord] = field(default_factory=list)
    version: int | None = None
    model: TrainedModel | None = None
    holdout_excess: list[float] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.version is not None


@dataclass
class _Ctx:
    labeled: pd.DataFrame
    today: int
    label_delay: int
    champion: TrainedModel
    cfg: RetrainConfig
    seed: int
    data: dict[str, Any] = field(default_factory=dict)


def _select_window(ctx: _Ctx) -> str:
    last = ctx.today - ctx.label_delay  # labels exist for days < last
    first = last - ctx.cfg.window_days
    df = ctx.labeled[(ctx.labeled["day"] >= first) & (ctx.labeled["day"] < last)]
    split = last - ctx.cfg.holdout_days
    ctx.data.update(window=(first, last), split=split, frame=df)
    return f"days {first}-{last - 1}, holdout from day {split}, {len(df):,} rows"


def _validate(ctx: _Ctx) -> str:
    df: pd.DataFrame = ctx.data["frame"]
    missing = [c for c in (*FEATURES, TARGET, "day") if c not in df.columns]
    if missing:
        raise StepFailed(f"missing columns {missing}")
    if len(df) < ctx.cfg.min_rows:
        raise StepFailed(f"only {len(df)} rows, need {ctx.cfg.min_rows}")
    if df[list(FEATURES)].isna().any().any():
        raise StepFailed("null feature values")
    rate = float(df[TARGET].mean())
    lo, hi = ctx.cfg.label_rate_bounds
    if not lo <= rate <= hi:
        raise StepFailed(f"label rate {rate:.3f} outside [{lo}, {hi}]")
    return f"schema ok, no nulls, label rate {rate:.3f}"


def _train(ctx: _Ctx) -> str:
    df: pd.DataFrame = ctx.data["frame"]
    split: int = ctx.data["split"]
    train = df[df["day"] < split]
    first = int(ctx.data["window"][0])
    ctx.data["model"] = train_model(train, (first, split), seed=ctx.seed)
    return f"{len(train):,} rows, positive rate {train[TARGET].mean():.3f}"


def _offline_eval(ctx: _Ctx) -> str:
    df: pd.DataFrame = ctx.data["frame"]
    hold = df[df["day"] >= ctx.data["split"]]
    model: TrainedModel = ctx.data["model"]
    p_new = model.predict_proba(hold)
    p_old = ctx.champion.predict_proba(hold)
    a_new, a_old = auc(hold[TARGET], p_new), auc(hold[TARGET], p_old)
    ctx.data["metrics"] = {"holdout_auc_candidate": a_new, "holdout_auc_champion": a_old}
    ctx.data["holdout_excess"] = [
        excess_log_loss(g[TARGET].to_numpy(), model.predict_proba(g))
        for _, g in hold.groupby("day")
    ]
    if a_new < a_old - ctx.cfg.max_offline_auc_drop:
        raise StepFailed(f"candidate holdout AUC {a_new:.3f} below champion {a_old:.3f}")
    return f"holdout AUC candidate {a_new:.3f} vs champion {a_old:.3f}"


STEPS: tuple[tuple[str, Callable[[_Ctx], str]], ...] = (
    ("select_window", _select_window),
    ("validate_data", _validate),
    ("train", _train),
    ("offline_eval", _offline_eval),
)


def run_retrain(
    labeled: pd.DataFrame,
    today: int,
    label_delay: int,
    champion: TrainedModel,
    registry: FileModelRegistry,
    trigger: str,
    config: RetrainConfig | None = None,
    seed: int = 0,
) -> PipelineRun:
    """Run the pipeline. On success the candidate is registered as the challenger."""
    ctx = _Ctx(labeled, today, label_delay, champion, config or RetrainConfig(), seed)
    run = PipelineRun(day=today, trigger=trigger)
    for name, fn in STEPS:
        t0 = time.perf_counter()
        try:
            note = fn(ctx)
        except StepFailed as exc:
            run.steps.append(StepRecord(name, "failed", time.perf_counter() - t0, str(exc)))
            return run
        run.steps.append(StepRecord(name, "ok", time.perf_counter() - t0, note))

    t0 = time.perf_counter()
    model: TrainedModel = ctx.data["model"]
    version = registry.register(model, today, {"trigger": trigger, **ctx.data["metrics"]})
    registry.set_stage(version, "challenger", today, reason=trigger)
    run.steps.append(
        StepRecord("register", "ok", time.perf_counter() - t0, f"v{version} -> challenger")
    )
    run.version = version
    run.model = model
    run.holdout_excess = [float(x) for x in np.asarray(ctx.data["holdout_excess"])]
    run.metrics = ctx.data["metrics"]
    return run
