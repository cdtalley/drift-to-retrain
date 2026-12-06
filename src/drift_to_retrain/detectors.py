"""Drift detectors: two on inputs (PSI, KS) and one on delayed-label performance (CUSUM).

All three share one interface: ``update(day, ...)`` returns a :class:`DriftSignal` and a
detector fires only after ``patience`` consecutive breaching batches, so a single odd day
(a holiday, a weekend lull) does not page anyone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .model import excess_log_loss, excess_log_loss_se

CATEGORICAL_MAX_LEVELS = 10


@dataclass(frozen=True)
class DriftSignal:
    detector: str
    day: int
    fired: bool
    breach: bool
    statistic: float
    worst_feature: str | None = None
    detail: dict[str, float] = field(default_factory=dict)


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index of ``current`` against ``reference``.

    Continuous features use reference quantile bins; low-cardinality features (counts,
    flags) are compared level by level. Empty bins are floored at 1e-4.
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    levels = np.union1d(np.unique(reference), np.unique(current))
    if len(levels) <= CATEGORICAL_MAX_LEVELS:
        ref_p = np.array([(reference == v).mean() for v in levels])
        cur_p = np.array([(current == v).mean() for v in levels])
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        ref_p = np.histogram(reference, edges)[0] / len(reference)
        cur_p = np.histogram(current, edges)[0] / len(current)
    ref_p = np.clip(ref_p, 1e-4, None)
    cur_p = np.clip(cur_p, 1e-4, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


class _Patience:
    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.streak = 0

    def step(self, breach: bool) -> bool:
        self.streak = self.streak + 1 if breach else 0
        if self.streak >= self.patience:
            self.streak = 0
            return True
        return False


class PSIDetector:
    """Fires when any feature's PSI exceeds ``threshold`` for ``patience`` batches."""

    name = "psi"

    def __init__(
        self,
        reference: pd.DataFrame,
        features: Sequence[str],
        threshold: float = 0.2,
        patience: int = 3,
    ) -> None:
        self.features = list(features)
        self.threshold = threshold
        self._patience = _Patience(patience)
        self.rebase(reference)

    def rebase(self, reference: pd.DataFrame) -> None:
        self.reference = reference[self.features].reset_index(drop=True)
        self._patience.streak = 0

    def update(self, day: int, batch: pd.DataFrame) -> DriftSignal:
        scores = {f: psi(self.reference[f], batch[f]) for f in self.features}
        worst = max(scores, key=scores.__getitem__)
        breach = scores[worst] > self.threshold
        return DriftSignal(
            self.name, day, self._patience.step(breach), breach, scores[worst], worst, scores
        )


class KSDetector:
    """Two-sample Kolmogorov-Smirnov test per feature with a Bonferroni correction.

    ``min_statistic`` adds an effect-size floor. With thousands of rows per batch the p-value
    alone flags shifts too small to matter; the benchmark runs both variants.
    """

    name = "ks"

    def __init__(
        self,
        reference: pd.DataFrame,
        features: Sequence[str],
        alpha: float = 0.01,
        min_statistic: float = 0.12,
        patience: int = 3,
    ) -> None:
        self.features = list(features)
        self.alpha = alpha
        self.min_statistic = min_statistic
        self._patience = _Patience(patience)
        self.rebase(reference)

    def rebase(self, reference: pd.DataFrame) -> None:
        self.reference = reference[self.features].reset_index(drop=True)
        self._patience.streak = 0

    def update(self, day: int, batch: pd.DataFrame) -> DriftSignal:
        cutoff = self.alpha / len(self.features)
        stats: dict[str, float] = {}
        flagged: list[str] = []
        for f in self.features:
            res = ks_2samp(self.reference[f].to_numpy(), batch[f].to_numpy())
            stat, pval = float(res.statistic), float(res.pvalue)
            stats[f] = stat
            if pval < cutoff and stat >= self.min_statistic:
                flagged.append(f)
        worst = max(stats, key=stats.__getitem__)
        breach = bool(flagged)
        return DriftSignal(
            self.name, day, self._patience.step(breach), breach, stats[worst], worst, stats
        )


class PerformanceDetector:
    """One-sided CUSUM on the champion's excess log loss, computed from delayed labels.

    Each labeled batch gives ``d = observed log loss - expected log loss``: how much worse the
    model did than its own probabilities predicted. ``d`` is standardized with its exact
    standard error under calibration, after subtracting the offset ``mu`` the model showed on
    its own holdout batches. The CUSUM accumulates standardized excess above a slack ``k`` and
    fires when it crosses ``h``. A pure input shift leaves ``d`` near ``mu``; a changed
    input-to-label relationship pushes it up.
    """

    name = "performance"

    def __init__(self, reference_excess: Sequence[float], k: float = 1.0, h: float = 5.0) -> None:
        self.k = k
        self.h = h
        self.rebase(reference_excess)

    def rebase(self, reference_excess: Sequence[float]) -> None:
        ref = np.asarray(reference_excess, dtype=float)
        if len(ref) < 1:
            raise ValueError("need at least one reference batch")
        self.mu = float(ref.mean())
        self.cusum = 0.0

    def update(self, day: int, y: np.ndarray, p: np.ndarray) -> DriftSignal:
        d = excess_log_loss(y, p)
        z = (d - self.mu) / max(excess_log_loss_se(p), 1e-9)
        self.cusum = max(0.0, self.cusum + z - self.k)
        level = self.cusum
        breach = level > self.h
        if breach:
            self.cusum = 0.0
        return DriftSignal(
            self.name, day, breach, breach, level, None, {"excess_log_loss": d, "z": z}
        )
