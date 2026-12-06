"""Champion/challenger promotion gate.

A challenger is promoted only when paired evidence from shadow traffic says it is better:

1. **Enough evidence** - at least ``min_labeled`` labeled shadow rows.
2. **Ranking lift** - the lower bound of a paired bootstrap interval on
   ``AUC(challenger) - AUC(champion)`` is above ``min_auc_lift``.
3. **No loss regression** - challenger log loss is not worse than the champion's.
4. **Calibration** - challenger ECE is at most ``max_ece`` (alert thresholds downstream
   assume the probabilities mean what they say).

If the evidence is in but the rules fail, or the shadow period runs past ``max_shadow_days``
without a decision, the challenger is rejected and the champion keeps serving.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .model import auc, ece, log_loss

Action = Literal["promote", "reject", "continue"]


@dataclass(frozen=True)
class GateConfig:
    min_labeled: int = 6000
    min_auc_lift: float = 0.0
    max_ece: float = 0.05
    max_shadow_days: int = 10
    n_boot: int = 200
    confidence: float = 0.95
    seed: int = 0


@dataclass(frozen=True)
class GateDecision:
    action: Action
    reasons: list[str]
    metrics: dict[str, float] = field(default_factory=dict)


def paired_bootstrap_auc_diff(
    y: np.ndarray,
    p_champion: np.ndarray,
    p_challenger: np.ndarray,
    n_boot: int,
    confidence: float,
    seed: int,
) -> tuple[float, float, float]:
    """Point estimate and percentile interval for AUC(challenger) - AUC(champion)."""
    rng = np.random.default_rng(seed)
    point = auc(y, p_challenger) - auc(y, p_champion)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = auc(y[idx], p_challenger[idx]) - auc(y[idx], p_champion[idx])
    tail = (1 - confidence) / 2
    lo, hi = np.nanquantile(diffs, [tail, 1 - tail])
    return float(point), float(lo), float(hi)


def evaluate_gate(
    y: np.ndarray,
    p_champion: np.ndarray,
    p_challenger: np.ndarray,
    shadow_days: int,
    config: GateConfig | None = None,
) -> GateDecision:
    cfg = config or GateConfig()
    n = len(y)
    if n < cfg.min_labeled:
        if shadow_days >= cfg.max_shadow_days:
            return GateDecision("reject", [f"shadow timed out with {n} labeled rows"], {"n": n})
        return GateDecision("continue", [f"{n} of {cfg.min_labeled} labeled rows"], {"n": n})

    point, lo, hi = paired_bootstrap_auc_diff(
        y, p_champion, p_challenger, cfg.n_boot, cfg.confidence, cfg.seed
    )
    ll_champ, ll_chal = log_loss(y, p_champion), log_loss(y, p_challenger)
    ece_chal = ece(y, p_challenger)
    metrics = {
        "n": float(n),
        "auc_champion": auc(y, p_champion),
        "auc_challenger": auc(y, p_challenger),
        "auc_diff": point,
        "auc_diff_lo": lo,
        "auc_diff_hi": hi,
        "logloss_champion": ll_champ,
        "logloss_challenger": ll_chal,
        "ece_challenger": ece_chal,
    }
    failures: list[str] = []
    if lo <= cfg.min_auc_lift:
        failures.append(f"AUC lift CI lower bound {lo:+.4f} not above {cfg.min_auc_lift:+.4f}")
    if ll_chal > ll_champ:
        failures.append(f"log loss regressed {ll_champ:.4f} -> {ll_chal:.4f}")
    if ece_chal > cfg.max_ece:
        failures.append(f"challenger ECE {ece_chal:.3f} above {cfg.max_ece:.3f}")
    if failures:
        return GateDecision("reject", failures, metrics)
    return GateDecision(
        "promote",
        [f"AUC {point:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}), log loss {ll_chal:.4f}"],
        metrics,
    )
