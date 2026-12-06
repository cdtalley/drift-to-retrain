"""Model training and the scoring metrics the lifecycle decisions are based on."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .stream import FEATURES, TARGET

EPS = 1e-6


@dataclass
class TrainedModel:
    """A fitted classifier plus the lineage needed to audit it later."""

    estimator: HistGradientBoostingClassifier
    features: tuple[str, ...]
    train_days: tuple[int, int]
    n_rows: int
    positive_rate: float
    data_fingerprint: str
    params: dict[str, float | int] = field(default_factory=dict)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(frame[list(self.features)])[:, 1]


def fingerprint(frame: pd.DataFrame) -> str:
    """Stable content hash of a training frame, stored with the model for lineage."""
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def train_model(
    frame: pd.DataFrame,
    train_days: tuple[int, int],
    seed: int = 0,
    features: tuple[str, ...] = FEATURES,
) -> TrainedModel:
    """Fit a gradient-boosted failure classifier on labeled rows."""
    params: dict[str, float | int] = {
        "max_iter": 150,
        "learning_rate": 0.08,
        "max_leaf_nodes": 31,
        "l2_regularization": 1.0,
    }
    est = HistGradientBoostingClassifier(
        max_iter=int(params["max_iter"]),
        learning_rate=float(params["learning_rate"]),
        max_leaf_nodes=int(params["max_leaf_nodes"]),
        l2_regularization=float(params["l2_regularization"]),
        early_stopping=False,
        random_state=seed,
    )
    est.fit(frame[list(features)], frame[TARGET])
    return TrainedModel(
        estimator=est,
        features=features,
        train_days=train_days,
        n_rows=len(frame),
        positive_rate=float(frame[TARGET].mean()),
        data_fingerprint=fingerprint(frame[[*features, TARGET]]),
        params=params,
    )


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, p))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def expected_log_loss(p: np.ndarray) -> float:
    """Log loss the model expects on this batch if its own probabilities are calibrated.

    Comparing observed loss against this removes the effect of a pure input shift: when the
    batch simply contains more risky devices, both numbers move together. When the input to
    label relationship changes, observed loss rises above what the model expects.
    """
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return float(-np.mean(p * np.log(p) + (1 - p) * np.log(1 - p)))


def excess_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    return log_loss(y, p) - expected_log_loss(p)


def excess_log_loss_se(p: np.ndarray) -> float:
    """Standard error of ``excess_log_loss`` on one batch if the model is calibrated.

    Under calibration each row's log loss has variance ``p (1 - p) log((1 - p) / p)^2``, so a
    batch's excess can be standardized exactly, with no reference spread to estimate.
    """
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    var = p * (1 - p) * np.log((1 - p) / p) ** 2
    return float(np.sqrt(var.sum()) / len(p))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-width probability bins."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)
