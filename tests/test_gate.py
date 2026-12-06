from __future__ import annotations

import numpy as np

from drift_to_retrain import GateConfig, evaluate_gate


def _labels(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    truth = rng.uniform(0.02, 0.4, n)
    return rng.binomial(1, truth), truth


def test_continue_until_enough_evidence() -> None:
    rng = np.random.default_rng(0)
    y, truth = _labels(rng, 1_000)
    d = evaluate_gate(y, truth, truth, shadow_days=2, config=GateConfig(min_labeled=6_000))
    assert d.action == "continue"


def test_times_out_without_evidence() -> None:
    rng = np.random.default_rng(0)
    y, truth = _labels(rng, 1_000)
    cfg = GateConfig(min_labeled=6_000, max_shadow_days=10)
    assert evaluate_gate(y, truth, truth, shadow_days=10, config=cfg).action == "reject"


def test_promotes_clearly_better_challenger() -> None:
    rng = np.random.default_rng(1)
    y, truth = _labels(rng, 8_000)
    noisy = np.clip(truth + rng.normal(0, 0.15, len(truth)), 0.001, 0.999)
    d = evaluate_gate(y, noisy, truth, shadow_days=4)
    assert d.action == "promote", d.reasons
    assert d.metrics["auc_diff_lo"] > 0


def test_rejects_equivalent_challenger() -> None:
    rng = np.random.default_rng(2)
    y, truth = _labels(rng, 8_000)
    d = evaluate_gate(y, truth, truth, shadow_days=4)
    assert d.action == "reject"
    assert any("lower bound" in r for r in d.reasons)


def test_rejects_miscalibrated_challenger_even_if_it_ranks_better() -> None:
    rng = np.random.default_rng(3)
    y, truth = _labels(rng, 8_000)
    noisy = np.clip(truth + rng.normal(0, 0.15, len(truth)), 0.001, 0.999)
    inflated = np.clip(truth * 2.0, 0, 0.999)  # same ranking as truth, wrong probabilities
    d = evaluate_gate(y, noisy, inflated, shadow_days=4)
    assert d.action == "reject"
    assert any("ECE" in r or "log loss" in r for r in d.reasons)
