from __future__ import annotations

import numpy as np
import pandas as pd

from drift_to_retrain import KSDetector, PerformanceDetector, PSIDetector, psi


def _frame(rng: np.random.Generator, n: int, shift: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame({"x": rng.normal(shift, 1.0, n), "k": rng.poisson(3, n)})


def test_psi_near_zero_for_same_distribution_and_large_for_shift() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 20_000)
    assert psi(ref, rng.normal(0, 1, 2_000)) < 0.03
    assert psi(ref, rng.normal(1.0, 1, 2_000)) > 0.5


def test_psi_handles_low_cardinality_features() -> None:
    ref = np.zeros(1000)
    cur = np.r_[np.zeros(500), np.ones(500)]
    assert psi(ref, cur) > 1.0
    assert psi(ref, np.zeros(100)) == 0.0


def test_psi_detector_needs_patience() -> None:
    rng = np.random.default_rng(1)
    det = PSIDetector(_frame(rng, 20_000), ["x", "k"], threshold=0.2, patience=3)
    fired = [det.update(d, _frame(rng, 2_000, shift=1.0)).fired for d in range(3)]
    assert fired == [False, False, True]
    sig = det.update(3, _frame(rng, 2_000))
    assert not sig.breach and sig.worst_feature in ("x", "k")


def test_ks_effect_floor_suppresses_tiny_shifts() -> None:
    rng = np.random.default_rng(2)
    ref = _frame(rng, 20_000)
    tiny = [_frame(rng, 5_000, shift=0.15) for _ in range(3)]
    no_floor = KSDetector(ref, ["x"], min_statistic=0.0, patience=3)
    floor = KSDetector(ref, ["x"], min_statistic=0.12, patience=3)
    assert [no_floor.update(d, b).fired for d, b in enumerate(tiny)][-1]
    assert not any(floor.update(d, b).fired for d, b in enumerate(tiny))


def test_performance_detector_quiet_when_calibrated_fires_when_not() -> None:
    rng = np.random.default_rng(3)
    det = PerformanceDetector([0.0, 0.0, 0.0])
    for d in range(30):
        p = rng.uniform(0.01, 0.3, 2_000)
        y = rng.binomial(1, p)
        assert not det.update(d, y, p).fired
    fired = []
    for d in range(30, 40):
        p = rng.uniform(0.01, 0.3, 2_000)
        y = rng.binomial(1, np.clip(p[::-1] * 1.5, 0, 1))  # labels no longer follow p
        fired.append(det.update(d, y, p).fired)
    assert any(fired)


def test_performance_detector_ignores_pure_input_shift() -> None:
    rng = np.random.default_rng(4)
    det = PerformanceDetector([0.0, 0.0])
    for d in range(30):
        p = rng.uniform(0.2, 0.6, 2_000)  # riskier devices, still calibrated
        assert not det.update(d, rng.binomial(1, p), p).fired
