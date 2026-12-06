from __future__ import annotations

import numpy as np

from drift_to_retrain import FEATURES, MONITORED, TARGET, StreamConfig, make_stream


def test_stream_is_deterministic_and_complete() -> None:
    a = make_stream(StreamConfig(n_devices=40, days=20, seed=1)).frame
    b = make_stream(StreamConfig(n_devices=40, days=20, seed=1)).frame
    assert a.equals(b)
    assert len(a) == 40 * 20 * 4
    assert not a[list(FEATURES)].isna().any().any()
    assert 0.01 < a[TARGET].mean() < 0.2


def test_drift_free_control_has_no_events() -> None:
    s = make_stream(StreamConfig(n_devices=40, days=120, drift_free=True))
    assert s.events == []
    assert s.frame["firmware_v2"].sum() == 0


def test_covariate_drift_moves_inputs(small_stream) -> None:
    pre = small_stream.days(30, 50)
    post = small_stream.days(60, 90)
    assert post["temp_c"].mean() - pre["temp_c"].mean() > 5
    assert post["rssi_dbm"].mean() - pre["rssi_dbm"].mean() < -4


def test_concept_drift_rolls_out_firmware(small_stream) -> None:
    assert small_stream.days(0, 95)["firmware_v2"].sum() == 0
    share = small_stream.days(110, 120)["firmware_v2"].mean()
    assert 0.55 < share < 0.85


def test_age_is_not_monitored() -> None:
    assert "device_age_days" in FEATURES
    assert "device_age_days" not in MONITORED


def test_events_carry_ground_truth_onsets() -> None:
    s = make_stream(StreamConfig(n_devices=10, days=120))
    kinds = {e.kind: e.onset_day for e in s.events}
    assert kinds == {"covariate": 50, "concept": 95}
    assert np.all(np.diff(s.frame["window"].to_numpy()) >= 0)
