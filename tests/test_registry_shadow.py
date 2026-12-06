from __future__ import annotations

import numpy as np

from drift_to_retrain import TARGET, FileModelRegistry, ShadowScorer


def test_register_load_and_exclusive_champion(tmp_path, champion, small_stream) -> None:
    reg = FileModelRegistry(tmp_path)
    v1 = reg.register(champion, day=27)
    reg.set_stage(v1, "champion", day=27)
    v2 = reg.register(champion, day=40, extra={"trigger": "test"})
    reg.set_stage(v2, "champion", day=46)
    assert reg.by_stage("champion") == v2
    assert reg.meta(v1)["stage"] == "archived"
    assert reg.meta(v2)["trigger"] == "test"
    assert reg.meta(v2)["data_fingerprint"] == champion.data_fingerprint
    batch = small_stream.day(30)
    assert np.allclose(reg.load(v1).predict_proba(batch), champion.predict_proba(batch))
    events = [(e["version"], e["event"]) for e in reg.events()]
    assert (v1, "archived") in events and (v2, "champion") in events


def test_shadow_never_changes_served_scores(champion, small_stream) -> None:
    shadow = ShadowScorer(champion, version=2, start_day=30)
    batch = small_stream.day(30)
    served = np.full(len(batch), 0.123)
    out = shadow.score(30, batch, served)
    assert out is served
    shadow.labels_arrived(30, batch)
    shadow.labels_arrived(31, small_stream.day(31))  # never scored: ignored
    y, p_champ, p_chal = shadow.paired()
    assert len(y) == len(batch) and np.array_equal(y, batch[TARGET].to_numpy())
    assert np.all(p_champ == 0.123)
    assert np.allclose(p_chal, champion.predict_proba(batch))
