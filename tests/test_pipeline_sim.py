from __future__ import annotations

import json
from pathlib import Path

import pytest

from drift_to_retrain import (
    FileModelRegistry,
    GateConfig,
    RetrainConfig,
    SimConfig,
    run_retrain,
    simulate,
)
from drift_to_retrain.cli import main


def test_retrain_registers_challenger_from_available_labels(tmp_path, champion, small_stream):
    reg = FileModelRegistry(tmp_path)
    cfg = RetrainConfig(min_rows=5_000)
    run = run_retrain(small_stream.frame, 60, 3, champion, reg, "test", cfg)
    assert run.ok, run.steps
    assert [s.name for s in run.steps] == [
        "select_window",
        "validate_data",
        "train",
        "offline_eval",
        "register",
    ]
    assert reg.by_stage("challenger") == run.version
    _, last = run.model.train_days
    assert last <= 60 - 3 - cfg.holdout_days  # no label from the future


def test_validation_failure_registers_nothing(tmp_path, champion, small_stream):
    reg = FileModelRegistry(tmp_path)
    cfg = RetrainConfig(min_rows=10**7)
    run = run_retrain(small_stream.frame, 60, 3, champion, reg, "test", cfg)
    assert not run.ok
    assert run.steps[-1].name == "validate_data" and run.steps[-1].status == "failed"
    assert reg.versions() == []


@pytest.fixture(scope="module")
def managed(small_stream):
    cfg = SimConfig(
        policy="managed",
        gate=GateConfig(min_labeled=1800),
        retrain=RetrainConfig(min_rows=5_000),
    )
    return simulate(small_stream, cfg)


def test_static_policy_never_changes_model(small_stream):
    res = simulate(small_stream, SimConfig(policy="static"))
    assert res.daily["version"].nunique() == 1
    assert res.events == []


def test_managed_policy_reacts_to_concept_drift(managed, small_stream):
    concept = next(e for e in small_stream.events if e.kind == "concept")
    retrains = [e for e in managed.events if e["event"] == "retrain"]
    assert any(e["day"] >= concept.onset_day for e in retrains)
    decided = [e for e in managed.events if e["event"] in ("promoted", "rejected")]
    assert decided, "every challenger gets a gate decision"
    for e in decided:
        assert e["reasons"]
    versions = managed.daily["version"].to_numpy()
    assert (versions[1:] >= versions[:-1]).all()


def test_alarms_include_input_and_performance_detectors(managed):
    assert {a.detector for a in managed.alarms} >= {"psi", "performance"}


def test_cli_simulate_static(capsys):
    assert main(["simulate", "--policy", "static", "--devices", "60"]) == 0
    assert "mean served AUC" in capsys.readouterr().out


def test_committed_results_are_labeled_synthetic():
    path = Path(__file__).resolve().parents[1] / "docs" / "results.json"
    if not path.exists():
        pytest.skip("run `make demo` to generate docs/results.json")
    data = json.loads(path.read_text())
    assert data["data"] == "synthetic"
    assert len(data["detectors"]) == 4
