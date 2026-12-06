from __future__ import annotations

import pytest

from drift_to_retrain import FleetStream, StreamConfig, make_stream
from drift_to_retrain.model import TrainedModel, train_model


@pytest.fixture(scope="session")
def small_stream() -> FleetStream:
    return make_stream(StreamConfig(n_devices=150, days=120, seed=5))


@pytest.fixture(scope="session")
def champion(small_stream: FleetStream) -> TrainedModel:
    return train_model(small_stream.days(0, 21), (0, 21), seed=0)
