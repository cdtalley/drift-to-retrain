"""drift-to-retrain: drift detection, shadow scoring, gated promotion and retraining."""

from .detectors import DriftSignal, KSDetector, PerformanceDetector, PSIDetector, psi
from .gate import GateConfig, GateDecision, evaluate_gate
from .pipeline import RetrainConfig, run_retrain
from .registry import FileModelRegistry
from .shadow import ShadowScorer
from .simulate import SimConfig, SimResult, simulate
from .stream import FEATURES, MONITORED, TARGET, FleetStream, StreamConfig, make_stream

__all__ = [
    "FEATURES",
    "MONITORED",
    "TARGET",
    "DriftSignal",
    "FileModelRegistry",
    "FleetStream",
    "GateConfig",
    "GateDecision",
    "KSDetector",
    "PSIDetector",
    "PerformanceDetector",
    "RetrainConfig",
    "ShadowScorer",
    "SimConfig",
    "SimResult",
    "StreamConfig",
    "evaluate_gate",
    "make_stream",
    "psi",
    "run_retrain",
    "simulate",
]
__version__ = "0.1.0"
