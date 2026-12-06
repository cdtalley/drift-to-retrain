"""A file-backed model registry with stages, lineage and an append-only audit log.

Layout::

    <root>/
      models/v0001/model.joblib   fitted estimator
      models/v0001/meta.json      lineage: training window, rows, data fingerprint, params
      events.jsonl                every stage transition with the simulated day and reason

It mirrors the parts of the MLflow Model Registry this pipeline needs (versions, a champion
alias, a challenger alias, archived and rejected states) with no server and no extra
dependency. Swapping in MLflow means implementing the same five methods.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib

from .model import TrainedModel

Stage = Literal["champion", "challenger", "archived", "rejected", "candidate"]


@dataclass(frozen=True)
class ModelVersion:
    version: int
    stage: Stage
    meta: dict[str, Any]


class FileModelRegistry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        (self.root / "models").mkdir(parents=True, exist_ok=True)
        self._events = self.root / "events.jsonl"

    def _dir(self, version: int) -> Path:
        return self.root / "models" / f"v{version:04d}"

    def versions(self) -> list[ModelVersion]:
        out = []
        for meta_path in sorted((self.root / "models").glob("v*/meta.json")):
            meta = json.loads(meta_path.read_text())
            out.append(ModelVersion(meta["version"], meta["stage"], meta))
        return out

    def register(self, model: TrainedModel, day: int, extra: dict[str, Any] | None = None) -> int:
        version = len(self.versions()) + 1
        path = self._dir(version)
        path.mkdir(parents=True)
        joblib.dump(model, path / "model.joblib")
        meta: dict[str, Any] = {
            "version": version,
            "stage": "candidate",
            "registered_day": day,
            "train_days": list(model.train_days),
            "n_rows": model.n_rows,
            "positive_rate": round(model.positive_rate, 5),
            "data_fingerprint": model.data_fingerprint,
            "features": list(model.features),
            "params": model.params,
            **(extra or {}),
        }
        (path / "meta.json").write_text(json.dumps(meta, indent=2))
        self._log({"day": day, "version": version, "event": "registered"})
        return version

    def load(self, version: int) -> TrainedModel:
        model: TrainedModel = joblib.load(self._dir(version) / "model.joblib")
        return model

    def meta(self, version: int) -> dict[str, Any]:
        meta: dict[str, Any] = json.loads((self._dir(version) / "meta.json").read_text())
        return meta

    def set_stage(self, version: int, stage: Stage, day: int, reason: str = "") -> None:
        """Move a version to ``stage``. Champion and challenger are exclusive aliases."""
        if stage in ("champion", "challenger"):
            for mv in self.versions():
                if mv.stage == stage and mv.version != version:
                    demoted: Stage = "archived" if stage == "champion" else "rejected"
                    self._write_stage(mv.version, demoted)
                    self._log(
                        {"day": day, "version": mv.version, "event": demoted, "reason": reason}
                    )
        self._write_stage(version, stage)
        self._log({"day": day, "version": version, "event": stage, "reason": reason})

    def _write_stage(self, version: int, stage: Stage) -> None:
        path = self._dir(version) / "meta.json"
        meta = json.loads(path.read_text())
        meta["stage"] = stage
        path.write_text(json.dumps(meta, indent=2))

    def by_stage(self, stage: Stage) -> int | None:
        for mv in self.versions():
            if mv.stage == stage:
                return mv.version
        return None

    def events(self) -> list[dict[str, Any]]:
        if not self._events.exists():
            return []
        return [json.loads(line) for line in self._events.read_text().splitlines() if line]

    def _log(self, event: dict[str, Any]) -> None:
        with self._events.open("a") as fh:
            fh.write(json.dumps(event) + "\n")
