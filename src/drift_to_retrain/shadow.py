"""Shadow scoring: the challenger scores live traffic next to the champion, invisibly.

Only the champion's score is served. The challenger's predictions on the exact same rows are
logged, and once labels arrive the two can be compared pairwise, row for row, on production
traffic rather than on an offline split.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .model import TrainedModel
from .stream import TARGET


@dataclass
class ShadowLog:
    days: list[int] = field(default_factory=list)
    y: list[np.ndarray] = field(default_factory=list)
    champion: list[np.ndarray] = field(default_factory=list)
    challenger: list[np.ndarray] = field(default_factory=list)


class ShadowScorer:
    def __init__(self, challenger: TrainedModel, version: int, start_day: int) -> None:
        self.challenger = challenger
        self.version = version
        self.start_day = start_day
        self._pending: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.log = ShadowLog()

    def score(self, day: int, batch: pd.DataFrame, champion_scores: np.ndarray) -> np.ndarray:
        """Score the challenger on the served batch; returns the champion scores unchanged."""
        self._pending[day] = (champion_scores, self.challenger.predict_proba(batch))
        return champion_scores

    def labels_arrived(self, day: int, labeled: pd.DataFrame) -> None:
        """Attach ground truth for a day that was shadow-scored (row order is preserved)."""
        if day not in self._pending:
            return
        champ, chal = self._pending.pop(day)
        self.log.days.append(day)
        self.log.y.append(labeled[TARGET].to_numpy())
        self.log.champion.append(champ)
        self.log.challenger.append(chal)

    def paired(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.log.days:
            empty = np.array([])
            return empty, empty, empty
        return (
            np.concatenate(self.log.y),
            np.concatenate(self.log.champion),
            np.concatenate(self.log.challenger),
        )

    def shadow_days(self, today: int) -> int:
        return today - self.start_day + 1
