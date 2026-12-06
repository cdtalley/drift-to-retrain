"""Synthetic telemetry stream for a fleet of battery-powered, cloud-connected IoT devices.

Every device reports one aggregated row per 6-hour window (4 rows per device per day). The
label is ``fail_24h``: whether the device needs a field visit (lockout, dead battery, bricked
radio) within the next 24 hours. Labels are only confirmed after a delay, when field service
closes the ticket, which is what makes performance monitoring on a live fleet hard.

Two drift events are injected with known onsets so detection can be scored:

* **Covariate (data) drift** - a summer heat wave plus a carrier tower change: ``temp_c`` rises
  and ``rssi_dbm`` drops. ``P(fail | features)`` is unchanged; only the inputs moved. Whether
  the model still holds up depends on how it extrapolates: gradient-boosted trees predict flat
  beyond the hottest temperature they trained on, so the heat wave costs some accuracy.
* **Concept drift** - a firmware v2 rollout. On v2 devices, failures are driven by retry storms
  (a radio retry loop that drains the battery) and the old low-battery signal matters less.
  ``P(fail | features)`` changes, so the old champion silently decays.

All data is synthetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

WINDOWS_PER_DAY = 4
FEATURES: tuple[str, ...] = (
    "battery_v",
    "temp_c",
    "rssi_dbm",
    "access_events",
    "api_calls",
    "retry_ratio",
    "device_age_days",
    "firmware_v2",
)
TARGET = "fail_24h"
# Features watched by the input drift detectors. ``device_age_days`` grows by construction, so
# against any fixed reference it "drifts" forever; monitoring it only produces alarms.
MONITORED: tuple[str, ...] = tuple(f for f in FEATURES if f != "device_age_days")


@dataclass(frozen=True)
class DriftEvent:
    """One injected drift with its ground-truth onset day."""

    kind: str  # "covariate" or "concept"
    onset_day: int
    ramp_days: int
    description: str


@dataclass(frozen=True)
class StreamConfig:
    n_devices: int = 500
    days: int = 150
    seed: int = 42
    covariate_onset: int | None = 50
    concept_onset: int | None = 95
    heat_shift_c: float = 7.0
    rssi_shift_db: float = -6.0
    v2_share: float = 0.7
    ramp_days: int = 5
    rollout_days: int = 10
    weekend_factor: float = 0.6
    drift_free: bool = False

    def events(self) -> list[DriftEvent]:
        if self.drift_free:
            return []
        out: list[DriftEvent] = []
        if self.covariate_onset is not None:
            out.append(
                DriftEvent(
                    "covariate",
                    self.covariate_onset,
                    self.ramp_days,
                    f"heat wave +{self.heat_shift_c:g} C and carrier change "
                    f"{self.rssi_shift_db:+g} dB",
                )
            )
        if self.concept_onset is not None:
            out.append(
                DriftEvent(
                    "concept",
                    self.concept_onset,
                    self.rollout_days,
                    f"firmware v2 rollout to {self.v2_share:.0%} of the fleet; "
                    "failures driven by retry storms",
                )
            )
        return out


@dataclass
class FleetStream:
    """The full synthetic stream plus its ground truth."""

    frame: pd.DataFrame
    events: list[DriftEvent] = field(default_factory=list)
    config: StreamConfig = field(default_factory=StreamConfig)

    def day(self, d: int) -> pd.DataFrame:
        return self.frame[self.frame["day"] == d]

    def days(self, start: int, end: int) -> pd.DataFrame:
        """Rows for days in ``[start, end)``."""
        return self.frame[(self.frame["day"] >= start) & (self.frame["day"] < end)]


def _ramp(day: np.ndarray, onset: int | None, ramp: int) -> np.ndarray:
    if onset is None:
        return np.zeros_like(day, dtype=float)
    return np.clip((day - onset + 1) / max(ramp, 1), 0.0, 1.0)


def failure_logit(
    battery_v: np.ndarray,
    temp_c: np.ndarray,
    rssi_dbm: np.ndarray,
    retry_ratio: np.ndarray,
    device_age_days: np.ndarray,
    firmware_v2: np.ndarray,
) -> np.ndarray:
    """Ground-truth log-odds of a field visit in the next 24 hours.

    v1 devices fail on low battery, heat, weak signal and age. On v2 the new power management
    halves the battery effect, but a retry loop makes ``retry_ratio`` the dominant driver.
    """
    low_batt = np.maximum(0.0, 3.05 - battery_v)
    hot = np.maximum(0.0, temp_c - 28.0)
    weak = np.maximum(0.0, -82.0 - rssi_dbm)
    age = device_age_days / 365.0
    v1 = -4.0 + 30.0 * low_batt + 0.20 * hot + 0.10 * weak + 0.20 * age
    v2 = -4.6 + 8.0 * low_batt + 0.20 * hot + 0.10 * weak + 0.20 * age
    v2 = v2 + 45.0 * np.maximum(0.0, retry_ratio - 0.05)
    return np.where(firmware_v2 > 0.5, v2, v1)


def make_stream(config: StreamConfig | None = None) -> FleetStream:
    """Generate the fleet stream. Deterministic for a given config."""
    cfg = config or StreamConfig()
    rng = np.random.default_rng(cfg.seed)
    n_dev, n_win = cfg.n_devices, cfg.days * WINDOWS_PER_DAY

    dev_idx = np.repeat(np.arange(n_dev), n_win)
    win = np.tile(np.arange(n_win), n_dev)
    day = win // WINDOWS_PER_DAY
    slot = win % WINDOWS_PER_DAY
    n = len(dev_idx)

    base_batt = rng.uniform(3.05, 3.3, n_dev)
    base_temp = rng.uniform(16.0, 26.0, n_dev)
    base_rssi = rng.normal(-74.0, 6.0, n_dev)
    traffic = rng.uniform(4.0, 14.0, n_dev)
    age0 = rng.uniform(30.0, 1400.0, n_dev)
    v2_cutover = rng.uniform(0.0, 1.0, n_dev)  # device upgrades when rollout share passes this

    events_cfg = {e.kind: e for e in cfg.events()}
    cov = events_cfg.get("covariate")
    con = events_cfg.get("concept")
    heat = _ramp(day, cov.onset_day if cov else None, cfg.ramp_days)
    rollout = _ramp(day, con.onset_day if con else None, cfg.rollout_days) * cfg.v2_share

    firmware_v2 = (v2_cutover[dev_idx] < rollout).astype(float)

    battery = base_batt[dev_idx] + rng.normal(0, 0.06, n)
    battery = battery - 0.15 * rng.binomial(1, 0.05, n) * rng.uniform(0.3, 1.0, n)
    cycle = 4.0 * np.sin((slot - 1) / WINDOWS_PER_DAY * 2 * np.pi)
    temp = base_temp[dev_idx] + cycle + rng.normal(0, 2.5, n) + cfg.heat_shift_c * heat
    rssi = base_rssi[dev_idx] + rng.normal(0, 4.0, n) + cfg.rssi_shift_db * heat

    weekday = (day % 7) < 5
    rate = traffic[dev_idx] * np.where(weekday, 1.0, cfg.weekend_factor)
    rate = rate * np.where(slot == 2, 1.6, np.where(slot == 0, 0.4, 1.0))
    access = rng.poisson(rate)

    retry = rng.beta(2.0, 60.0, n)
    storm = rng.binomial(1, 0.06, n) * rng.uniform(0.03, 0.12, n)
    retry = retry + storm * np.where(firmware_v2 > 0.5, 1.6, 1.0)
    api = 24 + 2 * access + rng.poisson(240 * retry)

    age = age0[dev_idx] + day
    logit = failure_logit(battery, temp, rssi, retry, age, firmware_v2)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))

    frame = pd.DataFrame(
        {
            "day": day.astype(int),
            "window": win.astype(int),
            "device_id": np.char.add("dev-", np.char.zfill(dev_idx.astype(str), 4)),
            "battery_v": battery.round(3),
            "temp_c": temp.round(2),
            "rssi_dbm": rssi.round(1),
            "access_events": access.astype(int),
            "api_calls": api.astype(int),
            "retry_ratio": retry.round(4),
            "device_age_days": age.round(0),
            "firmware_v2": firmware_v2.astype(int),
            TARGET: y.astype(int),
        }
    )
    frame = frame.sort_values(["window", "device_id"], kind="stable").reset_index(drop=True)
    return FleetStream(frame=frame, events=cfg.events(), config=cfg)
