# drift-to-retrain

**[Live demo: https://drift-to-retrain.vercel.app](https://drift-to-retrain.vercel.app)** (results from this repo's committed synthetic-data run)

[![Live demo page: top of the page, desktop](docs/demo-screenshot.png)](https://drift-to-retrain.vercel.app)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Data: synthetic](https://img.shields.io/badge/data-synthetic-lightgrey)

**A reference implementation of the production ML lifecycle for a simulated IoT fleet: drift detection, shadow deployment, champion/challenger promotion and automatic retraining, measured end to end.**

A failure-prediction model that ships to a device fleet starts decaying the day it ships. Summer heat pushes sensors into ranges it never saw, a carrier swaps towers, a firmware rollout changes *why* devices fail. Nothing errors. Dashboards stay green. The model keeps scoring with confidence while the field team rolls trucks to the wrong devices and misses the ones about to go dark. This repo is the system that catches that decay, builds a replacement, proves the replacement is better on live traffic, and only then swaps it in.

**Who it's for:** teams running ML on fleets of connected devices (smart locks and access control, meters, trackers, HVAC and industrial sensors, medical and lab instruments) and the ML platform engineers who own model health after launch.

Companion project: [iot-incident-agent](https://github.com/cdtalley/iot-incident-agent) detects and explains incidents in the same kind of fleet telemetry. This repo keeps the *models* on that telemetry healthy.

![Served model quality across a heat wave and a firmware rollout](docs/timeline.png)

## In plain language

A model that predicts device failures gets worse over time as conditions change, for example in a heat wave or after a software update. This project watches for that decay, trains a replacement, tests it quietly next to the current model, and switches only when the new one is measurably better. On simulated device fleets, a model that was never retrained fell to a quality score of 0.602 after a software update, while this system held 0.765, and it made no retrains or switches on fleets where nothing had changed. Without this, a team finds out its model is stale from customer complaints, or retrains on a calendar without checking that it helped.

## Production context

At SentriLock (2022–2025), Drake Talley owned the data science and analytics on IoT device telemetry and access-event data. That production work delivered **50% lower cloud cost, 80% fewer failures, and 35% less downtime**.

Those are results from production work, not from this repository. Everything in [Results](#results-synthetic-data) below comes from running this code on synthetic data.

## Design decisions

- A challenger is promoted only when the lower bound of a paired bootstrap interval on AUC(challenger) minus AUC(champion) is above zero (`GateConfig.min_auc_lift`). A higher point estimate is not enough.
- Log loss must not get worse, and expected calibration error must stay at or below 0.05, because downstream alert thresholds assume the probabilities mean what they say (`gate.py`).
- The gate waits for `min_labeled` shadow rows (6,000 by default) and the trigger has a 7-day cooldown, so one noisy day cannot swap the champion.

---

## System design

```mermaid
flowchart LR
    S[Fleet telemetry stream<br/>500 devices x 4 windows/day] --> C[Champion<br/>serves every score]
    S --> D1[PSI per feature]
    S --> D2[KS per feature<br/>Bonferroni + effect floor]
    L[Field-service labels<br/>arrive 3 days late] --> D3[Performance CUSUM<br/>excess log loss]
    C --> D3
    D1 & D2 & D3 --> T{Trigger<br/>cooldown 7 days}
    T --> P[Retrain pipeline<br/>select window, validate,<br/>train, offline eval]
    P -->|candidate fails offline| R0[Rebase drift reference]
    P --> REG[(File model registry<br/>versions, stages,<br/>lineage, audit log)]
    REG --> SH[Shadow scorer<br/>challenger scores live<br/>traffic, never served]
    S --> SH
    L --> G
    SH --> G{Champion/challenger gate<br/>paired bootstrap AUC CI,<br/>log loss, calibration}
    G -->|promote| C
    G -->|reject| R0
```

**Tradeoffs I chose**

| Decision | Why | What it costs |
|---|---|---|
| Three detectors, not one | Input detectors (PSI, KS) see drift the day it starts, with no labels; the performance detector is the only one that knows whether the drift actually hurts | More signals to reconcile, so every alarm goes through the same trigger, cooldown and gate |
| Performance detector on *excess* log loss (observed minus what the model's own probabilities expect), standardized by its exact standard error | A pure input shift moves both numbers together, so a riskier but correctly scored fleet does not page anyone; a changed input-to-label relationship does | Needs a calibrated model; a badly calibrated champion starts with a bias, measured on its holdout and subtracted |
| KS with an effect-size floor (D ≥ 0.12) | At 2,000 rows a day the p-value alone flags shifts too small to matter; without the floor KS raised 32.7 false alarms per 100 days (below) | A genuinely small shift is ignored until it grows |
| `device_age_days` excluded from drift monitoring | It grows by construction, so against any fixed reference it "drifts" forever | Age-distribution changes from new installs go unmonitored |
| Shadow before promotion, with a paired test on the same rows | Offline holdouts are a different time window; paired comparison on live traffic removes day-to-day noise from the comparison | Every swap waits for 3 days of labeled shadow traffic plus the 3-day label delay |
| One gate decision at the evidence threshold, not continuous peeking | Re-testing every day until the challenger "wins" inflates false promotions | A challenger that would have won with more data is rejected and retrained later |
| Rejected data-drift challenger rebases the drift reference to the last 14 days | The inputs moved but no better model exists: accept the new normal instead of alarming forever. 14 days keeps the weekday/weekend mix | A slow, harmful drift could be absorbed; the performance detector is the backstop |
| File-backed registry instead of an MLflow server | Same concepts (versions, champion/challenger aliases, lineage, audit log), zero infrastructure, deterministic in CI | No UI; swapping in MLflow means implementing five methods |
| Pipeline steps as plain functions, no Prefect or Airflow | Deterministic, fast simulation; each step maps one to one onto a scheduler task | No retries, scheduling or UI out of the box |

## How each piece works

| Component | File | What it does |
|---|---|---|
| Fleet stream | `stream.py` | 500 devices, one row per 6-hour window: battery, temperature, signal, access events, API calls, retry ratio, age, firmware. Label `fail_24h` (field visit within 24 hours) comes from a known logistic ground truth. Injects a **covariate drift** (heat wave +7 °C, carrier change −6 dB, day 50) and a **concept drift** (firmware v2 rollout to 70% of the fleet, failures driven by retry storms, day 95) |
| PSI detector | `detectors.py` | Reference-quantile bins (level by level for counts and flags), fires when any feature exceeds 0.2 for 3 consecutive days |
| KS detector | `detectors.py` | Two-sample KS per feature, Bonferroni-corrected α = 0.01, effect floor D ≥ 0.12, 3-day patience |
| Performance detector | `detectors.py` | One-sided CUSUM (k = 1, h = 5) on standardized excess log loss of the served scores, using labels that arrive 3 days late |
| Retrain pipeline | `pipeline.py` | `select_window` (last 21 labeled days, only labels that exist today) → `validate_data` (schema, nulls, row count, label rate) → `train` → `offline_eval` (time-split holdout vs champion) → `register` as challenger |
| Registry | `registry.py` | `models/v0001/model.joblib` + `meta.json` (training window, rows, data fingerprint, params, trigger) and an append-only `events.jsonl` |
| Shadow scorer | `shadow.py` | Scores the challenger on every served batch, returns the champion's scores untouched, joins both to labels when they arrive |
| Gate | `gate.py` | Needs 6,000 labeled shadow rows; promotes only if the lower bound of a 95% paired-bootstrap CI on AUC(challenger) − AUC(champion) is above 0, log loss does not regress and ECE ≤ 0.05 |
| Simulation | `simulate.py` | Runs `static`, `scheduled` (retrain every 14 days, promote blindly) and `managed` policies on the same stream |
| Benchmark | `benchmark.py` | Detection delay and false alarms on single-drift and drift-free streams; model quality and swaps by policy |

## Results (synthetic data)

All data is **synthetic**. Every number below is produced by `make demo` over **5 seeds** (42, 7, 11, 23, 99), each a 500-device fleet over 150 days (**300,000 rows per stream**), and saved to [`docs/results.json`](docs/results.json). Serving starts on day 28; labels arrive 3 days after each prediction.

**Detection delay and false alarms.** Each detector runs against the initial training data on three streams per seed: heat wave only, firmware rollout only, and a drift-free control. False alarms are alarms before onset plus every alarm on the control, over 1,055 monitored days.

| Detector | Heat wave (covariate): detected, median delay | Firmware rollout (concept): detected, median delay | False alarms | Per 100 days |
|---|---:|---:|---:|---:|
| PSI > 0.2 | 5/5, 3 days | 5/5, 2 days | 0 | 0.0 |
| KS + effect floor | 5/5, 2 days | 5/5, 3 days | 0 | 0.0 |
| KS, p-value only | 5/5, 1 day | 5/5, 1 day | **345** | **32.7** |
| Performance CUSUM | 4/5, 8.5 days | 5/5, 7 days | 0 | 0.0 |

The p-value-only KS test is one day faster and unusable: 200 of its 345 false alarms came on fleets with no drift at all. On the two control seeds I traced (42 and 7), access events were the largest shift in 75 of 80 alarms: the normal weekday/weekend cycle. The performance detector is slower because it waits for labels (3 of its days are label delay), but it is the only one that answers "does this hurt?". It missed the heat wave on one of the five seeds.

![Detector delay and false alarms](docs/detectors.png)

**Served model quality by policy** (mean daily AUC over 5 seeds; the system never sees these labels in time, they are for scoring only)

| Phase | Days | Static (never retrain) | Scheduled (every 14 days, no gate) | **Managed (this system)** |
|---|---|---:|---:|---:|
| Before drift | 28–49 | 0.669 | 0.669 | **0.669** |
| Heat wave | 50–94 | 0.700 | 0.726 | **0.714** |
| Firmware rollout | 95–104 | 0.642 | 0.682 | **0.672** |
| After rollout | 105–149 | 0.602 | 0.791 | **0.765** |
| Model swaps per run | | 0 | 8 | **2.6** |

- **Before and after retraining.** Across the 13 promotions the managed system made, served AUC averaged **0.672 in the week before** a promotion and **0.755 in the week after**; the never-retrained model scored 0.647 over those same weeks. 12 of the 13 promotions raised AUC week over week; the 13th (seed 99, day 87) dipped from 0.744 to 0.730, still above the static model's 0.694.
- **The firmware rollout.** The static model fell from 0.669 to 0.602 and never recovered. The managed system recovered to 0.765 on average after the rollout.
- **Gate decisions.** Per run, the managed system started 6.2 retrains on average: 2.6 promoted, 3.2 rejected by the gate on shadow traffic, 0.4 stopped by the offline check before shadow.
- **No drift, no churn.** On the drift-free control fleets the managed system started **0 retrains and made 0 promotions** across all 5 seeds. The scheduled policy swaps a model every 14 days regardless (8 per run), each untested.
- **The honest tradeoff.** Blind scheduled retraining scored higher after the rollout (0.791 vs 0.765) because it picks up fresh data sooner; the managed system pays for detection, the label delay, and 3 days of shadow evidence before each swap. What it buys is that every one of its swaps is backed by a paired confidence interval on live traffic, and it never swaps on a healthy fleet. Shortening the cooldown or adding a fast path for large performance alarms would close part of the gap.

**What happened on seed 42** (full step-by-step log in [`docs/run_log.md`](docs/run_log.md))

| Day | Event |
|---:|---|
| 52 | KS flags `temp_c`; candidate fails the offline check (holdout AUC 0.673 vs champion 0.686), reference rebased |
| 59 → 65 | Performance CUSUM fires; challenger v2 rejected in shadow (AUC lift CI −0.024 to +0.019) |
| 72 → 78 | CUSUM fires again as the heat wave pushes temperatures past anything the trees trained on; **v3 promoted**, AUC +0.022 (95% CI +0.005 to +0.039) |
| 87 → 93 | KS on `temp_c` again; v4 rejected (no significant lift), reference rebased |
| 100 → 106 | CUSUM catches the firmware rollout; v5 promoted on a narrow margin (+0.017) |
| 115 → 121 | PSI on `firmware_v2`; **v6 promoted, AUC +0.166 (95% CI +0.139 to +0.191)** once the window holds enough v2 devices |
| 130 → 136 | v7 brings no lift and is rejected; the champion keeps serving at about 0.82 |

## Quickstart

```bash
git clone https://github.com/cdtalley/drift-to-retrain.git
cd drift-to-retrain
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make demo-quick   # or: python -m drift_to_retrain demo --quick --out /tmp/drift-demo  (about 1 minute)
make demo         # or: python -m drift_to_retrain demo --out docs  (5 seeds, 15 minutes on a shared 8-core box)
```

One policy, one seed, with the registry kept on disk for inspection:

```bash
drift-to-retrain simulate --policy managed --seed 7 --registry /tmp/registry
cat /tmp/registry/events.jsonl
```

From Python:

```python
from drift_to_retrain import SimConfig, StreamConfig, make_stream, simulate

stream = make_stream(StreamConfig(seed=7))
result = simulate(stream, SimConfig(policy="managed"))
for event in result.events:
    print(event["day"], event["event"], event.get("trigger", ""))
```

On a busy machine, `export OMP_NUM_THREADS=1` keeps the gradient-boosting threads from fighting each other.

## Project structure

```
drift-to-retrain/
├── src/drift_to_retrain/
│   ├── stream.py      # synthetic fleet stream with covariate and concept drift
│   ├── model.py       # training, lineage fingerprint, AUC, log loss, excess loss, ECE
│   ├── detectors.py   # PSI, KS, performance CUSUM with a shared signal interface
│   ├── pipeline.py    # retrain orchestration: select, validate, train, evaluate, register
│   ├── registry.py    # file-backed model registry with stages and audit log
│   ├── shadow.py      # challenger shadow scoring on live traffic
│   ├── gate.py        # champion/challenger promotion rules
│   ├── simulate.py    # static, scheduled and managed policies
│   ├── benchmark.py   # detection delay, false alarms, policy comparison
│   ├── plots.py       # timeline and detector charts
│   ├── report.py      # markdown run log
│   ├── demo.py        # end-to-end demo that writes docs/
│   └── cli.py         # `drift-to-retrain demo` and `simulate`
├── tests/             # 26 pytest tests: stream, detectors, gate, registry, shadow, pipeline, simulation, CLI
├── docs/              # generated charts, run log and results.json
├── Makefile
└── pyproject.toml
```

## Development

```bash
make test    # pytest
make lint    # ruff check + ruff format --check
```

## Limitations

- The stream is synthetic and its drifts are clean steps and ramps. Real fleets drift in overlapping, partial ways (a heat wave during a firmware rollout), and real labels arrive with variable delay.
- The weekday/weekend cycle in access events is handled by an effect floor and whole-week reference windows, not by a seasonal reference. Strongly seasonal fleets would compare each day against the same weekday.
- The gate tests ranking (AUC), loss and calibration. A real deployment would also gate on latency, the alert rate at the operating threshold, and per-segment performance (for example per firmware version).
- Retraining uses a fixed 21-day window. Weighting recent data, or training per segment, would recover faster after a rollout.

## License

MIT. Built by [Drake Talley](https://github.com/cdtalley).
