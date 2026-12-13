"""Build the static demo page for drift-to-retrain into site/.

Reads the committed output of `make demo` (docs/results.json and the two charts in docs/).
Standard library only, so it runs in a plain Vercel build container with no install step.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from site_lib import (chart_card, code, fig_img, flow, hbar, page, section, stats, table, write_site)  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "docs/results.json").read_text())
assert R["data"] == "synthetic"
L = R["lifecycle"]
D = {d["detector"]: d for d in R["detectors"]}
ST = R["stream"]
n_seeds, n_dev, n_days = L["seeds"], ST["n_devices"], ST["days"]
PH = [("pre_drift", "Before drift"), ("heat_wave", "Heat wave"), ("firmware_rollout", "Firmware rollout"), ("after_rollout", "After rollout")]
ph = L["phases"]  # per-phase [start, end) taken from seed 42 (identical across seeds)
span = {k: (R["lifecycle_per_seed"][0]["phases"][k]) for k, _ in PH}

hero = stats(
    [
        (f'{L["static"]["auc"]["after_rollout"]:.3f} to {L["managed"]["auc"]["after_rollout"]:.3f}', "served AUC after the firmware rollout: never retrained vs this system"),
        (f'{L["promotions_with_gain"]} of {L["promotions_total"]}', "promotions raised AUC week over week"),
        ("0", f'retrains or promotions on the drift-free control fleets, all {n_seeds} seeds'),
        (f'{D["ks_no_floor"]["false_alarms_per_100_days"]:.1f}', "false alarms per 100 days for KS on p-value alone; 0.0 with an effect-size floor"),
    ]
)

arch = flow(
    nodes={
        "stream": ("Fleet telemetry", f"{n_dev} devices, 4 windows/day", 0, 0),
        "champ": ("Champion", "serves every score", 1, 0),
        "labels": ("Field-service labels", "arrive 3 days late", 2, 0),
        "det": ("Three detectors", "PSI, KS + effect floor, CUSUM", 0, 1),
        "trig": ("Trigger", "7-day cooldown", 1, 1),
        "retrain": ("Retrain pipeline", "window, validate, train, offline eval", 2, 1),
        "shadow": ("Shadow scorer", "challenger on live traffic", 1, 2),
        "gate": ("Promotion gate", "paired AUC CI, log loss, ECE", 0, 2),
        "reg": ("Model registry", "versions, lineage, audit log", 2, 2),
    },
    edges=[
        ("stream", "champ", None),
        ("labels", "champ", None),
        ("stream", "det", None),
        ("det", "trig", None),
        ("trig", "retrain", None),
        ("retrain", "reg", None),
        ("reg", "shadow", None),
        ("shadow", "gate", None),
    ],
    mobile_order=["stream", "labels", "champ", "det", "trig", "retrain", "reg", "shadow", "gate"],
)

pol = [("static", "Static (never retrain)"), ("scheduled", "Scheduled (every 14 days, no gate)"), ("managed", "<strong>Managed (this system)</strong>")]
phase_rows = []
for k, name in PH:
    a, b = span[k]
    phase_rows.append([name, f"{a}-{b - 1}"] + [f'{L[p]["auc"][k]:.3f}' for p, _ in pol])
phase_rows.append(["Model swaps per run", ""] + [f'{L[p]["mean_promotions"]:g}' for p, _ in pol])
phase_tbl = table(["Phase", "Days"] + [n for _, n in pol], phase_rows, numeric=(2, 3, 4))

after = [
    ("static", L["static"]["auc"]["after_rollout"], "#e0707a"),
    ("scheduled", L["scheduled"]["auc"]["after_rollout"], "#8fb3ff"),
    ("managed", L["managed"]["auc"]["after_rollout"], "#6d9bff"),
]
auc_svg = hbar(after, vmax=1.0, title="Served AUC after the firmware rollout, by retraining policy", fmt="{:.3f}", label_w=120, width=560)

det_names = {"psi": "PSI > 0.2", "ks": "KS + effect floor", "ks_no_floor": "KS, p-value only", "performance": "Performance CUSUM"}
det_rows = [
    [det_names[k], f'{D[k]["covariate_detected"]}, {D[k]["covariate_median_delay"]:g} days', f'{D[k]["concept_detected"]}, {D[k]["concept_median_delay"]:g} days', f'{D[k]["false_alarms"]}', f'{D[k]["false_alarms_per_100_days"]:.1f}']
    for k in ["psi", "ks", "ks_no_floor", "performance"]
]
det_tbl = table(["Detector", "Heat wave (covariate): detected, median delay", "Firmware rollout (concept): detected, median delay", "False alarms", "Per 100 days"], det_rows, numeric=(3, 4))
fa_svg = hbar(
    [(det_names[k], D[k]["false_alarms_per_100_days"], "#e0707a" if k == "ks_no_floor" else "#6d9bff") for k in ["psi", "ks", "ks_no_floor", "performance"]],
    vmax=max(d["false_alarms_per_100_days"] for d in D.values()),
    title="False alarms per 100 monitored days",
    fmt="{:.1f}",
    label_w=170,
    width=560,
)

ev_rows = []
for e in R["demo_seed_events"]:
    ev = e["event"]
    if ev == "retrain":
        what = f'Retrain started (v{e["version"]}) on {e["trigger"]}'
    elif ev == "retrain_failed":
        what = f'Candidate failed the offline check on {e["trigger"]}'
    elif ev == "promoted":
        what = f'<strong>v{e["version"]} promoted</strong>: AUC {e["auc_diff"]:+.3f} (95% CI {e["auc_diff_lo"]:+.3f} to {e["auc_diff_hi"]:+.3f})'
    elif ev == "rejected":
        what = f'v{e["version"]} rejected: AUC {e["auc_diff"]:+.3f} (95% CI {e["auc_diff_lo"]:+.3f} to {e["auc_diff_hi"]:+.3f}); {"; ".join(e["reasons"])}'
    elif ev == "reference_rebased":
        what = f'Drift reference rebased to days {e["window"][0]}-{e["window"][1]}'
    else:
        what = ev
    ev_rows.append([e["day"], what])
ev_tbl = table(["Day", f'Event (seed {ST["seed"]})'], ev_rows, numeric=(0,))

body = ""
body += section("plain", "In plain language", "<p>A model that predicts device failures gets worse over time as conditions change, for example in a heat wave or after a software update. This project watches for that decay, trains a replacement, tests it quietly next to the current model, and switches only when the new one is measurably better. On simulated device fleets, a model that was never retrained fell to a quality score of 0.602 after a software update, while this system held 0.765, and it made no retrains or switches on fleets where nothing had changed. Without this, a team finds out its model is stale from customer complaints, or retrains on a calendar without checking that it helped.</p>")
body += section(
    "what",
    "What it does",
    "<p>A failure-prediction model on a device fleet starts decaying the day it ships. Summer heat pushes sensors into ranges it never saw, a carrier swaps towers, a firmware rollout changes <em>why</em> devices fail. Nothing errors and dashboards stay green. "
    "This repo is the system that catches the decay, builds a replacement, proves the replacement is better on live traffic, and only then swaps it in.</p>"
    "<p>Three detectors watch the stream: PSI and a KS test (with an effect-size floor) see input drift without labels, and a CUSUM on excess log loss is the one that knows whether the drift actually hurts. "
    "Any alarm goes through one trigger and cooldown, then a retrain pipeline. The candidate is scored in shadow on live traffic and promoted only if a paired bootstrap confidence interval on AUC is above zero and calibration holds.</p>",
)
body += section("arch", "Architecture", arch, "Detection, retraining and promotion are separate steps, so each can be measured on its own.")
body += section(
    "results",
    "Results",
    hero
    + f"<p>Every figure is produced by <code>make demo</code> over {n_seeds} seeds: a {n_dev}-device fleet for {n_days} days (300,000 rows per stream). Serving starts on day 28 and labels arrive 3 days after each prediction.</p>"
    + chart_card("Served AUC after the firmware rollout", auc_svg, "Mean daily AUC over days 105-149, five seeds. Scores are used for evaluation only; the system never sees these labels in time.")
    + phase_tbl
    + "<p>The honest tradeoff: blind scheduled retraining scored higher after the rollout (0.791 vs 0.765) because it picks up fresh data sooner. "
    "The managed system pays for detection, the label delay and 3 days of shadow evidence before each swap. In return every swap is backed by a paired confidence interval on live traffic, and it never swaps on a healthy fleet; the scheduled policy swaps every 14 days regardless, 8 times per run.</p>"
    + "<h3>Detection delay and false alarms</h3>"
    + det_tbl
    + chart_card("False alarms per 100 monitored days", fa_svg, "KS on the p-value alone is one day faster and unusable: at 2,000 rows a day it flags shifts too small to matter, 200 of its 345 false alarms on fleets with no drift at all.")
    + "<h3>One run, step by step</h3>"
    + ev_tbl
    + fig_img("img/timeline.png", "Timeline of drift, alarms, retrains and promotions")
    + fig_img("img/detectors.png", "Detector delay and false alarms"),
    "All data is synthetic: a simulated fleet of connected devices with a heat wave and a firmware rollout injected at known days.",
    synthetic=True,
)
body += section(
    "run",
    "Run it",
    code(
        "git clone https://github.com/cdtalley/drift-to-retrain.git\n"
        "cd drift-to-retrain\n"
        "python -m venv .venv && source .venv/bin/activate\n"
        'pip install -e ".[dev]"\n\n'
        "make demo     # full 5-seed benchmark, writes docs/results.json and charts\n"
        "make test"
    )
    + f'<p>The full 5-seed benchmark took {R["runtime_seconds"] / 60:.0f} minutes on the machine that produced the committed results, so this page is built from those committed results rather than re-running it at deploy time.</p>',
)

html_text = page(
    repo="drift-to-retrain",
    title="drift-to-retrain: drift detection, shadow deployment and gated retraining",
    tagline="Catch model decay on a device fleet, and only swap the model when live evidence says the new one is better.",
    lede="A reference implementation of the production ML lifecycle for a simulated IoT fleet: drift detection, shadow scoring, champion/challenger promotion and automatic retraining, measured end to end.",
    sections=body,
    desc="Drift detection, shadow deployment, gated promotion and retraining for an IoT device fleet. Synthetic-data demo by Drake Talley.",
    kicker="drift-to-retrain / live demo",
)
write_site(ROOT / "site", html_text, copy=[ROOT / "docs/timeline.png", ROOT / "docs/detectors.png"])
print("wrote site/index.html", len(html_text), "bytes")
