"""Charts for the demo: lifecycle timeline and detector benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .simulate import SimResult

COLORS = {"static": "#9e9e9e", "scheduled": "#f0a202", "managed": "#1565c0"}


def plot_timeline(results: dict[str, SimResult], path: Path) -> None:
    managed = results["managed"]
    cfg = managed.stream.config
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    for ev in managed.stream.events:
        for a in (ax, ax2):
            a.axvspan(ev.onset_day, ev.onset_day + ev.ramp_days, color="#ffcdd2", alpha=0.6)
        ax.text(ev.onset_day + 0.5, 0.505, f"{ev.kind} drift", fontsize=8, color="#b71c1c")
    for name, res in results.items():
        d = res.daily
        ax.plot(
            d["day"],
            d["auc"].rolling(3, min_periods=1).mean(),
            color=COLORS[name],
            lw=2 if name == "managed" else 1.4,
            label=name,
        )
    for e in managed.events:
        if e["event"] == "promoted":
            ax.axvline(e["day"], color="#2e7d32", lw=1, ls="--")
        elif e["event"] == "rejected":
            ax.axvline(e["day"], color="#757575", lw=0.8, ls=":")
    ax.set_ylabel("served AUC (3-day mean)")
    ax.set_ylim(0.5, 0.9)
    ax.set_title(
        "Served model quality on the synthetic fleet (green dashed = promotion, "
        "gray dotted = challenger rejected)",
        fontsize=10,
    )
    ax.legend(loc="lower left", fontsize=9)

    t = managed.trace
    ax2.plot(
        t["day"], t["psi_max"].clip(upper=3), color="#6a1b9a", lw=1.2, label="max PSI (clip 3)"
    )
    ax2.axhline(0.2, color="#6a1b9a", lw=0.8, ls=":")
    ax3 = ax2.twinx()
    ax3.plot(t["day"], t["cusum"], color="#d84315", lw=1.2, label="performance CUSUM")
    ax3.axhline(5.0, color="#d84315", lw=0.8, ls=":")
    ax2.set_ylabel("max PSI")
    ax3.set_ylabel("CUSUM")
    ax2.set_xlabel("day")
    ax2.set_xlim(managed.daily["day"].min(), cfg.days - 1)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_detectors(summary: list[dict[str, Any]], path: Path) -> None:
    names = [r["detector"] for r in summary]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, key, title in (
        (axes[0], "covariate_median_delay", "Covariate drift: median delay (days)"),
        (axes[1], "concept_median_delay", "Concept drift: median delay (days)"),
        (axes[2], "false_alarms_per_100_days", "False alarms per 100 monitored days"),
    ):
        vals = [r[key] if r[key] is not None else 0 for r in summary]
        bars = ax.bar(names, vals, color=["#6a1b9a", "#00897b", "#80cbc4", "#d84315"])
        for b, r in zip(bars, summary, strict=True):
            label = "missed" if r[key] is None else f"{r[key]:g}"
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height(),
                label,
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", labelsize=8, rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
