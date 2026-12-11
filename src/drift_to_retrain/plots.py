"""Charts for the demo: lifecycle timeline and detector benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .simulate import SimResult

# Match the demo page dark theme (--bg / --fg / --muted / --accent).
BG = "#05070c"
CARD = "#0a0f1a"
FG = "#e9eef8"
MUTED = "#98a3ba"
GRID = "#1a2236"
COLORS = {"static": "#98a3ba", "scheduled": "#d9a24b", "managed": "#6d9bff"}
DRIFT = "#5a2a32"
DRIFT_TEXT = "#e0707a"
PROMOTE = "#6cc59a"
REJECT = "#6b7385"
PSI = "#a78bfa"
CUSUM = "#e0707a"


def _style_axes(ax) -> None:
    ax.set_facecolor(CARD)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(FG)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.8)


def plot_timeline(results: dict[str, SimResult], path: Path) -> None:
    managed = results["managed"]
    cfg = managed.stream.config
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    fig.patch.set_facecolor(BG)
    for ev in managed.stream.events:
        for a in (ax, ax2):
            a.axvspan(ev.onset_day, ev.onset_day + ev.ramp_days, color=DRIFT, alpha=0.55)
        ax.text(ev.onset_day + 0.5, 0.505, f"{ev.kind} drift", fontsize=8, color=DRIFT_TEXT)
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
            ax.axvline(e["day"], color=PROMOTE, lw=1, ls="--")
        elif e["event"] == "rejected":
            ax.axvline(e["day"], color=REJECT, lw=0.8, ls=":")
    ax.set_ylabel("served AUC (3-day mean)")
    ax.set_ylim(0.5, 0.9)
    ax.set_title(
        "Served model quality on the synthetic fleet (green dashed = promotion, "
        "gray dotted = challenger rejected)",
        fontsize=10,
        color=FG,
    )
    leg = ax.legend(loc="lower left", fontsize=9, frameon=True)
    leg.get_frame().set_facecolor(CARD)
    leg.get_frame().set_edgecolor(GRID)
    for t in leg.get_texts():
        t.set_color(FG)
    _style_axes(ax)

    t = managed.trace
    ax2.plot(t["day"], t["psi_max"].clip(upper=3), color=PSI, lw=1.2, label="max PSI (clip 3)")
    ax2.axhline(0.2, color=PSI, lw=0.8, ls=":")
    ax3 = ax2.twinx()
    ax3.plot(t["day"], t["cusum"], color=CUSUM, lw=1.2, label="performance CUSUM")
    ax3.axhline(5.0, color=CUSUM, lw=0.8, ls=":")
    ax2.set_ylabel("max PSI")
    ax3.set_ylabel("CUSUM")
    ax2.set_xlabel("day")
    ax2.set_xlim(managed.daily["day"].min(), cfg.days - 1)
    _style_axes(ax2)
    ax3.set_facecolor(CARD)
    ax3.tick_params(colors=MUTED, labelsize=8)
    ax3.yaxis.label.set_color(MUTED)
    for spine in ax3.spines.values():
        spine.set_color(GRID)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    leg2 = ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, frameon=True)
    leg2.get_frame().set_facecolor(CARD)
    leg2.get_frame().set_edgecolor(GRID)
    for text in leg2.get_texts():
        text.set_color(FG)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def plot_detectors(summary: list[dict[str, Any]], path: Path) -> None:
    names = [r["detector"] for r in summary]
    bar_colors = ["#a78bfa", "#6cc59a", "#5a9e7e", "#e0707a"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    fig.patch.set_facecolor(BG)
    for ax, key, title in (
        (axes[0], "covariate_median_delay", "Covariate drift: median delay (days)"),
        (axes[1], "concept_median_delay", "Concept drift: median delay (days)"),
        (axes[2], "false_alarms_per_100_days", "False alarms per 100 monitored days"),
    ):
        vals = [r[key] if r[key] is not None else 0 for r in summary]
        bars = ax.bar(names, vals, color=bar_colors)
        for b, r in zip(bars, summary, strict=True):
            label = "missed" if r[key] is None else f"{r[key]:g}"
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height(),
                label,
                ha="center",
                va="bottom",
                fontsize=8,
                color=FG,
            )
        ax.set_title(title, fontsize=9, color=FG)
        ax.tick_params(axis="x", labelsize=8, rotation=20)
        _style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
