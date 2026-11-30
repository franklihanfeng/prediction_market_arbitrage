"""Static charts for the README (matplotlib, light theme)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KALSHI = "#257de0"     # categorical slot 1
POLY = "#f47230"       # categorical slot 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title: str, banner: str | None):
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=10)
    if banner:
        ax.text(1.0, 1.02, banner, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def pair_chart(sp: pd.DataFrame, title: str, path: Path, banner: str | None = None):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    k_mid = (sp.k_bid + sp.k_ask) / 2
    a1.plot(sp.ts, k_mid, color=KALSHI, lw=1.6, label="Kalshi YES (bid/ask mid)")
    a1.plot(sp.ts, sp.p_mid, color=POLY, lw=1.6, label="Polymarket YES price")
    a1.set_ylabel("Price ($)", color=INK2, fontsize=9)
    a1.legend(frameon=False, fontsize=8, loc="upper left")
    _style(a1, title, banner)
    a2.plot(sp.ts, sp.net_edge * 100, color=INK2, lw=1.2)
    a2.axhline(0, color=INK, lw=0.8)
    on = sp[sp.net_edge > 0]
    a2.scatter(on.ts, on.net_edge * 100, s=18, color=KALSHI, edgecolor="white", linewidth=1,
               zorder=3, label=f"Profitable after fees ({len(on)} of {len(sp)} hours)")
    a2.set_ylabel("Best net edge (¢)", color=INK2, fontsize=9)
    a2.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.25))
    _style(a2, "", None)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def edge_histogram(spreads: pd.DataFrame, path: Path, banner: str | None = None):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    g = spreads.gross_edge * 100
    n = spreads.net_edge * 100
    lo = max(np.floor(min(g.quantile(0.001), n.quantile(0.001))), -15)
    hi = min(np.ceil(max(g.quantile(0.999), n.quantile(0.999))) + 1, 10)
    bins = np.arange(lo, hi + 0.25, 0.25)
    ax.hist(g.clip(lo, hi), bins=bins, histtype="step", color=KALSHI, linewidth=2,
            label=f"Before fees ({(g > 0).mean():.1%} of hours > 0)")
    ax.hist(n.clip(lo, hi), bins=bins, histtype="step", color=POLY, linewidth=2,
            label=f"After fees ({(n > 0).mean():.1%} of hours > 0)")
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_xlabel("Best locked-in edge per $1 contract (¢); right of 0 = arbitrage",
                  color=INK2, fontsize=9)
    ax.set_ylabel("Hourly observations", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "How often YES + NO across venues cost less than $1", banner)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def episode_durations(episodes: pd.DataFrame, path: Path, banner: str | None = None):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    if len(episodes):
        hrs = episodes.hours.clip(upper=48)
        ax.hist(hrs, bins=np.arange(0.5, 49.5, 1), color=KALSHI, edgecolor="white",
                linewidth=0.5)
    ax.set_xlabel("Episode length (hours, capped at 48)", color=INK2, fontsize=9)
    ax.set_ylabel("Episodes", color=INK2, fontsize=9)
    _style(ax, "How long profitable gaps last", banner)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
