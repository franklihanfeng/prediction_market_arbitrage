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


def structure_chart(s, sp: pd.DataFrame, path: Path, banner: str | None = None):
    """Cost of each leg over time (top) and the structure's net edge (bottom)."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    styles = {"kalshi": [KALSHI, "#7fb2ee"], "polymarket": [POLY, "#f8ab7c"]}
    seen = {"kalshi": 0, "polymarket": 0}
    for i, leg in enumerate(s.legs):
        col = styles[leg.venue][min(seen[leg.venue], 1)]
        seen[leg.venue] += 1
        name = "Kalshi" if leg.venue == "kalshi" else "Polymarket"
        a1.plot(sp.ts, sp[f"leg{i}"], color=col, lw=1.5,
                label=f"Buy {leg.side.upper()} on {name} ({leg.market_id[:28]})")
    a1.set_ylabel("Price to buy ($)", color=INK2, fontsize=9)
    a1.legend(frameon=False, fontsize=7.5, loc="upper left")
    _style(a1, f"{s.sid} (pays ${s.payout:g} whatever happens)", banner)
    a2.plot(sp.ts, sp.net_edge * 100, color=INK2, lw=1.2)
    a2.axhline(0, color=INK, lw=0.8)
    on = sp[sp.net_edge > 0]
    a2.scatter(on.ts, on.net_edge * 100, s=16, color=KALSHI, edgecolor="white", linewidth=1,
               zorder=3, label=f"Profitable after fees ({len(on)} of {len(sp)} hours)")
    a2.set_ylabel("Net edge (¢)", color=INK2, fontsize=9)
    lo = max(float(sp.net_edge.min() * 100), -30)
    a2.set_ylim(lo - 1, max(float(sp.net_edge.max() * 100), 1) + 1)
    a2.legend(frameon=False, fontsize=8, loc="lower left")
    _style(a2, "", None)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sensitivity_chart(sens: pd.DataFrame, path: Path, banner: str | None = None):
    """Realized P&L under each execution assumption, grouped by smoothing and lag."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    groups = [(sm, lag) for sm in sorted(sens.smoothing_bars.unique())
              for lag in sorted(sens.lag_bars.unique())]
    spreads = sorted(sens.poly_half_spread_cents.unique())
    shades = ["#bcd7f6", "#6fa8ea", KALSHI][-len(spreads):]
    w = 0.8 / len(spreads)
    for j, hs in enumerate(spreads):
        vals = [float(sens[(sens.smoothing_bars == sm) & (sens.lag_bars == lag)
                           & (sens.poly_half_spread_cents == hs)].realized_pnl_usd.iloc[0])
                for sm, lag in groups]
        xs = np.arange(len(groups)) + (j - (len(spreads) - 1) / 2) * w
        ax.bar(xs, vals, width=w * 0.92, color=shades[j], label=f"{hs:g}¢ Polymarket half-spread")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([f"{'raw prices' if sm == 1 else f'{sm}-bar median'}\n"
                        f"{'same-bar fill' if lag == 0 else f'fill {lag}h later'}"
                        for sm, lag in groups], fontsize=8, color=INK2)
    ax.set_ylabel("Realized P&L ($, 100 contracts)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Profit depends on assumptions you cannot observe", banner)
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
            label=f"Before fees ({(g > 0).mean():.1%} of structure-hours > 0)")
    ax.hist(n.clip(lo, hi), bins=bins, histtype="step", color=POLY, linewidth=2,
            label=f"After fees ({(n > 0).mean():.1%} of structure-hours > 0)")
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_xlabel("Locked-in edge per structure (¢); right of 0 = arbitrage, left edge collects everything lower",
                  color=INK2, fontsize=9)
    ax.set_ylabel("Structure-hours", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "How often the locked-in trade cost less than its payout", banner)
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
