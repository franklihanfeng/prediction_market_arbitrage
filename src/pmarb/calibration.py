"""Study 3: forecast accuracy. Which venue's prices are better probabilities?

Two comparisons:

* Every settled market on its own venue: the price `h` hours before close is scored
  against the result (Brier score, log loss, calibration curve, Murphy decomposition
  Brier = reliability - resolution + uncertainty). Venues list different questions, so this
  says how well calibrated each venue is overall, not which is better.
* Head to head on the SAME event (pairs.py): both venues' probabilities for one outcome at
  the same moment, scored against what happened. The difference in Brier score is tested
  with a bootstrap that resamples whole release families (CPI month, FOMC meeting),
  because outcomes within one release are strongly dependent (exactly one bracket wins).

Prices on both venues are the price of a $1 claim, so they include any risk premium and
the favourite-longshot bias; that is part of what calibration measures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .pairs import kalshi_mid

HORIZONS_H = (1, 24, 72, 168)
EPS = 0.01


def market_prob_series(q: pd.DataFrame, venue: str) -> pd.Series:
    """Probability over time: Kalshi bid/ask mid (last trade if the book is empty);
    Polymarket price."""
    q = q.sort_values("ts").set_index("ts")
    if venue == "kalshi":
        mid, _ = kalshi_mid(q)
        return mid.fillna(q.price).dropna()
    return q.price.dropna()


def prob_at(s: pd.Series, t: pd.Timestamp, max_stale: str = "12h") -> float:
    s = s[s.index <= t]
    if s.empty or (t - s.index[-1]) > pd.Timedelta(max_stale):
        return np.nan
    return float(s.iloc[-1])


def forecasts(markets: pd.DataFrame, quotes: pd.DataFrame, cluster: dict | None = None,
              horizons=HORIZONS_H) -> pd.DataFrame:
    """One row per (market, horizon) with the probability then and the outcome."""
    cluster = cluster or {}
    m = markets[markets.result.isin(["yes", "no"]) & markets.close_time.notna()]
    m = m.set_index(["venue", "market_id"])
    rows = []
    for key, q in quotes.groupby(["venue", "market_id"]):
        if key not in m.index:
            continue
        mm = m.loc[key]
        s = market_prob_series(q, key[0])
        for h in horizons:
            p = prob_at(s, mm.close_time - pd.Timedelta(hours=h))
            if np.isnan(p):
                continue
            rows.append({"venue": key[0], "market_id": key[1], "h": h, "p": p,
                         "y": 1.0 if mm.result == "yes" else 0.0,
                         "cluster": cluster.get(key, mm.event_id or key[1])})
    return pd.DataFrame(rows)


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def murphy(p, y, bins: int = 10) -> dict:
    """Brier = reliability - resolution + uncertainty (binned)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    ybar = y.mean()
    rel = res = 0.0
    for k in range(bins):
        sel = b == k
        if sel.any():
            w = sel.mean()
            rel += w * (p[sel].mean() - y[sel].mean()) ** 2
            res += w * (y[sel].mean() - ybar) ** 2
    return {"reliability": rel, "resolution": res, "uncertainty": ybar * (1 - ybar)}


def calibration_curve(p, y, bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"p": p, "y": y})
    d["bin"] = np.minimum((d.p * bins).astype(int), bins - 1)
    return (d.groupby("bin").agg(mean_p=("p", "mean"), freq=("y", "mean"), n=("y", "size"))
            .reset_index())


def ece(p, y, bins: int = 10) -> float:
    c = calibration_curve(p, y, bins)
    return float((c.n * (c.mean_p - c.freq).abs()).sum() / c.n.sum())


def cluster_bootstrap(df: pd.DataFrame, stat, n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby("cluster")]
    if len(groups) < 2:
        return (np.nan, np.nan)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(stat(pd.concat([groups[i] for i in pick])))
    return float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))


def venue_scores(f: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    rows = []
    for (venue, h), g in f.groupby(["venue", "h"]):
        lo, hi = cluster_bootstrap(g, lambda d: brier(d.p, d.y), n_boot)
        mu = murphy(g.p, g.y)
        rows.append({"venue": venue, "hours_before_close": h, "markets": len(g),
                     "clusters": g.cluster.nunique(), "brier": brier(g.p, g.y),
                     "brier_ci": f"[{lo:.3f}, {hi:.3f}]", "log_loss": log_loss(g.p, g.y),
                     "ece": ece(g.p, g.y), **mu})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- head to head


def head_to_head(frames: dict[str, pd.DataFrame], outcomes: dict[str, float],
                 close_times: dict, family: dict, horizons=HORIZONS_H,
                 n_boot: int = 2000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kalshi vs Polymarket probability of the same event at the same time."""
    rows = []
    for pid, df in frames.items():
        y = outcomes.get(pid)
        ct = close_times.get(pid)
        if y is None or ct is None or pd.isna(ct):
            continue
        for h in horizons:
            t = ct - pd.Timedelta(hours=h)
            sub = df[df.index <= t]
            if sub.empty or (t - sub.index[-1]) > pd.Timedelta("12h"):
                continue
            r = sub.iloc[-1]
            rows.append({"pid": pid, "cluster": family.get(pid, pid), "h": h,
                         "p_k": float(np.clip(r.p_k, 0, 1)), "p_p": float(r.p_p), "y": y})
    d = pd.DataFrame(rows)
    if d.empty:
        return d, d
    summ = []
    for h, g in d.groupby("h"):
        diff = lambda x: brier(x.p_k, x.y) - brier(x.p_p, x.y)  # noqa: E731
        lo, hi = cluster_bootstrap(g, diff, n_boot)
        summ.append({"hours_before_close": h, "events": len(g), "clusters": g.cluster.nunique(),
                     "brier_kalshi": brier(g.p_k, g.y), "brier_poly": brier(g.p_p, g.y),
                     "diff_k_minus_p": diff(g), "diff_ci": f"[{lo:+.4f}, {hi:+.4f}]",
                     "logloss_kalshi": log_loss(g.p_k, g.y), "logloss_poly": log_loss(g.p_p, g.y),
                     "mean_abs_disagreement_c": 100 * float((g.p_k - g.p_p).abs().mean())})
    return d, pd.DataFrame(summ)
