"""Study 1: price discovery. Which venue moves first, and how fast does the other catch up?

For every event that both venues price (pairs.py), p_K and p_P are two noisy prices of one
efficient price, so their gap is stationary (cointegration vector (1, -1) is known, not
estimated). The standard market-microstructure tools then apply:

* VECM with known cointegrating vector:
      Δp_t = α · gap_{t-1} + Σ_i Γ_i Δp_{t-i} + ε_t,     gap = p_K - p_P
  - Gonzalo-Granger component share: CS_K = α_P / (α_P - α_K). The venue that does NOT
    error-correct is the one the other follows; CS_K = 1 means Kalshi leads fully.
  - Hasbrouck information share: share of the efficient-price innovation variance due to
    each venue, ψ = α_⊥ normalised, IS_j = ([ψ F]_j)² / ψ Ω ψ'. F is the Cholesky factor of
    Ω, so IS depends on the ordering when the residuals are correlated; we report both
    orderings (lower and upper bound) and their midpoint, as is conventional.
* Granger causality on returns (F tests both ways) and the lead-lag cross-correlation.
* Half-life of a gap from an AR(1) fit on gap_t.
* Event study around scheduled releases (CPI 8:30 ET, FOMC 2:00 pm ET): each venue's
  cumulative move as a share of the final move, and how long the gap stays open.

All functions take a DataFrame indexed by bar end with columns p_k, p_p (pairs.pair_frame).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------ helpers


def on_grid(df: pd.DataFrame, bar: str) -> pd.DataFrame:
    """Reinstate the regular bar grid so that diff() never spans a hole in the data."""
    if df.empty:
        return df
    return df.asfreq(bar)


def _ols(y: np.ndarray, X: np.ndarray):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta, resid


def _lagmat(x: np.ndarray, p: int) -> np.ndarray:
    """Columns x_{t-1} .. x_{t-p} for t = p .. n-1 (x is n×k)."""
    n = len(x)
    return np.hstack([x[p - i - 1:n - i - 1] for i in range(p)])


def _f_sf(f: float, d1: int, d2: int) -> float:
    """Survival function of the F distribution (scipy if available)."""
    try:
        from scipy.stats import f as fdist
        return float(fdist.sf(f, d1, d2))
    except ImportError:  # pragma: no cover
        return float("nan")


# --------------------------------------------------------------------------------- VECM


def vecm_shares(df: pd.DataFrame, bar: str = "1h", lags: int = 2) -> dict:
    """Information shares from a VECM with the known cointegrating vector (1, -1)."""
    g = on_grid(df[["p_k", "p_p"]], bar)
    lvl = g.values
    d = np.diff(lvl, axis=0)                       # Δp_t for t = 1..n-1
    gap_lag = (lvl[:-1, 0] - lvl[:-1, 1])[:, None]  # gap_{t-1}
    rows = []
    for t in range(lags, len(d)):
        dl = d[t - lags:t][::-1].ravel()             # Δp_{t-1}, ..., Δp_{t-lags}
        rows.append(np.concatenate([[1.0], gap_lag[t], dl, d[t]]))
    if not rows:
        return {"n": 0}
    m = np.array(rows)
    m = m[~np.isnan(m).any(axis=1)]
    k = 2 + 2 * lags
    if len(m) < 30 + k:
        return {"n": len(m)}
    X, Y = m[:, :k], m[:, k:]
    B, E = _ols(Y, X)
    a_k, a_p = B[1, 0], B[1, 1]
    omega = np.cov(E.T, ddof=k)
    out = {"n": len(m), "alpha_k": a_k, "alpha_p": a_p}
    denom = a_p - a_k
    out["cs_k"] = a_p / denom if abs(denom) > 1e-12 else np.nan
    psi = np.array([a_p, -a_k])     # α_⊥ (any scale; shares are scale-free)
    var = psi @ omega @ psi
    shares = []
    for order in ([0, 1], [1, 0]):
        om = omega[np.ix_(order, order)]
        try:
            F = np.linalg.cholesky(om)
        except np.linalg.LinAlgError:
            shares.append(np.nan)
            continue
        contrib = (psi[order] @ F) ** 2
        is_first = contrib[0] / var
        shares.append(is_first if order[0] == 0 else 1 - is_first)
    lo, hi = np.nanmin(shares), np.nanmax(shares)
    out.update(is_k_low=lo, is_k_high=hi, is_k_mid=(lo + hi) / 2,
               resid_corr=omega[0, 1] / math.sqrt(omega[0, 0] * omega[1, 1]))
    # t-stats for alphas (homoskedastic OLS), to show which side error-corrects
    xtx_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(xtx_inv)[1] * np.diag(omega))
    out["t_alpha_k"], out["t_alpha_p"] = a_k / se[0], a_p / se[1]
    return out


# ---------------------------------------------------------------------------- Granger


def granger(df: pd.DataFrame, bar: str = "1h", lags: int = 2) -> dict:
    """F tests that one venue's past returns help predict the other's (VAR in returns)."""
    g = on_grid(df[["p_k", "p_p"]], bar)
    d = g.diff().values[1:]
    if len(d) <= lags + 10:
        return {}
    Y = d[lags:]
    L = _lagmat(d, lags)                 # [Δk_{t-1}, Δp_{t-1}, Δk_{t-2}, Δp_{t-2}, ...]
    ok = ~(np.isnan(Y).any(axis=1) | np.isnan(L).any(axis=1))
    Y, L = Y[ok], L[ok]
    n = len(Y)
    if n < 30:
        return {"n": n}
    const = np.ones((n, 1))
    own = {0: L[:, 0::2], 1: L[:, 1::2]}
    out = {"n": n}
    for tgt, src, name in ((0, 1, "poly_to_kalshi"), (1, 0, "kalshi_to_poly")):
        Xu = np.hstack([const, own[0], own[1]])
        Xr = np.hstack([const, own[tgt]])
        _, eu = _ols(Y[:, tgt], Xu)
        _, er = _ols(Y[:, tgt], Xr)
        rss_u, rss_r = eu @ eu, er @ er
        d2 = n - Xu.shape[1]
        if rss_u <= 0 or d2 <= 0:
            continue
        f = ((rss_r - rss_u) / lags) / (rss_u / d2)
        out[f"F_{name}"] = f
        out[f"p_{name}"] = _f_sf(f, lags, d2)
    return out


def cross_correlation(df: pd.DataFrame, bar: str = "1h", max_lag: int = 3) -> pd.Series:
    """corr(Δp_K at t, Δp_P at t+lag). Positive lag peak = Kalshi moves first."""
    g = on_grid(df[["p_k", "p_p"]], bar).diff()
    return pd.Series({lag: g.p_k.corr(g.p_p.shift(-lag)) for lag in range(-max_lag, max_lag + 1)})


def gap_half_life(gap: pd.Series, bar: str = "1h") -> dict:
    """AR(1) on the gap: gap_t = c + φ gap_{t-1}. Half-life in bars = ln 0.5 / ln φ."""
    g = gap.asfreq(bar)
    y, x = g.values[1:], g.values[:-1]
    ok = ~(np.isnan(y) | np.isnan(x))
    if ok.sum() < 20:
        return {"phi": np.nan, "half_life_bars": np.nan}
    X = np.column_stack([np.ones(ok.sum()), x[ok]])
    (c, phi), _ = _ols(y[ok], X)
    hl = math.log(0.5) / math.log(phi) if 0 < phi < 1 else (0.0 if phi <= 0 else np.inf)
    return {"phi": phi, "half_life_bars": hl}


# ------------------------------------------------------------------------- event study


def event_windows(frames: dict[str, pd.DataFrame], cal: pd.DataFrame, bar: str = "1h",
                  horizon: int = 24, pre: int = 3, min_move: float = 0.02) -> pd.DataFrame:
    """One row per (pair, event, h): each venue's move since the last pre-event bar.

    Kept only when the pair has quotes from `pre` bars before to `horizon` bars after, and
    the average final move of the two venues is at least `min_move` (an event that did not
    move this market carries no information about who leads).
    """
    rows = []
    for pid, df in frames.items():
        g = on_grid(df[["p_k", "p_p"]], bar)
        if g.empty:
            continue
        for e in cal.itertuples():
            pos = g.index.searchsorted(e.ts, side="right") - 1   # last bar ending <= event
            if pos - pre < 0 or pos + horizon >= len(g):
                continue
            w = g.iloc[pos - pre:pos + horizon + 1]
            if w.isna().any().any():
                continue
            base = g.iloc[pos]
            final = g.iloc[pos + horizon] - base
            move = (final.p_k + final.p_p) / 2
            if abs(move) < min_move:
                continue
            sign = np.sign(move)
            for h in range(-pre, horizon + 1):
                v = g.iloc[pos + h] - base
                rows.append({"pid": pid, "event": e.event, "event_ts": e.ts, "h": h,
                             "move_k": v.p_k * sign, "move_p": v.p_p * sign,
                             "final": abs(move),
                             "abs_gap": abs(g.iloc[pos + h].p_k - g.iloc[pos + h].p_p)})
    return pd.DataFrame(rows)


def absorption(ev: pd.DataFrame) -> pd.DataFrame:
    """Average share of the final move each venue has made, by bars since the event."""
    if ev.empty:
        return ev
    e = ev.assign(share_k=ev.move_k / ev.final, share_p=ev.move_p / ev.final)
    return e.groupby("h").agg(share_k=("share_k", "mean"), share_p=("share_p", "mean"),
                              abs_gap_c=("abs_gap", lambda x: 100 * x.mean()),
                              n=("pid", "size")).reset_index()


def first_to_half(ev: pd.DataFrame, level: float = 0.5) -> pd.DataFrame:
    """Per (pair, event): bars until each venue first reaches `level` of the final move."""
    out = []
    for (pid, ts), w in ev[ev.h >= 0].groupby(["pid", "event_ts"]):
        w = w.sort_values("h")
        hk = w.h[w.move_k >= level * w.final].min()
        hp = w.h[w.move_p >= level * w.final].min()
        out.append({"pid": pid, "event_ts": ts, "event": w.event.iloc[0],
                    "bars_kalshi": hk, "bars_poly": hp})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------ driver


def run(frames: dict[str, pd.DataFrame], cal: pd.DataFrame, bar: str = "1h",
        lags: int = 2, horizon: int = 24) -> dict:
    rows = []
    for pid, df in frames.items():
        r = {"pid": pid, "bars": len(df)}
        r.update(vecm_shares(df, bar, lags))
        gr = granger(df, bar, lags)
        r.update({k: v for k, v in gr.items() if k != "n"})
        r.update(gap_half_life(df.gap, bar))
        cc = cross_correlation(df, bar)
        r["xcorr_lead_k"] = cc[cc.index > 0].sum() - cc[cc.index < 0].sum()
        rows.append(r)
    table = pd.DataFrame(rows)
    ev = event_windows(frames, cal, bar, horizon)
    return {"table": table, "events": ev, "absorption": absorption(ev),
            "first_to_half": first_to_half(ev) if len(ev) else pd.DataFrame()}


def bootstrap_median(x: pd.Series, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    x = pd.Series(x).dropna().values
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, (n, len(x)), replace=True), axis=1)
    return float(np.median(x)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))
