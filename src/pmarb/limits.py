"""Study 2: limits to arbitrage. What explains how large cross-venue gaps get, and how long?

Theory (Shleifer-Vishny; Roll-Schwartz-Subrahmanyam on futures-cash bases): a gap between
two prices of the same payoff is only traded away when it exceeds the cost of trading it.
Inside that no-arbitrage band nobody has a reason to close it, so it should behave like
noise; outside the band arbitrageurs step in and it should close fast. So we test:

1. What predicts the size of the gap |p_K - p_P|: Kalshi's quoted spread, fees (which on
   Kalshi scale with P(1-P)), time to settlement, Polymarket volume, recent volatility and
   proximity to scheduled news. Pooled OLS with family fixed effects and standard errors
   clustered by pair.
2. Whether gaps outside the cost band decay faster than gaps inside it (a threshold AR(1):
   gap_t = φ_in·gap_{t-1}·1[inside] + φ_out·gap_{t-1}·1[outside]). Confidence intervals by
   resampling whole pairs.
3. Whether the same variables PREDICT when a tradable gap opens, out of sample: a logit
   trained on the first 60% of calendar time and scored (AUC) on the last 40%.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import BACKTEST

FEATURES = ["k_half_spread_c", "k_fee_c", "log_days_to_close", "poly_log_volume",
            "vol_p_24h_c", "vol_k_24h_c", "post_news_24h", "extremity"]


def panel(frames: dict[str, pd.DataFrame], meta: pd.DataFrame, cal: pd.DataFrame,
          bar: str = "1h", poly_half_spread: float | None = None) -> pd.DataFrame:
    """One row per pair-bar with the gap, the cost band and the explanatory variables."""
    h = BACKTEST.poly_half_spread if poly_half_spread is None else poly_half_spread
    per_day = pd.Timedelta("1D") / pd.Timedelta(bar)
    meta = meta.set_index("pid")
    news = np.sort(cal.ts.values.astype("datetime64[ns]"))
    rows = []
    for pid, df in frames.items():
        g = df.asfreq(bar)
        m = meta.loc[pid]
        d = pd.DataFrame(index=g.index)
        d["pid"], d["family"], d["indicator"] = pid, m.family, m.indicator
        d["gap_c"] = 100 * g.gap
        d["abs_gap_c"] = d.gap_c.abs()
        d["k_half_spread_c"] = 100 * g.k_half_spread
        d["k_fee_c"] = 100 * g.k_fee
        d["band_c"] = d.k_half_spread_c + 100 * h + d.k_fee_c
        d["outside"] = (d.abs_gap_c > d.band_c).astype(float).where(d.gap_c.notna())
        close = m.close_time if pd.notna(m.close_time) else g.index.max()
        days = (close - g.index).total_seconds() / 86400
        d["log_days_to_close"] = np.log1p(np.clip(days, 0, None))
        d["poly_log_volume"] = math.log1p(m.poly_volume) if pd.notna(m.poly_volume) else np.nan
        win = max(2, int(per_day))
        d["vol_p_24h_c"] = 100 * g.p_p.diff().rolling(win, min_periods=win // 2).std()
        d["vol_k_24h_c"] = 100 * g.p_k.diff().rolling(win, min_periods=win // 2).std()
        t = g.index.values.astype("datetime64[ns]")
        last = np.searchsorted(news, t, side="right") - 1
        since = np.where(last >= 0, (t - news[np.clip(last, 0, None)]) / np.timedelta64(1, "h"),
                         np.inf)
        d["post_news_24h"] = (since <= 24).astype(float)
        d["extremity"] = (g.p_p - 0.5).abs()
        d["gap_lag_c"] = d.gap_c.shift(1)
        d["outside_lag"] = d.outside.shift(1)
        rows.append(d)
    p = pd.concat(rows) if rows else pd.DataFrame()
    return p.dropna(subset=["gap_c"])


def gap_regression(p: pd.DataFrame) -> pd.DataFrame:
    """OLS of |gap| (cents) on the features with family fixed effects, SEs clustered by pair."""
    import statsmodels.api as sm
    d = p.dropna(subset=FEATURES + ["abs_gap_c"]).copy()
    feats = [f for f in FEATURES if d[f].std() > 0]
    X = d[feats]
    X = (X - X.mean()) / X.std()            # standardised: coefficients are ¢ per 1 s.d.
    fe = pd.get_dummies(d.indicator, prefix="fe", drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([X, fe], axis=1))
    res = sm.OLS(d.abs_gap_c, X).fit(cov_type="cluster",
                                     cov_kwds={"groups": pd.factorize(d.pid)[0]})
    out = pd.DataFrame({"coef_cents_per_sd": res.params, "se": res.bse, "t": res.tvalues,
                        "p": res.pvalues}).loc[feats]
    out.attrs.update(n=int(res.nobs), r2=float(res.rsquared), clusters=d.pid.nunique())
    return out


def threshold_ar(p: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Decay of the gap inside vs outside the cost band, with a pair-level bootstrap.

    Each pair's gap is demeaned (a persistent level difference, such as a stale rule, is not
    something an AR coefficient should absorb).
    """
    d = p.dropna(subset=["gap_c", "gap_lag_c", "outside_lag"]).copy()
    d["y"] = d.gap_c - d.groupby("pid").gap_c.transform("mean")
    d["x"] = d.gap_lag_c - d.groupby("pid").gap_c.transform("mean")
    groups = {k: g for k, g in d.groupby("pid")}

    def fit(sub: pd.DataFrame):
        out = {}
        for name, mask in (("inside", sub.outside_lag == 0), ("outside", sub.outside_lag == 1)):
            s = sub[mask]
            out[name] = float((s.x * s.y).sum() / (s.x ** 2).sum()) if len(s) > 10 else np.nan
        return out

    point = fit(d)
    rng = np.random.default_rng(seed)
    keys = list(groups)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(keys, len(keys), replace=True)
        boots.append(fit(pd.concat([groups[k] for k in pick])))
    b = pd.DataFrame(boots)

    def hl(phi):
        return math.log(0.5) / math.log(phi) if 0 < phi < 1 else np.nan

    res = {"n_inside": int((d.outside_lag == 0).sum()), "n_outside": int((d.outside_lag == 1).sum())}
    for k in ("inside", "outside"):
        res[f"phi_{k}"] = point[k]
        res[f"phi_{k}_ci"] = (float(b[k].quantile(0.025)), float(b[k].quantile(0.975)))
        res[f"half_life_{k}_bars"] = hl(point[k])
    res["share_outside"] = float(d.outside_lag.mean())
    diff = b.outside - b.inside
    res["p_outside_not_faster"] = float((diff >= 0).mean())
    return res


def predict_oos(p: pd.DataFrame, train_frac: float = 0.6) -> dict:
    """Logit for 'a tradable gap is open NEXT bar', trained on early data, scored later."""
    import statsmodels.api as sm
    from sklearn.metrics import roc_auc_score
    d = p.copy()
    d["target"] = d.groupby("pid").outside.shift(-1)
    d = d.dropna(subset=FEATURES + ["target", "outside"])
    if d.empty or d.target.nunique() < 2:
        return {}
    cut = d.index.min() + (d.index.max() - d.index.min()) * train_frac
    tr, te = d[d.index <= cut], d[d.index > cut]
    feats = [f for f in FEATURES if tr[f].std() > 0]
    out = {"cutoff": str(cut)[:16], "n_train": len(tr), "n_test": len(te),
           "base_rate_test": float(te.target.mean())}
    if te.target.nunique() < 2 or tr.target.nunique() < 2:
        return out
    for name, cols in (("persistence_only", ["outside"]), ("features_only", feats),
                       ("features_plus_persistence", feats + ["outside"])):
        Xtr = sm.add_constant(((tr[cols] - tr[cols].mean()) / tr[cols].std()).fillna(0))
        Xte = sm.add_constant(((te[cols] - tr[cols].mean()) / tr[cols].std()).fillna(0),
                              has_constant="add")
        try:
            m = sm.Logit(tr.target, Xtr).fit(disp=0, maxiter=200)
            out[f"auc_{name}"] = float(roc_auc_score(te.target, m.predict(Xte)))
        except Exception as e:  # perfect separation etc.
            out[f"auc_{name}"] = f"failed: {type(e).__name__}"
    return out


def decay_curves(p: pd.DataFrame, horizon: int = 12) -> pd.DataFrame:
    """Average size of a gap h bars after it was seen, as a share of its size then,
    split by whether it started inside or outside the cost band (demeaned per pair, as
    in threshold_ar). remaining = mean |g_{t+h}| / mean |g_t| over the same starting bars.
    """
    out = []
    d = p.copy()
    d["g"] = d.gap_c - d.groupby("pid").gap_c.transform("mean")
    for h in range(horizon + 1):
        fut = d.groupby("pid").g.shift(-h)
        ok = fut.notna() & d.outside.notna()
        for flag, name in ((0.0, "inside"), (1.0, "outside")):
            sel = ok & (d.outside == flag)
            out.append({"h": h, "start": name,
                        "remaining": float(fut[sel].abs().mean() / d.g[sel].abs().mean()),
                        "n": int(sel.sum())})
    return pd.DataFrame(out)


def band_summary(p: pd.DataFrame) -> pd.DataFrame:
    """Share of pair-hours outside the band and typical gap/band sizes, by indicator."""
    return (p.groupby("indicator")
            .agg(pair_hours=("gap_c", "size"), pairs=("pid", "nunique"),
                 median_abs_gap_c=("abs_gap_c", "median"), median_band_c=("band_c", "median"),
                 share_outside_band=("outside", "mean"))
            .reset_index())
