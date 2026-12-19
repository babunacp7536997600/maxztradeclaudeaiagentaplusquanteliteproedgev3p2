"""Cross-sectional ranking (relative strength, 12-1 momentum, vol-adjusted momentum, trend quality) + a quintile back-test."""
from __future__ import annotations
import numpy as np
import pandas as pd

FACTORS = ["mom_12_1", "rs63", "rs126", "vol_adj_mom", "trend_r2"]
WEIGHTS = {"mom_12_1": 0.25, "rs63": 0.25, "rs126": 0.20, "vol_adj_mom": 0.20, "trend_r2": 0.10}


def rank_universe(results: dict) -> pd.DataFrame:
    """results = scan['results'] -> DataFrame[symbol, sector, rank_pct, sector_rank_pct, factor columns].  rank_pct 100 = strongest."""
    rows = [{"symbol": s, "sector": (r.get("sector") or "-"), **{f: r["x"].get(f, np.nan) for f in FACTORS}} for s, r in results.items() if r.get("x")]
    if not rows:
        return pd.DataFrame(columns=["symbol", "sector", "rank_pct"])
    df = pd.DataFrame(rows)
    pct = df[FACTORS].rank(pct=True) * 100
    w = pd.Series(WEIGHTS)
    num = (pct * w).sum(axis=1, skipna=True)
    den = (pct.notna() * w).sum(axis=1).replace(0, np.nan)
    df["rank_pct"] = (num / den).round(1)
    sec = df.groupby("sector")["rank_pct"].mean()
    df["sector_strength"] = df["sector"].map(sec).round(1)
    df["sector_rank_pct"] = df["sector_strength"].rank(pct=True).mul(100).round(0)
    return df.sort_values("rank_pct", ascending=False).reset_index(drop=True)


def quintile_backtest(closes: pd.DataFrame, bench: pd.Series | None = None, hold: int = 21, lookback: int = 126, skip: int = 21, cost_pct: float = 0.25) -> dict:
    """closes: dates x symbols.  Every `hold` bars rank stocks on (lookback-skip) momentum, hold each quintile for `hold` bars.
    -> {table (per-quintile mean fwd return, hit-rate vs universe median), spread, n_periods, per_period}"""
    c = closes.dropna(axis=1, thresh=int(len(closes) * 0.8)).ffill()
    T = len(c)
    if T < lookback + skip + hold * 4:
        return {"ok": False}
    rows = []
    for t in range(lookback + skip, T - hold, hold):
        mom = c.iloc[t - skip] / c.iloc[t - skip - lookback + skip] - 1
        fwd = c.iloc[t + hold] / c.iloc[t] - 1
        df = pd.DataFrame({"m": mom, "f": fwd}).dropna()
        if len(df) < 25:
            continue
        df["q"] = pd.qcut(df["m"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
        g = df.groupby("q")["f"].mean() * 100
        rows.append({"date": c.index[t], **{f"Q{q}": g.get(q, np.nan) for q in range(1, 6)}, "universe": df["f"].mean() * 100})
    if len(rows) < 4:
        return {"ok": False}
    per = pd.DataFrame(rows).set_index("date")
    mean = per.mean()
    spread = (per["Q5"] - per["Q1"])
    t_stat = float(spread.mean() / (spread.std() / np.sqrt(len(spread)))) if spread.std() > 0 else 0.0
    table = pd.DataFrame({"Avg fwd return %": mean.round(2), "Hit-rate vs universe %": [(per[c_] > per["universe"]).mean() * 100 if c_ != "universe" else np.nan for c_ in mean.index]})
    return {"ok": True, "table": table, "spread": float(spread.mean()), "t_stat": t_stat, "n_periods": int(len(per)), "per_period": per,
            "top_beats": float((per["Q5"] - cost_pct > per["universe"]).mean() * 100), "monotonic": bool(all(mean[f"Q{i}"] <= mean[f"Q{i+1}"] for i in range(1, 5)))}
