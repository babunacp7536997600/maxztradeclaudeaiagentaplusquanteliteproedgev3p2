"""Per-stock extra features computed once in the scan: weekly (higher-timeframe) trend, circuit lock, breadth flags,
mean-reversion setups (RSI-2 / IBS / Bollinger pullback in an up-trend) and momentum factors for cross-sectional ranking."""
from __future__ import annotations
import numpy as np
import pandas as pd


def _ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def weekly_alignment(d: pd.DataFrame) -> pd.DataFrame:
    """Daily-indexed booleans wk_up / wk_dn from COMPLETED weeks only (a Wednesday signal sees last Friday's weekly bar - no look-ahead)."""
    w = d[["Open", "High", "Low", "Close"]].resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    if len(w) < 12:
        return pd.DataFrame({"wk_up": False, "wk_dn": False}, index=d.index)
    c = w["Close"]
    e10, e30 = _ema(c, 10), _ema(c, 30)
    macd = _ema(c, 12) - _ema(c, 26)
    hist = macd - _ema(macd, 9)
    up = (c > e10) & (e10 > e30) & (hist > 0)
    dn = (c < e10) & (e10 < e30) & (hist < 0)
    f = pd.DataFrame({"wk_up": up, "wk_dn": dn}).shift(1).fillna(False).astype(bool)    # features of the previous completed week
    return f.reindex(d.index, method="bfill").fillna(False).astype(bool)


def rsi2(c: pd.Series, n: int = 2) -> pd.Series:
    dl = c.diff()
    up, dn = dl.clip(lower=0), (-dl).clip(lower=0)
    ru, rd = up.ewm(alpha=1 / n, adjust=False).mean(), dn.ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + ru / rd.replace(0, np.nan))


def mr_signals(d: pd.DataFrame) -> pd.DataFrame:
    """Mean-reversion setups.  BUY only inside a long-term up-trend (Close > 200-day), SELL only inside a down-trend."""
    c, h, l = d["Close"], d["High"], d["Low"]
    r2 = rsi2(c)
    ibs = (c - l) / (h - l).replace(0, np.nan)
    long_trend = c > d["S200"].fillna(d["S50"])
    short_trend = c < d["S200"].fillna(d["S50"])
    out = pd.DataFrame(index=d.index)
    out["rsi2"], out["ibs"] = r2, ibs
    out["mr_rsi2_buy"] = (r2 < 10) & long_trend
    out["mr_ibs_buy"] = (ibs < 0.2) & (c < c.shift(1)) & long_trend
    out["mr_bb_buy"] = (c < d["BB_LOW"]) & long_trend
    out["mr_rsi2_sell"] = (r2 > 90) & short_trend
    out["mr_ibs_sell"] = (ibs > 0.8) & (c > c.shift(1)) & short_trend
    out["mr_bb_sell"] = (c > d["BB_UP"]) & short_trend
    out["mr_buy_n"] = out[["mr_rsi2_buy", "mr_ibs_buy", "mr_bb_buy"]].sum(axis=1)
    out["mr_sell_n"] = out[["mr_rsi2_sell", "mr_ibs_sell", "mr_bb_sell"]].sum(axis=1)
    return out


def circuit_state(d: pd.DataFrame) -> dict:
    """Heuristic circuit-lock detector (open~high~low~close with a >=4.5 % move): you cannot exit a locked stock."""
    c, h, l = d["Close"], d["High"], d["Low"]
    chg = (c / c.shift(1) - 1) * 100
    locked = (chg.abs() >= 4.5) & (((h - l) / c) < 0.004)
    tail = locked.tail(10)
    return {"locked_today": bool(locked.iloc[-1]), "locked_recent": bool(tail.any()), "locks": int(tail.sum())}


def momentum_factors(d: pd.DataFrame, bench_close: pd.Series | None) -> dict:
    c = d["Close"]
    n = len(c)
    mom_12_1 = float(c.iloc[-22] / c.iloc[-253] - 1) * 100 if n >= 253 else (float(c.iloc[-22] / c.iloc[0] - 1) * 100 if n > 40 else np.nan)
    ret = c.pct_change()
    vol = float(ret.tail(126).std())
    r126 = float(c.iloc[-1] / c.iloc[-127] - 1) if n > 127 else np.nan
    out = {"mom_12_1": mom_12_1, "vol_adj_mom": (r126 / (vol * np.sqrt(126))) if vol and np.isfinite(r126) else np.nan}
    for k, nn in (("rs63", 63), ("rs126", 126)):
        if bench_close is not None and n > nn:
            b = bench_close.reindex(c.index, method="ffill")
            out[k] = float((c.iloc[-1] / c.iloc[-nn - 1]) / (b.iloc[-1] / b.iloc[-nn - 1]) - 1) * 100
        else:
            out[k] = np.nan
    r2 = np.nan
    if n >= 63:                                                  # trend quality: R^2 of log price over 63 days
        y = np.log(c.tail(63).values); x = np.arange(len(y))
        r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    out["trend_r2"] = r2
    return out


def extras(d: pd.DataFrame, bench_close: pd.Series | None = None, mr: pd.DataFrame | None = None) -> dict:
    """Last-bar feature dict stored as scan result r['x']."""
    wk = weekly_alignment(d)
    mr = mr if mr is not None else mr_signals(d)
    last, m = d.iloc[-1], mr.iloc[-1]
    atr = float(last["ATR"]) if pd.notna(last["ATR"]) else float(last["Close"]) * 0.02
    x = {"wk_up": bool(wk["wk_up"].iloc[-1]), "wk_dn": bool(wk["wk_dn"].iloc[-1]),
         "above50": bool(last["Close"] > last["S50"]) if pd.notna(last["S50"]) else False,
         "above200": bool(last["Close"] > last["S200"]) if pd.notna(last["S200"]) else False,
         "near_high": bool(last["Close"] >= 0.95 * d["High"].tail(252).max()),
         "gap_atr": float((last["Open"] - d["Close"].iloc[-2]) / atr) if len(d) > 2 else 0.0,
         "rsi2": float(m["rsi2"]) if pd.notna(m["rsi2"]) else None, "ibs": float(m["ibs"]) if pd.notna(m["ibs"]) else None,
         "mr_buy": [k for k in ("rsi2", "ibs", "bb") if bool(m[f"mr_{k}_buy"])], "mr_sell": [k for k in ("rsi2", "ibs", "bb") if bool(m[f"mr_{k}_sell"])],
         "sma5": float(d["Close"].tail(5).mean()), "adv_value": float((d["Close"] * d["Volume"]).tail(20).mean()) if d["Volume"].tail(20).sum() > 0 else None,
         "circuit": circuit_state(d)}
    x.update(momentum_factors(d, bench_close))
    return x
