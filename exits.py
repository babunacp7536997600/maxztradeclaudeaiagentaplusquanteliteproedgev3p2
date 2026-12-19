"""
Exit-model and entry-model simulator.  Compares: fixed target/stop, breakeven-at-1R, partial profit + breakeven, ATR chandelier trail,
and the mean-reversion rule exit (close back above the 5-day average) - all gap-aware, net of costs, stop assumed first inside an ambiguous bar.
Entry models: next-open, or a pullback limit order (fills only if price dips), plus an optional "do not chase a gap" filter.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
import engine as E

MODELS = {
    "fixed": "Fixed target / stop (baseline)",
    "breakeven": "Move stop to entry after +1R",
    "partial": "Book 50% at +1R, rest to target, stop to entry",
    "chandelier": "ATR trailing stop (no fixed target)",
    "rule_sma5": "Exit when close crosses 5-day average (mean-reversion)",
}


def _trade(O, H, L, C, A, S5, i, sd, n, tm, sm, model, entry_mode, cost_pct, chase, k_trail, stop_atr, pull_atr=0.3, max_wait=2):
    T = len(C)
    a = A[i]
    if not np.isfinite(a) or a <= 0:
        return None
    u = math.sqrt(n)
    if entry_mode == "pullback":
        lim = C[i] - sd * pull_atr * a
        j0, e = None, None
        for j in range(i + 1, min(i + 1 + max_wait, T)):
            if (sd == 1 and L[j] <= lim) or (sd == -1 and H[j] >= lim):
                e = min(O[j], lim) if sd == 1 else max(O[j], lim)
                j0 = j
                break
        if j0 is None:
            return None
    else:
        j0 = i + 1
        if j0 >= T:
            return None
        e = O[j0]
        if chase is not None and sd * (e - C[i]) > chase * a:
            return None
    risk = stop_atr * a if stop_atr else sm * u * a
    last = j0 + n - 1
    if risk <= 0 or last >= T:
        return None
    stop = e - sd * risk
    tgt = None if model in ("chandelier", "rule_sma5") else e + sd * tm * u * a
    R, reason, bars = walk(O, H, L, C, S5, j0, last, e, sd, stop, tgt, risk, model, k_trail, a, complete=True)
    R -= cost_pct / 100.0 * e / risk
    return {"j0": j0, "R": R, "bars": bars, "reason": reason, "entry": e, "risk": risk}


def walk(O, H, L, C, S5, j0, last, e, sd, stop, tgt, risk, model, k_trail, a, complete=True):
    """Walk bars j0..last for a trade entered at `e`.  -> (gross R, reason, bars).  reason == 'open' when the data ends before an exit."""
    one_r = e + sd * risk
    partial_done, locked = False, 0.0
    extreme = e
    xp, reason, jx = C[last], ("time" if complete else "open"), last
    for j in range(j0, last + 1):
        o, h, l, c = O[j], H[j], L[j], C[j]
        first = j == j0
        stop_hit = (l <= stop) if sd == 1 else (h >= stop)
        if not first and ((sd == 1 and o <= stop) or (sd == -1 and o >= stop)):
            xp, reason, jx = o, "gap-stop", j; break
        if tgt is not None and not first and ((sd == 1 and o >= tgt) or (sd == -1 and o <= tgt)):
            xp, reason, jx = o, "gap-target", j; break
        if stop_hit:
            xp, reason, jx = stop, "stop", j; break
        if tgt is not None and ((sd == 1 and h >= tgt) or (sd == -1 and l <= tgt)):
            xp, reason, jx = tgt, "target", j; break
        if model == "partial" and not partial_done and ((sd == 1 and h >= one_r) or (sd == -1 and l <= one_r)):
            partial_done, locked = True, 0.5
        if model in ("breakeven", "partial") and ((sd == 1 and h >= one_r) or (sd == -1 and l <= one_r)):
            stop = e                                   # takes effect from the next bar
        if model == "chandelier":
            extreme = max(extreme, h) if sd == 1 else min(extreme, l)
            trail = extreme - sd * k_trail * a
            stop = max(stop, trail) if sd == 1 else min(stop, trail)
        if model == "rule_sma5" and np.isfinite(S5[j]) and ((sd == 1 and c > S5[j]) or (sd == -1 and c < S5[j])):
            xp, reason, jx = c, "rule", j; break
    r_rem = sd * (xp - e) / risk
    R = (locked * 1.0 + (1 - locked) * r_rem) if partial_done else r_rem
    return R, reason, jx - j0 + 1


def simulate(d: pd.DataFrame, pos, side: str, n: int, tm: float = 1.1, sm: float = 0.55, model: str = "fixed", entry: str = "next_open",
             cost_pct: float = E.COST_PCT, chase_atr=None, k_trail: float = 2.5, stop_atr=None, declutter: bool = True) -> pd.DataFrame:
    """-> DataFrame[date, R, bars, reason, entry, risk] for signals at the CLOSE of bars `pos`; empty frame if nothing tradable."""
    pos = np.asarray(pos, int)
    if len(pos) == 0:
        return pd.DataFrame(columns=["date", "R", "bars", "reason", "entry", "risk"])
    if declutter:
        pos = pos[E.declutter_mask(pos, n)]
    O, H, L, C = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close"))
    A = d["ATR"].values.astype(float)
    S5 = d["Close"].rolling(5).mean().values
    sd = 1 if side == "BUY" else -1
    rows = []
    for i in pos:
        t = _trade(O, H, L, C, A, S5, int(i), sd, n, tm, sm, model, entry, cost_pct, chase_atr, k_trail, stop_atr)
        if t:
            t["date"] = d.index[t["j0"]]
            rows.append(t)
    out = pd.DataFrame(rows, columns=["date", "R", "bars", "reason", "entry", "risk", "j0"]) if rows else pd.DataFrame(columns=["date", "R", "bars", "reason", "entry", "risk", "j0"])
    out.attrs["n_signals"] = int(len(pos))
    return out


def summarize(df: pd.DataFrame, n_signals: int | None = None) -> dict:
    if df is None or len(df) == 0:
        return {"n": 0}
    R = df["R"].astype(float).values
    neg = float(-R[R < 0].sum())
    cum = np.cumsum(R)
    ns = n_signals if n_signals is not None else df.attrs.get("n_signals", len(df))
    return {"n": int(len(R)), "win": float((R > 0).mean() * 100), "expR": float(R.mean()), "pf": float(R[R > 0].sum() / neg) if neg > 0 else float("inf"),
            "avg_bars": float(df["bars"].mean()), "maxdd": float((cum - np.maximum.accumulate(cum)).min()), "fill": float(len(R) / max(ns, 1) * 100),
            "avgR_win": float(R[R > 0].mean()) if (R > 0).any() else 0.0, "avgR_loss": float(R[R < 0].mean()) if (R < 0).any() else 0.0,
            "gap_stops": int((df["reason"] == "gap-stop").sum())}


def compare_models(frames: dict, side_fn, n: int, tm: float, sm: float, models=None, entries=("next_open",), cost_pct: float = E.COST_PCT,
                   chase_atr=None, progress=None) -> pd.DataFrame:
    """frames: {symbol: (d, pos_buy, pos_sell)} -> one row per (model, entry) pooled over the universe."""
    rows = []
    combos = [(m, en) for m in (models or list(MODELS)) for en in entries]
    for k, (m, en) in enumerate(combos):
        if progress:
            progress(k / len(combos), f"{MODELS.get(m, m)} · {en}")
        parts, nsig = [], 0
        for sym, (d, pb, ps) in frames.items():
            for side, pos in (("BUY", pb), ("SELL", ps)):
                if side_fn is not None and not side_fn(side):
                    continue
                t = simulate(d, pos, side, n, tm, sm, m, en, cost_pct, chase_atr)
                nsig += t.attrs.get("n_signals", 0)
                if len(t):
                    t["side"] = side; parts.append(t)
        allt = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["R", "bars", "reason"])
        s = summarize(allt, nsig)
        rows.append({"Exit model": MODELS.get(m, m), "Entry": {"next_open": "Next open", "pullback": "Pullback limit"}.get(en, en), **s})
    return pd.DataFrame(rows)


def prepare(prices: dict, bench_df, tf_label: str, thr: float = 30.0) -> dict:
    """{symbol: (prepared frame d, BUY signal positions, SELL signal positions)} for the Exit Lab."""
    tf = next(t for t in E.TIMEFRAMES if t["label"] == tf_label)
    fam = tf["family"]
    regime, bench = E.market_regime(bench_df)
    out = {}
    for sym, df in prices.items():
        if len(df) < 250:
            continue
        try:
            d = E.ind(df); fl = E.pattern_flags(d)
            b = None if bench is None else bench.reindex(d.index, method="ffill")
            s = E.family_scores(d, fl, regime, b)[fam].values.astype(float)
        except Exception:
            continue
        out[sym] = (d, np.where(s >= thr)[0], np.where(s <= -thr)[0])
    return out
