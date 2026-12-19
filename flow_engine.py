"""
flow_engine.py - volume profile, footprint / order-flow and big-player price zones (pure pandas / numpy, no Streamlit).

WHAT IS REAL, WHAT IS ESTIMATED  (every output carries an evidence grade)
  Grade 3  Disclosed deal      NSE bulk / block deal: named client, side, quantity, price, date           (exact, large trades only)
  Grade 2  Monthly disclosure  AMC portfolio files you upload: fund house added / cut shares in a month  (cost band = that month's
                               volume-weighted price band - the exact fill price is not published)
  Grade 1  Quarterly / reported  Shareholding pattern or reported holder tables: category or named holder changed in a quarter
                               (cost band = that quarter's volume-weighted price band)
  Grade 0  Inferred            price x volume footprint: clusters of high-volume, one-sided bars (ALL participants, anonymous)

ORDER FLOW FROM OHLCV
  Exchanges do not publish bid / ask prints for free, so the buy / sell split of each bar is ESTIMATED with Bulk Volume
  Classification (Easley, Lopez de Prado, O'Hara 2012) blended with the close-location value.  Delta, cumulative delta (CVD),
  price-level delta ("footprint ladder"), stacked imbalances and absorption are derived from that estimate.  They are a research
  proxy, not true tick-level order flow.

PROBABILITIES
  "Touch probability" = how often THIS asset's price touched +/- m units (unit = sqrt(n) x ATR) within the next n bars in the past,
  measured either (a) under the same signal bucket or (b) when price sat on a rolling big-player support / supply zone, shrunk
  toward the unconditional frequency.  It is a measured historical frequency, never a promise.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import engine as E

EPS = 1e-9
HZ = {t["label"]: t for t in E.TIMEFRAMES}
HORIZONS = [t["label"] for t in E.TIMEFRAMES]
PROFILE_LOOKBACK = {"1 Day": 10, "5 Trading Days": 20, "2 Weeks": 40, "2-5 Weeks": 63, "1 Month": 63, "3 Months": 126, "6 Months+": 252}
CLUSTER_LOOKBACK = {"1 Day": 40, "5 Trading Days": 60, "2 Weeks": 90, "2-5 Weeks": 120, "1 Month": 120, "3 Months": 200, "6 Months+": 400}
GRADE_NAME = {3: "Disclosed deal (exact)", 2: "Monthly AMC disclosure (cost band estimated)", 1: "Quarterly / reported holding (cost band estimated)",
              0: "Inferred from price x volume (anonymous)"}
ANCHOR_COLS = ["Participant", "Category", "Side", "Evidence", "Grade", "Price low", "VWAP", "Price high", "Since", "Last activity", "Amount ₹Cr",
               "Qty", "Vs LTP", "P&L % at LTP", "Distance % (VWAP vs LTP)", "Note"]


# ------------------------------------------------------------------------------
# Order-flow estimation
# ------------------------------------------------------------------------------
def _erf(x):
    x = np.asarray(x, float)
    sign, ax = np.sign(x), np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-ax * ax)
    return sign * y


def _phi(z):
    return 0.5 * (1.0 + _erf(np.asarray(z, float) / math.sqrt(2.0)))


def buy_fraction(d: pd.DataFrame, win: int = 20) -> pd.Series:
    """Estimated share (0..1) of each bar's volume that was buyer-initiated: 50% Bulk Volume Classification + 50% close-location value."""
    dp = d["Close"].diff()
    sig = dp.rolling(win, min_periods=5).std()
    bvc = pd.Series(_phi((dp / (sig + EPS)).fillna(0.0).values), index=d.index)
    clv = (((d["Close"] - d["Low"]) - (d["High"] - d["Close"])) / (d["High"] - d["Low"] + EPS) + 1.0) / 2.0
    return (0.5 * bvc + 0.5 * clv).clip(0.0, 1.0).fillna(0.5)


def _vol(d: pd.DataFrame) -> np.ndarray:
    has = bool(d["HAS_VOL"].iloc[-1]) if "HAS_VOL" in d else bool(d["Volume"].sum() > 0)
    return d["Volume"].astype(float).values if has else np.ones(len(d))


def has_volume(d: pd.DataFrame) -> bool:
    return bool(d["HAS_VOL"].iloc[-1]) if "HAS_VOL" in d else bool(d["Volume"].sum() > 0)


def profile_delta(w: pd.DataFrame, bf: pd.Series, bins: int = 48) -> dict | None:
    """Volume-at-price split into estimated buy / sell volume per price bin (the 'footprint ladder')."""
    if w is None or len(w) < 3:
        return None
    lo, hi = float(w["Low"].min()), float(w["High"].max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return None
    vols = _vol(w)
    b = bf.reindex(w.index).fillna(0.5).values
    edges = np.linspace(lo, hi, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    i0 = np.clip(np.searchsorted(edges, w["Low"].values, side="right") - 1, 0, bins - 1)
    i1 = np.clip(np.searchsorted(edges, w["High"].values, side="right") - 1, 0, bins - 1)
    cnt = (i1 - i0 + 1).astype(float)

    def spread(v):
        diff = np.zeros(bins + 1)
        np.add.at(diff, i0, v / cnt)
        np.add.at(diff, i1 + 1, -v / cnt)
        return np.cumsum(diff)[:bins]
    tot, buy = spread(vols), spread(vols * b)
    sell = tot - buy
    if tot.sum() <= 0:
        return None
    poc = int(tot.argmax())
    lo_i = hi_i = poc
    acc = tot[poc]
    while acc < 0.70 * tot.sum() and (lo_i > 0 or hi_i < bins - 1):
        down = tot[lo_i - 1] if lo_i > 0 else -1
        up = tot[hi_i + 1] if hi_i < bins - 1 else -1
        if up >= down:
            hi_i += 1
            acc += tot[hi_i]
        else:
            lo_i -= 1
            acc += tot[lo_i]
    sm = np.convolve(np.r_[tot[0], tot, tot[-1]], np.ones(3) / 3, mode="valid")
    mean = tot.mean()
    hvn = [float(centers[i]) for i in range(1, bins - 1) if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] >= 1.15 * mean]
    lvn = [float(centers[i]) for i in range(1, bins - 1) if sm[i] <= sm[i - 1] and sm[i] <= sm[i + 1] and sm[i] <= 0.6 * mean]
    return {"edges": edges, "centers": centers, "total": tot, "buy": buy, "sell": sell, "delta": buy - sell, "poc": float(centers[poc]),
            "val": float(edges[lo_i]), "vah": float(edges[hi_i + 1]), "hvn": hvn, "lvn": lvn, "bars": int(len(w)), "volume": bool(has_volume(w)),
            "start": w.index[0], "end": w.index[-1]}


def imbalances(prof: dict | None, ratio: float = 2.5) -> list[dict]:
    """Price bins where one side clearly dominated; 2+ adjacent bins = 'stacked' (a footprint-style imbalance zone)."""
    if not prof:
        return []
    buy, sell, tot, c, e = prof["buy"], prof["sell"], prof["total"], prof["centers"], prof["edges"]
    big = tot >= 0.8 * tot.mean()
    r = buy / (sell + EPS)
    kind = np.where(big & (r >= ratio), 1, np.where(big & (r <= 1.0 / ratio), -1, 0))
    out, i = [], 0
    while i < len(kind):
        if kind[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < len(kind) and kind[j + 1] == kind[i]:
            j += 1
        out.append({"side": "BUY" if kind[i] > 0 else "SELL", "low": float(e[i]), "high": float(e[j + 1]), "bins": j - i + 1,
                    "stacked": (j - i + 1) >= 2, "ratio": float(buy[i:j + 1].sum() / (sell[i:j + 1].sum() + EPS)), "volume": float(tot[i:j + 1].sum())})
        i = j + 1
    return sorted(out, key=lambda x: -x["volume"])[:8]


def cvd_stats(d: pd.DataFrame, bf: pd.Series, lookback: int = 20) -> dict:
    v = pd.Series(_vol(d), index=d.index)
    delta = v * (2 * bf - 1)
    cvd = delta.cumsum()
    w = d.tail(lookback)
    tot = float(v.tail(lookback).sum())
    share = float(delta.tail(lookback).sum() / tot * 100) if tot > 0 else 0.0
    px_high = float(w["Close"].iloc[-1]) >= 0.985 * float(w["High"].max())
    px_low = float(w["Close"].iloc[-1]) <= 1.015 * float(w["Low"].min())
    cv = cvd.tail(lookback)
    cv_up = float(cv.iloc[-1]) >= float(cv.max()) - 0.15 * (float(cv.max() - cv.min()) + EPS)
    cv_dn = float(cv.iloc[-1]) <= float(cv.min()) + 0.15 * (float(cv.max() - cv.min()) + EPS)
    div = "bearish (price at highs, buying not confirming)" if px_high and not cv_up else \
          "bullish (price at lows, selling not confirming)" if px_low and not cv_dn else None
    return {"delta_share_20": round(share, 1), "delta_share_5": round(float(delta.tail(5).sum() / max(float(v.tail(5).sum()), EPS) * 100), 1),
            "divergence": div, "series": cvd.tail(180), "state": "Buyers in control" if share > 8 else "Sellers in control" if share < -8 else "Balanced"}


def absorption_levels(d: pd.DataFrame, bf: pd.Series, lookback: int = 60) -> list[dict]:
    """Heavy volume that did not move price much: passive buyers (absorbing selling) or passive sellers (absorbing buying)."""
    w = d.tail(lookback)
    if not has_volume(d) or len(w) < 10:
        return []
    rng, atr = (w["High"] - w["Low"]), w["ATR"]
    m = (w["VOL_SPIKE"] >= 1.5) & (rng <= 0.9 * atr)
    out = []
    for ts in w.index[m.values]:
        r = w.loc[ts]
        pos = (r["Close"] - r["Low"]) / (r["High"] - r["Low"] + EPS)
        side = "BUY" if pos >= 0.55 and bf.loc[ts] >= 0.5 else "SELL" if pos <= 0.45 and bf.loc[ts] <= 0.5 else None
        if side:
            out.append({"date": ts, "side": side, "low": float(r["Low"]), "high": float(r["High"]), "volume_x": float(r["VOL_SPIKE"])})
    return out[-8:]


# ------------------------------------------------------------------------------
# Period price bands (cost band estimation for monthly / quarterly disclosures)
# ------------------------------------------------------------------------------
def period_band(d: pd.DataFrame, start, end) -> dict | None:
    w = d.loc[pd.Timestamp(start):pd.Timestamp(end)]
    if len(w) < 2:
        return None
    tp = ((w["High"] + w["Low"] + w["Close"]) / 3).values
    v = _vol(w)
    if v.sum() <= 0:
        return None
    order = np.argsort(tp)
    cum = np.cumsum(v[order]) / v.sum()
    q = lambda p: float(tp[order][np.searchsorted(cum, p)])
    return {"vwap": float((tp * v).sum() / v.sum()), "p25": q(0.25), "p75": q(0.75), "low": float(w["Low"].min()), "high": float(w["High"].max()),
            "start": w.index[0], "end": w.index[-1], "bars": int(len(w))}


# ------------------------------------------------------------------------------
# Anchors (where big players put money)
# ------------------------------------------------------------------------------
def _anchor(participant, category, side, grade, lo, vwap, hi, since, last, amount, qty=None, note=""):
    return {"Participant": participant, "Category": category, "Side": side, "Evidence": GRADE_NAME[grade], "Grade": grade,
            "Price low": float(lo), "VWAP": float(vwap), "Price high": float(hi), "Since": pd.Timestamp(since), "Last activity": pd.Timestamp(last),
            "Amount ₹Cr": None if amount is None else round(float(amount), 1), "Qty": None if qty is None else float(qty), "Note": note}


def anchors_from_deals(deals: pd.DataFrame | None) -> list[dict]:
    """One anchor per (named participant, side) from disclosed bulk / block deals - exact prices and dates."""
    if deals is None or len(deals) == 0:
        return []
    out = []
    for (p, cat, side), g in deals.groupby(["Participant", "Category", "Side"]):
        q = float(g["Qty"].sum())
        vwap = float((g["Qty"] * g["Price"]).sum() / q)
        lo, hi = float(g["Price"].min()), float(g["Price"].max())
        if hi - lo < 0.004 * vwap:
            lo, hi = vwap * 0.998, vwap * 1.002
        out.append(_anchor(p, cat, side, 3, lo, vwap, hi, g["Date"].min(), g["Date"].max(), float(g["Value_Cr"].sum()), q,
                           f"{len(g)} disclosed deal(s)"))
    return out


def anchors_from_mf(holdings: pd.DataFrame | None, symbol: str, d: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """-> (anchors, holders_without_entry): a month where a fund house raised / cut its quantity becomes a buy / sell anchor."""
    if holdings is None or len(holdings) == 0:
        return [], []
    h = holdings[(holdings["Symbol"] == symbol)]
    if h.empty:
        return [], []
    g = h.groupby(["Fund house", "Month"], as_index=False).agg(Qty=("Qty", "sum"), Value_Cr=("Value_Cr", "sum")).sort_values("Month")
    anchors, holders = [], []
    for fh, s in g.groupby("Fund house"):
        s = s.reset_index(drop=True)
        for i in range(len(s)):
            m = pd.Timestamp(s.loc[i, "Month"])
            end = (m + pd.offsets.MonthEnd(0))
            if i == 0:
                holders.append({"Participant": fh, "Category": "Mutual Fund", "Month": m, "Qty": float(s.loc[i, "Qty"]), "Value ₹Cr": float(s.loc[i, "Value_Cr"])})
                continue
            dq = float(s.loc[i, "Qty"] - s.loc[i - 1, "Qty"])
            if abs(dq) < 0.01 * max(float(s.loc[i - 1, "Qty"]), 1.0):
                continue
            band = period_band(d, m, end)
            if not band:
                continue
            anchors.append(_anchor(fh, "Mutual Fund", "BUY" if dq > 0 else "SELL", 2, band["p25"], band["vwap"], band["p75"], band["start"], band["end"],
                                   abs(dq) * band["vwap"] / 1e7, abs(dq), f"{'added' if dq > 0 else 'cut'} in {m:%b %Y}"))
    return anchors, holders


def anchors_from_shareholding(sh_long: pd.DataFrame | None, d: pd.DataFrame, mcap_cr: float | None) -> list[dict]:
    """Quarter-on-quarter change of FII / DII / MF / insurer holding -> category anchor with the quarter's cost band."""
    if sh_long is None or len(sh_long) == 0:
        return []
    p = sh_long.pivot_table(index="Quarter", columns="Category", values="Pct", aggfunc="sum").sort_index()
    out = []
    for cat in ("FII/FPI", "DII (total)", "Mutual Fund", "Insurance"):
        if cat not in p.columns:
            continue
        s = p[cat].dropna()
        for i in range(1, len(s)):
            dpp = float(s.iloc[i] - s.iloc[i - 1])
            if abs(dpp) < 0.05:
                continue
            start, end = s.index[i - 1] + pd.Timedelta(days=1), s.index[i]
            band = period_band(d, start, end)
            if not band:
                continue
            amt = abs(dpp) / 100.0 * mcap_cr if mcap_cr else None
            out.append(_anchor(f"{cat} (category total)", cat.replace(" (total)", ""), "BUY" if dpp > 0 else "SELL", 1, band["p25"], band["vwap"], band["p75"],
                               band["start"], band["end"], amt, None, f"{dpp:+.2f} pp holding change in quarter ending {end:%b %Y}"))
    return out


def anchors_from_yahoo(inst: pd.DataFrame | None, d: pd.DataFrame, classify=None) -> list[dict]:
    """Best effort: Yahoo 'institutional / mutual-fund holders' with a reported change -> named anchor with the quarter's cost band."""
    if inst is None or len(inst) == 0:
        return []
    cols = {str(c).lower(): c for c in inst.columns}
    ch, sh, dt, hd = cols.get("pctchange"), cols.get("shares"), cols.get("date reported"), cols.get("holder")
    if not (ch and sh and dt and hd):
        return []
    out = []
    for _, r in inst.iterrows():
        try:
            pc, shares, end = float(r[ch]), float(r[sh]), pd.Timestamp(r[dt])
        except Exception:
            continue
        if not np.isfinite(pc) or abs(pc) < 0.005 or shares <= 0:
            continue
        band = period_band(d, end - pd.Timedelta(days=92), end)
        if not band:
            continue
        moved = shares * abs(pc) / (1 + pc) if pc > 0 else shares * abs(pc) / max(1 - abs(pc), 0.05)
        name = str(r[hd]).strip()
        out.append(_anchor(name, classify(name) if classify else "Institution", "BUY" if pc > 0 else "SELL", 1, band["p25"], band["vwap"], band["p75"],
                           band["start"], band["end"], moved * band["vwap"] / 1e7, moved, f"reported change {pc * 100:+.1f}% (Yahoo)"))
    return out


def inferred_clusters(d: pd.DataFrame, bf: pd.Series, lookback: int, side: str, top: int = 3) -> list[dict]:
    """Anonymous big-player clusters: high-volume one-sided bars grouped by price.  Amount is a directional price x volume proxy."""
    if not has_volume(d):
        return []
    w = d.tail(lookback)
    b = bf.reindex(w.index)
    pos = (w["Close"] - w["Low"]) / (w["High"] - w["Low"] + EPS)
    spike = w["VOL_SPIKE"].fillna(1.0) >= 1.4
    m = spike & ((w["Close"] > w["Open"]) & (b > 0.55) & (pos > 0.5) if side == "BUY" else (w["Close"] < w["Open"]) & (b < 0.45) & (pos < 0.5))
    s = w[m.values].copy()
    if len(s) == 0:
        return []
    s["tp"] = (s["High"] + s["Low"] + s["Close"]) / 3
    s["dirv"] = s["Volume"].astype(float) * (2 * b.loc[s.index] - 1).abs()
    s = s.sort_values("tp")
    gap = 0.8 * float(w["ATR"].median())
    grp = (s["tp"].diff().fillna(0) > gap).cumsum()
    out = []
    for _, g in s.groupby(grp):
        v = g["Volume"].astype(float)
        vwap = float((g["tp"] * v).sum() / v.sum())
        spread = max(float(np.sqrt(((g["tp"] - vwap) ** 2 * v).sum() / v.sum())), 0.25 * float(w["ATR"].median()))
        out.append(_anchor("Big players (inferred, all participants)", "Inferred", side, 0, vwap - 0.6 * spread, vwap, vwap + 0.6 * spread,
                           g.index.min(), g.index.max(), float((g["dirv"] * g["tp"]).sum() / 1e7), float(g["dirv"].sum()),
                           f"{len(g)} high-volume {'up' if side == 'BUY' else 'down'} bars"))
    return sorted(out, key=lambda a: -(a["Amount ₹Cr"] or 0))[:top]


def build_anchors(d: pd.DataFrame, bf: pd.Series, ltp: float, *, deals=None, mf=None, symbol: str = "", sh=None, mcap=None, yahoo=None,
                  classify=None, lookback: int = 200) -> tuple[pd.DataFrame, list[dict]]:
    """All evidence merged into one table, strongest evidence first.  Returns (anchors, named holders whose entry price is unknown)."""
    parts = anchors_from_deals(deals)
    mf_a, holders = anchors_from_mf(mf, symbol, d)
    parts += mf_a
    parts += anchors_from_shareholding(sh, d, mcap)
    if yahoo is not None:
        for key in ("institutional", "mutualfund"):
            parts += anchors_from_yahoo(yahoo.get(key), d, classify)
    for side in ("BUY", "SELL"):
        parts += inferred_clusters(d, bf, lookback, side)
    if not parts:
        return pd.DataFrame(columns=ANCHOR_COLS), holders
    a = pd.DataFrame(parts)
    state, pnl, dist = [], [], []
    for _, r in a.iterrows():
        if r["Side"] == "BUY":
            state.append("above their cost - in profit, acts as support" if ltp > r["Price high"] else "inside their cost zone" if ltp >= r["Price low"]
                         else "below their cost - under water, overhead supply")
            pnl.append(round((ltp / r["VWAP"] - 1) * 100, 1))
        else:
            state.append("above their selling zone - supply absorbed" if ltp > r["Price high"] else "inside their selling zone" if ltp >= r["Price low"]
                         else "below their selling zone - overhead resistance")
            pnl.append(round((r["VWAP"] / ltp - 1) * 100, 1))
        dist.append(round((r["VWAP"] / ltp - 1) * 100, 2))
    a["Vs LTP"], a["P&L % at LTP"], a["Distance % (VWAP vs LTP)"] = state, pnl, dist
    a = a.sort_values(["Grade", "Amount ₹Cr"], ascending=[False, False], na_position="last").reset_index(drop=True)
    return a[ANCHOR_COLS], holders


def support_resistance(a: pd.DataFrame, ltp: float, atr: float) -> dict:
    """Nearest named / inferred SUPPORT (buyers at or below price) and RESISTANCE (sellers above, plus trapped buyers above) anchors."""
    if a is None or a.empty:
        return {"support": [], "resistance": []}
    sup = a[(a["Side"] == "BUY") & (a["Price low"] <= ltp + 0.25 * atr)].copy()
    sup["gap"] = (ltp - sup["VWAP"]).abs()
    res_sell = a[(a["Side"] == "SELL") & (a["Price high"] >= ltp - 0.25 * atr)].copy()
    res_trap = a[(a["Side"] == "BUY") & (a["Price low"] > ltp)].copy()
    res_trap["Note"] = res_trap["Note"].astype(str) + " | trapped buyers: supply near their break-even"
    res = pd.concat([res_sell, res_trap], ignore_index=True)
    res["gap"] = (res["VWAP"] - ltp).abs()
    # named / disclosed evidence outranks an anonymous inferred zone that is only slightly closer (1 ATR of distance is worth one evidence grade)
    key = lambda x: x.assign(_rank=x["gap"] / max(atr, EPS) - x["Grade"]).sort_values("_rank", kind="stable").head(4).drop(columns="_rank")
    return {"support": key(sup).drop(columns="gap").to_dict("records") if len(sup) else [],
            "resistance": key(res).drop(columns="gap").to_dict("records") if len(res) else []}


# ------------------------------------------------------------------------------
# Reach probabilities
# ------------------------------------------------------------------------------
def zone_conditions(d: pd.DataFrame, bf: pd.Series, win: int = 60):
    """Rolling (no look-ahead) 'price sits on big-player support / supply' masks plus the rolling zone VWAPs."""
    tp = (d["High"] + d["Low"] + d["Close"]) / 3
    v = pd.Series(_vol(d), index=d.index)
    atr = d["ATR"]
    spike = d["VOL_SPIKE"].fillna(1.0) >= 1.3
    up = spike & (d["Close"] > d["Open"]) & (bf > 0.55)
    dn = spike & (d["Close"] < d["Open"]) & (bf < 0.45)

    def rvwap(mask):
        num = (tp * v * mask).rolling(win, min_periods=1).sum()
        den = (v * mask).rolling(win, min_periods=1).sum()
        return (num / den.where(den > 0)).where(mask.rolling(win, min_periods=1).sum() >= 2)
    zb, zs = rvwap(up), rvwap(dn)
    cmf = d["CMF20"].fillna(0.0)
    sup = ((d["Close"] >= zb - 0.5 * atr) & (d["Close"] <= zb + 1.5 * atr) & (cmf > 0)).fillna(False)
    res = ((d["Close"] <= zs + 0.5 * atr) & (d["Close"] >= zs - 1.5 * atr) & (cmf < 0)).fillna(False)
    return sup, res, zb, zs


def _curve(dist_up: np.ndarray, dist_dn: np.ndarray, valid: np.ndarray, cond: np.ndarray, k: float) -> dict:
    grid = np.asarray(E.TOUCH_GRID, float)
    nn = int(cond.sum())
    res = {"n": nn, "grid": E.TOUCH_GRID}
    for name, dist in (("up", dist_up), ("down", dist_dn)):
        dv = dist[valid]
        base = (dv[:, None] >= grid[None, :]).mean(0) if len(dv) else np.zeros(len(grid))
        if nn > 0:
            cnd = (dist[cond][:, None] >= grid[None, :]).mean(0)
            p = (cnd * nn + k * base) / (nn + k)
        else:
            p = base
        res[name] = np.minimum.accumulate(np.clip(p, 0, 1)) * 100
    return res


def _fwd(d: pd.DataFrame, n: int):
    c, h, l, atr = d["Close"], d["High"], d["Low"], d["ATR"]
    fh = h.iloc[::-1].rolling(n, min_periods=n).max().iloc[::-1].shift(-1)
    fl = l.iloc[::-1].rolling(n, min_periods=n).min().iloc[::-1].shift(-1)
    unit = math.sqrt(n) * atr
    valid = (fh.notna() & fl.notna() & unit.notna()).values
    return (fh - c) / (unit + EPS), (c - fl) / (unit + EPS), valid


def touch_curve_fast(d: pd.DataFrame, score: pd.Series, n: int, k: float = 20.0) -> dict:
    """Numerically identical to engine.touch_curve (signal-bucket conditioned), ~10x faster - used for the whole-universe scan."""
    up, dn, valid = _fwd(d, n)
    valid = valid & score.notna().values
    cur = float(score.iloc[-1]) if pd.notna(score.iloc[-1]) else 0.0
    s = score.values
    with np.errstate(invalid="ignore"):
        bucket = (s >= 30) if cur >= 30 else (s <= -30) if cur <= -30 else (np.abs(s) < 30)
    return _curve(up.values, dn.values, valid, valid & bucket, k)


def cond_touch_curve(d: pd.DataFrame, n: int, cond: pd.Series, k: float = 20.0) -> dict:
    """Same measurement as engine.touch_curve but conditioned on an arbitrary historical mask (no look-ahead in the mask)."""
    up, dn, valid = _fwd(d, n)
    cm = valid & cond.reindex(d.index).fillna(False).values.astype(bool)
    return _curve(up.values, dn.values, valid, cm, k)


def _unit_rows(curve, side, ltp, unit):
    sd = 1 if side == "up" else -1
    return [{"Level": round(ltp + sd * m * unit, 2), "Move %": round(sd * m * unit / ltp * 100, 2), "Touch prob %": round(E._prob_at(curve, side, m), 1),
             "Basis": f"{m:g} x sqrt(n)-ATR"} for m in (0.5, 1.0, 1.5, 2.0)]


def horizon_view(d: pd.DataFrame, sc, label: str, anchors: pd.DataFrame, prof: dict | None, bf: pd.Series, conds) -> dict:
    """Everything for ONE strategy / time-frame: nearest support & resistance, up / down reach ladders with probabilities."""
    tf = HZ[label]
    n, fam = tf["n"], tf["family"]
    ltp, atr = float(d["Close"].iloc[-1]), float(d["ATR"].iloc[-1])
    unit = math.sqrt(n) * atr
    sup_mask, res_mask, _, _ = conds
    sig = touch_curve_fast(d, sc[fam], n)
    c_sup, c_res = cond_touch_curve(d, n, sup_mask), cond_touch_curve(d, n, res_mask)
    on_sup, on_res = bool(sup_mask.iloc[-1]), bool(res_mask.iloc[-1])
    up_curve, up_basis = (c_sup, f"price is ON big-player support; measured on {c_sup['n']} similar days") if on_sup and c_sup["n"] >= 25 else \
                         (sig, f"signal-conditioned; {sig['n']} similar days")
    dn_curve, dn_basis = (c_res, f"price is ON big-player supply; measured on {c_res['n']} similar days") if on_res and c_res["n"] >= 25 else \
                         (sig, f"signal-conditioned; {sig['n']} similar days")
    sr = support_resistance(anchors, ltp, atr)

    def structural(side):
        cands = []
        if prof:
            cands += [("Volume-profile POC", prof["poc"]), ("Value-area high", prof["vah"]), ("Value-area low", prof["val"])]
            cands += [("High-volume node", x) for x in prof["hvn"]]
            cands += [("Low-volume pocket (fast-move zone)", x) for x in prof["lvn"]]
        r = d.iloc[-1]
        cands += [("52-week high", r.get("HH252")), ("SMA50", r.get("S50")), ("SMA200", r.get("S200")), ("20-bar high", d["High"].tail(20).max()), ("20-bar low", d["Low"].tail(20).min())]
        for key, lst in (("support", sr["support"]), ("resistance", sr["resistance"])):
            for a in lst:
                cands.append((f"{a['Participant']} ({'buy' if a['Side'] == 'BUY' else 'sell'} zone, {a['Evidence'].split(' (')[0]})", a["VWAP"]))
        rows, seen = [], set()
        for nm, lv in cands:
            if lv is None or not np.isfinite(lv) or abs(lv / ltp - 1) < 0.002:
                continue
            if (lv > ltp) != (side == "up") or round(lv, 1) in seen:
                continue
            seen.add(round(lv, 1))
            dist = abs(lv - ltp) / (unit + EPS)
            rows.append({"Level type": nm, "Price": round(float(lv), 2), "Move %": round((lv / ltp - 1) * 100, 2),
                         "Touch prob %": round(E._prob_at(up_curve if side == "up" else dn_curve, side, dist), 1)})
        return sorted(rows, key=lambda x: abs(x["Move %"]))[:10]

    def lvl(curve, side, p):
        m = E._level_at(curve, side, p)
        return round(ltp + (m if side == "up" else -m) * unit, 2)
    up50, up25, dn50, dn25 = lvl(up_curve, "up", 50), lvl(up_curve, "up", 25), lvl(dn_curve, "down", 50), lvl(dn_curve, "down", 25)
    p_up, p_dn = E._prob_at(up_curve, "up", 1.0), E._prob_at(dn_curve, "down", 1.0)
    bias = "UP / BUY" if p_up > p_dn + 3 else "DOWN / SELL" if p_dn > p_up + 3 else "BALANCED"
    return {"label": label, "style": tf["style"], "n": n, "ltp": ltp, "unit": unit, "bias": bias, "on_support": on_sup, "on_supply": on_res,
            "support": sr["support"], "resistance": sr["resistance"],
            "up": _unit_rows(up_curve, "up", ltp, unit), "down": _unit_rows(dn_curve, "down", ltp, unit),
            "up_levels": structural("up"), "down_levels": structural("down"), "up_basis": up_basis, "down_basis": dn_basis,
            "up50": up50, "up25": up25, "down50": dn50, "down25": dn25, "p_up1": round(p_up, 1), "p_dn1": round(p_dn, 1),
            "up50_pct": round((up50 / ltp - 1) * 100, 2), "up25_pct": round((up25 / ltp - 1) * 100, 2),
            "down50_pct": round((dn50 / ltp - 1) * 100, 2), "down25_pct": round((dn25 / ltp - 1) * 100, 2),
            "samples_up": up_curve["n"], "samples_down": dn_curve["n"]}


# ------------------------------------------------------------------------------
# Intraday footprint (15m / 60m bars)
# ------------------------------------------------------------------------------
def intraday_sessions(df: pd.DataFrame | None, sessions: int = 5, bins: int = 30) -> list[dict]:
    """Per-session volume profile and estimated delta from intraday bars (needs yfinance 5m/15m/60m data)."""
    if df is None or len(df) < 20 or float(df["Volume"].sum()) <= 0:
        return []
    x = df.copy()
    x["HAS_VOL"] = True
    bf = buy_fraction(x, win=30)
    out = []
    for day, g in list(x.groupby(x.index.normalize()))[-sessions:]:
        p = profile_delta(g, bf, bins)
        if not p:
            continue
        v = g["Volume"].astype(float)
        delta = float((v * (2 * bf.loc[g.index] - 1)).sum())
        out.append({"date": day, "open": float(g["Open"].iloc[0]), "high": float(g["High"].max()), "low": float(g["Low"].min()),
                    "close": float(g["Close"].iloc[-1]), "volume": float(v.sum()), "delta": delta,
                    "delta_pct": round(delta / max(float(v.sum()), EPS) * 100, 1), "poc": p["poc"], "vah": p["vah"], "val": p["val"],
                    "imbalances": imbalances(p)[:3], "profile": p})
    return out


# ------------------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------------------
def flow_map(d: pd.DataFrame, sc, *, symbol: str = "", deals=None, mf=None, sh=None, mcap=None, yahoo=None, classify=None, intraday=None) -> dict:
    """Full volume-profile / footprint / order-flow / big-player map for a stock, across all 7 strategies and time frames."""
    ltp, atr = float(d["Close"].iloc[-1]), float(d["ATR"].iloc[-1])
    bf = buy_fraction(d)
    anchors, holders = build_anchors(d, bf, ltp, deals=deals, mf=mf, symbol=symbol, sh=sh, mcap=mcap, yahoo=yahoo, classify=classify)
    conds = zone_conditions(d, bf)
    profiles = {lab: profile_delta(d.tail(PROFILE_LOOKBACK[lab]), bf, 48) for lab in HORIZONS}
    views = {lab: horizon_view(d, sc, lab, anchors, profiles[lab], bf, conds) for lab in HORIZONS}
    cvd = cvd_stats(d, bf)
    return {"symbol": symbol, "ltp": ltp, "atr": atr, "volume": has_volume(d), "anchors": anchors, "holders": holders, "profiles": profiles,
            "imbalances": {lab: imbalances(profiles[lab]) for lab in HORIZONS}, "cvd": cvd, "absorption": absorption_levels(d, bf), "views": views,
            "intraday": {k: intraday_sessions(v) for k, v in (intraday or {}).items()}, "bf": bf, "asof": d.index[-1],
            "n_named": int((anchors["Grade"] >= 1).sum()) if len(anchors) else 0}


def flow_light(d: pd.DataFrame, sc) -> dict:
    """Compact version for the whole-universe scan (cards): inferred zones + signal-conditioned reach levels for every horizon."""
    if d is None or len(d) < 150:
        return {"ok": False}
    ltp, atr = float(d["Close"].iloc[-1]), float(d["ATR"].iloc[-1])
    bf = buy_fraction(d)
    cl = {s: inferred_clusters(d, bf, 200, s, top=3) for s in ("BUY", "SELL")}

    def nearest(side):
        lst = cl[side]
        if side == "BUY":
            c = [a for a in lst if a["Price low"] <= ltp + 0.25 * atr] or lst
        else:
            c = [a for a in lst if a["Price high"] >= ltp - 0.25 * atr] or lst
        if not c:
            return None
        a = min(c, key=lambda x: abs(x["VWAP"] - ltp))
        return {"low": a["Price low"], "high": a["Price high"], "vwap": a["VWAP"], "since": a["Since"], "last": a["Last activity"], "amount": a["Amount ₹Cr"]}
    vol = has_volume(d)
    out = {"ok": True, "volume": vol, "buy": nearest("BUY"), "sell": nearest("SELL"), "cvd20": cvd_stats(d, bf)["delta_share_20"] if vol else None, "hz": {}}
    prof = profile_delta(d.tail(126), bf, 40)
    out["poc"], out["vah"], out["val"] = (prof["poc"], prof["vah"], prof["val"]) if prof else (None, None, None)
    for lab in HORIZONS:
        t = HZ[lab]
        curve = touch_curve_fast(d, sc[t["family"]], t["n"])
        unit = math.sqrt(t["n"]) * atr
        up50, up25 = ltp + E._level_at(curve, "up", 50) * unit, ltp + E._level_at(curve, "up", 25) * unit
        dn50, dn25 = ltp - E._level_at(curve, "down", 50) * unit, ltp - E._level_at(curve, "down", 25) * unit
        p_up, p_dn = E._prob_at(curve, "up", 1.0), E._prob_at(curve, "down", 1.0)
        out["hz"][lab] = {"up50": round(up50, 2), "up25": round(up25, 2), "down50": round(dn50, 2), "down25": round(dn25, 2),
                          "up50_pct": round((up50 / ltp - 1) * 100, 1), "up25_pct": round((up25 / ltp - 1) * 100, 1),
                          "down50_pct": round((dn50 / ltp - 1) * 100, 1), "down25_pct": round((dn25 / ltp - 1) * 100, 1),
                          "p_up1": round(p_up, 0), "p_dn1": round(p_dn, 0), "samples": curve["n"],
                          "bias": "UP / BUY" if p_up > p_dn + 3 else "DOWN / SELL" if p_dn > p_up + 3 else "BALANCED"}
    return out


def nav_zones(nav: pd.Series, lookbacks: dict | None = None) -> dict:
    """Mutual fund: where the NAV spent its time (unit-holder acceptance zones) and since when.  Funds have no volume or order flow."""
    lookbacks = lookbacks or {"3 Months": 63, "6 Months+": 252, "1 Month": 21}
    nav = nav.dropna()
    out = {}
    for lab, n in lookbacks.items():
        w = nav.tail(n)
        if len(w) < 10:
            continue
        lo, hi = float(w.min()), float(w.max())
        if hi <= lo:
            continue
        edges = np.linspace(lo, hi, 25)
        cnt, _ = np.histogram(w.values, bins=edges)
        i = int(cnt.argmax())
        lo_i = hi_i = i
        acc = cnt[i]
        while acc < 0.7 * cnt.sum() and (lo_i > 0 or hi_i < len(cnt) - 1):
            dn = cnt[lo_i - 1] if lo_i > 0 else -1
            up = cnt[hi_i + 1] if hi_i < len(cnt) - 1 else -1
            if up >= dn:
                hi_i += 1
                acc += cnt[hi_i]
            else:
                lo_i -= 1
                acc += cnt[lo_i]
        zlo, zhi = float(edges[lo_i]), float(edges[hi_i + 1])
        inside = w[(w >= zlo) & (w <= zhi)]
        # since when has NAV been (continuously) above / inside / below the acceptance zone
        cur = float(w.iloc[-1])
        state = "above" if cur > zhi else "inside" if cur >= zlo else "below"
        mask = (w > zhi) if state == "above" else ((w >= zlo) & (w <= zhi)) if state == "inside" else (w < zlo)
        run = 0
        for v in mask.values[::-1]:
            if v:
                run += 1
            else:
                break
        out[lab] = {"poc": float((edges[i] + edges[i + 1]) / 2), "low": zlo, "high": zhi, "state": state, "since": w.index[len(w) - run] if run else w.index[-1],
                    "days_in_state": run, "nav": cur, "avg_nav": float(w.mean()), "pct_days_in_zone": round(len(inside) / len(w) * 100, 0)}
    return out
