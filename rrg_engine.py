"""
rrg_engine.py - Relative Rotation Graph (RRG) maths.  Pure numpy / pandas: no Streamlit, no network (easy to unit-test).

What an RRG shows
  x axis  RS-Ratio     > 100  the asset is stronger than the benchmark (relative to its own recent average)
  y axis  RS-Momentum  > 100  that relative strength is rising
  Quadrants (clockwise rotation):  Leading -> Weakening -> Lagging -> Improving -> Leading ...

Formulae (documented approximation of the JdK indicators - the original JdK formula is proprietary):
  RS        = 100 * asset / benchmark
  RS_s      = EMA(RS, S)                               (smoothing)
  z         = (RS_s - SMA(RS_s, W)) / STD(RS_s, W)     (normalised, so a sector index, a stock and a fund share one scale)
  RS-Ratio  = 100 + z
  RS-Mom    = 100 + (z - z[M bars ago]) / RMS of that change over max(10, W/2) bars

Prediction: the (RS-Ratio, RS-Momentum) point is a 2-D state.  A damped VAR(1) model  s[t+1] = c + A s[t] + e  is fitted
on the asset's own history (stride = the horizon's tail step), rolled forward k steps, and a residual bootstrap (Monte Carlo)
gives the probability of each quadrant.  A walk-forward test measures how often that call was right in the past and compares
it with the naive "stays in the same quadrant" call, so the reliability is always shown next to the prediction.
"""
from __future__ import annotations

import hashlib
import math
import re

import numpy as np
import pandas as pd

QUADS = ("Leading", "Weakening", "Lagging", "Improving")
QCOLOR = {"Leading": "#22c55e", "Weakening": "#eab308", "Lagging": "#ef4444", "Improving": "#3b82f6"}
QFILL = {"Leading": "rgba(34,197,94,0.10)", "Weakening": "rgba(234,179,8,0.10)",
         "Lagging": "rgba(239,68,68,0.10)", "Improving": "rgba(59,130,246,0.10)"}
QEMOJI = {"Leading": "🟢", "Weakening": "🟡", "Lagging": "🔴", "Improving": "🔵"}
QRANK = {"Leading": 3, "Improving": 2, "Weakening": 1, "Lagging": 0}      # for "upgrade / downgrade" ordering
QMEANING = {
    "Leading": "stronger than the benchmark and still gaining",
    "Weakening": "stronger than the benchmark but losing momentum",
    "Lagging": "weaker than the benchmark and still losing",
    "Improving": "weaker than the benchmark but momentum is turning up",
}

# ------------------------------------------------------------------------------------------------------------------
# Horizons.  bar = candle used for the maths; per = history to download; W / M / S = normalisation window, momentum lag and
# smoothing (all in bars of that candle); step = bars between two tail points (so a 12-point tail spans about one horizon).
# 1 Day .. 1 Month use daily candles, 3 / 6 months use weekly candles, 6 months+ uses monthly candles, so each horizon has
# enough history for its windows even on Yahoo's data limits.
# ------------------------------------------------------------------------------------------------------------------
HORIZONS = {
    "1 Min":                    dict(bar="1m",  per="5d",  W=30, M=5,  S=3, step=1, intra=True,  tail_unit="1-min candle"),
    "5 Min":                    dict(bar="5m",  per="1mo", W=30, M=5,  S=3, step=1, intra=True,  tail_unit="5-min candle"),
    "10 Min":                   dict(bar="10m", per="1mo", W=30, M=5,  S=3, step=1, intra=True,  tail_unit="10-min candle"),
    "15 Min":                   dict(bar="15m", per="1mo", W=30, M=5,  S=3, step=1, intra=True,  tail_unit="15-min candle"),
    "30 Min":                   dict(bar="30m", per="1mo", W=30, M=5,  S=3, step=1, intra=True,  tail_unit="30-min candle"),
    "1 Hour":                   dict(bar="1h",  per="6mo", W=30, M=5,  S=3, step=1, intra=True,  tail_unit="1-hour candle"),
    "4 Hour":                   dict(bar="4h",  per="6mo", W=24, M=4,  S=3, step=1, intra=True,  tail_unit="4-hour candle"),
    "1 Day":                    dict(bar="1d",  per="2y",  W=20, M=3,  S=3, step=1, intra=False, tail_unit="trading day"),
    "5 Trading Days (1 Week)":  dict(bar="1d",  per="2y",  W=20, M=5,  S=3, step=1, intra=False, tail_unit="trading day"),
    "2-3 Weeks":                dict(bar="1d",  per="2y",  W=30, M=10, S=5, step=1, intra=False, tail_unit="trading day"),
    "1 Month":                  dict(bar="1d",  per="2y",  W=42, M=21, S=5, step=2, intra=False, tail_unit="2 trading days"),
    "3 Months":                 dict(bar="1wk", per="5y",  W=26, M=13, S=4, step=1, intra=False, tail_unit="week"),
    "6 Months":                 dict(bar="1wk", per="5y",  W=52, M=26, S=6, step=2, intra=False, tail_unit="2 weeks"),
    "6 Months+":                dict(bar="1mo", per="10y", W=24, M=12, S=3, step=1, intra=False, tail_unit="month"),
}
TAIL_MIN, TAIL_MAX, TAIL_DEFAULT = 10, 15, 12
MIN_FIT = 18          # samples needed to fit the prediction model
MIN_POINTS = 5        # fewer tail points than this = asset is skipped as "insufficient history"


def horizon_text(h: str) -> str:
    p = HORIZONS[h]
    return (f"candle **{p['bar']}** · RS-window {p['W']} · momentum lag {p['M']} · smoothing {p['S']} · "
            f"each tail point = 1 {p['tail_unit']}")


# ------------------------------------------------------------------------------------------------------------------
# Series preparation
# ------------------------------------------------------------------------------------------------------------------
def to_bar_index(s: pd.Series, bar: str) -> pd.Series:
    """Put prices from any source (Yahoo candles, mutual-fund NAV) on one common index so they can be divided."""
    s = pd.to_numeric(s, errors="coerce").dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if len(s) == 0:
        return s
    idx = pd.DatetimeIndex(s.index)
    naive = idx.tz_localize(None) if idx.tz is not None else idx
    if bar in ("1wk", "1mo"):
        freq = "W" if bar == "1wk" else "M"
        out = s.copy()
        out.index = naive
        g = out.groupby(out.index.to_period(freq)).last()
        g.index = g.index.start_time
        return g
    if bar == "1d":
        out = s.copy()
        out.index = naive.normalize()
        return out[~out.index.duplicated(keep="last")]
    return s            # intraday: keep the exchange timestamps (all intraday series come from the same source)


def basket_series(closes: dict, min_names: int = 2) -> pd.Series:
    """Equal-weight index of several stocks (average of their returns, so a stock joining late causes no jump)."""
    cols = {k: v for k, v in closes.items() if v is not None and len(v) > 5}
    if len(cols) < min_names:
        return pd.Series(dtype=float)
    df = pd.concat(cols, axis=1).sort_index().ffill(limit=5)
    rets = df.pct_change(fill_method=None)
    cnt = rets.notna().sum(axis=1)
    r = rets.mean(axis=1, skipna=True).where(cnt >= min_names).dropna()
    if len(r) < 10:
        return pd.Series(dtype=float)
    return 100 * (1 + r).cumprod()


# ------------------------------------------------------------------------------------------------------------------
# RS-Ratio / RS-Momentum
# ------------------------------------------------------------------------------------------------------------------
def rrg_series(asset: pd.Series, bench: pd.Series, W: int, M: int, S: int) -> pd.DataFrame:
    """Per-bar RS-Ratio and RS-Momentum of `asset` against `bench` (both already on the same kind of index)."""
    empty = pd.DataFrame(columns=["ratio", "mom"], dtype=float)
    if asset is None or bench is None or len(asset) == 0 or len(bench) == 0:
        return empty
    df = pd.concat([asset.rename("a"), bench.rename("b")], axis=1, join="inner").dropna()
    df = df[(df["a"] > 0) & (df["b"] > 0)]
    w2 = max(10, W // 2)
    if len(df) < S + W + M + w2 + MIN_POINTS:
        return empty
    rs = 100.0 * df["a"] / df["b"]
    rs_s = rs.ewm(span=S, adjust=False).mean() if S > 1 else rs
    sd = rs_s.rolling(W).std(ddof=0)
    z = (rs_s - rs_s.rolling(W).mean()) / sd.where(sd > 1e-12)
    dz = z - z.shift(M)
    rms = np.sqrt((dz ** 2).rolling(w2).mean())
    mom = dz / rms.where(rms > 1e-12)
    out = pd.DataFrame({"ratio": 100.0 + z, "mom": 100.0 + mom}).replace([np.inf, -np.inf], np.nan).dropna()
    return out


def quad(x: float, y: float) -> str:
    if x >= 100:
        return "Leading" if y >= 100 else "Weakening"
    return "Improving" if y >= 100 else "Lagging"


def tail_positions(n_rows: int, n: int, step: int, back: int = 0) -> list:
    """Row positions of the tail (oldest first).  `back` = how many bars ago the tail should end (time-travel)."""
    end = n_rows - 1 - max(0, back)
    if end < 0:
        return []
    return list(range(end, -1, -max(1, step)))[:max(1, n)][::-1]


def make_tail(rr: pd.DataFrame, n: int, step: int, back: int = 0) -> pd.DataFrame:
    pos = tail_positions(len(rr), n, step, back)
    return rr.iloc[pos] if pos else rr.iloc[0:0]


# ------------------------------------------------------------------------------------------------------------------
# Movement description ("kahan se kahan")
# ------------------------------------------------------------------------------------------------------------------
_ARROWS = ["→", "↗", "↑", "↖", "←", "↙", "↓", "↘"]


def heading(tail: pd.DataFrame) -> tuple:
    """(arrow, degrees) of the latest drift of the point, math convention (0 = east, 90 = north)."""
    if len(tail) < 2:
        return "·", float("nan")
    j = max(0, len(tail) - 3)
    dx = float(tail["ratio"].iloc[-1] - tail["ratio"].iloc[j])
    dy = float(tail["mom"].iloc[-1] - tail["mom"].iloc[j])
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return "·", float("nan")
    ang = math.degrees(math.atan2(dy, dx)) % 360
    return _ARROWS[int(((ang + 22.5) % 360) // 45)], ang


def movement(tail: pd.DataFrame) -> dict:
    """Where the asset is now, where it came from, since when, and the quadrant path across the tail."""
    qs = [quad(x, y) for x, y in zip(tail["ratio"], tail["mom"])]
    now = qs[-1]
    i = len(qs) - 1
    while i > 0 and qs[i - 1] == now:
        i -= 1
    came = qs[i - 1] if i > 0 else None
    path = [qs[0]] + [q for a, q in zip(qs, qs[1:]) if q != a]
    arrow, ang = heading(tail)
    return dict(quadrant=now, came_from=came, since=tail.index[i], bars_in=len(qs) - i, path=" → ".join(path),
                arrow=arrow, angle=ang, ratio=float(tail["ratio"].iloc[-1]), mom=float(tail["mom"].iloc[-1]),
                d_ratio=float(tail["ratio"].iloc[-1] - tail["ratio"].iloc[0]), d_mom=float(tail["mom"].iloc[-1] - tail["mom"].iloc[0]),
                quads=qs)


# ------------------------------------------------------------------------------------------------------------------
# Prediction
# ------------------------------------------------------------------------------------------------------------------
def _seed(key: str, extra: int = 0) -> int:
    return (int(hashlib.md5(str(key).encode()).hexdigest()[:8], 16) + 7919 * extra) % (2 ** 32)


def states(rr: pd.DataFrame, step: int) -> np.ndarray:
    """(ratio-100, mom-100) sampled every `step` bars and aligned so the latest bar is always the last sample."""
    a = rr[["ratio", "mom"]].to_numpy(dtype=float) - 100.0
    return a[::-1][::max(1, step)][::-1]


def fit_var(S: np.ndarray, ridge: float = 1e-2, rho_max: float = 0.97):
    """Damped VAR(1) with intercept.  Returns A (2x2), c (2,), residuals (n-1, 2)."""
    X, Y = S[:-1], S[1:]
    Z = np.c_[X, np.ones(len(X))]
    reg = ridge * np.diag([1.0, 1.0, 0.0]) * len(X)
    B = np.linalg.solve(Z.T @ Z + reg, Z.T @ Y)
    A, c = B[:2].T, B[2]
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    if rho > rho_max:
        A = A * (rho_max / rho)                 # never let the forecast explode
    res = Y - (X @ A.T + c)
    return A, c, res


def _quad_idx(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """0 Leading, 1 Weakening, 2 Lagging, 3 Improving for deviations from 100."""
    return np.where(x >= 0, np.where(y >= 0, 0, 1), np.where(y >= 0, 3, 2))


def _mc(S_last, A, c, res, k, n_mc, rng):
    s = np.tile(S_last, (n_mc, 1))
    sims = np.empty((n_mc, k, 2))
    for j in range(k):
        s = c + s @ A.T + res[rng.integers(0, len(res), n_mc)]
        sims[:, j] = s
    return sims


def predict(rr: pd.DataFrame, step: int, k: int, key: str, n_mc: int = 400) -> dict:
    """Forecast k tail-steps ahead.  ok=False when the history is too short."""
    S = states(rr, step)
    if len(S) < MIN_FIT:
        return dict(ok=False, reason=f"only {len(S)} usable points (need {MIN_FIT})")
    S = S[-160:]
    A, c, res = fit_var(S)
    path = []
    s = S[-1].copy()
    for _ in range(k):
        s = c + A @ s
        path.append(s.copy())
    path = np.array(path) + 100.0
    sims = _mc(S[-1], A, c, res, k, n_mc, np.random.default_rng(_seed(key)))
    qi = _quad_idx(sims[..., 0], sims[..., 1])                      # (n_mc, k)
    final = qi[:, -1]
    probs = {q: 100.0 * float(np.mean(final == i)) for i, q in enumerate(QUADS)}
    touch = {q: 100.0 * float(np.mean((qi == i).any(axis=1))) for i, q in enumerate(QUADS)}
    pq = max(QUADS, key=lambda q: probs[q])
    fin = sims[:, -1, :]
    return dict(ok=True, path=path, probs=probs, touch=touch, quadrant=pq, conf=probs[pq],
                sd_ratio=float(np.std(fin[:, 0])), sd_mom=float(np.std(fin[:, 1])), n_fit=len(S),
                ratio=float(path[-1, 0]), mom=float(path[-1, 1]))


# (current quadrant, predicted quadrant) -> (relative-strength view, plain-language reading)
_OUTLOOK = {
    ("Improving", "Leading"): ("Positive", "Strengthening - moving toward Leading"),
    ("Lagging", "Improving"): ("Positive", "Bottoming - early recovery vs the benchmark"),
    ("Lagging", "Leading"): ("Positive", "Sharp turnaround - jumping straight to Leading"),
    ("Weakening", "Leading"): ("Positive", "Momentum re-accelerating - back to Leading"),
    ("Leading", "Leading"): ("Positive", "Leadership continues"),
    ("Improving", "Improving"): ("Mixed", "Recovering but not confirmed yet"),
    ("Weakening", "Improving"): ("Mixed", "Choppy - relative strength is turning down then up"),
    ("Leading", "Weakening"): ("Caution", "Losing steam - momentum is fading"),
    ("Leading", "Improving"): ("Caution", "Leadership fading quickly"),
    ("Weakening", "Weakening"): ("Caution", "Fading - watch for a slip to Lagging"),
    ("Improving", "Weakening"): ("Caution", "Failed recovery - strength rolling over"),
    ("Weakening", "Lagging"): ("Negative", "Turning weak - heading to Lagging"),
    ("Leading", "Lagging"): ("Negative", "Sharp deterioration vs the benchmark"),
    ("Lagging", "Lagging"): ("Negative", "Weak - keeps underperforming"),
    ("Improving", "Lagging"): ("Negative", "Recovery failing - back to Lagging"),
    ("Lagging", "Weakening"): ("Mixed", "Unusual path - watch closely"),
}


def outlook(cur: str, pred: str) -> tuple:
    return _OUTLOOK.get((cur, pred), ("Mixed", f"{cur} → {pred}"))


def conviction(conf: float) -> str:
    """Wording for the Monte-Carlo probability of the predicted quadrant (a toss-up must not read like a call)."""
    return "High" if conf >= 70 else "Moderate" if conf >= 50 else "Low (toss-up)"


# ------------------------------------------------------------------------------------------------------------------
# Walk-forward reliability of the prediction
# ------------------------------------------------------------------------------------------------------------------
def walk_forward(rr: pd.DataFrame, step: int, k: int, key: str, n_origins: int = 40, n_mc: int = 150) -> list:
    """Replay the forecast from past origins.  Each row = (predicted, actual, naive, confidence, dir_x_hit, dir_y_hit)."""
    S = states(rr, step)
    out = []
    last = len(S) - 1 - k
    for t in range(max(MIN_FIT - 1, last - n_origins + 1), last + 1):
        h = S[max(0, t - 159): t + 1]
        if len(h) < MIN_FIT:
            continue
        A, c, res = fit_var(h)
        sims = _mc(h[-1], A, c, res, k, n_mc, np.random.default_rng(_seed(key, t)))
        fin = _quad_idx(sims[:, -1, 0], sims[:, -1, 1])
        p = np.bincount(fin, minlength=4) / n_mc
        pi = int(np.argmax(p))
        s = h[-1].copy()
        for _ in range(k):
            s = c + A @ s
        act = S[t + k]
        out.append((QUADS[pi], QUADS[int(_quad_idx(act[0:1], act[1:2])[0])], QUADS[int(_quad_idx(h[-1][0:1], h[-1][1:2])[0])],
                    100.0 * float(p[pi]), bool((s[0] - h[-1][0]) * (act[0] - h[-1][0]) > 0), bool((s[1] - h[-1][1]) * (act[1] - h[-1][1]) > 0)))
    return out


def summarize_walk_forward(rows: list) -> dict:
    n = len(rows)
    if n == 0:
        return dict(n=0)
    hit = np.array([r[0] == r[1] for r in rows])
    base = np.array([r[2] == r[1] for r in rows])
    conf = np.array([r[3] for r in rows])
    buckets = []
    for lo, hi, lab in ((0, 50, "below 50%"), (50, 70, "50 - 70%"), (70, 101, "70% and above")):
        m = (conf >= lo) & (conf < hi)
        if m.sum():
            buckets.append(dict(confidence=lab, forecasts=int(m.sum()), hit_rate=100.0 * float(hit[m].mean())))
    return dict(n=n, model=100.0 * float(hit.mean()), naive=100.0 * float(base.mean()),
                direction=100.0 * float(np.mean([(float(r[4]) + float(r[5])) / 2 for r in rows])), buckets=buckets)


# ------------------------------------------------------------------------------------------------------------------
# Industry baskets (equal-weight groups of NSE stocks; Yahoo has no industry indices).  Symbols that fail to download are
# skipped, a basket needs at least 2 live names.
# ------------------------------------------------------------------------------------------------------------------
INDUSTRIES = {
    "Private Banks": "HDFCBANK ICICIBANK KOTAKBANK AXISBANK INDUSINDBK FEDERALBNK IDFCFIRSTB BANDHANBNK",
    "PSU Banks": "SBIN BANKBARODA PNB CANBK UNIONBANK",
    "NBFC & Lending": "BAJFINANCE BAJAJFINSV CHOLAFIN SHRIRAMFIN MUTHOOTFIN SBICARD LICHSGFIN RECLTD PFC",
    "Insurance": "SBILIFE HDFCLIFE ICICIPRULI ICICIGI",
    "Capital Markets & Exchanges": "CDSL CAMS ANGELONE IEX MCX KFINTECH",
    "IT Services": "TCS INFY HCLTECH WIPRO TECHM LTIM PERSISTENT COFORGE MPHASIS",
    "Pharma": "SUNPHARMA DRREDDY CIPLA DIVISLAB LUPIN AUROPHARMA TORNTPHARM ZYDUSLIFE ALKEM",
    "Hospitals & Healthcare": "APOLLOHOSP MAXHEALTH",
    "Auto OEMs": "MARUTI M&M EICHERMOT BAJAJ-AUTO HEROMOTOCO TVSMOTOR ASHOKLEY",
    "Auto Components": "BHARATFORG MOTHERSON BOSCHLTD BALKRISIND MRF APOLLOTYRE",
    "FMCG": "HINDUNILVR ITC NESTLEIND BRITANNIA DABUR TATACONSUM GODREJCP MARICO COLPAL",
    "Steel": "TATASTEEL JSWSTEEL JINDALSTEL SAIL JSL",
    "Non-Ferrous Metals & Mining": "HINDALCO VEDL NMDC NATIONALUM COALINDIA",
    "Oil & Gas": "RELIANCE ONGC BPCL IOC HINDPETRO GAIL",
    "Power": "NTPC POWERGRID TATAPOWER NHPC ADANIPOWER JSWENERGY",
    "Cement": "ULTRACEMCO GRASIM AMBUJACEM SHREECEM JKCEMENT RAMCOCEM",
    "Capital Goods & Engineering": "LT SIEMENS ABB BHEL CUMMINSIND POLYCAB HAVELLS",
    "Defence & Railways PSU": "HAL BEL MAZDOCK COCHINSHIP RVNL IRCON",
    "Telecom": "BHARTIARTL INDUSTOWER TATACOMM",
    "Realty": "DLF GODREJPROP OBEROIRLTY PRESTIGE LODHA",
    "Consumer Durables": "TITAN VOLTAS DIXON CROMPTON PAGEIND HAVELLS",
    "Retail, Hotels & Consumer Services": "TRENT JUBLFOOD INDHOTEL IRCTC NAUKRI",
    "Paints & Chemicals": "ASIANPAINT PIDILITIND SRF UPL PIIND DEEPAKNTR AARTIIND NAVINFLUOR",
    "Ports, Aviation & Logistics": "ADANIPORTS INDIGO",
}
INDUSTRIES = {k: v.split() for k, v in INDUSTRIES.items()}

# BSE index tickers on Yahoo (coverage varies: whatever has no data is listed under "No data" after a run)
BSE_BROAD = {"Sensex": "^BSESN", "BSE 100": "BSE-100.BO", "BSE 200": "BSE-200.BO", "BSE 500": "BSE-500.BO",
             "BSE Midcap": "BSE-MIDCAP.BO", "BSE Smallcap": "BSE-SMLCAP.BO"}
BSE_SECTORS = {"BSE IT": "BSE-IT.BO", "BSE Bankex": "BSE-BANK.BO", "BSE Auto": "BSE-AUTO.BO", "BSE Healthcare": "BSE-HC.BO",
               "BSE FMCG": "BSE-FMCG.BO", "BSE Metal": "BSE-METAL.BO", "BSE Oil & Gas": "BSE-OILGAS.BO", "BSE Power": "BSE-POWER.BO",
               "BSE Realty": "BSE-REALTY.BO", "BSE Teck": "BSE-TECK.BO", "BSE Consumer Durables": "BSE-CD.BO",
               "BSE Capital Goods": "BSE-CG.BO", "BSE PSU": "BSE-PSU.BO"}


def short_name(name: str, n: int = 24) -> str:
    """Compact label for the chart (mutual-fund names are very long)."""
    s = re.sub(r"\s*[-–]\s*(direct( plan)?|regular( plan)?|growth( option)?|growth|idcw)\b.*$", "", name, flags=re.I)
    s = re.sub(r"\s+(direct|growth|plan|option)\b", "", s, flags=re.I).replace(" Fund", "").strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"
