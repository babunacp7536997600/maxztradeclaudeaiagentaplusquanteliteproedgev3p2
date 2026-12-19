"""
Candle FOOTPRINT: volume traded at the BID (sellers hitting) and at the ASK (buyers lifting) for every price row of every candle,
plus delta, point-of-control, value area, diagonal imbalances and cumulative delta - for every time-frame.

Honest note: Yahoo / free feeds carry OHLCV bars, not tick-by-tick bid/ask prints.  The footprint is therefore RECONSTRUCTED:
  1. each candle is rebuilt from the finest bars available inside it (1m for 5m-15m candles, 5m for 30m-1h, 15m for 4h-1D, 1h for 1W, 1D for 1M);
  2. every sub-bar's volume is split into buy / sell with Bulk Volume Classification (Easley, Lopez de Prado, O'Hara):  buy share = Phi(dClose / sigma);
  3. buys are placed toward the upper rows of the sub-bar and sells toward the lower rows;
  4. where no finer bars exist (e.g. old candles, indices have no volume) the candle itself is modelled the same way and is flagged 'model'.
With a real tick / depth feed the same renderer would show exact numbers.  Works from the on-disk cache, so it also works offline.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TICK = 0.05
NICE = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2500, 5000]
# time-frame -> (finest bars used inside each candle, yfinance period to request for them)
SUB = {"1m": None, "5m": ("1m", "5d"), "10m": ("1m", "5d"), "15m": ("1m", "5d"), "30m": ("5m", "60d"), "1h": ("5m", "60d"),
       "4h": ("15m", "60d"), "1d": ("15m", "60d"), "1wk": ("1h", "1y"), "1mo": ("1d", "5y")}
MINUTES = {"1m": 1, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 375, "1wk": 1875, "1mo": 8000}
_erf = np.frompyfunc(math.erf, 1, 1)


def tick_for(price: float) -> float:
    return 0.05 if price >= 1 else 0.01


def auto_row_size(lo: float, hi: float, target_rows: int = 26, tick: float = TICK) -> float:
    rough = max(hi - lo, tick) / max(target_rows, 4)
    for n in NICE:
        if n >= rough and n >= tick - 1e-12:
            return float(n)
    return float(NICE[-1])


def bvc_buy_fraction(b: pd.DataFrame) -> np.ndarray:
    """Share of each bar's volume classified as buyer-initiated (0.03..0.97).  70 % Bulk-Volume-Classification, 30 % close-location in the bar."""
    c = b["Close"].astype(float)
    dc = c.diff().fillna(c - b["Open"].astype(float))
    sigma = dc.rolling(50, min_periods=8).std()
    sigma = sigma.fillna(dc.std() if np.isfinite(dc.std()) and dc.std() > 0 else np.nan)
    fallback = float((b["High"] - b["Low"]).mean() / 2) or TICK
    sigma = sigma.replace(0, np.nan).fillna(fallback)
    z = (dc / sigma).values.astype(float)
    phi = 0.5 * (1.0 + _erf(z / math.sqrt(2)).astype(float))
    rng = (b["High"] - b["Low"]).replace(0, np.nan)
    loc = ((c - b["Low"]) / rng).fillna(0.5).values.astype(float)
    return np.clip(0.7 * phi + 0.3 * loc, 0.03, 0.97)


def _alloc(vol_buy: float, vol_sell: float, lo: float, hi: float, base: float, rs: float, n_rows: int, ask: np.ndarray, bid: np.ndarray, col: int):
    r0 = int(np.clip(math.floor((lo - base) / rs + 1e-9), 0, n_rows - 1))
    r1 = int(np.clip(math.floor((hi - base) / rs - 1e-9), r0, n_rows - 1)) if hi > lo else r0
    k = r1 - r0 + 1
    wb = np.arange(1, k + 1, dtype=float); wb /= wb.sum()          # buys concentrate toward the high of the bar
    ws = wb[::-1]                                                  # sells toward the low
    ask[r0:r1 + 1, col] += vol_buy * wb
    bid[r0:r1 + 1, col] += vol_sell * ws


@dataclass
class Footprint:
    rows: np.ndarray                      # price of each row (centre), ascending
    row_size: float
    ask: np.ndarray                       # [rows, candles] volume bought at the ask
    bid: np.ndarray                       # [rows, candles] volume sold at the bid
    bars: pd.DataFrame                    # parent OHLCV of the displayed candles
    delta: np.ndarray
    vol: np.ndarray
    cvd: np.ndarray
    poc: np.ndarray                       # price of the point of control per candle
    vah: np.ndarray
    val: np.ndarray
    imb_buy: np.ndarray                   # [rows, candles] bool - buy imbalance (ask >= ratio x bid one row below)
    imb_sell: np.ndarray
    src: list = field(default_factory=list)   # 'sub-bars' | 'model'
    imb_ratio: float = 3.0
    quality: dict = field(default_factory=dict)


def build(parent: pd.DataFrame, sub: pd.DataFrame | None = None, iv: str = "5m", n_candles: int = 30, row_size: float | None = None,
          imb_ratio: float = 3.0, value_area: float = 0.70) -> Footprint | None:
    """parent = OHLCV candles of the chosen time-frame; sub = finer OHLCV bars (may be None / partial)."""
    p = parent.dropna(subset=["Open", "High", "Low", "Close"]).tail(int(n_candles)).copy()
    if len(p) < 2 or float(p["Volume"].fillna(0).sum()) <= 0:
        return None
    lo, hi = float(p["Low"].min()), float(p["High"].max())
    tick = tick_for(float(p["Close"].iloc[-1]))
    rs = float(row_size) if row_size else auto_row_size(lo, hi, tick=tick)
    base = math.floor(lo / rs) * rs
    n_rows = int(math.ceil((hi - base) / rs - 1e-9)) + 1
    N = len(p)
    ask, bid = np.zeros((n_rows, N)), np.zeros((n_rows, N))
    src = []
    idx = p.index
    step = (idx[1:] - idx[:-1]).median() if N > 1 else pd.Timedelta(minutes=MINUTES.get(iv, 5))
    ends = list(idx[1:]) + [idx[-1] + step]
    has_sub = sub is not None and len(sub) > 0 and float(sub["Volume"].fillna(0).sum()) > 0
    if has_sub:
        sub = sub.dropna(subset=["Open", "High", "Low", "Close"]).copy()
        sub["_f"] = bvc_buy_fraction(sub)
        sidx = sub.index
        siv = (SUB.get(iv) or (None,))[0]
        sub_min = float(MINUTES.get(siv, 0)) or (float((sidx[1:] - sidx[:-1]).median().total_seconds() / 60) if len(sidx) > 1 else 1.0)   # trading minutes per sub-bar
    pf = bvc_buy_fraction(p)
    for i in range(N):
        t0, t1 = idx[i], ends[i]
        V = float(p["Volume"].iloc[i] or 0)
        used = False
        if has_sub and V > 0:
            a, b_ = sidx.searchsorted(t0, side="left"), sidx.searchsorted(t1, side="left")
            seg = sub.iloc[a:b_]
            expected = max(MINUTES.get(iv, (t1 - t0).total_seconds() / 60.0) / max(sub_min, 1e-9), 1.0)     # sub-bars a FULL candle should contain (not the overnight gap)
            if len(seg) and float(seg["Volume"].sum()) > 0 and (len(seg) >= 0.5 * expected or i == N - 1):
                scale = V / float(seg["Volume"].sum())
                for o_, h_, l_, c_, v_, f_ in zip(seg["Open"], seg["High"], seg["Low"], seg["Close"], seg["Volume"], seg["_f"]):
                    v_ = float(v_) * scale
                    _alloc(v_ * f_, v_ * (1 - f_), float(l_), float(h_), base, rs, n_rows, ask, bid, i)
                used = True
        if not used and V > 0:
            _alloc(V * pf[i], V * (1 - pf[i]), float(p["Low"].iloc[i]), float(p["High"].iloc[i]), base, rs, n_rows, ask, bid, i)
        src.append("sub-bars" if used else "model")
    rows = base + (np.arange(n_rows) + 0.5) * rs
    tot = ask + bid
    delta = ask.sum(0) - bid.sum(0)
    poc_i = tot.argmax(0)
    vah, val = np.zeros(N), np.zeros(N)
    for j in range(N):
        col = tot[:, j]
        if col.sum() <= 0:
            vah[j] = val[j] = rows[poc_i[j]]
            continue
        lo_i = hi_i = int(poc_i[j]); acc = col[lo_i]; target = value_area * col.sum()
        while acc < target and (lo_i > 0 or hi_i < n_rows - 1):
            up = col[hi_i + 1] if hi_i < n_rows - 1 else -1
            dn = col[lo_i - 1] if lo_i > 0 else -1
            if up >= dn:
                hi_i += 1; acc += col[hi_i]
            else:
                lo_i -= 1; acc += col[lo_i]
        vah[j], val[j] = rows[hi_i], rows[lo_i]
    # diagonal imbalances (standard footprint reading): ask at row r vs bid one row BELOW; bid at row r vs ask one row ABOVE
    minv = 0.02 * float(tot.max())
    imb_buy = np.zeros_like(ask, bool); imb_sell = np.zeros_like(ask, bool)
    imb_buy[1:] = (ask[1:] >= imb_ratio * np.maximum(bid[:-1], 1e-9)) & (ask[1:] >= minv)
    imb_sell[:-1] = (bid[:-1] >= imb_ratio * np.maximum(ask[1:], 1e-9)) & (bid[:-1] >= minv)
    q = {"sub-bars": src.count("sub-bars"), "model": src.count("model"), "sub_interval": (SUB.get(iv) or (None,))[0]}
    return Footprint(rows=rows, row_size=rs, ask=ask, bid=bid, bars=p, delta=delta, vol=tot.sum(0), cvd=np.cumsum(delta), poc=rows[poc_i], vah=vah, val=val,
                     imb_buy=imb_buy, imb_sell=imb_sell, src=src, imb_ratio=imb_ratio, quality=q)


def _fmt(v: float) -> str:
    v = float(v)
    if v >= 1e7: return f"{v / 1e7:.1f}Cr"
    if v >= 1e5: return f"{v / 1e5:.1f}L"
    if v >= 1e3: return f"{v / 1e3:.1f}k"
    return f"{v:.0f}"


def summary_table(fp: Footprint) -> pd.DataFrame:
    return pd.DataFrame({"Candle": [str(t) for t in fp.bars.index], "Open": fp.bars["Open"].values, "High": fp.bars["High"].values, "Low": fp.bars["Low"].values,
                         "Close": fp.bars["Close"].values, "Volume": fp.vol.round(0), "Delta": fp.delta.round(0), "CVD": fp.cvd.round(0), "POC": fp.poc.round(2),
                         "VAH": fp.vah.round(2), "VAL": fp.val.round(2), "Buy imbalances": fp.imb_buy.sum(0), "Sell imbalances": fp.imb_sell.sum(0), "Built from": fp.src})


def figure(fp: Footprint, title: str = "", show_numbers: bool = True, color_by: str = "delta", label_fmt: str = "%d %b %H:%M"):
    """Plotly footprint: heat-coloured cells with 'bid x ask' numbers, POC / value-area, candle OHLC, delta bars and cumulative delta."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    N, R = fp.ask.shape[1], fp.ask.shape[0]
    x = np.arange(N)
    tot = fp.ask + fp.bid
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(tot > 0, (fp.ask - fp.bid) / tot, np.nan) if color_by == "delta" else np.where(tot > 0, tot / np.nanmax(tot), np.nan)
    z = np.where(tot > 0, z, np.nan)
    if color_by == "delta":
        cs, zmin, zmax = [[0, "#b91c1c"], [0.5, "#1f2937"], [1, "#15803d"]], -1, 1
    else:
        cs, zmin, zmax = [[0, "#0f172a"], [1, "#f59e0b"]], 0, 1
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.72, 0.14, 0.14], vertical_spacing=0.02)
    fig.add_trace(go.Heatmap(z=z, x=x, y=fp.rows, colorscale=cs, zmin=zmin, zmax=zmax, showscale=False, xgap=1, ygap=1, hoverinfo="skip"), row=1, col=1)
    if show_numbers:
        size = 10 if N <= 22 else 9 if N <= 34 else 8
        groups = {"n": ([], [], [], "#e5e7eb"), "b": ([], [], [], "#4ade80"), "s": ([], [], [], "#fb7185")}
        rr, cc = np.where(tot > 0)
        for r, c in zip(rr, cc):
            key = "b" if fp.imb_buy[r, c] and not fp.imb_sell[r, c] else "s" if fp.imb_sell[r, c] and not fp.imb_buy[r, c] else "n"
            g = groups[key]
            g[0].append(c); g[1].append(fp.rows[r]); g[2].append(f"{_fmt(fp.bid[r, c])}×{_fmt(fp.ask[r, c])}")
        for key, nm in (("n", "Bid × Ask"), ("b", "Buy imbalance"), ("s", "Sell imbalance")):
            xs, ys, tx, col = groups[key]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="text", text=tx, textfont=dict(size=size, color=col), name=nm, hoverinfo="skip", showlegend=key != "n"), row=1, col=1)
    # candle wick + body on the left edge of every column
    b = fp.bars
    up = (b["Close"] >= b["Open"]).values
    for flag, col in ((True, "#22c55e"), (False, "#ef4444")):
        wx, wy, bx, by = [], [], [], []
        for i in np.where(up == flag)[0]:
            xi = i - 0.44
            wx += [xi, xi, None]; wy += [float(b["Low"].iloc[i]), float(b["High"].iloc[i]), None]
            bx += [xi, xi, None]; by += [float(b["Open"].iloc[i]), float(b["Close"].iloc[i]), None]
        fig.add_trace(go.Scatter(x=wx, y=wy, mode="lines", line=dict(color=col, width=1.2), hoverinfo="skip", showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", line=dict(color=col, width=6), hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=fp.poc, mode="markers", marker=dict(symbol="diamond", size=8, color="#facc15", line=dict(color="#111", width=1)), name="POC",
                             hovertemplate="POC %{y:.2f}<extra></extra>"), row=1, col=1)
    for nm, arr in (("VAH (70% value area high)", fp.vah), ("VAL (70% value area low)", fp.val)):
        fig.add_trace(go.Scatter(x=x, y=arr, mode="markers", marker=dict(symbol="line-ew", size=14, color="#facc15", line=dict(color="#facc15", width=2)), name=nm,
                                 hovertemplate=nm.split(" ")[0] + " %{y:.2f}<extra></extra>", showlegend=nm.startswith("VAH")), row=1, col=1)
    fig.add_hline(y=float(b["Close"].iloc[-1]), line=dict(color="#38bdf8", width=1, dash="dot"), row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=fp.delta, marker_color=np.where(fp.delta >= 0, "#22c55e", "#ef4444"), name="Delta", text=[_fmt(abs(v)) for v in fp.delta], textposition="outside",
                         textfont=dict(size=8), hovertemplate="Delta %{y:,.0f}<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=fp.cvd, mode="lines+markers", line=dict(color="#a78bfa", width=2), marker=dict(size=4), name="Cumulative delta", hovertemplate="CVD %{y:,.0f}<extra></extra>"), row=3, col=1)
    step = max(1, N // 12)
    labels = [t.strftime(label_fmt) if hasattr(t, "strftime") else str(t) for t in b.index]
    fig.update_xaxes(tickmode="array", tickvals=list(x[::step]), ticktext=labels[::step], range=[-0.6, N - 0.4], showgrid=False)
    fig.update_yaxes(showgrid=False, row=1, col=1)
    fig.update_layout(template="plotly_dark", height=760, margin=dict(l=5, r=5, t=34, b=5), title=dict(text=title, font=dict(size=13)), legend=dict(orientation="h", y=1.04),
                      bargap=0.25, xaxis3=dict(title=None))
    return fig


def demo_bars(iv: str = "5m", n: int = 140, seed: int = 7, start_price: float = 1500.0) -> pd.DataFrame:
    """SYNTHETIC bars so the screen can be tried with no data at all (clearly labelled DEMO in the UI)."""
    rng = np.random.default_rng(seed)
    mins = max(MINUTES.get(iv, 5), 1)
    if iv in ("1d", "1wk", "1mo"):
        idx = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=n, tz="Asia/Kolkata")
    else:
        days = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=max(n // max(375 // mins, 1) + 2, 3), tz="Asia/Kolkata")
        st = []
        for d in days:
            st += list(pd.date_range(d + pd.Timedelta(hours=9, minutes=15), d + pd.Timedelta(hours=15, minutes=29), freq=f"{mins}min"))
        idx = pd.DatetimeIndex(st)[-n:]
    c = start_price * np.exp(np.cumsum(rng.normal(0, 0.0012 * math.sqrt(max(mins, 1) ** 0.5), len(idx))))
    o = np.r_[c[0], c[:-1]]
    hh = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.0006, len(idx))))
    ll = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.0006, len(idx))))
    v = rng.integers(5_000, 60_000, len(idx)) * max(mins, 1) ** 0.5
    return pd.DataFrame({"Open": o, "High": hh, "Low": ll, "Close": c, "Volume": v.astype(float)}, index=idx)


def _runs(mask: np.ndarray, k: int = 3):
    """Start/end row of runs of >= k consecutive True values."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if j - i + 1 >= k:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def reads(fp: Footprint) -> list[str]:
    """Plain-language reading of the latest candles (rule-based, from the reconstructed footprint)."""
    out = []
    b, N = fp.bars, len(fp.bars)
    o, c = float(b["Open"].iloc[-1]), float(b["Close"].iloc[-1])
    d_last = float(fp.delta[-1])
    if d_last > 0 and c < o:
        out.append("Absorption: the last candle had BUYING delta but closed DOWN - sellers absorbed the buyers (bearish sign if it happens at a high).")
    elif d_last < 0 and c > o:
        out.append("Absorption: the last candle had SELLING delta but closed UP - buyers absorbed the sellers (bullish sign if it happens at a low).")
    elif abs(d_last) > 0.25 * float(fp.vol[-1]):
        out.append(f"Strong {'buying' if d_last > 0 else 'selling'} in the last candle: delta is {abs(d_last) / max(float(fp.vol[-1]), 1) * 100:.0f}% of its volume and price agrees.")
    for k in range(max(0, N - 3), N):
        for a_, z_ in _runs(fp.imb_buy[:, k]):
            out.append(f"Stacked BUY imbalances in candle {k - N + 1 if k < N - 1 else 'last'} between {fp.rows[a_]:.2f}-{fp.rows[z_]:.2f}: aggressive buyers - that zone tends to act as support.")
        for a_, z_ in _runs(fp.imb_sell[:, k]):
            out.append(f"Stacked SELL imbalances in candle {k - N + 1 if k < N - 1 else 'last'} between {fp.rows[a_]:.2f}-{fp.rows[z_]:.2f}: aggressive sellers - that zone tends to act as resistance.")
    if c > fp.vah[-1]:
        out.append(f"Price {c:.2f} is ABOVE the last candle's value area (VAH {fp.vah[-1]:.2f}): acceptance higher - bullish unless it falls back inside.")
    elif c < fp.val[-1]:
        out.append(f"Price {c:.2f} is BELOW the last candle's value area (VAL {fp.val[-1]:.2f}): acceptance lower - bearish unless it climbs back inside.")
    if N >= 8:
        px = float(b["Close"].iloc[-1] - b["Close"].iloc[-8]); cv = float(fp.cvd[-1] - fp.cvd[-8])
        if px > 0 and cv < 0:
            out.append("Divergence: price rose over the last 8 candles but cumulative delta FELL - the rally is not backed by aggressive buying.")
        elif px < 0 and cv > 0:
            out.append("Divergence: price fell over the last 8 candles but cumulative delta ROSE - selling is not backed by aggressive sellers.")
    return out[:6] or ["No standout footprint signal in the latest candles."]
