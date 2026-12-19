"""
Order book / market depth (DOM) for the Quant Screener.

REAL depth   : free feeds (Yahoo) do not carry NSE market depth.  If you have a broker bridge / own feed, point the app at a JSON endpoint or upload a
               snapshot (CSV / JSON) - any of the common shapes is accepted (bids/asks arrays, Kite-style depth.buy/sell, rows with bid_qty/ask_qty).
MODELLED     : with no depth feed the ladder is *modelled* from the traded volume-at-price of the recent bars of the SELECTED time-frame (liquidity sits
               where volume traded), tilted by the latest order-flow imbalance.  It is shown with a loud "MODELLED" badge and is NOT exchange data.
Level-1      : best bid / ask + sizes from Yahoo when the symbol exposes them.
Everything works offline from cached bars.
"""
from __future__ import annotations
import io
import json
import math

import numpy as np
import pandas as pd

import footprint as FP

COLS = ["price", "bid_qty", "ask_qty"]


# ------------------------------------------------------------------ parsing of REAL depth
def _num(v):
    try:
        return float(str(v).replace(",", ""))
    except Exception:
        return np.nan


def _side_rows(items):
    out = []
    for it in items or []:
        if isinstance(it, dict):
            p = next((it[k] for k in ("price", "p", "rate", "Price") if k in it), None)
            q = next((it[k] for k in ("quantity", "qty", "size", "q", "volume", "Qty") if k in it), None)
        else:
            p, q = (it[0], it[1]) if len(it) >= 2 else (None, None)
        p, q = _num(p), _num(q)
        if np.isfinite(p) and np.isfinite(q) and q >= 0:
            out.append((p, q))
    return out


def parse_depth(obj) -> pd.DataFrame:
    """JSON text / dict / list / CSV text -> ladder DataFrame[price, bid_qty, ask_qty] (descending price).  Empty frame if nothing usable."""
    if isinstance(obj, (bytes, bytearray)):
        obj = obj.decode("utf-8", "ignore")
    if isinstance(obj, str):
        s = obj.strip()
        if not s:
            return pd.DataFrame(columns=COLS)
        if s[0] in "{[":
            try:
                obj = json.loads(s)
            except Exception:
                return pd.DataFrame(columns=COLS)
        else:
            return _from_csv(s)
    bids = asks = None
    if isinstance(obj, dict):
        d = obj.get("depth", obj)
        if isinstance(d, dict) and "data" in d and isinstance(d["data"], dict):
            d = d["data"]
        for kb, ka in (("bids", "asks"), ("bid", "ask"), ("buy", "sell"), ("Bids", "Asks")):
            if isinstance(d, dict) and kb in d and ka in d:
                bids, asks = _side_rows(d[kb]), _side_rows(d[ka])
                break
        if bids is None and isinstance(obj.get("rows"), list):
            obj = obj["rows"]
    if bids is None and isinstance(obj, list):
        rows = []
        for r in obj:
            if not isinstance(r, dict):
                continue
            p = _num(next((r[k] for k in ("price", "Price", "p") if k in r), np.nan))
            b = _num(next((r[k] for k in ("bid_qty", "bidQty", "bid", "buy_qty", "bidSize") if k in r), 0))
            a = _num(next((r[k] for k in ("ask_qty", "askQty", "ask", "sell_qty", "askSize") if k in r), 0))
            if np.isfinite(p):
                rows.append((p, 0 if np.isnan(b) else b, 0 if np.isnan(a) else a))
        return _tidy(pd.DataFrame(rows, columns=COLS))
    if bids is None:
        return pd.DataFrame(columns=COLS)
    return _tidy(pd.DataFrame([(p, q, 0.0) for p, q in bids] + [(p, 0.0, q) for p, q in asks], columns=COLS))


def _from_csv(text: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception:
        return pd.DataFrame(columns=COLS)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if {"side", "price"} <= set(df.columns):
        qcol = next((c for c in ("qty", "quantity", "size") if c in df.columns), None)
        if not qcol:
            return pd.DataFrame(columns=COLS)
        sd = df["side"].astype(str).str.lower().str[0]
        out = pd.DataFrame({"price": df["price"].astype(float), "bid_qty": np.where(sd.isin(["b"]), df[qcol], 0.0), "ask_qty": np.where(sd.isin(["a", "s"]), df[qcol], 0.0)})
        return _tidy(out)
    m = {"bid": "bid_qty", "bidqty": "bid_qty", "ask": "ask_qty", "askqty": "ask_qty"}
    df = df.rename(columns={c: m.get(c, c) for c in df.columns})
    if {"price", "bid_qty", "ask_qty"} <= set(df.columns):
        return _tidy(df[COLS].astype(float))
    return pd.DataFrame(columns=COLS)


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=COLS)
    df = df.groupby("price", as_index=False).sum(numeric_only=True)
    return df.sort_values("price", ascending=False).reset_index(drop=True)[COLS]


def fetch_json(url: str, timeout: float = 4.0):
    import requests
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "TraderDashboard/3", "Accept": "application/json,text/csv"})
    r.raise_for_status()
    return r.text


def level1(yf_symbol: str) -> dict | None:
    """Best bid/ask + sizes if Yahoo exposes them for the symbol (often missing for NSE) - never raises."""
    try:
        import yfinance as yf
        i = yf.Ticker(yf_symbol).info or {}
        b, a = _num(i.get("bid")), _num(i.get("ask"))
        if np.isfinite(b) and np.isfinite(a) and b > 0 and a > 0:
            return {"bid": b, "ask": a, "bid_size": _num(i.get("bidSize")), "ask_size": _num(i.get("askSize"))}
    except Exception:
        pass
    return None


# ------------------------------------------------------------------ MODELLED depth
def volume_profile(bars: pd.DataFrame, base: float, rs: float, n_rows: int):
    b = bars.dropna(subset=["Open", "High", "Low", "Close"])
    ask, bid = np.zeros((n_rows, 1)), np.zeros((n_rows, 1))
    if len(b) == 0 or float(b["Volume"].sum()) <= 0:
        return ask[:, 0], bid[:, 0]
    f = FP.bvc_buy_fraction(b)
    for h_, l_, v_, f_ in zip(b["High"], b["Low"], b["Volume"].fillna(0), f):
        FP._alloc(float(v_) * f_, float(v_) * (1 - f_), float(l_), float(h_), base, rs, n_rows, ask, bid, 0)
    return ask[:, 0], bid[:, 0]


def estimate(bars: pd.DataFrame, iv: str, last: float | None = None, levels: int = 5, flow_window: int = 20) -> pd.DataFrame:
    """Modelled ladder around `last` (descending price).  `levels` quotes per side (NSE shows 5; many brokers show 20)."""
    b = bars.dropna(subset=["Open", "High", "Low", "Close"]).tail(150)
    if len(b) < 5:
        return pd.DataFrame(columns=COLS)
    last = float(last if last is not None else b["Close"].iloc[-1])
    tick = FP.tick_for(last)
    spread = tick * max(1, round(last * 0.00005 / tick))
    best_bid = math.floor((last - spread / 2) / tick + 1e-9) * tick
    best_ask = round(best_bid + spread, 4)
    levels = int(max(1, levels))
    n_rows = levels * 2 + 6
    base = best_bid - (levels + 2) * tick
    pa, pb = volume_profile(b, base, tick, n_rows)
    prof = pa + pb
    pn = prof / prof.max() if prof.max() > 0 else np.zeros(n_rows)
    vpm = float(b["Volume"].mean()) / max(FP.MINUTES.get(iv, 5), 1)
    unit = max(vpm * 1.5, 1.0)
    tail = b.tail(flow_window)
    f = FP.bvc_buy_fraction(tail)
    vv = tail["Volume"].fillna(0).values.astype(float)
    imb = float(((f * vv).sum() - ((1 - f) * vv).sum()) / max(vv.sum(), 1e-9))
    rows = []
    for j in range(levels):
        pb_price, pa_price = round(best_bid - j * tick, 4), round(best_ask + j * tick, 4)
        ib, ia = int(np.clip(round((pb_price - base) / tick), 0, n_rows - 1)), int(np.clip(round((pa_price - base) / tick), 0, n_rows - 1))
        depth_mult = 1 + 0.12 * j
        bid_q = unit * depth_mult * (1 + 1.5 * pn[ib]) * (1 + 0.6 * imb)
        ask_q = unit * depth_mult * (1 + 1.5 * pn[ia]) * (1 - 0.6 * imb)
        rows.append((pb_price, int(max(bid_q, 1)), 0)); rows.append((pa_price, 0, int(max(ask_q, 1))))
    df = _tidy(pd.DataFrame(rows, columns=COLS))
    df.attrs.update({"modelled": True, "imbalance_input": imb, "last": last, "tick": tick})
    return df


# ------------------------------------------------------------------ analytics + figures
def summary(df: pd.DataFrame, depth_levels: int = 5) -> dict:
    if df is None or df.empty:
        return {}
    bids, asks = df[df["bid_qty"] > 0].sort_values("price", ascending=False), df[df["ask_qty"] > 0].sort_values("price")
    if bids.empty or asks.empty:
        return {}
    bb, ba = float(bids["price"].iloc[0]), float(asks["price"].iloc[0])
    tb, ta = float(bids["bid_qty"].head(depth_levels).sum()), float(asks["ask_qty"].head(depth_levels).sum())
    mid = (bb + ba) / 2
    imb = (tb - ta) / (tb + ta) * 100 if tb + ta > 0 else 0.0
    return {"best_bid": bb, "best_ask": ba, "spread": round(ba - bb, 4), "spread_bps": round((ba - bb) / mid * 1e4, 2), "bid_depth": tb, "ask_depth": ta,
            "imbalance_pct": round(imb, 1), "pressure": "Buyers heavier" if imb > 15 else "Sellers heavier" if imb < -15 else "Balanced",
            "bid_wall": float(bids.loc[bids["bid_qty"].idxmax(), "price"]), "ask_wall": float(asks.loc[asks["ask_qty"].idxmax(), "price"])}


def dom_figure(df: pd.DataFrame, title: str = ""):
    import plotly.graph_objects as go
    d = df.sort_values("price", ascending=True)
    y = [f"{p:,.2f}" for p in d["price"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=y, x=-d["bid_qty"], orientation="h", marker_color="#22c55e", name="Bid qty", text=[f"{int(v):,}" if v > 0 else "" for v in d["bid_qty"]],
                         textposition="inside", hovertemplate="Bid %{text}<extra></extra>"))
    fig.add_trace(go.Bar(y=y, x=d["ask_qty"], orientation="h", marker_color="#ef4444", name="Ask qty", text=[f"{int(v):,}" if v > 0 else "" for v in d["ask_qty"]],
                         textposition="inside", hovertemplate="Ask %{text}<extra></extra>"))
    fig.update_layout(template="plotly_dark", barmode="relative", height=max(330, 26 * len(d) + 80), margin=dict(l=5, r=5, t=34, b=5), title=dict(text=title, font=dict(size=13)),
                      legend=dict(orientation="h", y=1.08), xaxis=dict(showticklabels=False, zeroline=True), yaxis=dict(type="category", title="Price"))
    return fig


def depth_figure(df: pd.DataFrame):
    import plotly.graph_objects as go
    bids = df[df["bid_qty"] > 0].sort_values("price", ascending=False)
    asks = df[df["ask_qty"] > 0].sort_values("price", ascending=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bids["price"], y=bids["bid_qty"].cumsum(), mode="lines", line=dict(color="#22c55e", shape="hv", width=2), fill="tozeroy", fillcolor="rgba(34,197,94,.25)", name="Cumulative bids"))
    fig.add_trace(go.Scatter(x=asks["price"], y=asks["ask_qty"].cumsum(), mode="lines", line=dict(color="#ef4444", shape="hv", width=2), fill="tozeroy", fillcolor="rgba(239,68,68,.25)", name="Cumulative asks"))
    fig.update_layout(template="plotly_dark", height=330, margin=dict(l=5, r=5, t=10, b=5), legend=dict(orientation="h", y=1.1), xaxis_title="Price", yaxis_title="Cumulative quantity")
    return fig
