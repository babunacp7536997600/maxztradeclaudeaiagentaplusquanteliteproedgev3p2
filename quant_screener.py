"""Quant Screener (merged into Trader Dashboard Pro): live charts with signal box, Smart Money Flow, order blocks, footprint profile,
big-player zones, breakouts, support/resistance; intraday engines; horizon stock finder; pattern scanner; sector / index relative strength;
ATR trade plan and Signal Lab. Page entry point: render()."""
import os, pickle, re, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, streamlit as st, yfinance as yf
import plotly.graph_objects as go
import footprint as FPT
import orderbook as OB
import tv_chart as tvc
from plotly.subplots import make_subplots

IST = ZoneInfo("Asia/Kolkata")
CD = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "qs"); os.makedirs(CD, exist_ok=True)
try: _V = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
except Exception: _V = (0, 0)
STRETCH = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}

N50 = ("ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE BAJAJFINSV BEL BHARTIARTL CIPLA COALINDIA "
       "DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK HDFCLIFE HEROMOTOCO HINDALCO HINDUNILVR ICICIBANK INDUSINDBK INFY "
       "ITC JIOFIN JSWSTEEL KOTAKBANK LT M&M MARUTI NESTLEIND NTPC ONGC POWERGRID RELIANCE SBILIFE SBIN SHRIRAMFIN SUNPHARMA "
       "TATACONSUM TATAMOTORS TATASTEEL TCS TECHM TITAN TRENT ULTRACEMCO WIPRO").split()
IDX = {"NIFTY 50": "^NSEI", "BANK NIFTY": "^NSEBANK", "NIFTY IT": "^CNXIT", "INDIA VIX": "^INDIAVIX"}
PER = {"1m": "5d", "5m": "5d", "15m": "1mo", "1h": "3mo", "1d": "1y"}
yfs = lambda s: s if s.startswith("^") else s + ".NS"

# ---------- data (live -> disk cache -> offline fallback) ----------
TFS = ["1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d", "1wk", "1mo"]
INTRA = TFS[:7]
MINS = {"1m": 1, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60, "4h": 240}
PER.update({"10m": "1mo", "30m": "1mo", "1h": "6mo", "4h": "6mo", "1d": "2y", "1wk": "5y", "1mo": "10y"})
NXT = ("ABB ADANIGREEN ADANIPOWER AMBER AMBUJACEM AUROPHARMA BANKBARODA BHEL BOSCHLTD CANBK CHOLAFIN COLPAL DABUR DLF DIVISLAB "
       "GAIL GODREJCP HAVELLS HAL ICICIGI IDFCFIRSTB INDHOTEL INDIGO IOC IRCTC IRFC JINDALSTEL JSWENERGY LICI LODHA LUPIN "
       "MARICO MAXHEALTH MUTHOOTFIN NAUKRI PFC PIDILITIND PNB POLYCAB RECLTD SIEMENS SRF TORNTPHARM TVSMOTOR UNITDSPR "
       "VEDL VBL ZYDUSLIFE PERSISTENT DIXON TATAPOWER").split()

@st.cache_data(ttl=3600, show_spinner=False)
def find(q):
    try:
        return [(r.get("shortname") or r.get("longname") or r["symbol"], r["symbol"])
                for r in yf.Search(q, max_results=10).quotes if r["symbol"].endswith((".NS", ".BO"))]
    except Exception:
        return []

def _fetch_raw(sym, iv, per=None):
    per = per or PER[iv]
    f = CD + "/%s_%s_%s.pkl" % (sym.replace("^", "_").replace("&", "_"), iv, per)
    try:
        d = yf.Ticker(sym).history(period=per, interval=iv, auto_adjust=False)
        if d.empty: raise ValueError("empty")
        d = d[["Open", "High", "Low", "Close", "Volume"]]
        d.index = d.index.tz_convert(IST) if d.index.tz else d.index.tz_localize(IST)
        pickle.dump((d, time.time()), open(f, "wb"))
        return d, "LIVE", time.time()
    except Exception:
        if os.path.exists(f):
            d, t = pickle.load(open(f, "rb")); return d, "OFFLINE (cached)", t
        return pd.DataFrame(), "NO DATA", 0
DERIVED = {"10m": ("5m", "10min", "5min"), "4h": ("1h", "4h", "9h15min")}   # NSE sessions start 09:15

def tidy(d):
    """Yahoo often returns a last row full of NaN (pre-open / forming candle). It broke index tiles and could corrupt signals: drop it."""
    if d is None or len(d) == 0: return d
    d = d.dropna(subset=["Open", "High", "Low", "Close"]).copy(); d["Volume"] = d["Volume"].fillna(0)
    return d

def resample(d, rule, off):
    return d.resample(rule, offset=off).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Close"])

def fetch(sym, iv, per=None):
    if iv in DERIVED:
        base, rule, off = DERIVED[iv]; d, src, ts = _fetch_raw(sym, base, per or PER[iv])
        return (tidy(resample(tidy(d), rule, off)) if len(d) else d), src, ts
    d, src, ts = _fetch_raw(sym, iv, per); return tidy(d), src, ts
load = st.cache_data(ttl=45, show_spinner=False)(fetch)

def mkt():
    n = datetime.now(IST)
    return n.weekday() < 5 and (9, 15) <= (n.hour, n.minute) <= (15, 30), n

def ind(d, iv="5m", ema=9):
    d = d.copy(); d["day"] = d.index.date
    tp = (d.High + d.Low + d.Close) / 3; rng = (d.High - d.Low).replace(0, np.nan)
    d["delta"] = d.Volume * ((d.Close - d.Open) / rng).fillna(0)   # approx. delta (candle data, no ticks)
    g = (lambda s: s.groupby(d.day).cumsum()) if iv in INTRA else (lambda s: s.rolling(20, min_periods=1).sum())
    d["vwap"] = g(tp * d.Volume) / g(d.Volume).replace(0, np.nan)
    d["cdelta"] = g(d.delta)
    d["ema9"] = d.Close.ewm(span=ema).mean(); d["vavg"] = d.Volume.rolling(20).mean()
    pc = d.Close.shift()
    d["atr"] = pd.concat([d.High - d.Low, (d.High - pc).abs(), (d.Low - pc).abs()], axis=1).max(axis=1).rolling(14).mean()
    d["smf"] = np.where((d.Close > d.vwap) & (d.ema9 > d.vwap) & (d.cdelta > 0), 1,
               np.where((d.Close < d.vwap) & (d.ema9 < d.vwap) & (d.cdelta < 0), -1, 0))
    return d

def levels(d, iv="5m", orb=15):
    if iv in INTRA:   # session based: opening range = first 15 min, PDH/PDL = previous session
        days = sorted(set(d.day)); t = d[d.day == days[-1]]
        p = d[d.day == days[-2]] if len(days) > 1 else d.iloc[:0]
        n = max(1, orb // MINS[iv]); o = t.iloc[:n]; ok = len(o) == n
        return dict(t=t, pdh=p.High.max(), pdl=p.Low.min(), dh=t.High.max(), dl=t.Low.min(),
                    orh=o.High.max() if ok else np.nan, orl=o.Low.min() if ok else np.nan)
    t = d.iloc[-20:]; pr = d.iloc[-21:-1]   # 1d / 1wk: previous candle + 20-bar range
    return dict(t=t, pdh=d.High.iloc[-2], pdl=d.Low.iloc[-2], dh=t.High.max(), dl=t.Low.min(), orh=pr.High.max(), orl=pr.Low.min())

def signals(d, L, volx=1.5, rp=.7):
    r, t = d.iloc[-1], L["t"]
    bull = {"Breakout": r.Close > L["orh"], "Volume": r.Volume > volx * r.vavg, "PDH": r.Close > L["pdh"],
            "Range": (r.Close - L["dl"]) / max(L["dh"] - L["dl"], 1e-9) >= rp,
            "Brk Confirm": len(t) > 1 and bool((t.Close.iloc[-2:] > L["orh"]).all())}
    bear = {"Breakout": r.Close < L["orl"], "VWAP": r.Close < r.vwap,
            "DL": len(t) > 1 and r.Close <= t.Low.iloc[:-1].min(), "PDL": r.Close < L["pdl"],
            "Brk Confirm": len(t) > 1 and bool((t.Close.iloc[-2:] < L["orl"]).all())}
    return {k: bool(v) for k, v in bull.items()}, {k: bool(v) for k, v in bear.items()}

def pivots(d, k=5):
    hi, lo, H, Lw = d.High.values, d.Low.values, [], []
    for i in range(k, len(d) - k):
        if hi[i] == hi[i - k:i + k + 1].max(): H.append((i, hi[i]))
        if lo[i] == lo[i - k:i + k + 1].min(): Lw.append((i, lo[i]))
    return H, Lw

def sr(d, k=5, mx=6):
    H, Lw = pivots(d, int(k)); lv = []
    for _, p in reversed(sorted(H + Lw)[-12:]):
        if all(abs(p / q - 1) > .003 for q in lv): lv.append(p)
    return lv[:int(mx)]

def order_blocks(d, am=2.0, mx=4):
    o, c, h, l, a = (d[x].values for x in ["Open", "Close", "High", "Low", "atr"]); out = []
    for i in range(len(d) - 4):
        if np.isnan(a[i]): continue
        for side, cond, imp in ((1, c[i] < o[i], c[i + 3] - c[i]), (-1, c[i] > o[i], c[i] - c[i + 3])):
            if cond and imp > am * a[i]:
                end = len(d) - 1
                for j in range(i + 4, len(d)):
                    if (side == 1 and c[j] < l[i]) or (side == -1 and c[j] > h[i]): end = j; break
                out.append((side, i, end, l[i], h[i]))
    return out[-int(mx):]

def vol_div(d, k=3):
    H, Lw = pivots(d, int(k)); v = d.Volume.values; r = []
    if len(H) > 1 and H[-1][1] > H[-2][1] and v[H[-1][0]] < v[H[-2][0]]: r.append(("Bearish vol-div", H[-2], H[-1]))
    if len(Lw) > 1 and Lw[-1][1] < Lw[-2][1] and v[Lw[-1][0]] < v[Lw[-2][0]]: r.append(("Bullish vol-div", Lw[-2], Lw[-1]))
    return r

# ---------- chart ----------
def box(dct, title):
    c = lambda v: "<span style='color:#22c55e'>YES</span>" if v else "<span style='color:#94a3b8'>NO</span>"
    return "<b>%s %d/5</b><br>" % (title, sum(dct.values())) + "<br>".join("%s: %s" % (k, c(v)) for k, v in dct.items())

def breakouts(d, n=20, vm=1.2):
    hh = d.High.rolling(n).max().shift(1); ll = d.Low.rolling(n).min().shift(1)
    vk = (d.Volume > vm * d.vavg) | (d.Volume.sum() == 0); up = (d.Close > hh) & vk; dn = (d.Close < ll) & vk
    return up & ~up.shift(1, fill_value=False), dn & ~dn.shift(1, fill_value=False)

def vprofile(d, nb=30):
    nb = int(nb)   # volume-at-price split into buy/sell by close location (approximate footprint)
    lo, hi = d.Low.min(), d.High.max(); e = np.linspace(lo, hi, nb + 1); buy = np.zeros(nb); sell = np.zeros(nb)
    for h_, l_, c_, v in zip(d.High.values, d.Low.values, d.Close.values, d.Volume.values):
        i0 = min(int((l_ - lo) / (hi - lo + 1e-9) * nb), nb - 1); i1 = min(int((h_ - lo) / (hi - lo + 1e-9) * nb), nb - 1)
        w = v / (i1 - i0 + 1); f = (c_ - l_) / (h_ - l_) if h_ > l_ else .5
        buy[i0:i1 + 1] += w * f; sell[i0:i1 + 1] += w * (1 - f)
    return e, buy, sell

def chart(d, iv, o):
    intra = iv in INTRA; x = d.index; last = d.Close.iloc[-1]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[.62, .19, .19], vertical_spacing=.015)
    fig.add_candlestick(x=x, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="Price",
                        increasing_line_color="#22c55e", decreasing_line_color="#ef4444", row=1, col=1)
    if o["vwap"]: fig.add_scatter(x=x, y=d.vwap, line=dict(color="#38bdf8", width=1.5), name="VWAP", row=1, col=1)
    if o["smf"]:
        for s_, col in ((1, "34,197,94"), (-1, "244,63,94")):
            fig.add_scatter(x=x, y=d.vwap.where(d.smf == s_), line_width=0, showlegend=False, hoverinfo="skip", row=1, col=1)
            fig.add_scatter(x=x, y=d.ema9.where(d.smf == s_), line=dict(color="rgb(%s)" % col, width=1), fill="tonexty",
                            fillcolor="rgba(%s,.30)" % col, name="Smart Money Flow", showlegend=s_ == 1, row=1, col=1)
    if (o["zones"] or o["vp"]) and d.Volume.sum() > 0:
        e, buy, sell = vprofile(d); tot = buy + sell + 1e-9
        for i in range(len(tot)):
            if o["zones"] and tot[i] > 1.5 * tot.mean() and max(buy[i], sell[i]) / tot[i] >= .58:
                fig.add_hrect(y0=e[i], y1=e[i + 1], line_width=0, row=1, col=1,
                              fillcolor="rgba(34,197,94,.14)" if buy[i] > sell[i] else "rgba(239,68,68,.14)")
            if o["vp"]:
                fig.add_shape(type="rect", xref="paper", yref="y", x0=.995 - .14 * tot[i] / tot.max(), x1=.995, y0=e[i], y1=e[i + 1],
                              line_width=0, fillcolor="rgba(34,197,94,.45)" if buy[i] >= sell[i] else "rgba(239,68,68,.45)")
        if o["vp"]:
            k = int(tot.argmax()); fig.add_hline(y=(e[k] + e[k + 1]) / 2, line=dict(color="#facc15", width=1, dash="dash"),
                                                  annotation_text="POC", annotation_position="top right", row=1, col=1)
        if o["zones"]:
            for nm, col in (("Big players BUY zone", "#22c55e"), ("Big players SELL zone", "#ef4444")):
                fig.add_scatter(x=[None], y=[None], mode="markers", marker=dict(color=col, symbol="square", size=10), name=nm, row=1, col=1)
    if o["ob"]:
        for side, i, e_, lo, hi in order_blocks(d):
            fig.add_shape(type="rect", x0=x[i], x1=x[e_], y0=lo, y1=hi, line_width=0, row=1, col=1,
                          fillcolor="rgba(34,197,94,.30)" if side == 1 else "rgba(239,68,68,.30)")
    if o["sr"]:
        for p in sr(d):
            sup = p < last
            fig.add_hline(y=p, line=dict(color="#22c55e" if sup else "#ef4444", width=1, dash="dot"), row=1, col=1,
                          annotation_text=("Support %.2f" if sup else "Resistance %.2f") % p, annotation_position="bottom left")
    if o["vd"]:
        for name, a_, b_ in vol_div(d):
            fig.add_scatter(x=[x[a_[0]], x[b_[0]]], y=[a_[1], b_[1]], mode="lines+markers", name=name,
                            line=dict(color="#facc15", dash="dot"), row=1, col=1)
    if o["bo"]:
        u_, dn_ = breakouts(d)
        fig.add_scatter(x=x[u_.values], y=d.Low[u_] * .998, mode="markers+text", text="BO", textposition="bottom center",
                        marker=dict(symbol="triangle-up", size=11, color="#22c55e"), name="Breakout", row=1, col=1)
        fig.add_scatter(x=x[dn_.values], y=d.High[dn_] * 1.002, mode="markers+text", text="BD", textposition="top center",
                        marker=dict(symbol="triangle-down", size=11, color="#ef4444"), name="Breakdown", row=1, col=1)
    L = levels(d, iv)
    for k, lab, col, flag in (("pdh", "PDH" if intra else "Prev H", "#f59e0b", o["pd"]), ("pdl", "PDL" if intra else "Prev L", "#f59e0b", o["pd"]),
                              ("orh", "ORB H" if intra else "20-bar H", "#22d3ee", o["orb"]), ("orl", "ORB L" if intra else "20-bar L", "#22d3ee", o["orb"]),
                              ("dh", "Day high", "#ef4444", o["pd"] and intra), ("dl", "Day low", "#22c55e", o["pd"] and intra)):
        if flag and not np.isnan(L[k]):
            fig.add_hline(y=L[k], line=dict(color=col, width=1, dash="dot"), annotation_text=lab, annotation_position="top left", row=1, col=1)
    if o["box"]:
        b, s_ = signals(d, L)
        for xx, dct, t in ((.005, b, "BULLISH"), (.13, s_, "BEARISH")):
            fig.add_annotation(xref="paper", yref="paper", x=xx, y=.385, xanchor="left", yanchor="bottom", showarrow=False, align="left",
                               text=box(dct, t), bgcolor="rgba(15,23,42,.85)", bordercolor="#334155", font=dict(size=11))
        fig.add_annotation(xref="paper", yref="paper", x=.005, y=.37, xanchor="left", yanchor="top", showarrow=False,
                           text="Not a Buy/Sell signal (%s)" % iv, font=dict(size=9, color="#94a3b8"))
    fig.add_bar(x=x, y=d.Volume, marker_color=np.where(d.Close >= d.Open, "#22c55e", "#ef4444"), name="Volume", row=2, col=1)
    if o["delta"]:
        fig.add_bar(x=x, y=d.delta, marker_color=np.where(d.delta >= 0, "#22c55e", "#ef4444"), name="Delta (approx)", row=3, col=1)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])] + ([dict(bounds=[15.5, 9.25], pattern="hour")] if intra else []))
    fig.update_layout(template="plotly_dark", height=720, xaxis_rangeslider_visible=False, margin=dict(l=5, r=5, t=10, b=5),
                      legend=dict(orientation="h", y=1.03))
    return fig

# ---------- scanners ----------
def feat(s, d):
    if len(d) < 30: return []
    d = ind(d); L = levels(d); b, sh = signals(d, L); r = d.iloc[-1]
    return [dict(Stock=s, LTP=round(r.Close, 2), Chg=round((r.Close / L["t"].Open.iloc[0] - 1) * 100, 2),
                 RVOL=round(r.Volume / r.vavg, 2) if r.vavg > 0 else 0, Bull=sum(b.values()), Bear=sum(sh.values()), SMF=int(r.smf))]

def scan_intraday(syms):
    data, src, ts = get_bulk(syms, "5m", "5d")
    return pd.DataFrame(each(feat, data)), src, len(data)

ENG = {"Strong Intraday": lambda t: t[(t.Bull >= 3) | (t.Bear >= 3)],
       "Sonic Pulse (volume burst)": lambda t: t[(t.RVOL >= 2) & (t.Chg.abs() >= 1)],
       "Titan Flow BULLISH": lambda t: t[t.SMF == 1], "Titan Flow BEARISH": lambda t: t[t.SMF == -1],
       "Quant Elite (confluence)": lambda t: t[((t.Bull >= 4) & (t.SMF == 1) & (t.RVOL >= 1.5)) | ((t.Bear >= 4) & (t.SMF == -1))]}

def swing(d):
    c, h, l, n = d.Close.values, d.High.values, d.Low.values, len(d); out = []
    if n < 100: return out
    seg = lambda a, b: (h[n - 60 + a:n - 60 + b].max() - l[n - 60 + a:n - 60 + b].min()) / c[-1]
    if seg(0, 20) > seg(20, 40) > seg(40, 60) and c[-1] > c[-50:].mean() and c[-1] >= .9 * h[-250:].max(): out.append(("VCP", "Near level"))
    base = c[-30:-8].min(); top = h[-30:].max()
    if base > 0 and top / base - 1 >= .15 and (h[-7:].max() - l[-7:].min()) / c[-1] < .08 and (top - c[-1]) < .5 * (top - base): out.append(("Bull Flag", "Near level"))
    tp = np.sort(h[-40:])[-3:]
    if (tp.max() - tp.min()) / tp.max() < .015 and np.polyfit(range(40), l[-40:], 1)[0] > 0 and c[-1] >= .97 * tp.max():
        out.append(("Ascending Triangle", "Broke out" if c[-1] > tp.max() else "Near level"))
    s = c[-80:]; li = int(np.argmax(s[:30])); rim = s[-7:].max()
    if s[li:-7].min() <= .88 * s[li] and rim >= .95 * s[li] and (rim - c[-1]) / rim < .07 and c[-1] >= .9 * s[li]: out.append(("Cup & Handle", "Near level"))
    l6, h6 = l[-60:], h[-60:]; i1 = int(np.argmin(l6[:30])); i2 = 30 + int(np.argmin(l6[30:]))
    if abs(l6[i1] - l6[i2]) / l6[i1] < .03 and i2 - i1 >= 10:
        neck = h6[i1:i2].max()
        if neck >= 1.05 * l6[i2] and c[-1] >= .97 * neck: out.append(("Double Bottom", "Broke out" if c[-1] > neck else "Near level"))
    return out

def sw(s, d):
    return [dict(Stock=s, Pattern=p, Close=round(d.Close.iloc[-1], 2), Stage=st_,
                                               **{"1D %": round((d.Close.iloc[-1] / d.Close.iloc[-2] - 1) * 100, 2)}) for p, st_ in swing(d)] if len(d) > 100 else []

# ---------- bulk download (one batch request, falls back to last saved copy) ----------
import zlib
HP = {"1d": ("2y", 1), "1h": ("6mo", 7), "15m": ("1mo", 25)}

def bulk(syms, iv, per):
    f = CD + "/bulk_%s_%s_%08x.pkl" % (iv, per, zlib.crc32(",".join(syms).encode()))
    try:
        raw = yf.download([yfs(x) for x in syms], period=per, interval=iv, group_by="ticker", auto_adjust=False, threads=True, progress=False)
        out = {}
        for x in syms:
            try:
                z = raw[yfs(x)][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                if len(z) > 30:
                    z.index = z.index.tz_convert(IST) if z.index.tz else z.index.tz_localize(IST); out[x] = z
            except Exception: pass
        if not out: raise ValueError("empty")
        pickle.dump((out, time.time()), open(f, "wb")); return out, "LIVE", time.time()
    except Exception:
        if os.path.exists(f): o, t = pickle.load(open(f, "rb")); return o, "OFFLINE (cached)", t
        return {}, "NO DATA", 0

@st.cache_data(ttl=900, show_spinner="Downloading market data for the universe…")
def _bulk(syms, iv, per):
    r = bulk(syms, iv, per)
    if r[1] != "LIVE": raise RuntimeError(r)   # a failed / offline result is never cached
    return r

def get_bulk(syms, iv, per):
    try: return _bulk(syms, iv, per)
    except Exception as e: return e.args[0] if e.args and isinstance(e.args[0], tuple) else ({}, "NO DATA", 0)

def each(fn, data):   # one bad symbol never kills the scan
    out = []
    for x, z in data.items():
        try: out += fn(x, z)
        except Exception: pass
    return out

# ---------- indices / sectors / relative strength ----------
SECS = {"Nifty IT": "^CNXIT", "Nifty Bank": "^NSEBANK", "Nifty Financial Services": "^CNXFIN", "Nifty Auto": "^CNXAUTO", "Nifty FMCG": "^CNXFMCG",
        "Nifty Pharma": "^CNXPHARMA", "Nifty Metal": "^CNXMETAL", "Nifty Energy": "^CNXENERGY", "Nifty Realty": "^CNXREALTY",
        "Nifty Media": "^CNXMEDIA", "Nifty PSU Bank": "^CNXPSUBANK", "Nifty Infrastructure": "^CNXINFRA", "Nifty Consumption": "^CNXCONSUM",
        "Nifty Commodities": "^CNXCMDT", "Nifty PSE": "^CNXPSE"}
CAT = {"Nifty 50": "^NSEI", "Sensex": "^BSESN", "Nifty Next 50": "^NSMIDCP", "Nifty 100": "^CNX100", "Nifty 500": "^CRSLDX",
       "Nifty Midcap 100": "NIFTY_MIDCAP_100.NS", "Nifty Smallcap 100": "^CNXSC", "India VIX": "^INDIAVIX", **SECS}
HD = {"1D": 1, "1W": 5, "2W": 10, "3W": 15, "1M": 22, "3M": 63, "6M": 126, "1Y": 250}
SECK = [(k, v) for v, ks in {"Nifty Bank": "bank", "Nifty IT": "software|information technology|it services", "Nifty Auto": "auto",
        "Nifty Pharma": "drug|biotech|pharma|healthcare|medical|diagnostic", "Nifty Metal": "steel|aluminum|copper|metal|mining",
        "Nifty Energy": "oil|gas|coal|power|utilities|energy", "Nifty Realty": "real estate",
        "Nifty FMCG": "packaged|household|beverage|tobacco|consumer defensive|food",
        "Nifty Financial Services": "credit|insurance|capital markets|asset management|financial",
        "Nifty Infrastructure": "engineering|infrastructure|construction|industrials|building|cement",
        "Nifty Media": "broadcasting|entertainment|advertising|publishing",
        "Nifty Consumption": "consumer cyclical|retail|apparel|restaurants|travel|lodging"}.items() for k in ks.split("|")]

@st.cache_data(ttl=86400, show_spinner=False)
def sector_of(sym):   # Yahoo industry/sector -> closest NSE sector index
    try:
        i = yf.Ticker(sym).info; lab = i.get("industry") or i.get("sector") or ""
        t = ("%s %s" % (i.get("industry", ""), i.get("sector", ""))).lower()
    except Exception:
        return "", ""
    return next((v for k, v in SECK if k in t), ""), lab

ret = lambda d, n: round((d.Close.iloc[-1] / d.Close.iloc[-1 - n] - 1) * 100, 2) if len(d) > n else np.nan

@st.cache_data(ttl=120, show_spinner="Comparing with sector & index…")
def rel(sym, sec, bch):
    jobs = [(k, t, iv) for k, t in (("Stock", sym), ("Sector", sec), ("Index", bch)) if t for iv in TFS]
    with ThreadPoolExecutor(8) as ex:
        return {(k, iv): d for k, iv, d in ex.map(lambda j: (j[0], j[2], fetch(j[1], j[2], "2y" if j[2] == "1d" else None)[0]), jobs)}

def rtable(D, rows):
    out = []
    for lab, iv, n in rows:
        r = {k + " %": ret(D[(k, iv)], n) if (k, iv) in D else np.nan for k in ("Stock", "Sector", "Index")}
        vs = lambda a, b: round(a - b, 2) if pd.notna(a) and pd.notna(b) else np.nan
        r["vs Sector (pts)"] = vs(r["Stock %"], r["Sector %"]); r["vs Index (pts)"] = vs(r["Stock %"], r["Index %"])
        v = [x for x in (r["vs Sector (pts)"], r["vs Index (pts)"]) if pd.notna(x)]
        r["Verdict"] = "n/a" if not v else "🟢 Outperform" if all(x > .25 for x in v) else "🔴 Underperform" if all(x < -.25 for x in v) else "🟡 Mixed"
        out.append({"Period": lab, **r})
    return pd.DataFrame(out)

@st.cache_data(ttl=600, show_spinner="Loading all indices & sectors…")
def scan_idx():
    with ThreadPoolExecutor(8) as ex: res = list(ex.map(lambda kv: (kv[0], fetch(kv[1], "1d", "2y")[0]), CAT.items()))
    return pd.DataFrame([dict(Name=n, Last=round(d.Close.iloc[-1], 2), **{h: ret(d, k) for h, k in HD.items()}) for n, d in res if len(d) > 5])

# ---------- horizon finder ----------
HZ = {"Short Swing (1 week)": 10, "Swing (2-3 weeks)": 20, "One Month": 30, "Positional (1-3 months)": 60,
      "3 Month": 90, "6 Month": 125, "6 Month+ (52-week)": 250}

def hz(s, d, n, bpd=1):
    n *= bpd
    if len(d) < n + 25: return []
    c = d.Close; hh = d.High.rolling(n).max().shift(1); ll = d.Low.rolling(n).min().shift(1); up = c > hh; bd = "-"
    if up.iloc[-1]:
        stg, lv, i = "Broke out", hh.iloc[-1], len(d) - 1
        while i > 0 and up.iloc[i - 1] and len(d) - i < 15: i -= 1
        bd = d.index[i].strftime("%d %b %Y" if bpd == 1 else "%d %b %H:%M")
    elif c.iloc[-1] >= .97 * hh.iloc[-1]: stg, lv = "Near breakout", hh.iloc[-1]
    elif c.iloc[-1] < ll.iloc[-1]: stg, lv = "Breakdown", ll.iloc[-1]
    elif c.iloc[-1] <= 1.03 * ll.iloc[-1]: stg, lv = "Near breakdown", ll.iloc[-1]
    else: return []
    return [dict(Stock=s, Stage=stg, Close=round(c.iloc[-1], 2), Level=round(lv, 2), **{"Dist %": round((c.iloc[-1] / lv - 1) * 100, 2)},
                 **{"Breakout date": bd}, RVOL=round(d.Volume.iloc[-1] / max(d.Volume.iloc[-21:-1].mean(), 1), 2),
                 **{"1D %": round((c.iloc[-1] / c.iloc[-2] - 1) * 100, 2)}, Trend="Up" if c.iloc[-1] > c.iloc[-50:].mean() else "Down")]

# ---------- TradingView-style live chart: every layer is an indicator you can show / hide / configure ----------
LIVE = {"Live: off": 0, "Live 3s": 3, "Live 5s": 5, "Live 10s": 10, "Live 30s": 30, "Live 60s": 60}
TFL = {"1h": "1H", "4h": "4H", "1d": "1D", "1wk": "1W", "1mo": "1M"}
live_load = st.cache_data(ttl=2, show_spinner=False)(fetch)
CALC = dict(box=dict(volx=1.5, rp=70), bo=dict(n=20, vm=1.2), smf=dict(ema=9), ob=dict(atr=2.0, max=4), sr=dict(k=5, max=6), zones=dict(vm=1.5, dom=58),
            vp=dict(bins=30), orb=dict(min=15), vd=dict(k=3))
LIM = dict(box=dict(volx=(.5, 5), rp=(50, 95)), bo=dict(n=(5, 100), vm=(.5, 5)), smf=dict(ema=(2, 100)), ob=dict(atr=(1, 6), max=(1, 15)), sr=dict(k=(2, 15), max=(2, 12)),
           zones=dict(vm=(1, 4), dom=(50, 90)), vp=dict(bins=(10, 60)), orb=dict(min=(5, 60)), vd=dict(k=(2, 10)))

def calc_cfg(cfg=None):
    """Indicator settings that change the calculation (validated and clamped); visual settings (colors, opacity) live in the browser."""
    out = {}
    for lay, dflt in CALC.items():
        out[lay] = {}
        for k, dv in dflt.items():
            try: v = float(((cfg or {}).get(lay) or {}).get(k, dv))
            except Exception: v = float(dv)
            lo, hi = LIM[lay][k]; v = min(max(v, lo), hi); out[lay][k] = int(round(v)) if isinstance(dv, int) else round(v, 3)
    return out

def tv_payload(d, iv, meta, cfg=None):
    cc = calc_cfg(cfg); x = d.index
    T = (np.asarray((x - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds()).astype(np.int64) + 19800).tolist()   # shown in IST
    n = len(d); last = d.iloc[-1]; intra = iv in INTRA
    Lv = levels(d, iv, cc["orb"]["min"]); b, s_ = signals(d, Lv, cc["box"]["volx"], cc["box"]["rp"] / 100)
    f = lambda a, nd=2: [None if pd.isna(v) else round(float(v), nd) for v in a]
    lv = []
    for k, lab, col, g in (("pdh", "PDH" if intra else "Prev H", "#f59e0b", "pd"), ("pdl", "PDL" if intra else "Prev L", "#f59e0b", "pd"),
                           ("orh", "ORB H" if intra else "20-bar H", "#22d3ee", "orb"), ("orl", "ORB L" if intra else "20-bar L", "#22d3ee", "orb"),
                           ("dh", "Day high", "#ef4444", "pd" if intra else None), ("dl", "Day low", "#22c55e", "pd" if intra else None)):
        if g and not np.isnan(Lv[k]): lv.append(dict(p=round(float(Lv[k]), 2), t=lab, c=col, g=g))
    for q in sr(d, cc["sr"]["k"], cc["sr"]["max"]):
        sup = q < last.Close; lv.append(dict(p=round(float(q), 2), t="Support" if sup else "Resistance", c="#22c55e" if sup else "#ef4444", g="sr"))
    zn, vp = [], None
    if d.Volume.sum() > 0:
        e, buy, sell = vprofile(d, cc["vp"]["bins"]); tot = buy + sell + 1e-9; vp = dict(e=f(e), b=f(buy, 0), s=f(sell, 0))
        zn = [dict(lo=round(float(e[i]), 2), hi=round(float(e[i + 1]), 2), s=1 if buy[i] > sell[i] else -1) for i in range(len(tot))
              if tot[i] > cc["zones"]["vm"] * tot.mean() and max(buy[i], sell[i]) / tot[i] >= cc["zones"]["dom"] / 100]
    up, dn = breakouts(d, cc["bo"]["n"], cc["bo"]["vm"]); sf = d.smf
    mk = [[T[i], 1, "BO", "bo"] for i in np.where(up.values)[0]] + [[T[i], 0, "BD", "bo"] for i in np.where(dn.values)[0]]
    mk += [[T[i], 1, "TF", "tfl"] for i in np.where(((sf == 1) & (sf.shift() != 1)).values)[0]] + [[T[i], 0, "TF", "tfl"] for i in np.where(((sf == -1) & (sf.shift() != -1)).values)[0]]
    rv = float(last.Volume / last.vavg) if last.vavg > 0 else 0.0
    chg = (last.Close / (Lv["t"].Open.iloc[0] if intra else d.Close.iloc[-2]) - 1) * 100
    nb, ns, sm = sum(b.values()), sum(s_.values()), int(last.smf)
    eng_ = lambda name, k, txt: dict(n=name, k=k, v=txt if k else "-")
    eng = [eng_("Strong Intraday", 1 if nb >= 3 and nb >= ns else -1 if ns >= 3 else 0, "BULL %d/5" % nb if nb >= ns else "BEAR %d/5" % ns),
           eng_("Sonic Pulse", (1 if chg > 0 else -1) if rv >= 2 and abs(chg) >= 1 else 0, "%.1fx vol" % rv),
           eng_("Titan Flow", sm, "BULL" if sm > 0 else "BEAR"),
           eng_("Quant Elite", 1 if nb >= 4 and sm == 1 and rv >= 1.5 else -1 if ns >= 4 and sm == -1 else 0, "LONG" if nb >= 4 else "SHORT")]
    return dict(t=T, o=f(d.Open), h=f(d.High), l=f(d.Low), c=f(d.Close), v=f(d.Volume, 0), vw=f(d.vwap), em=f(d.ema9), sm=[int(v) for v in d.smf], dl=f(d.delta, 0),
                lv=lv, mk=mk, zn=zn, vp=vp, bx=dict(b=b, s=s_), eng=eng, meta=dict(meta, tf=iv), calc=cc,
                ob=[dict(s=sd, t0=T[i], t1=T[e_], op=e_ == n - 1, lo=round(float(lo), 2), hi=round(float(hi), 2)) for sd, i, e_, lo, hi in order_blocks(d, cc["ob"]["atr"], cc["ob"]["max"])],
                vd=[dict(n=nm, t0=T[a[0]], p0=round(float(a[1]), 2), t1=T[c[0]], p1=round(float(c[1]), 2)) for nm, a, c in vol_div(d, cc["vd"]["k"])])

def tv_view(ysym, iv, sec):
    def body():
        d, src, ts = (live_load if sec else load)(ysym, iv)
        if len(d) < 30: st.error("No data for %s on %s." % (ysym, iv)); return
        cfg = st.session_state.get("qs_cfg") or {}; cc = calc_cfg(cfg); op, _ = mkt()
        meta = dict(sym=ysym, src=src, open=bool(op), upd=datetime.fromtimestamp(ts, IST).strftime("%H:%M:%S") if ts else "-")
        v = tvc.tv_chart(tv_payload(ind(d, iv, cc["smf"]["ema"]).tail(400), iv, meta, cfg))
        if isinstance(v, dict) and v.get("n") != st.session_state.get("qs_n"):   # a click / settings change made inside the chart
            st.session_state["qs_n"] = v.get("n"); ch = False
            if v.get("tf") in TFS and v["tf"] != st.session_state.get("qs_tf", "5m"): st.session_state["qs_tf_req"] = v["tf"]; ch = True
            if isinstance(v.get("cfg"), dict) and calc_cfg(v["cfg"]) != calc_cfg(st.session_state.get("qs_cfg")): st.session_state["qs_cfg"] = v["cfg"]; ch = True
            if ch: st.rerun()
        if tvc._C is None: st.warning("TradingView-style component unavailable here: tick 'classic Plotly chart' in Screener settings.")
    (st.fragment(run_every=sec or None)(body) if hasattr(st, "fragment") else body)()

# ---------- Footprint + order book (live -> disk cache -> offline; every time-frame) ----------
VIEWS = ["📈 Chart", "👣 Footprint", "📚 Order book"]


def _bars_or_demo(ysym, iv, sec, need=30):
    """(bars, source label, is_demo).  Real data first (live or cached), demo only if the user explicitly ticks it."""
    d, src, ts = (live_load if sec else load)(ysym, iv)
    if len(d) >= need:
        return d, src, False, ts
    if st.checkbox("No data for this symbol/time-frame. Show DEMO data (synthetic prices) just to try the screen", False, key="qs_demo_" + iv):
        return FPT.demo_bars(iv), "DEMO (synthetic)", True, time.time()
    st.error("No (or too little) data for %s on %s. Open the app once while online to cache it (then it also works offline), or try another symbol / time-frame." % (ysym, iv))
    return None, src, False, ts


def _status(ysym, iv, src, ts, demo):
    op, _ = mkt()
    badge = "🧪 DEMO (synthetic)" if demo else ("🟢 LIVE" if src == "LIVE" and op else "🟡 LIVE feed, market closed (last session)" if src == "LIVE" else "🟠 " + src)
    st.caption("%s · %s · %s · updated %s IST" % (badge, ysym, TFL.get(iv, iv), datetime.fromtimestamp(ts, IST).strftime("%d %b %H:%M:%S") if ts else "-"))
    if demo:
        st.warning("DEMO DATA - synthetic prices, not the market.")
    elif src.startswith("OFFLINE"):
        st.warning("Offline mode: using the last data saved on this machine (cached while online).")


def fp_view(ysym, iv, sec):
    def body():
        d, src, demo, ts = _bars_or_demo(ysym, iv, sec)
        if d is None:
            return
        _status(ysym, iv, src, ts, demo)
        c1, c2, c3, c4, c5 = st.columns([1.4, 1.2, 1, 1, 1])
        n = c1.slider("Candles", 12, 60, 30, key="qs_fp_n")
        rsz = c2.selectbox("Row size", ["Auto", "Finer (÷2)", "Coarser (×2)"], key="qs_fp_rs")
        ratio = c3.selectbox("Imbalance ×", [2.0, 3.0, 4.0, 5.0], index=1, key="qs_fp_imb")
        colr = c4.radio("Colour by", ["Delta", "Volume"], horizontal=True, key="qs_fp_col")
        nums = c5.checkbox("Numbers", True, key="qs_fp_nums")
        d = tidy(d)
        if d.Volume.sum() <= 0:
            st.info("%s has no traded volume in the feed (index / spot) - a footprint needs a stock or future with volume." % ysym)
            return
        sub, sub_src = pd.DataFrame(), "-"
        if not demo and FPT.SUB.get(iv):
            siv, per = FPT.SUB[iv]
            sub, sub_src, _ = load(ysym, siv, per)
        elif demo and FPT.SUB.get(iv):
            sub = FPT.demo_bars(FPT.SUB[iv][0], n=int(n) * 60, seed=11, start_price=float(d.Close.iloc[0]))
        win = d.tail(int(n))
        rs0 = FPT.auto_row_size(float(win.Low.min()), float(win.High.max()), tick=FPT.tick_for(float(win.Close.iloc[-1])))
        rs = rs0 / 2 if rsz.startswith("Finer") else rs0 * 2 if rsz.startswith("Coarser") else rs0
        rs = max(rs, FPT.tick_for(float(win.Close.iloc[-1])))
        fp = FPT.build(d, sub if len(sub) else None, iv, int(n), rs, float(ratio))
        if fp is None:
            st.info("Not enough candles with volume to build a footprint.")
            return
        q = fp.quality
        st.caption("Built from: %d of %d candles rebuilt from %s bars (%s), %d modelled from the candle itself · row size %.2f · buy/sell split = Bulk Volume Classification (estimate - Yahoo has no tick bid/ask)." %
                   (q["sub-bars"], len(fp.src), q["sub_interval"] or "-", sub_src, q["model"], fp.row_size))
        st.plotly_chart(FPT.figure(fp, "%s · %s footprint (bid × ask)" % (ysym.replace(".NS", ""), TFL.get(iv, iv)), nums, "delta" if colr == "Delta" else "volume",
                                   "%d %b" if iv in ("1d", "1wk", "1mo") else "%d %b %H:%M"), **STRETCH)
        st.markdown("**Reading the latest candles**")
        for t in FPT.reads(fp):
            st.markdown("- " + t)
        with st.expander("Per-candle table (delta, POC, value area, imbalances)"):
            st.dataframe(FPT.summary_table(fp).iloc[::-1], hide_index=True, **STRETCH)
        with st.expander("How to read a footprint"):
            st.markdown("Each cell shows **bid × ask** volume at that price row (sellers hitting the bid × buyers lifting the ask). Green = buyers dominate the cell, red = sellers. "
                        "**Yellow diamond = POC** (most traded row); the yellow dashes mark the 70 % **value area** (VAH / VAL). Bright green / red numbers are **diagonal imbalances** "
                        "(ask at a row ≥ ratio × bid one row below, or the mirror). Bars below = candle **delta**; purple line = **cumulative delta**. "
                        "Price up with falling CVD, or delta opposite to the candle, are the classic absorption / divergence warnings.")
    (st.fragment(run_every=sec or None)(body) if hasattr(st, "fragment") else body)()


def ob_view(ysym, iv, sec):
    def body():
        d, src, demo, ts = _bars_or_demo(ysym, iv, sec, need=20)
        if d is None:
            return
        _status(ysym, iv, src, ts, demo)
        d = tidy(d)
        c1, c2 = st.columns([2.2, 1])
        mode = c1.radio("Depth source", ["Modelled (from volume profile)", "My live feed (JSON URL)", "Paste / upload snapshot"], horizontal=True, key="qs_ob_src")
        lv = c2.selectbox("Levels per side", [5, 10, 20], key="qs_ob_lv")
        ladder, label, real = pd.DataFrame(), "", False
        if mode.startswith("My live"):
            url = st.text_input("Depth endpoint (returns JSON: bids/asks arrays, Kite-style depth.buy/sell, or rows with bid_qty/ask_qty)", key="qs_ob_url",
                                placeholder="http://localhost:8000/depth?symbol=RELIANCE")
            if url:
                try:
                    ladder = OB.parse_depth(OB.fetch_json(url))
                    real, label = len(ladder) > 0, "LIVE depth from your feed"
                    if not real:
                        st.warning("The endpoint answered but no bid/ask rows could be read from it.")
                except Exception as e:
                    st.warning("Could not read the depth endpoint (%s). Showing modelled depth instead." % str(e)[:90])
        elif mode.startswith("Paste"):
            up = st.file_uploader("Depth snapshot (CSV or JSON)", type=["csv", "json", "txt"], key="qs_ob_up")
            txt = st.text_area("…or paste it here", key="qs_ob_txt", height=90, placeholder="price,bid_qty,ask_qty\n1500.00,1200,0\n1500.05,0,900")
            raw = (up.getvalue().decode("utf-8", "ignore") if up is not None else txt)
            if raw and raw.strip():
                ladder = OB.parse_depth(raw)
                real, label = len(ladder) > 0, "Your snapshot"
                if not real:
                    st.warning("Could not read any bid/ask rows from that snapshot.")
        if ladder.empty:
            if d.Volume.sum() <= 0:
                st.info("%s has no traded volume in the feed (index / spot), so depth cannot be modelled. Use a stock / future, or supply a real depth feed above." % ysym)
                return
            ladder = OB.estimate(d, iv, float(d.Close.iloc[-1]), int(lv))
            label, real = "MODELLED depth", False
        if ladder.empty:
            st.info("Not enough bars to model depth.")
            return
        (st.success if real else st.warning)("%s%s" % (("✅ " if real else "⚠️ "), label + (" - exchange data you supplied." if real else
              " - estimated from the traded volume-at-price of the recent %s candles and the latest order-flow imbalance. It is NOT exchange market depth.")))
        l1 = None if (demo or ysym.startswith("^")) else _l1(ysym)
        sm = OB.summary(ladder, min(5, int(lv)))
        if not sm:
            st.info("Depth snapshot needs both bid and ask rows.")
            return
        m = st.columns(6)
        m[0].metric("Best bid", "%.2f" % sm["best_bid"]); m[1].metric("Best ask", "%.2f" % sm["best_ask"])
        m[2].metric("Spread", "%.2f" % sm["spread"], "%.1f bps" % sm["spread_bps"]); m[3].metric("Bid depth (top 5)", "{:,.0f}".format(sm["bid_depth"]))
        m[4].metric("Ask depth (top 5)", "{:,.0f}".format(sm["ask_depth"])); m[5].metric("Imbalance", "%+.0f%%" % sm["imbalance_pct"], sm["pressure"])
        if l1:
            st.caption("Yahoo level-1 quote: bid %.2f × %s · ask %.2f × %s" % (l1["bid"], "{:,.0f}".format(l1["bid_size"]) if l1["bid_size"] == l1["bid_size"] else "-", l1["ask"],
                                                                              "{:,.0f}".format(l1["ask_size"]) if l1["ask_size"] == l1["ask_size"] else "-"))
        cA, cB = st.columns([1.15, 1])
        cA.plotly_chart(OB.dom_figure(ladder, "%s · %s depth ladder" % (ysym.replace(".NS", ""), "live" if real else "modelled")), **STRETCH)
        cB.plotly_chart(OB.depth_figure(ladder), **STRETCH)
        st.caption("Biggest bid wall %.2f · biggest ask wall %.2f. Walls are where the most quantity is resting (real) or where the most volume has traded (modelled)." % (sm["bid_wall"], sm["ask_wall"]))
        with st.expander("Ladder table"):
            st.dataframe(ladder, hide_index=True, **STRETCH)
    (st.fragment(run_every=sec or None)(body) if hasattr(st, "fragment") else body)()


@st.cache_data(ttl=10, show_spinner=False)
def _l1(ysym):
    return OB.level1(ysym)


def render():
    # ---------- UI ----------
    sb = st.expander("⚙️ Screener settings (exchange, scan universe, auto refresh, refresh data)")
    exch = sb.radio("Exchange", ["NSE", "BSE"], horizontal=True)
    uni = sb.selectbox("Scan universe", ["Nifty 50", "Nifty 50 + Next 50"])
    extra = [s for s in sb.text_area("Extra scan symbols (comma separated)").upper().replace(" ", "").split(",") if s]
    if sb.checkbox("Auto refresh (60s)", False):
        from streamlit_autorefresh import st_autorefresh; st_autorefresh(interval=60000, key="ar")
    univ = tuple(dict.fromkeys(N50 + (NXT if "Next" in uni else []) + extra))
    if sb.button("🔄 Refresh all data"): st.cache_data.clear()
    classic = sb.checkbox("Use the classic Plotly chart instead of the TradingView-style live chart", False)

    for col, (k, v) in zip(st.columns(4), IDX.items()):
        q_, _, _ = load(v, "1d", "1mo")
        if len(q_) > 1: col.metric(k, "{:,.2f}".format(q_.Close.iloc[-1]), "%.2f%%" % ((q_.Close.iloc[-1] / q_.Close.iloc[-2] - 1) * 100))
        else: col.metric(k, '—', 'no data')

    LAY = dict(box="Signal box", bo="Breakouts", vwap="VWAP", smf="Smart Money Flow", ob="Order Blocks", sr="Support / Resistance",
               zones="Big players zones", vp="Footprint profile", delta="Delta bars", orb="ORB / Range", pd="PDH / PDL / Day H-L", vd="Volume divergence")
    fragment = getattr(st, "fragment", lambda f: f)

    @fragment
    def chart_panel(d, iv, ysym):
        cL, cR = st.columns([5, 1.3])
        with cR:
            st.caption("⚙️ Chart layers")
            with st.container(height=500):
                O = {k: st.checkbox(v, True, key="L" + k) for k, v in LAY.items()}
        fig = chart(ind(d, iv).tail(400), iv, O); fig.update_layout(height=560, uirevision=ysym + iv)
        cL.plotly_chart(fig, **STRETCH)

    t1, t2, t3, t4, t5, t6, t7 = st.tabs(["📈 Chart", "⚡ Strong Intraday", "🎯 Stock Finder", "🌀 Patterns", "📊 vs Sector & Index", "🏭 Sectors & Indices", "🧠 Plan & Lab"])
    with t1:
        sfx = ".NS" if exch == "NSE" else ".BO"
        c1, c2, c3 = st.columns([2, 2, 2])
        q = c1.text_input("Search", "RELIANCE", placeholder="🔍 stock / index / sector", label_visibility="collapsed").strip()
        live = LIVE[c3.selectbox("Live refresh", list(LIVE), index=2, label_visibility="collapsed")]
        if "qs_tf_req" in st.session_state: st.session_state["qs_tf"] = st.session_state.pop("qs_tf_req")
        st.session_state.setdefault("qs_tf", "5m")
        iv = st.radio("Timeframe", TFS, key="qs_tf", horizontal=True, format_func=lambda t: TFL.get(t, t), label_visibility="collapsed")
        guess = q.upper() if (q.startswith("^") or "." in q) else q.upper().replace(" ", "") + sfx
        cands = [("%s  [index / sector]" % n, t) for n, t in CAT.items() if q.lower() in n.lower()] if q else [("Nifty 50  [index]", "^NSEI")]
        cands += [(guess + "  (as typed)", guess)] if q else []
        cands += [("%s (%s)" % (n, s_), s_) for n, s_ in (find(q) if len(q) > 2 else []) if s_.endswith(sfx)]
        cands = list(dict.fromkeys(cands))
        ysym = c2.selectbox("Select", cands, format_func=lambda z: z[0], label_visibility="collapsed")[1] if len(cands) > 1 else cands[0][1]
        view = st.radio("View", VIEWS, key="qs_view", horizontal=True, label_visibility="collapsed")
        d, src, ts = load(ysym, iv); op, now = mkt()
        sec = live if op else (60 if live else 0)
        if view == VIEWS[0]:
            st.caption("%s · %s · %s · data: %s · updated %s IST" % ("🟢 MARKET OPEN" if op else "🔴 MARKET CLOSED", ysym, iv, src,
                       datetime.fromtimestamp(ts, IST).strftime("%d %b %H:%M:%S") if ts else "-"))
            if src.startswith("OFFLINE"): st.warning("Offline mode: showing last saved data.")
        if view == VIEWS[1]: fp_view(ysym, iv, sec)
        elif view == VIEWS[2]: ob_view(ysym, iv, sec)
        elif len(d) < 30: st.error("No (or too little) data for %s on %s. Open once while online, or try another symbol." % (ysym, iv))
        elif classic: chart_panel(d, iv, ysym)
        else: tv_view(ysym, iv, sec)
    with t2:
        df, src, n_ = scan_intraday(univ)
        st.caption("Data: %s · %d of %d stocks loaded" % (src, n_, len(univ)))
        if df.empty: st.error("No intraday data. Press 🔄 Refresh all data in the sidebar (market closed + nothing cached = empty).")
        else:
            df["Score"] = df[["Bull", "Bear"]].max(axis=1)
            for name, fn in ENG.items():
                st.subheader(name); r = fn(df)
                st.dataframe(r.sort_values("Score", ascending=False), hide_index=True, **STRETCH) if len(r) else st.caption("No matches right now.")
    with t3:
        c1, c2 = st.columns([4, 1.5])
        hzn = c1.radio("Horizon", list(HZ), horizontal=True); tf = c2.radio("Timeframe", list(HP), horizontal=True)
        per, bpd = HP[tf]; data, src, ts = get_bulk(univ, tf, per)
        r = pd.DataFrame(each(lambda x, z: hz(x, z, HZ[hzn], bpd), data))
        st.caption("Data: %s · %d of %d stocks loaded · level = highest high / lowest low of the last %d sessions · near = within 3%%" % (src, len(data), len(univ), HZ[hzn]))
        if not data: st.error("Market data could not be downloaded. Check the internet, then press 🔄 Refresh all data in the sidebar.")
        elif r.empty: st.info("Scanned %d stocks: none near a level. On %s Yahoo gives limited history, so long horizons need the 1d timeframe." % (len(data), tf))
        for stg in ("Broke out", "Near breakout", "Breakdown", "Near breakdown"):
            x_ = r[r.Stage == stg] if len(r) else r
            if len(x_): st.subheader("%s (%d)" % (stg, len(x_))); st.dataframe(x_.drop(columns="Stage").sort_values("RVOL", ascending=False), hide_index=True, **STRETCH)
    with t4:
        data, _, _ = get_bulk(univ, "1d", "2y"); sdf = pd.DataFrame(each(sw, data))
        if sdf.empty: st.info("No pattern setups found.")
        else:
            pick = st.multiselect("Pattern", sorted(sdf.Pattern.unique()), default=sorted(sdf.Pattern.unique()))
            st.dataframe(sdf[sdf.Pattern.isin(pick)], hide_index=True, **STRETCH)
    with t5:
        isidx = ysym.startswith("^") or ysym in CAT.values()
        auto, lab = ("", "") if isidx else sector_of(ysym)
        sn = ["(none)"] + list(SECS); bl = list(CAT)
        c1, c2 = st.columns(2)
        sec = c1.selectbox("Sector index", sn, index=sn.index(auto) if auto in sn else 0)
        bn = c2.selectbox("Benchmark index", bl, index=bl.index("Sensex" if exch == "BSE" else "Nifty 50"))
        st.caption("%s · industry: %s · change the sector above if auto-detect is wrong" % (ysym, lab or "n/a"))
        D = rel(ysym, CAT.get(sec, ""), CAT[bn])
        st.subheader("By horizon (daily closes)")
        st.dataframe(rtable(D, [(h, "1d", n) for h, n in HD.items()]), hide_index=True, **STRETCH)
        st.subheader("By timeframe (move over the last 20 candles of each)")
        st.dataframe(rtable(D, [(tf, tf, 20) for tf in TFS]), hide_index=True, **STRETCH)
        w = st.radio("Rebased chart window (start = 100)", list(HD)[1:], index=4, horizontal=True)
        fg = go.Figure()
        for k, nm in (("Stock", ysym), ("Sector", sec), ("Index", bn)):
            x_ = D.get((k, "1d"))
            if x_ is not None and len(x_) > HD[w]:
                x_ = x_.Close.iloc[-HD[w] - 1:]; fg.add_scatter(x=x_.index, y=x_ / x_.iloc[0] * 100, name=nm)
        fg.update_layout(template="plotly_dark", height=380, margin=dict(l=5, r=5, t=10, b=5), legend=dict(orientation="h"))
        st.plotly_chart(fg, **STRETCH)
    with t6:
        f_ = st.text_input("🔍 Search index / sector (e.g. bank, pharma, metal)").lower()
        ix = scan_idx()
        if ix.empty: st.info("No index data yet (open once while online).")
        else:
            ix = ix[ix.Name.str.lower().str.contains(f_, regex=False)] if f_ else ix
            st.caption("Returns in %, sorted by 1M. Strongest sectors first.")
            st.dataframe(ix.sort_values("1M", ascending=False), hide_index=True, **STRETCH)
    with t7:
        if len(d) < 60: st.info("Search a stock in the Chart tab first.")
        else:
            x = ind(d, iv); L = levels(x, iv); b, s_ = signals(x, L); r = x.iloc[-1]
            st.subheader("Multi-timeframe confluence · %s" % ysym); rows = []
            for t_ in TFS:
                z = load(ysym, t_)[0]
                if len(z) < 40: continue
                z = ind(z, t_); bz, sz = signals(z, levels(z, t_)); nb, ns = sum(bz.values()), sum(sz.values())
                rows.append({"Timeframe": t_, "Bullish /5": nb, "Bearish /5": ns, "Smart Money": ["Bearish", "Neutral", "Bullish"][int(z.smf.iloc[-1]) + 1],
                             "Trend (vs 20-bar avg)": "Up" if z.Close.iloc[-1] > z.Close.rolling(20).mean().iloc[-1] else "Down",
                             "Bias": "🟢 Bullish" if nb > ns and nb >= 3 else "🔴 Bearish" if ns > nb and ns >= 3 else "🟡 Neutral"})
            mt = pd.DataFrame(rows)
            if len(mt): st.dataframe(mt, hide_index=True, **STRETCH); st.metric("Alignment", "%d bullish · %d bearish of %d timeframes" % ((mt.Bias.str.contains("Bull")).sum(), (mt.Bias.str.contains("Bear")).sum(), len(mt)))
            st.subheader("Trade plan on %s (ATR based)" % iv)
            nb, ns = sum(b.values()), sum(s_.values()); side = 1 if nb > ns and nb >= 3 else -1 if ns > nb and ns >= 3 else 0
            k1, k2 = st.columns(2); cap = k1.number_input("Capital (₹)", 10000, 100000000, 100000, 10000); rk = k2.number_input("Risk per trade (%)", .25, 5.0, 1.0, .25)
            if side == 0 or pd.isna(r.atr): st.info("No clear bias on %s (Bullish %d/5, Bearish %d/5): no trade plan. Wait for confirmation." % (iv, nb, ns))
            else:
                R = 1.5 * r.atr; px = r.Close; q_ = int(cap * rk / 100 / R)
                m = st.columns(6)
                for c_, (lab, v) in zip(m, (("Side", "LONG" if side > 0 else "SHORT"), ("Entry", px), ("Stop-loss", px - side * R), ("Target 1 (1.5R)", px + side * 1.5 * R), ("Target 2 (3R)", px + side * 3 * R), ("Qty / risk ₹", "%d / %d" % (q_, q_ * R)))):
                    c_.metric(lab, v if isinstance(v, str) else "%.2f" % v)
            st.subheader("Signal Lab: past hit-rate on %s %s" % (ysym, iv))
            up, dn = breakouts(x); sf = x.smf
            ev = {"Breakout (20-bar high + volume)": (up, 1), "Breakdown": (dn, -1), "Smart Money turns bullish": ((sf == 1) & (sf.shift() != 1), 1), "Smart Money turns bearish": ((sf == -1) & (sf.shift() != -1), -1)}
            lab_rows = []
            for nm, (mk, sd) in ev.items():
                for k in (5, 10, 20):
                    fw = ((x.Close.shift(-k) / x.Close - 1)[mk].dropna() * 100 * sd)
                    if len(fw): lab_rows.append({"Signal": nm, "Next bars": k, "Samples": len(fw), "Win rate %": round((fw > 0).mean() * 100, 1), "Avg move % (signal direction)": round(fw.mean(), 2), "Worst %": round(fw.min(), 2)})
            st.dataframe(pd.DataFrame(lab_rows), hide_index=True, **STRETCH) if lab_rows else st.info("Not enough signals in the loaded history.")
            st.caption("Past results on this stock and timeframe only; fewer than ~20 samples are unreliable. Not a guarantee of future results.")
    st.caption("Rule-based scanner for education. Not investment advice; signals are not guaranteed.")
