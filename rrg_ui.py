"""
rrg_ui.py - the "🔄 RRG (Relative Rotation)" page of Trader Dashboard Pro.  Page entry point: render().

Flow:  horizon -> exchange + benchmark -> choose what to rotate (1 sectors / industries / indices, 2 stocks, 3 mutual funds)
       -> ▶ Run RRG -> 4-quadrant graph with 10-15 point tails, movement table, quadrant board, prediction + its track record.
The maths lives in rrg_engine.py (pure, unit-tested); data comes from the same sources as the Quant Screener (Yahoo + disk cache
fallback) and mfapi.in for mutual-fund NAV.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import StringIO

import numpy as np
import pandas as pd
import requests
import streamlit as st

import data as D
import quant_screener as QS
import rrg_engine as R
from knowledge import MFU, STOCK_NAMES, UA, master_symbols

STRETCH = QS.STRETCH
IST = QS.IST
SEP = " — "
MAX_ASSETS = 150
KINDS = ("Sector", "Industry", "Index", "Stock", "MF")
PALETTE = ["#38bdf8", "#f472b6", "#a3e635", "#fb923c", "#c084fc", "#2dd4bf", "#fde047", "#f87171", "#60a5fa", "#4ade80",
           "#e879f9", "#fbbf24", "#22d3ee", "#fb7185", "#a78bfa", "#34d399", "#facc15", "#93c5fd", "#fdba74", "#86efac"]
# widgets whose value must survive a trip to another page (Streamlit forgets widgets that are not drawn on a run)
KEEP = ["rrg_horizon", "rrg_exch", "rrg_bench", "rrg_tail", "rrg_k", "rrg_all_sec", "rrg_all_ind", "rrg_all_idx", "rrg_pick_grp",
        "rrg_stocks", "rrg_mf_sel", "rrg_mf_direct"]

NSE_BENCH = {"Nifty 50": "^NSEI", "Nifty 100": "^CNX100", "Nifty 500": "^CRSLDX", "Nifty Next 50": "^NSMIDCP",
             "Nifty Midcap 100": "NIFTY_MIDCAP_100.NS", "Nifty Smallcap 100": "^CNXSC", "Sensex": "^BSESN"}
BSE_BENCH = {"Sensex": "^BSESN", "BSE 100": "BSE-100.BO", "BSE 500": "BSE-500.BO", "Nifty 50": "^NSEI"}


# ======================================================================================================================
# Catalogues
# ======================================================================================================================
def sectors_for(exch):
    return dict(R.BSE_SECTORS) if exch == "BSE" else dict(QS.SECS)


def indices_for(exch):
    if exch == "BSE":
        return dict(R.BSE_BROAD)
    return {k: v for k, v in QS.CAT.items() if k not in QS.SECS and k != "India VIX"}


@st.cache_data(ttl=86400, show_spinner=False)
def nse_listed():
    """Every NSE equity (EQUITY_L.csv).  NSE sometimes blocks cloud servers: then [] and the built-in list + live search are used."""
    for url in ("https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv", "https://archives.nseindia.com/content/equities/EQUITY_L.csv"):
        try:
            r = requests.get(url, headers=UA, timeout=8)
            if not r.ok:
                continue
            df = pd.read_csv(StringIO(r.text))
            df.columns = [c.strip().upper() for c in df.columns]
            df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
            out = [(str(s).strip(), str(n).strip().title()) for s, n in zip(df["SYMBOL"], df["NAME OF COMPANY"])]
            if len(out) > 500:
                return out
        except Exception:
            continue
    return []


@st.cache_data(ttl=86400, show_spinner=False)
def stock_base():
    names = dict(STOCK_NAMES)
    syms = list(dict.fromkeys(master_symbols() + QS.N50 + QS.NXT))
    for s, n in nse_listed():
        names.setdefault(s, n)
        syms.append(s)
    syms = sorted(dict.fromkeys(syms))
    return [f"{s}{SEP}{names.get(s, s)}" for s in syms]


def sym_of(label):
    return label.split(SEP)[0].strip()


def code_of(label):
    m = re.search(r"\[(\d+)\]\s*$", label)
    return m.group(1) if m else None


def is_direct_growth(name):
    n = name.lower()
    return "direct" in n and "growth" in n and not re.search(r"idcw|dividend|payout|reinvest|bonus|segregated|etf", n)


# ======================================================================================================================
# Data (live -> disk cache fallback via QS.fetch; mutual funds via mfapi.in)
# ======================================================================================================================
def _fetch_many(tickers, bar, per):
    out = dict(close={}, src={}, ts=0.0)

    def one(t):
        try:
            d, s, ts = QS.fetch(t, bar, per)
            return t, (d["Close"] if d is not None and len(d) else None), s, ts
        except Exception:
            return t, None, "NO DATA", 0.0
    with ThreadPoolExecutor(8) as ex:
        for t, c, s, ts in ex.map(one, tickers):
            out["src"][t] = s
            if c is not None and len(c):
                out["close"][t] = c
                out["ts"] = max(out["ts"], ts or 0.0)
    return out


@st.cache_data(ttl=60, show_spinner=False)
def _load_fast(tickers, bar, per):
    return _fetch_many(tickers, bar, per)


@st.cache_data(ttl=900, show_spinner=False)
def _load_slow(tickers, bar, per):
    return _fetch_many(tickers, bar, per)


def load_prices(tickers, bar, per, intra):
    fn = _load_fast if intra else _load_slow
    res = fn(tuple(sorted(set(tickers))), bar, per)
    if not res["close"]:
        try:
            fn.clear()                     # a failed download is never kept in the cache
        except Exception:
            pass
    return res


def _fetch_mf(codes):
    def one(c):
        try:
            _, s, name = D._mf_nav_raw3(c)
            return c, s, name
        except Exception:
            return c, None, ""
    with ThreadPoolExecutor(6) as ex:
        return {c: (s, n) for c, s, n in ex.map(one, codes) if s is not None and len(s) > 30}


@st.cache_data(ttl=3600, show_spinner=False)
def _load_mf(codes):
    return _fetch_mf(codes)


def load_mf(codes):
    res = _load_mf(tuple(sorted(set(codes))))
    if not res:
        try:
            _load_mf.clear()
        except Exception:
            pass
    return res


# ======================================================================================================================
# Build the RRG data set for the chosen horizon / universe
# ======================================================================================================================
def run_rrg(cfg):
    hp = R.HORIZONS[cfg["horizon"]]
    bar, per, intra = hp["bar"], hp["per"], hp["intra"]
    sfx = ".NS" if cfg["exch"] == "NSE" else ".BO"
    bench_t = cfg["bench_t"]
    jobs = []                                                    # (kind, label, short, ticker)
    for n, t in cfg["sectors"].items():
        jobs.append(("Sector", n, n, t))
    for n, t in cfg["indices"].items():
        jobs.append(("Index", n, n, t))
    for s in cfg["stocks"]:
        jobs.append(("Stock", s, s, s + sfx))
    tickers = {bench_t} | {j[3] for j in jobs}
    for ind in cfg["industries"]:
        tickers |= {x + sfx for x in R.INDUSTRIES[ind]}
    note = []
    mfs = cfg["mfs"]
    if intra and mfs:
        note.append("Mutual funds were skipped: NAV is published once a day, so funds can only be rotated on 1 Day and longer horizons.")
        mfs = {}
    px = load_prices(sorted(tickers), bar, per, intra)
    close = {t: R.to_bar_index(s, bar) for t, s in px["close"].items()}
    bench = close.get(bench_t)
    if bench is None or len(bench) < 30:
        return dict(error=f"Benchmark {cfg['bench']} ({bench_t}) has no data for the {cfg['horizon']} horizon "
                          f"(source status: {px['src'].get(bench_t, 'n/a')}). Try another benchmark or horizon, or press 🔄 Refresh Terminal.")
    series = []                                                  # (kind, label, short, Series)
    no_data = []
    for kind, label, short, t in jobs:
        if t == bench_t:
            note.append(f"{label} is the benchmark itself, so it is not drawn.")
        elif t in close:
            series.append((kind, label, short, close[t]))
        else:
            no_data.append(f"{label} ({t})")
    for ind in cfg["industries"]:
        b = R.basket_series({x: close.get(x + sfx) for x in R.INDUSTRIES[ind]})
        if len(b):
            series.append(("Industry", ind, ind, b))
        else:
            no_data.append(f"{ind} (basket needs 2+ stocks with data)")
    if mfs:
        navs = load_mf(list(mfs))
        for code, label in mfs.items():
            if code in navs:
                s, nm = navs[code]
                series.append(("MF", label, R.short_name(nm or label), R.to_bar_index(s, bar)))
            else:
                no_data.append(f"{label} (NAV not available)")
    assets, short_hist = {}, []
    for kind, label, short, s in series:
        rr = R.rrg_series(s, bench, hp["W"], hp["M"], hp["S"])
        if len(rr) < R.MIN_POINTS:
            short_hist.append(label)
            continue
        assets[f"{kind}|{label}"] = dict(kind=kind, label=label, short=short, rr=rr)
    srcs = {v for k, v in px["src"].items() if k in tickers}
    return dict(error=None, id=time.time(), cfg=cfg, assets=assets, no_data=no_data, short_hist=short_hist, note=note,
                live=("LIVE" in srcs), offline=any(str(v).startswith("OFFLINE") for v in srcs), ts=px["ts"],
                asof=bench.index[-1])


# ======================================================================================================================
# Figure
# ======================================================================================================================
def _fmt_t(ts, intra):
    try:
        return ts.strftime("%d %b %H:%M" if intra else "%d %b %Y")
    except Exception:
        return str(ts)


def make_figure(items, *, color_by, labels, focus, overlay_pred, pred_mode=False, hist_n=5, height=700, intra=False):
    import plotly.graph_objects as go
    fig = go.Figure()
    xs, ys = [], []
    for it in items:
        t = it["tail"].iloc[-hist_n:] if pred_mode else it["tail"]
        xs += list(t["ratio"]); ys += list(t["mom"])
        if (overlay_pred or pred_mode) and it["pred"] and it["pred"]["ok"]:
            xs += list(it["pred"]["path"][:, 0]); ys += list(it["pred"]["path"][:, 1])
    rx = max(1.5, 1.18 * max([abs(v - 100) for v in xs] or [1.5]))
    ry = max(1.5, 1.18 * max([abs(v - 100) for v in ys] or [1.5]))
    box = {"Leading": (100, 100 + rx, 100, 100 + ry), "Weakening": (100, 100 + rx, 100 - ry, 100),
           "Lagging": (100 - rx, 100, 100 - ry, 100), "Improving": (100 - rx, 100, 100, 100 + ry)}
    for q, (x0, x1, y0, y1) in box.items():
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=R.QFILL[q], line_width=0, layer="below")
    fig.add_shape(type="line", x0=100, x1=100, y0=100 - ry, y1=100 + ry, line=dict(color="#6b7280", width=1))
    fig.add_shape(type="line", x0=100 - rx, x1=100 + rx, y0=100, y1=100, line=dict(color="#6b7280", width=1))
    corner = {"Leading": (100 + rx, 100 + ry, "right", "top"), "Weakening": (100 + rx, 100 - ry, "right", "bottom"),
              "Lagging": (100 - rx, 100 - ry, "left", "bottom"), "Improving": (100 - rx, 100 + ry, "left", "top")}
    for q, (cx, cy, xa, ya) in corner.items():
        fig.add_annotation(x=cx, y=cy, text=f"<b>{q.upper()}</b>", showarrow=False, xanchor=xa, yanchor=ya,
                           font=dict(size=15, color=R.QCOLOR[q]), opacity=0.9)
    legend = len(items) <= 25
    for i, it in enumerate(items):
        name = it["name"]
        dim = bool(focus) and name not in focus
        col = R.QCOLOR[it["mv"]["quadrant"]] if color_by == "Quadrant" else PALETTE[i % len(PALETTE)]
        t = it["tail"].iloc[-hist_n:] if pred_mode else it["tail"]
        x, y = t["ratio"].to_numpy(), t["mom"].to_numpy()
        n = len(x)
        base_op = 0.15 if dim else 1.0
        show_lbl = (not dim) and (labels == "All" or (labels == "Focus only" and bool(focus) and name in focus))
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=col, width=1.5 if dim else 2.2), opacity=base_op * (0.45 if pred_mode else 0.7),
                                 hoverinfo="skip", legendgroup=name, showlegend=False))
        if n > 1:
            qs_ = [R.quad(a, b) for a, b in zip(x, y)]
            fig.add_trace(go.Scatter(
                x=x[:-1], y=y[:-1], mode="markers", legendgroup=name, showlegend=False,
                marker=dict(size=np.linspace(4, 8, n)[:-1], color=col, opacity=list(np.linspace(0.25, 0.85, n)[:-1] * base_op)),
                customdata=[[_fmt_t(d, intra), q] for d, q in zip(t.index[:-1], qs_[:-1])],
                hovertemplate=f"<b>{name}</b><br>%{{customdata[0]}} · %{{customdata[1]}}<br>RS-Ratio %{{x:.2f}} · RS-Mom %{{y:.2f}}<extra></extra>"))
            fig.add_annotation(x=x[-1], y=y[-1], ax=x[-2], ay=y[-2], xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=3, arrowsize=1.3, arrowwidth=2, arrowcolor=col, standoff=9, opacity=base_op, text="")
        mv = it["mv"]
        fig.add_trace(go.Scatter(
            x=[x[-1]], y=[y[-1]], mode="markers+text" if show_lbl else "markers", name=name, legendgroup=name, showlegend=legend,
            marker=dict(size=15, color=col, opacity=base_op, line=dict(color="#ffffff", width=1.5)),
            text=[it["short"]], textposition="top center", textfont=dict(size=11, color="#e6edf3"),
            hovertemplate=(f"<b>{name}</b> ({it['kind']})<br>{mv['quadrant']} · {mv['arrow']}<br>RS-Ratio {x[-1]:.2f} · RS-Mom {y[-1]:.2f}"
                           f"<br>{_fmt_t(t.index[-1], intra)}<extra></extra>")))
        pr = it["pred"]
        if (overlay_pred or pred_mode) and pr and pr["ok"] and not dim:
            px = [x[-1]] + list(pr["path"][:, 0]); py = [y[-1]] + list(pr["path"][:, 1])
            err = dict(error_x=dict(type="data", array=[0] * (len(px) - 1) + [pr["sd_ratio"]], visible=True, color=col, thickness=1),
                       error_y=dict(type="data", array=[0] * (len(py) - 1) + [pr["sd_mom"]], visible=True, color=col, thickness=1)) if pred_mode else {}
            fig.add_trace(go.Scatter(
                x=px, y=py, mode="lines+markers", legendgroup=name, showlegend=False, line=dict(color=col, width=2.4, dash="dot"),
                marker=dict(symbol="diamond-open", size=[1] + [8] * (len(px) - 2) + [13], color=col, line=dict(width=2)), **err,
                hovertemplate=f"<b>{name}</b> predicted<br>RS-Ratio %{{x:.2f}} · RS-Mom %{{y:.2f}}<extra></extra>"))
            fig.add_annotation(x=px[-1], y=py[-1], text=f"{pr['quadrant']} {pr['conf']:.0f}%", showarrow=False, yshift=-16,
                               font=dict(size=10, color=R.QCOLOR[pr["quadrant"]]))
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="#0b0e14", plot_bgcolor="#0b0e14", uirevision="rrg",
        margin=dict(l=10, r=10, t=10, b=10), hoverlabel=dict(font_size=12),
        xaxis=dict(title="RS-Ratio  (relative strength vs benchmark)  →", range=[100 - rx, 100 + rx], zeroline=False, showgrid=True, gridcolor="#1a2230"),
        yaxis=dict(title="RS-Momentum  (is that strength rising?)  →", range=[100 - ry, 100 + ry], zeroline=False, showgrid=True, gridcolor="#1a2230"),
        legend=dict(orientation="h", yanchor="top", y=-0.12, font=dict(size=11)))
    return fig


# ======================================================================================================================
# Tables
# ======================================================================================================================
def _movement_df(items, intra):
    rows = []
    for it in items:
        m = it["mv"]
        rows.append({"Name": it["name"], "Type": it["kind"], "Quadrant now": f"{R.QEMOJI[m['quadrant']]} {m['quadrant']}",
                     "Came from": f"{R.QEMOJI[m['came_from']]} {m['came_from']}" if m["came_from"] else "(same all through the tail)",
                     "In this quadrant since": _fmt_t(m["since"], intra), "Tail steps there": m["bars_in"],
                     "RS-Ratio": round(m["ratio"], 2), "RS-Momentum": round(m["mom"], 2), "Heading": m["arrow"],
                     "Δ Ratio (tail)": round(m["d_ratio"], 2), "Δ Mom (tail)": round(m["d_mom"], 2), "Path": m["path"],
                     "_q": R.QUADS.index(m["quadrant"])})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["_q", "RS-Ratio"], ascending=[True, False]).drop(columns="_q")
    return df


def _pred_df(items, k, unit):
    rows = []
    pcol = f"Predicted (+{k} × {unit})"
    for it in items:
        pr = it["pred"]
        cur = it["mv"]["quadrant"]
        if not pr or not pr["ok"]:
            rows.append({"Name": it["name"], "Type": it["kind"], "Now": f"{R.QEMOJI[cur]} {cur}", pcol: "n/a",
                         "Confidence %": np.nan, "Reading": (pr or {}).get("reason", "not enough history"), "_s": -99, "_c": 0})
            continue
        view, text = R.outlook(cur, pr["quadrant"])
        rows.append({"Name": it["name"], "Type": it["kind"], "Now": f"{R.QEMOJI[cur]} {cur}",
                     pcol: f"{R.QEMOJI[pr['quadrant']]} {pr['quadrant']}", "Confidence %": round(pr["conf"], 0), "Conviction": R.conviction(pr["conf"]),
                     **{f"P({q}) %": round(pr["probs"][q], 0) for q in R.QUADS},
                     "Pred. RS-Ratio": round(pr["ratio"], 2), "Pred. RS-Mom": round(pr["mom"], 2),
                     "RS view": view, "Reading": text, "_s": R.QRANK[pr["quadrant"]] - R.QRANK[cur], "_c": pr["conf"]})
    df = pd.DataFrame(rows)
    return df


# ======================================================================================================================
# Selection panel
# ======================================================================================================================
def _persist_in():
    for k in KEEP:
        if k not in st.session_state and ("_keep_" + k) in st.session_state:
            st.session_state[k] = st.session_state["_keep_" + k]


def _persist_out():
    for k in KEEP:
        if k in st.session_state:
            st.session_state["_keep_" + k] = st.session_state[k]


def _ms_state(container, label, options, key, default):
    """Multiselect whose remembered value is cleaned against the current options (a stale value would raise an error)."""
    cur = st.session_state.get(key)
    st.session_state[key] = list(default) if cur is None else [v for v in cur if v in options]
    return container.multiselect(label, options, key=key)


def _cb_add_mf_category(cat):
    try:
        rows = D.mf_codes(cat)
    except Exception:
        rows = []
    cur = list(st.session_state.get("rrg_mf_sel", []))
    for _, code, name in rows:
        cur.append(f"{name}  [{code}]")
    st.session_state["rrg_mf_sel"] = list(dict.fromkeys(cur))


def _cb_clear(key):
    st.session_state[key] = []


def _selection_ui(exch):
    sec_map, idx_map = sectors_for(exch), indices_for(exch)
    st.markdown("##### 1️⃣ All sectors · all industries · all indices")
    c1, c2, c3 = st.columns(3)
    st.session_state.setdefault("rrg_all_sec", True)
    all_sec = c1.checkbox(f"All sectors ({len(sec_map)} {'BSE' if exch == 'BSE' else 'NSE'} sector indices)", key="rrg_all_sec")
    all_ind = c2.checkbox(f"All industries ({len(R.INDUSTRIES)} equal-weight stock baskets)", key="rrg_all_ind")
    all_idx = c3.checkbox(f"All indices ({len(idx_map)} broad indices)", key="rrg_all_idx")
    opts = [f"Sector{SEP}{n}" for n in sec_map] + [f"Industry{SEP}{n}" for n in R.INDUSTRIES] + [f"Index{SEP}{n}" for n in idx_map]
    st.session_state["rrg_pick_grp"] = [v for v in st.session_state.get("rrg_pick_grp", []) if v in opts]
    pick = st.multiselect("…or pick only some (type to search)", opts, key="rrg_pick_grp")
    sel_sec = {n: t for n, t in sec_map.items() if all_sec or f"Sector{SEP}{n}" in pick}
    sel_ind = [n for n in R.INDUSTRIES if all_ind or f"Industry{SEP}{n}" in pick]
    sel_idx = {n: t for n, t in idx_map.items() if all_idx or f"Index{SEP}{n}" in pick}
    st.caption("Industries are equal-weight baskets of the leading stocks of that industry (Yahoo has no industry indices).")

    st.markdown(f"##### 2️⃣ Stocks - search any {exch} stock")
    q = st.text_input("Search by company name or symbol (e.g. reliance, tata, zomato)", key="rrg_stock_q").strip()
    cur = [v for v in st.session_state.get("rrg_stocks", [])]
    base = stock_base()
    hits = []
    if len(q) >= 2:
        ql = q.lower()
        hits += [b for b in base if ql in b.lower()][:60]
        sfx = ".NS" if exch == "NSE" else ".BO"
        try:
            hits += [f"{s[:-3]}{SEP}{n}" for n, s in QS.find(q) if s.endswith(sfx)]
        except Exception:
            pass
    options = list(dict.fromkeys(cur + hits + base))
    sel_stocks_l = st.multiselect(f"Selected stocks ({len(base):,} built-in names + live search; type here to filter)", options, key="rrg_stocks")
    b1, b2 = st.columns([1, 5])
    b1.button("Clear stocks", key="rrg_clr_st", on_click=_cb_clear, args=("rrg_stocks",))
    stocks = list(dict.fromkeys(sym_of(x) for x in sel_stocks_l))

    st.markdown("##### 3️⃣ Mutual funds - search any fund")
    m1, m2 = st.columns([3, 1])
    mq = m1.text_input("Search fund (e.g. parag parikh, nippon small cap, hdfc index)", key="rrg_mf_q").strip()
    st.session_state.setdefault("rrg_mf_direct", True)
    direct = m2.checkbox("Direct-Growth only", key="rrg_mf_direct")
    mcur = list(st.session_state.get("rrg_mf_sel", []))
    mhits = []
    if len(mq) >= 3:
        try:
            res = D.mf_find(mq)
        except Exception:
            res = []
        mhits = [f"{n}  [{c}]" for c, n in res if (not direct or is_direct_growth(n))][:60]
        if not mhits and res:
            st.caption("No Direct-Growth plan matched; untick the filter to see every plan.")
    mopts = list(dict.fromkeys(mcur + mhits))
    sel_mf_l = st.multiselect("Selected mutual funds", mopts, key="rrg_mf_sel")
    q1, q2, q3 = st.columns([2, 2, 1])
    cat = q1.selectbox("Quick add a whole category", list(MFU), key="rrg_mf_cat")
    q2.button("➕ Add top funds of this category", key="rrg_add_cat", on_click=_cb_add_mf_category, args=(cat,))
    q3.button("Clear funds", key="rrg_clr_mf", on_click=_cb_clear, args=("rrg_mf_sel",))
    mfs = {code_of(x): x.rsplit("[", 1)[0].strip() for x in sel_mf_l if code_of(x)}
    return dict(sectors=sel_sec, industries=sel_ind, indices=sel_idx, stocks=stocks, mfs=mfs)


def _signature(cfg):
    return (cfg["horizon"], cfg["exch"], cfg["bench_t"], tuple(cfg["sectors"]), tuple(cfg["industries"]), tuple(cfg["indices"]),
            tuple(cfg["stocks"]), tuple(sorted(cfg["mfs"])))


# ======================================================================================================================
# Results
# ======================================================================================================================
def _memo(run, key, fn):
    store = st.session_state.setdefault("rrg_memo", {})
    k = (run["id"],) + key
    if k not in store:
        if len(store) > 4000:
            store.clear()
        store[k] = fn()
    return store[k]


def _build_items(run, n_tail, k, back_steps):
    hp = R.HORIZONS[run["cfg"]["horizon"]]
    step = hp["step"]
    back = back_steps * step
    items, cut = [], []
    for key, a in run["assets"].items():
        rr = a["rr"].iloc[: len(a["rr"]) - back] if back else a["rr"]
        tail = R.make_tail(rr, n_tail, step)
        if len(tail) < R.MIN_POINTS:
            cut.append(a["label"])
            continue
        pred = _memo(run, ("pred", key, k, back), lambda rr=rr, key=key: R.predict(rr, step, k, key))
        items.append(dict(key=key, name=a["label"], short=a["short"], kind=a["kind"], rr=rr, tail=tail, mv=R.movement(tail), pred=pred))
    return items, cut


def _wf_all(run, items, k):
    hp = R.HORIZONS[run["cfg"]["horizon"]]
    rows = []
    for it in items[:120]:
        rows += _memo(run, ("wf", it["key"], k), lambda it=it: R.walk_forward(run["assets"][it["key"]]["rr"], hp["step"], k, it["key"]))
    return R.summarize_walk_forward(rows)


def _footer(run):
    cfg = run["cfg"]
    if run["no_data"] or run["short_hist"]:
        with st.expander(f"No data / not enough history ({len(run['no_data']) + len(run['short_hist'])})"):
            if run["no_data"]:
                st.write("**No data from the source:** " + ", ".join(run["no_data"]))
            if run["short_hist"]:
                st.write(f"**Too little history for the {cfg['horizon']} windows:** " + ", ".join(run["short_hist"]))
    if _signature(cfg) != st.session_state.get("rrg_sel_sig"):
        st.info("The selection or settings above changed after this run - press **▶ Run RRG** to refresh the graph.")


def _show(run, n_tail, k):
    cfg = run["cfg"]
    hp = R.HORIZONS[cfg["horizon"]]
    intra = hp["intra"]
    unit = hp["tail_unit"]
    kinds = [x for x in KINDS if any(a["kind"] == x for a in run["assets"].values())]
    if not run["assets"]:
        st.error("None of the selected assets has enough history for this horizon. Pick a longer-history asset or a shorter horizon.")

    st.markdown(f"### {cfg['horizon']} · benchmark **{cfg['bench']}** · {cfg['exch']}")
    ms = QS.mkt()
    status = "🟢 market open" if ms[0] else "🔴 market closed (last session)"
    src = "LIVE data" if run["live"] and not run["offline"] else ("⚠️ part of the data is the last saved copy (offline)" if run["offline"] else "data")
    st.caption(f"{status} · {src} · latest candle {_fmt_t(run['asof'], intra)} · {len(run['assets'])} assets drawn · "
               + R.horizon_text(cfg["horizon"]).replace("**", ""))
    for n in run["note"]:
        st.info(n)

    with st.expander("🎛️ Display controls (filters, focus, time-travel) - no re-download needed", expanded=True):
        d1, d2, d3, d4 = st.columns(4)
        types = _ms_state(d1, "Show types", kinds, "rrg_types", kinds)
        quads = _ms_state(d2, "Show quadrants", list(R.QUADS), "rrg_quads", R.QUADS)
        default_color = 1 if len(run["assets"]) <= 12 else 0
        color_by = d3.radio("Colour by", ["Quadrant", "Asset"], index=default_color, horizontal=True, key="rrg_color")
        labels = d4.radio("Labels", ["All", "Focus only", "None"], horizontal=True, key="rrg_labels")
        e1, e2 = st.columns([3, 2])
        back_steps = e2.slider(f"⏪ Time-travel: show the graph N steps ago (1 step = {unit})", 0, 30, 0, key="rrg_back")
        overlay = e2.checkbox("Overlay predicted path on this chart", False, key="rrg_overlay")
        all_names = [a["label"] for a in run["assets"].values()]
        focus = _ms_state(e1, "🔦 Focus on (others fade) - pick the sectors / stocks / funds you want to follow", all_names, "rrg_focus", [])

    items, cut = _build_items(run, n_tail, k, back_steps)
    view = [it for it in items if it["kind"] in types and it["mv"]["quadrant"] in quads]
    if cut:
        st.caption(f"Not enough history to go back {back_steps} steps for: {', '.join(cut[:8])}{' …' if len(cut) > 8 else ''}")

    cnt = {q: sum(1 for it in items if it["mv"]["quadrant"] == q) for q in R.QUADS}
    for c, q in zip(st.columns(4), R.QUADS):
        c.metric(f"{R.QEMOJI[q]} {q}", cnt[q], help=R.QMEANING[q])

    if not view:
        st.warning("Nothing to draw with the current filters.")
        _footer(run)
        return
    if len(view) > 60:
        st.caption("⚠️ More than 60 assets on one graph is dense - use the type / quadrant filters or Focus, and set Labels to 'Focus only'.")
    fig = make_figure(view, color_by=color_by, labels=labels, focus=focus, overlay_pred=overlay, intra=intra,
                      height=720)
    st.plotly_chart(fig, config={"displaylogo": False}, **STRETCH)
    st.caption(f"Each dot is one {unit}; the big dot with the arrow is the latest position ({n_tail} points tail). "
               "Healthy rotation runs clockwise: Improving → Leading → Weakening → Lagging → Improving.")

    st.markdown("### 🧭 Where is each one - and where did it come from?")
    cols = st.columns(4)
    for c, q in zip(cols, R.QUADS):
        mem = sorted([it for it in view if it["mv"]["quadrant"] == q], key=lambda it: -it["mv"]["ratio"])
        c.markdown(f"**{R.QEMOJI[q]} {q} ({len(mem)})**")
        c.caption(R.QMEANING[q])
        if mem:
            c.markdown("\n".join(f"- {it['name']} {it['mv']['arrow']}" + (f" _(from {it['mv']['came_from']})_" if it["mv"]["came_from"] else "") for it in mem[:40]))
    mdf = _movement_df(view, intra)
    st.dataframe(mdf, hide_index=True, **STRETCH)
    st.download_button("⬇️ Download movement table (CSV)", mdf.to_csv(index=False).encode("utf-8"),
                       file_name=f"rrg_{cfg['horizon'].replace(' ', '_')}_movement.csv", mime="text/csv", key="rrg_dl_mv")

    # ----------------------------------------------------------------------------------------------- prediction
    st.markdown("## 🔮 Prediction - where each one is likely to be next")
    st.caption(f"Model: damped VAR(1) on each asset's own (RS-Ratio, RS-Momentum) path, rolled forward **{k} steps** "
               f"(= {k} × {unit}), with 400 Monte-Carlo paths for the quadrant probabilities. It is a statistical extrapolation of the "
               "rotation, not a certainty - read it together with the track record below.")
    pf = _pred_df(view, k, unit)
    pfig = make_figure(view, color_by=color_by, labels=labels, focus=focus, overlay_pred=True, pred_mode=True, intra=intra, height=640)
    st.plotly_chart(pfig, config={"displaylogo": False}, **STRETCH)
    st.caption("Solid dot = now · dotted line with ◇ = predicted path · last ◇ carries the predicted quadrant and its probability; "
               "the cross-hair at that end is the ±1σ uncertainty.")
    if len(pf) and "RS view" in pf.columns:
        sort_by = st.selectbox("Sort predictions by", ["Biggest upgrade first", "Biggest downgrade first", "Highest confidence"], key="rrg_psort")
        if sort_by == "Biggest upgrade first":
            pf = pf.sort_values(["_s", "_c"], ascending=[False, False])
        elif sort_by == "Biggest downgrade first":
            pf = pf.sort_values(["_s", "_c"], ascending=[True, False])
        else:
            pf = pf.sort_values("_c", ascending=False)
        up = [it["name"] for it in view if it["pred"] and it["pred"]["ok"] and R.QRANK[it["pred"]["quadrant"]] > R.QRANK[it["mv"]["quadrant"]]]
        dn = [it["name"] for it in view if it["pred"] and it["pred"]["ok"] and R.QRANK[it["pred"]["quadrant"]] < R.QRANK[it["mv"]["quadrant"]]]
        s1, s2 = st.columns(2)
        s1.success(f"⬆️ Predicted to move up a quadrant ({len(up)}): " + (", ".join(up[:12]) + (" …" if len(up) > 12 else "") if up else "none"))
        s2.error(f"⬇️ Predicted to move down a quadrant ({len(dn)}): " + (", ".join(dn[:12]) + (" …" if len(dn) > 12 else "") if dn else "none"))
    pdisp = pf.drop(columns=[c for c in ("_s", "_c") if c in pf.columns])
    st.dataframe(pdisp, hide_index=True, **STRETCH)
    st.download_button("⬇️ Download prediction table (CSV)", pdisp.to_csv(index=False).encode("utf-8"),
                       file_name=f"rrg_{cfg['horizon'].replace(' ', '_')}_prediction.csv", mime="text/csv", key="rrg_dl_pr")

    with st.expander("📏 How reliable has this prediction been? (walk-forward track record)", expanded=True):
        wf = _wf_all(run, view, k)
        if not wf.get("n"):
            st.info("Not enough history to replay past forecasts for these assets on this horizon.")
        else:
            w1, w2, w3, w4 = st.columns(4)
            w1.metric("Past forecasts replayed", f"{wf['n']:,}")
            w2.metric("Quadrant called right", f"{wf['model']:.0f}%")
            w3.metric("Naive 'no change' call", f"{wf['naive']:.0f}%")
            w4.metric("Direction right (ratio & mom)", f"{wf['direction']:.0f}%")
            if wf["model"] > wf["naive"] + 3:
                st.success(f"Over the last replayed forecasts the model beat the naive 'stays in the same quadrant' call by {wf['model'] - wf['naive']:.0f} points on this horizon.")
            elif wf["model"] >= wf["naive"] - 3:
                st.warning("The model is about as good as the naive 'stays in the same quadrant' call here - treat the prediction as low-edge.")
            else:
                st.error("The model is currently WORSE than the naive 'stays in the same quadrant' call on this horizon - do not lean on the prediction.")
            if wf["buckets"]:
                st.dataframe(pd.DataFrame(wf["buckets"]).rename(columns={"confidence": "Model confidence", "forecasts": "Forecasts", "hit_rate": "Quadrant called right %"})
                             .round({"Quadrant called right %": 0}), hide_index=True, **STRETCH)
            st.caption("Each past forecast was made only from data available at that time (no look-ahead), for the last ~40 origins of every asset shown. "
                       "Overlapping windows make the samples dependent, so treat these percentages as indicative, not exact.")
    st.caption("RRG shows RELATIVE strength versus the benchmark, not absolute direction: a 'Leading' stock can still fall if the market falls. "
               "Research tool only - not investment advice.")

    _footer(run)


# ======================================================================================================================
# Page
# ======================================================================================================================
def render():
    _persist_in()
    st.markdown("## 🔄 RRG - Relative Rotation Graph")
    st.caption("See which sectors, industries, indices, stocks and mutual funds are rotating into leadership and which are fading, "
               "on any horizon from 1 minute to 6 months+, with a prediction of the next move.")

    st.session_state.setdefault("rrg_horizon", "1 Day")
    horizon = st.radio("⏱️ Horizon / timeframe", list(R.HORIZONS), horizontal=True, key="rrg_horizon")
    st.caption(R.horizon_text(horizon))

    c1, c2, c3, c4 = st.columns([1.1, 1.5, 1.7, 1.7])
    st.session_state.setdefault("rrg_exch", "NSE")
    exch = c1.radio("Exchange", ["NSE", "BSE"], horizontal=True, key="rrg_exch")
    bmap = BSE_BENCH if exch == "BSE" else NSE_BENCH
    if st.session_state.get("rrg_bench") not in bmap:
        st.session_state["rrg_bench"] = list(bmap)[0]
    bench = c2.selectbox("Benchmark", list(bmap), key="rrg_bench")
    st.session_state.setdefault("rrg_tail", R.TAIL_DEFAULT)
    n_tail = c3.slider("Tail length (points)", R.TAIL_MIN, R.TAIL_MAX, key="rrg_tail")
    st.session_state.setdefault("rrg_k", 5)
    k = c4.slider("Prediction: steps ahead", 3, 10, key="rrg_k")

    with st.container(border=True):
        st.markdown("**What do you want to put on the RRG?** (choose from any of the three; they are combined)")
        pick = _selection_ui(exch)

    cfg = dict(horizon=horizon, exch=exch, bench=bench, bench_t=bmap[bench], **pick)
    total = len(cfg["sectors"]) + len(cfg["industries"]) + len(cfg["indices"]) + len(cfg["stocks"]) + len(cfg["mfs"])
    st.caption(f"Selected: **{len(cfg['sectors'])}** sectors · **{len(cfg['industries'])}** industries · **{len(cfg['indices'])}** indices · "
               f"**{len(cfg['stocks'])}** stocks · **{len(cfg['mfs'])}** funds = **{total}** assets")
    if R.HORIZONS[horizon]["intra"]:
        st.caption("ℹ️ Intraday horizons: Yahoo does not publish intraday candles for every sector index, and mutual funds only have a daily NAV, "
                   "so those are listed under 'No data' / skipped.")
    _persist_out()

    run_clicked = st.button("▶ Run RRG", type="primary", key="rrg_run")
    if run_clicked:
        if total == 0:
            st.warning("Select at least one sector / industry / index / stock / fund first.")
        elif total > MAX_ASSETS:
            st.warning(f"{total} assets selected; the limit is {MAX_ASSETS} per run so the graph stays readable. Remove a few.")
        else:
            with st.spinner("Downloading prices and computing RS-Ratio / RS-Momentum…"):
                res = run_rrg(cfg)
            if res.get("error"):
                st.session_state.pop("rrg_run_data", None)
                st.error(res["error"])
            else:
                st.session_state["rrg_run_data"] = res
                st.session_state["rrg_sel_sig"] = _signature(cfg)
                st.session_state["rrg_memo"] = {}
                for kk in ("rrg_types", "rrg_quads", "rrg_focus", "rrg_back", "rrg_overlay"):     # a new run starts with clean display filters
                    st.session_state.pop(kk, None)
    run = st.session_state.get("rrg_run_data")
    if run:
        _show(run, n_tail, k)
    else:
        st.info("Choose the horizon and the universe above, then press **▶ Run RRG**. Tip: leave 'All sectors' ticked and run it once to see the whole market rotation.")
    st.caption("Rule-based analytics for education. Not investment advice; signals are not guaranteed.")
