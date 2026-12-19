"""
flow_ui.py - Streamlit views for the Volume Profile / Footprint / Order-flow / Big-player zones feature.

  card_flow_html()       2-3 compact lines for every stock card in the recommendation tabs
  mf_card_flow_html()    NAV-zone line for mutual fund cards
  picks_map()            table "who is positioned where" for all picks shown on a recommendation page
  flow_panel()           full panel used in Search / Full Analysis for stocks
  mf_flow_panel()        NAV acceptance zones, reach ladder and AMC portfolio changes for funds

Deliberately does not import ui.py (ui.py imports this module); the few helpers it needs are re-declared here.
"""
from __future__ import annotations

import html as _html
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data as D
import engine as E
import flow_engine as FE
import inst_data as ID
import inst_engine as IE

_V = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
STRETCH = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}
GREEN, RED, AMBER, GREY = "#10b981", "#ef4444", "#f59e0b", "#9ca3af"
LAYOUT = dict(template="plotly_dark", paper_bgcolor="#0b0e14", plot_bgcolor="#121722", margin=dict(l=0, r=0, t=26, b=0))
STYLE_OF = {t["label"]: t["style"] for t in E.TIMEFRAMES}


def esc(x) -> str:
    return _html.escape(str(x)).replace("$", "&#36;")


def H(s: str):
    st.markdown(re.sub(r"\s*\n\s*", "", s.strip()), unsafe_allow_html=True)


def _d(ts, f="%d %b %Y"):
    try:
        return pd.Timestamp(ts).strftime(f)
    except Exception:
        return "-"


def _p(x, dec=2):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:,.{dec}f}"


def _amt(a):
    return "amount n/a" if a is None or (isinstance(a, float) and not np.isfinite(a)) else f"₹{a:,.0f} Cr"


# ------------------------------------------------------------------------------
# Cards (recommendation tabs)
# ------------------------------------------------------------------------------
def _nearest(lst, ltp):
    return min(lst, key=lambda a: abs(a["VWAP"] - ltp)) if lst else None


def _state_short(a, ltp):
    if a["Side"] == "BUY":
        return "in profit" if ltp > a["Price high"] else "at cost" if ltp >= a["Price low"] else "under water"
    return "supply absorbed" if ltp > a["Price high"] else "inside supply" if ltp >= a["Price low"] else "overhead supply"


def _anchor_line(label, a, ltp, named=True):
    who = f"<b>{esc(a['Participant'])}</b>" if named else "<b>Big players (inferred)</b>"
    return (f'<div><span class="tactical-label">{label}:</span> {who} {a["Price low"]:,.0f}-{a["Price high"]:,.0f} · since {_d(a["Since"], "%d %b %y")}'
            f' · {_amt(a["Amount ₹Cr"])} <span class="small-note">({_state_short(a, ltp)}{"" if named else ", proxy"})</span></div>')


def card_flow_html(res, sym, tf_label, dmap=None) -> str:
    """Buy-side / sell-side big-player zones (named when a disclosed deal exists, else inferred) + reach levels for this horizon."""
    fl = res.get("flow") or {}
    if not fl.get("ok") or not fl.get("volume"):
        return ""
    ltp = float(res["price"])
    named = FE.anchors_from_deals(dmap.get(sym)) if dmap and sym in dmap else []
    out = []
    for side, label, key in (("BUY", "🟢 Buy-side zone", "buy"), ("SELL", "🔴 Sell-side zone", "sell")):
        a = _nearest([x for x in named if x["Side"] == side], ltp)
        if a:
            out.append(_anchor_line(label, a, ltp, True))
        elif fl.get(key):
            z = fl[key]
            pa = {"Price low": z["low"], "Price high": z["high"], "Since": z["since"], "Amount ₹Cr": z["amount"], "Side": side}
            out.append(_anchor_line(label, pa, ltp, False))
    h = (fl.get("hz") or {}).get(tf_label)
    if h:
        out.append(f'<div><span class="tactical-label">⬆ Up reach:</span> 50% → {h["up50"]:,.2f} ({h["up50_pct"]:+.1f}%) · 25% → {h["up25"]:,.2f} ({h["up25_pct"]:+.1f}%)'
                   f' &nbsp;<span class="tactical-label">⬇ Down reach:</span> 50% → {h["down50"]:,.2f} ({h["down50_pct"]:+.1f}%) · 25% → {h["down25"]:,.2f} ({h["down25_pct"]:+.1f}%)'
                   f' <span class="small-note">(measured touch frequency, n={h["samples"]:,})</span></div>')
    return "".join(out)


def mf_card_flow_html(f, tf_label) -> str:
    fl = f.get("flow") or {}
    if not fl.get("ok"):
        return ""
    out = []
    zones = fl.get("nav_zones") or {}
    z = zones.get("3 Months") or zones.get("6 Months+") or zones.get("1 Month")
    if z:
        st_ = {"above": "NAV above the zone", "inside": "NAV inside the zone", "below": "NAV below the zone"}[z["state"]]
        out.append(f'<div><span class="tactical-label">NAV acceptance zone:</span> {z["low"]:,.2f}-{z["high"]:,.2f} · {st_} since {_d(z["since"], "%d %b %y")}</div>')
    h = (fl.get("hz") or {}).get(tf_label)
    if h:
        out.append(f'<div><span class="tactical-label">⬆ NAV reach:</span> 50% → {h["up50"]:,.2f} ({h["up50_pct"]:+.1f}%) · 25% → {h["up25"]:,.2f} ({h["up25_pct"]:+.1f}%)'
                   f' &nbsp;<span class="tactical-label">⬇</span> 50% → {h["down50"]:,.2f} ({h["down50_pct"]:+.1f}%) · 25% → {h["down25"]:,.2f} ({h["down25_pct"]:+.1f}%)</div>')
    return "".join(out)


def picks_map(rows, tf_label, kp, dmap=None, funds=False):
    """Table under the recommendation cards: for every pick, where big players are positioned and how far price can go either way."""
    recs = []
    for r in rows:
        key, res, t = r[0], r[1], r[2]
        fl = res.get("flow") or {}
        if not fl.get("ok"):
            continue
        h = (fl.get("hz") or {}).get(tf_label)
        if not h:
            continue
        ltp = res["nav"] if funds else res["price"]
        row = {"Asset": res.get("short", key) if funds else key, "Signal": t["signal"], "LTP" if not funds else "NAV": round(ltp, 2)}
        if funds:
            z = (fl.get("nav_zones") or {}).get("3 Months") or {}
            row.update({"NAV zone (3M)": f"{z['low']:,.2f}-{z['high']:,.2f}" if z else "-", "State": z.get("state", "-"), "Since": _d(z.get("since")) if z else "-"})
        else:
            named = FE.anchors_from_deals(dmap.get(key)) if dmap and key in dmap else []
            for side, nm in (("BUY", "Buy-side zone"), ("SELL", "Sell-side zone")):
                a = _nearest([x for x in named if x["Side"] == side], ltp)
                if a:
                    row[nm] = f"{a['Participant']} {a['Price low']:,.0f}-{a['Price high']:,.0f}"
                    row[nm + " since"] = _d(a["Since"], "%d %b %y")
                    row[nm + " ₹Cr"] = a["Amount ₹Cr"]
                    row[nm + " basis"] = "disclosed deal"
                else:
                    z = fl.get("buy" if side == "BUY" else "sell")
                    row[nm] = f"inferred {z['low']:,.0f}-{z['high']:,.0f}" if z else "-"
                    row[nm + " since"] = _d(z["since"], "%d %b %y") if z else "-"
                    row[nm + " ₹Cr"] = z["amount"] if z else None
                    row[nm + " basis"] = "price x volume proxy" if z else "-"
        row.update({"⬆ 50% / 25% reach": f"{h['up50']:,.2f} ({h['up50_pct']:+.1f}%) / {h['up25']:,.2f} ({h['up25_pct']:+.1f}%)",
                    "⬇ 50% / 25% reach": f"{h['down50']:,.2f} ({h['down50_pct']:+.1f}%) / {h['down25']:,.2f} ({h['down25_pct']:+.1f}%)", "Samples": h["samples"]})
        recs.append(row)
    if not recs:
        return
    with st.expander(f"🏦 Big-player map for the picks above - {tf_label} ({STYLE_OF.get(tf_label, '')})", expanded=False):
        st.dataframe(pd.DataFrame(recs), hide_index=True, **STRETCH)
        st.caption("Named = disclosed NSE bulk/block deal (exact price, date, amount). 'Inferred' = anonymous high-volume cluster from price x volume; its ₹ Cr is a directional proxy, not a disclosure. "
                   "Reach levels are measured touch frequencies of this asset's own history within the horizon, not guarantees.")


# ------------------------------------------------------------------------------
# Charts
# ------------------------------------------------------------------------------
def _short(name, n=26):
    return name if len(name) <= n else name[: n - 1] + "…"


def _bands(fig, anchors, ltp, max_per_side=3):
    for side, color in (("BUY", "16,185,129"), ("SELL", "239,68,68")):
        a = anchors[anchors["Side"] == side].copy()
        if a.empty:
            continue
        a["gap"] = (a["VWAP"] - ltp).abs()
        a = a.sort_values(["Grade", "gap"], ascending=[False, True]).head(max_per_side)
        for _, r in a.iterrows():
            op = {3: 0.22, 2: 0.17, 1: 0.13, 0: 0.09}[int(r["Grade"])]
            fig.add_hrect(y0=r["Price low"], y1=r["Price high"], fillcolor=f"rgba({color},{op})", line_width=0,
                          annotation_text=f"{side.title()}: {_short(r['Participant'])} · {_d(r['Since'], '%d %b')}", annotation_position="top left",
                          annotation_font_size=9)


def price_with_zones(d, fm, tf, height=440):
    w = d.tail(200)
    fig = go.Figure(go.Candlestick(x=w.index, open=w.Open, high=w.High, low=w.Low, close=w.Close, name="Price",
                                   increasing_line_color=GREEN, decreasing_line_color=RED))
    _bands(fig, fm["anchors"], fm["ltp"])
    p = fm["profiles"].get(tf)
    if p:
        for y, nm, col in ((p["poc"], "POC", AMBER), (p["vah"], "VAH", GREY), (p["val"], "VAL", GREY)):
            fig.add_hline(y=y, line_color=col, line_width=1, line_dash="dot", annotation_text=nm, annotation_position="right")
    v = fm["views"][tf]
    for y, nm, col in ((v["up50"], "↑50%", GREEN), (v["down50"], "↓50%", RED)):
        fig.add_hline(y=y, line_color=col, line_width=1, line_dash="dash", annotation_text=nm, annotation_position="right")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(height=height, xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.02, x=1, xanchor="right"), **LAYOUT)
    return fig


def profile_figure(p, ltp, anchors=None, height=420, title=None):
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.68, 0.32], horizontal_spacing=0.01)
    fig.add_trace(go.Bar(x=p["buy"], y=p["centers"], orientation="h", name="Est. buy volume", marker_color="rgba(16,185,129,0.8)"), row=1, col=1)
    fig.add_trace(go.Bar(x=p["sell"], y=p["centers"], orientation="h", name="Est. sell volume", marker_color="rgba(239,68,68,0.8)"), row=1, col=1)
    fig.add_trace(go.Bar(x=p["delta"], y=p["centers"], orientation="h", name="Delta", marker_color=[GREEN if x >= 0 else RED for x in p["delta"]], showlegend=False), row=1, col=2)
    for y, nm, col in ((ltp, f"LTP {ltp:,.2f}", "#e5e7eb"), (p["poc"], "POC", AMBER)):
        fig.add_hline(y=y, line_color=col, line_dash="dot", annotation_text=nm, annotation_position="right")
    fig.add_hrect(y0=p["val"], y1=p["vah"], fillcolor="rgba(148,163,184,0.08)", line_width=0)
    if anchors is not None and len(anchors):
        _bands(fig, anchors, ltp, 2)
    fig.update_layout(height=height, barmode="stack", title=title, legend=dict(orientation="h", y=1.07, x=0), **LAYOUT)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    return fig


def cvd_figure(cvd, d, height=300):
    s = cvd["series"]
    px = d["Close"].reindex(s.index)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=s.index, y=s.values, name="Cumulative delta (est.)", line=dict(color=AMBER, width=1.6)), secondary_y=False)
    fig.add_trace(go.Scatter(x=px.index, y=px.values, name="Price", line=dict(color="#93c5fd", width=1.2)), secondary_y=True)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(height=height, legend=dict(orientation="h", y=1.1, x=0), **LAYOUT)
    return fig


# ------------------------------------------------------------------------------
# Stock panel
# ------------------------------------------------------------------------------
def _get_map(sym, res, kp, with_intraday):
    pure = sym.replace(".NS", "").replace(".BO", "")
    inp = ID.symbol_inputs(pure)
    n_deals = 0 if inp["deals"] is None else len(inp["deals"])
    sig = (pure, str(res["asof"]), ID.upload_signature(), bool(with_intraday), n_deals)
    cache = st.session_state.setdefault("_flow_cache", {})
    if sig in cache:
        return cache[sig], inp["deal_status"]
    intr = None
    if with_intraday:
        df = D.intraday(sym if sym.endswith((".NS", ".BO")) else pure + ".NS", "15m", "30d")
        intr = {"15m": df} if df is not None else None
    fm = FE.flow_map(res["_d"], res["_sc"], symbol=pure, deals=inp["deals"], mf=inp["mf"], sh=inp["sh"], mcap=inp["mcap"], yahoo=inp["yahoo"],
                     classify=IE.classify_client, intraday=intr)
    if len(cache) > 12:
        cache.pop(next(iter(cache)))
    cache[sig] = fm
    return fm, inp["deal_status"]


def _hero(v, side):
    buy = side == "BUY"
    lst = v["support"] if buy else v["resistance"]
    col = GREEN if buy else RED
    head = (f"🟢 BUY SIDE - where big players are holding / defending" if buy else "🔴 SELL SIDE - where big players are supplying / exited")
    body = []
    for a in lst[:3]:
        body.append(f"<b>{esc(a['Participant'])}</b> · {a['Price low']:,.2f}-{a['Price high']:,.2f} (VWAP {a['VWAP']:,.2f}) · since <b>{_d(a['Since'])}</b> · {_amt(a['Amount ₹Cr'])} · "
                    f"<span class='small-note'>{esc(a['Evidence'])}; {esc(a['Vs LTP'])}</span>")
    if not body:
        body = ["No named or inferred zone found on this side within the lookback."]
    if buy:
        reach = (f"Within <b>{v['n']} sessions</b> ({esc(v['style'])}): <b>50%</b> chance to touch <b>{v['up50']:,.2f}</b> ({v['up50_pct']:+.1f}%), "
                 f"<b>25%</b> chance to touch <b>{v['up25']:,.2f}</b> ({v['up25_pct']:+.1f}%). <span class='small-note'>{esc(v['up_basis'])}</span>")
    else:
        reach = (f"Within <b>{v['n']} sessions</b> ({esc(v['style'])}): <b>50%</b> chance to touch <b>{v['down50']:,.2f}</b> ({v['down50_pct']:+.1f}%), "
                 f"<b>25%</b> chance to touch <b>{v['down25']:,.2f}</b> ({v['down25_pct']:+.1f}%). <span class='small-note'>{esc(v['down_basis'])}</span>")
    H(f'<div class="hero" style="border-left:4px solid {col}"><b style="color:{col}">{head}</b><br>' + "<br>".join(body) +
      f'<div style="margin-top:6px">{"⬆" if buy else "⬇"} {reach}</div></div>')


def _anchor_table(a, side, show_inferred):
    t = a[a["Side"] == side]
    if not show_inferred:
        t = t[t["Grade"] >= 1]
    if t.empty:
        st.caption("No named participant found for this side. Upload NSE deals / AMC / shareholding files on the 🏛️ Institutional Holdings page, or tick 'show inferred'.")
        return
    show = t[["Participant", "Category", "Evidence", "Price low", "VWAP", "Price high", "Since", "Last activity", "Amount ₹Cr", "Vs LTP", "P&L % at LTP"]].copy()
    show["Since"] = show["Since"].dt.strftime("%d %b %Y")
    show["Last activity"] = show["Last activity"].dt.strftime("%d %b %Y")
    st.dataframe(show.round(2), hide_index=True, **STRETCH)


def flow_panel(sym: str, res: dict, tf: str, kp: str = "flow"):
    """Search / Full Analysis: volume profile + footprint + order flow + named big-player zones for every strategy and time frame."""
    d = res["_d"]
    if not bool(d["HAS_VOL"].iloc[-1]):
        st.info("This instrument has no traded volume (index / fund), so volume-profile and order-flow analysis is not available. NAV / price-zone views are shown elsewhere.")
        return
    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    with c1:
        intraday_on = st.checkbox("Include intraday footprint (15-min bars, last 5 sessions)", value=tf in ("1 Day", "5 Trading Days"), key=f"{kp}_intr")
    with c2:
        show_inf = st.checkbox("Show inferred (anonymous) zones", value=True, key=f"{kp}_inf")
    with c3:
        st.caption(f"Strategy view: **{STYLE_OF.get(tf, '')}** · {tf}")
    with st.spinner("Building volume profile, footprint and big-player zones…"):
        fm, dstat = _get_map(sym, res, kp, intraday_on)
    v = fm["views"][tf]
    n_named = fm["n_named"]
    st.caption(f"Evidence: {n_named} named / disclosed anchor(s) + {int((fm['anchors']['Grade'] == 0).sum())} inferred zone(s)" + (f" · deals source: {dstat}" if dstat else "")
               + " · buy / sell split of every bar is ESTIMATED (Bulk Volume Classification), not tick-level order flow.")

    tabs = st.tabs(["🏦 Buy side / Sell side zones", "📊 Volume profile", "👣 Footprint & order flow", "🧭 Strategy × time-frame"])
    # ---- tab 1 ---------------------------------------------------------------------
    with tabs[0]:
        h1, h2 = st.columns(2)
        with h1:
            _hero(v, "BUY")
        with h2:
            _hero(v, "SELL")
        st.plotly_chart(price_with_zones(d, fm, tf), key=f"{kp}_pz", **STRETCH)
        a1, a2 = st.columns(2)
        with a1:
            st.markdown("**🟢 Buy side - who put money in, at what price, since when**")
            _anchor_table(fm["anchors"], "BUY", show_inf)
        with a2:
            st.markdown("**🔴 Sell side - who sold / supplies, at what price, since when**")
            _anchor_table(fm["anchors"], "SELL", show_inf)
        if fm["holders"]:
            with st.expander("Named holders whose entry price is not visible (first month of an uploaded AMC file)"):
                st.dataframe(pd.DataFrame(fm["holders"]).assign(Month=lambda x: x["Month"].dt.strftime("%b %Y")), hide_index=True, **STRETCH)
        u, dn = st.columns(2)
        with u:
            st.markdown(f"**⬆ Up / buy-side reach within {v['n']} sessions**")
            st.dataframe(pd.DataFrame(v["up"]), hide_index=True, **STRETCH)
            if v["up_levels"]:
                st.dataframe(pd.DataFrame(v["up_levels"]), hide_index=True, **STRETCH)
        with dn:
            st.markdown(f"**⬇ Down / sell-side reach within {v['n']} sessions**")
            st.dataframe(pd.DataFrame(v["down"]), hide_index=True, **STRETCH)
            if v["down_levels"]:
                st.dataframe(pd.DataFrame(v["down_levels"]), hide_index=True, **STRETCH)
        st.caption("Touch probability = how often this stock's price touched that distance within the horizon in its own history under the stated condition (shrunk toward its unconditional frequency). "
                   "It is a measured frequency, not a forecast guarantee. Named rows are exact only for disclosed deals; monthly / quarterly rows use that period's volume-weighted price band as the cost estimate.")
    # ---- tab 2 ---------------------------------------------------------------------
    with tabs[1]:
        win = st.selectbox("Profile window (matches a strategy)", FE.HORIZONS, index=FE.HORIZONS.index(tf), key=f"{kp}_pw",
                           format_func=lambda x: f"{x} · {STYLE_OF.get(x, '')} · last {FE.PROFILE_LOOKBACK[x]} sessions")
        p = fm["profiles"].get(win)
        if not p:
            st.info("Not enough data for a profile in this window.")
        else:
            m = st.columns(5)
            m[0].metric("Point of control", _p(p["poc"]))
            m[1].metric("Value area high", _p(p["vah"]))
            m[2].metric("Value area low", _p(p["val"]))
            m[3].metric("High-volume nodes", len(p["hvn"]))
            m[4].metric("Low-volume pockets", len(p["lvn"]))
            st.plotly_chart(profile_figure(p, fm["ltp"], fm["anchors"], title=f"Volume at price · last {p['bars']} sessions ({_d(p['start'])} → {_d(p['end'])})"), key=f"{kp}_pf", **STRETCH)
            st.caption("Left: estimated buy (green) vs sell (red) volume at each price. Right: delta (buy − sell). POC = most traded price; value area = 70% of volume. "
                       "High-volume nodes tend to act as support / resistance; low-volume pockets are where price usually moves fast.")
            lv = pd.DataFrame({"Type": ["High-volume node"] * len(p["hvn"]) + ["Low-volume pocket"] * len(p["lvn"]), "Price": [round(x, 2) for x in p["hvn"] + p["lvn"]]})
            lv["Distance %"] = ((lv["Price"] / fm["ltp"] - 1) * 100).round(2)
            if len(lv):
                st.dataframe(lv.sort_values("Price"), hide_index=True, **STRETCH)
    # ---- tab 3 ---------------------------------------------------------------------
    with tabs[2]:
        cv = fm["cvd"]
        m = st.columns(4)
        m[0].metric("Order-flow state", cv["state"])
        m[1].metric("Delta share (20d)", f"{cv['delta_share_20']:+.1f}%")
        m[2].metric("Delta share (5d)", f"{cv['delta_share_5']:+.1f}%")
        m[3].metric("CVD vs price", cv["divergence"].split(" (")[0].title() + " divergence" if cv["divergence"] else "Confirming")
        if cv["divergence"]:
            st.warning(f"Divergence: {cv['divergence']}.")
        st.plotly_chart(cvd_figure(cv, d), key=f"{kp}_cvd", **STRETCH)
        imb = fm["imbalances"].get(tf) or []
        if imb:
            st.markdown("**Price-level imbalances (footprint view) in this strategy's window**")
            idf = pd.DataFrame(imb)
            idf["zone"] = idf.apply(lambda r: f"{r['low']:,.2f}-{r['high']:,.2f}", axis=1)
            st.dataframe(idf[["side", "zone", "stacked", "ratio", "volume"]].rename(columns={"side": "Dominant side", "zone": "Price zone", "stacked": "Stacked (2+ levels)",
                                                                                              "ratio": "Buy/Sell ratio", "volume": "Volume"}).round(2), hide_index=True, **STRETCH)
        if fm["absorption"]:
            st.markdown("**Absorption bars** (heavy volume, little price progress - passive buyers / sellers defending a level)")
            adf = pd.DataFrame(fm["absorption"])
            adf["date"] = pd.to_datetime(adf["date"]).dt.strftime("%d %b %Y")
            st.dataframe(adf.rename(columns={"date": "Date", "side": "Passive side", "low": "Low", "high": "High", "volume_x": "Volume x avg"}).round(2), hide_index=True, **STRETCH)
        sessions = (fm.get("intraday") or {}).get("15m") or []
        st.markdown("**Intraday footprint - last sessions (15-minute bars)**")
        if sessions:
            tbl = pd.DataFrame([{"Session": s["date"].strftime("%d %b %Y"), "Open": s["open"], "High": s["high"], "Low": s["low"], "Close": s["close"],
                                 "Volume": s["volume"], "Est. delta %": s["delta_pct"], "POC": s["poc"], "VAH": s["vah"], "VAL": s["val"],
                                 "Imbalance zones": ", ".join(f"{i['side'][0]} {i['low']:,.1f}-{i['high']:,.1f}{'*' if i['stacked'] else ''}" for i in s["imbalances"])} for s in sessions])
            st.dataframe(tbl.round(2), hide_index=True, **STRETCH)
            last = sessions[-1]
            st.plotly_chart(profile_figure(last["profile"], last["close"], None, height=340, title=f"Latest session footprint · {last['date']:%d %b %Y}"), key=f"{kp}_ifp", **STRETCH)
            st.caption("* = stacked imbalance (2+ adjacent price levels dominated by one side). Delta is estimated from 15-minute bars.")
        else:
            st.info("Intraday bars are not available right now (market data feed, or the checkbox above is off).")
        st.caption("True footprint / order-flow charts need tick-level bid-ask prints, which free sources do not provide. This panel estimates the split with Bulk Volume Classification on OHLCV bars.")
    # ---- tab 4 ---------------------------------------------------------------------
    with tabs[3]:
        rows = []
        for lab in FE.HORIZONS:
            w = fm["views"][lab]
            s0 = w["support"][0] if w["support"] else None
            r0 = w["resistance"][0] if w["resistance"] else None
            rows.append({"Strategy": w["style"], "Time frame": lab, "Bias": w["bias"],
                         "Buy-side support": f"{s0['Participant'].split(' (')[0]} {s0['Price low']:,.0f}-{s0['Price high']:,.0f} since {_d(s0['Since'], '%d %b %y')}" if s0 else "-",
                         "Sell-side supply": f"{r0['Participant'].split(' (')[0]} {r0['Price low']:,.0f}-{r0['Price high']:,.0f} since {_d(r0['Since'], '%d %b %y')}" if r0 else "-",
                         "⬆ 50% / 25%": f"{w['up50']:,.2f} ({w['up50_pct']:+.1f}%) / {w['up25']:,.2f} ({w['up25_pct']:+.1f}%)",
                         "⬇ 50% / 25%": f"{w['down50']:,.2f} ({w['down50_pct']:+.1f}%) / {w['down25']:,.2f} ({w['down25_pct']:+.1f}%)", "Samples": w["samples_up"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
        st.caption("Each row uses its own volume-profile window and its own horizon (sqrt-time ATR units). Pick the row that matches your strategy: Intraday = 1 Day, Short Swing = 5 Trading Days, "
                   "F&O = 2 Weeks, Swing = 2-5 Weeks / 1 Month, Positional = 3 Months, Long Term = 6 Months+.")


# ------------------------------------------------------------------------------
# Mutual fund panel
# ------------------------------------------------------------------------------
def _match_scheme(name, mf):
    toks = set(re.findall(r"[a-z0-9]+", name.lower())) - {"fund", "plan", "growth", "direct", "regular", "option"}
    best, score = None, 0.0
    for sc in mf["Scheme"].dropna().unique():
        t2 = set(re.findall(r"[a-z0-9]+", str(sc).lower())) - {"fund", "plan", "growth", "direct", "regular", "option"}
        if t2 and toks:
            j = len(toks & t2) / len(toks | t2)
            if j > score:
                best, score = sc, j
    return best if score >= 0.5 else None


def mf_flow_panel(res: dict, tf: str, kp: str = "mfflow"):
    navs = res.get("navs")
    if navs is None or len(navs) < 60:
        return
    zones = FE.nav_zones(navs, {"1 Month": 21, "3 Months": 63, "6 Months+": 252})
    st.markdown("**🧺 NAV acceptance zones (where unit-holders' average NAV sits) - and since when**")
    rows = [{"Window": k, "Acceptance zone": f"{z['low']:,.2f}-{z['high']:,.2f}", "Most-time NAV": round(z["poc"], 2), "NAV now": round(z["nav"], 2),
             "State": z["state"], "In this state since": _d(z["since"]), "Days": z["days_in_state"], "% days inside zone": z["pct_days_in_zone"]} for k, z in zones.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
    fl = FE.flow_light(res["_d"], res["_sc"])
    if fl.get("ok"):
        hz = pd.DataFrame([{"Strategy": STYLE_OF[k], "Time frame": k, "Bias": v["bias"], "⬆ 50% NAV": f"{v['up50']:,.2f} ({v['up50_pct']:+.1f}%)", "⬆ 25% NAV": f"{v['up25']:,.2f} ({v['up25_pct']:+.1f}%)",
                            "⬇ 50% NAV": f"{v['down50']:,.2f} ({v['down50_pct']:+.1f}%)", "⬇ 25% NAV": f"{v['down25']:,.2f} ({v['down25_pct']:+.1f}%)", "Samples": v["samples"]}
                           for k, v in fl["hz"].items() if k != "1 Day"])
        st.markdown("**⬆⬇ NAV reach by time frame (measured touch frequency)**")
        st.dataframe(hz, hide_index=True, **STRETCH)
    mf = st.session_state.get("inst_upload_mf")
    st.markdown("**🏦 What this scheme's fund house is buying / selling (from uploaded AMC portfolio files)**")
    if mf is None or len(mf) == 0:
        st.info("Mutual funds have no traded volume and the unit-holder register is not published, so there is no 'big player price zone' for the NAV itself. "
                "Upload the AMC monthly portfolio on the 🏛️ Institutional Holdings page to see which stocks this scheme added or cut, in ₹ Cr, and since which month.")
        return
    sch = _match_scheme(res.get("Fund", ""), mf)
    if not sch:
        st.info("No uploaded portfolio sheet matches this scheme's name. Upload that fund house's monthly portfolio file (the sheet name should contain the scheme name).")
        return
    ch = IE.mf_changes(mf[mf["Scheme"] == sch])
    st.caption(f"Matched uploaded sheet: {sch}")
    if len(ch):
        a, b = st.columns(2)
        with a:
            st.markdown("**🟢 Added / new**")
            st.dataframe(ch[ch["Action"].isin(["ADDED", "NEW"])].head(15), hide_index=True, **STRETCH)
        with b:
            st.markdown("**🔴 Trimmed / exited**")
            st.dataframe(ch[ch["Action"].isin(["TRIMMED", "EXITED"])].head(15), hide_index=True, **STRETCH)
