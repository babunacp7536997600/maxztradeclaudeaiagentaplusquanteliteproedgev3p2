"""
Trader Dashboard Pro - Streamlit entry point.

Pages (nothing from v1 was removed):
  🏠 Market & FII Radar · ⭐ Watchlist & Pinned · 🔍 Search & Multi-TF Engine · 🎯 Stocks (High Conviction)
  💼 Mutual Funds (Ranked) · 🤖 AI Quant Copilot · 📰 News & Forex Factory · 🧪 Validation & Reliability · 🧪 Performance Lab
  🏛️ Institutional Holdings (named big players, funds, hold windows) · 🧠 AI Precision Agent (gated picks + verification)
  Volume profile / footprint / order-flow / named big-player zones appear in the Stocks, Mutual Funds and Search pages.

  🧭 Unified Confluence (Trader Dashboard tier + Quant Screener checks must agree) · 📊 Quant Screener (live charts, signal box, order blocks, engines, finder)
  🔄 RRG (Relative Rotation Graph: sectors / industries / indices / NSE+BSE stocks / mutual funds on 1 min .. 6 months+, 4-quadrant tails, prediction)

Only the page you open is executed (v1 ran all 7 tabs on every click), so the app feels much faster on a phone.
"""
import json
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Trader Dashboard | Pro Stock, MF & AI Terminal", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")

import agent_ui  # noqa: E402
import copilot as C  # noqa: E402
import data as D  # noqa: E402
import engine as E  # noqa: E402
import flow_ui  # noqa: E402
import inst_data as ID  # noqa: E402
import inst_ui  # noqa: E402
import macro as M  # noqa: E402
import confluence  # noqa: E402
import quant_screener as QS  # noqa: E402
import rrg_ui  # noqa: E402
import store  # noqa: E402
import pro_ui  # noqa: E402
import ui  # noqa: E402
import validation as V  # noqa: E402
from knowledge import BENCH, IX, MFU, UNI  # noqa: E402

H, esc, STRETCH = ui.H, ui.esc, ui.STRETCH
ui.inject_css()
ui.init_state()

PAGES = ["🏠 Market & FII Radar", "⭐ Watchlist & Pinned", "🔍 Search & Multi-TF Engine", "🎯 Stocks (High Conviction)",
         "💼 Mutual Funds (Ranked)", "🤖 AI Quant Copilot", "📰 News & Forex Factory", "🧪 Validation & Reliability",
         "🧪 Performance Lab", "🏛️ Institutional Holdings", "🧠 AI Precision Agent", "🧭 Unified Confluence", "📊 Quant Screener",
         "🔄 RRG (Relative Rotation)"]
PRO_PAGES = ["🚀 Action Board", "🔬 Stock X-Ray", "🌡️ Regime & NSE Data", "🧮 Risk & Portfolio", "📒 Journal & Scoreboard", "🧪 Edge Labs", "🔔 Alerts & Automation"]
NAV = PRO_PAGES + PAGES          # PAGES keeps its original indices (other code refers to PAGES[9] etc.)
TF_DESC = {"1 Day": "same-day setups (exit by 3:15 PM)", "5 Trading Days": "short swing - 5 trading days (1 week)", "2 Weeks": "about 10 trading days",
           "2-5 Weeks": "swing - 2 to 5 weeks", "1 Month": "about 21 trading days", "3 Months": "positional - 2 to 3 months", "6 Months+": "long term - 6 months or more"}


def cache_buster():
    st.cache_data.clear()
    st.rerun()


# ==============================================================================
# Shared: picking the best N setups, grouped by expected move
# ==============================================================================
def pick_banded(rows, side, thr, edges, per_band=8, min_total=6):
    """
    rows = [(key, res, tf_row)].  For each expected-move band (3 sections) keep up to `per_band` setups that clear `thr`.
    If fewer than `min_total` clear it overall, top up with the next-best signals (flagged as lower conviction).
    """
    cand = sorted([r for r in rows if r[2]["signal"] == side], key=lambda r: -r[2]["prob"])
    ok = []
    for b in range(3):
        ok += [r for r in cand if r[2]["prob"] >= thr and E.band_of(r[2]["exp_pct"], edges) == b][:per_band]
    ok.sort(key=lambda r: -r[2]["prob"])
    n_ok = len(ok)
    fill = [r for r in cand if r[2]["prob"] < thr][: max(0, min_total - n_ok)]
    return ok + fill, n_ok


def tier_caption(cal, tf):
    """One-line measured performance of every tier for the chosen horizon (pooled over the universe)."""
    try:
        t = cal[tf]["tier"]
    except Exception:
        return
    parts = []
    for side in ("BUY", "SELL"):
        bits = []
        for name in ("A+", "A", "B", "ALL"):
            rate, n, _ = t[side][name]
            bits.append(f"{name} {rate:.1f}% (n={n:,})" if rate is not None else f"{name} -")
        parts.append(f"**{side}:** " + " · ".join(bits))
    base = cal[tf]["base_up"]
    st.caption(f"Measured hit-rate by confirmation tier for **{tf}** (market base-rate: up {base:.1f}% / down {100 - base:.1f}%) - " + "  |  ".join(parts))


def aplus_radar(rows, card_fn, kp, cal=None, tf=None, funds=False):
    """Every Tier A+ idea (all 8 confirmations agree) for the chosen horizon, regardless of the probability slider."""
    ap = sorted([r for r in rows if r[2]["tier"] == "A+"], key=lambda r: (-int(r[2]["aplus_verified"]), -r[2]["prob"]))
    st.markdown(f"## ✦ A+ radar - the rare {'funds' if funds else 'setups'} where all 8 confirmations agree")
    if cal is not None:
        tier_caption(cal, tf)
    if not ap:
        st.info("Abhi koi A+ setup nahi hai - ye normal hai. A+ jaanbujhkar kam aata hai; ek mahine me gine-chune hi mil sakte hain.")
        return
    ver = sum(1 for r in ap if r[2]["aplus_verified"])
    ui.kind_note(f"{len(ap)} A+ idea(s). '✓ edge verified' means the measured A+ hit-rate beat both the market base-rate (+3 pts) and the average signal (+1 pt); "
              f"{ver} of {len(ap)} carry that badge. Unverified A+ is still just a strong-looking signal - see the Validation page.")
    cols = st.columns(3)
    for j, r in enumerate(ap[:9]):
        with cols[j % 3]:
            card_fn(r, j + 1, f"{kp}_ap_{j}", False)


def render_banded(chosen, n_ok, edges, titles, card_fn, kp, side, thr):
    ui.lowconf_note(n_ok, len(chosen), thr, side)
    ranks = {r[0]: i + 1 for i, r in enumerate(chosen)}
    for b, title in enumerate(titles):
        items = [r for r in chosen if E.band_of(r[2]["exp_pct"], edges) == b]
        H(f'<div class="band-head"><b>{esc(title[0])}</b><span>{esc(title[1])} · {len(items)} {"setup" if len(items) == 1 else "setups"}</span></div>')
        if not items:
            st.caption("No qualifying setups in this expected-move band right now.")
            continue
        cols = st.columns(3)
        for j, r in enumerate(items):
            with cols[j % 3]:
                card_fn(r, ranks[r[0]], f"{kp}_{side}_{b}_{j}", r[0] in [c[0] for c in chosen[n_ok:]])


# ==============================================================================
# PAGE 1 - Market & FII radar
# ==============================================================================
def page_market():
    ms = ui.market_now()
    try:
        x = D.idx()
        if not x.empty:
            cols = st.columns(4)
            for i, k in enumerate(list(IX)):
                if k in x.columns:
                    cols[i].metric(IX[k], f"{x[k].iloc[-1]:,.1f}", f"{(x[k].iloc[-1] / x[k].iloc[-2] - 1) * 100:+.2f}%")
    except Exception:
        pass

    ui.banner("⚡", "Institutional FII / FPI & DII money-flow radar", "Cash-market flows, streaks and cumulative totals (provisional exchange data).")
    flows_df, src = D.flows()
    live = D.flows_live(src)
    if not live:
        st.warning("Live FII/DII sources are unreachable right now - the flow numbers below are ILLUSTRATIVE placeholders, not real data.")
    L = None
    if flows_df is not None and len(flows_df) > 0:
        L = flows_df.iloc[0]
        dt = f"{L.Date:%d %b %Y}"
        c1, c2, c3 = st.columns(3)
        c1.metric(f"FII / FPI net ({dt})", f"₹{L['FII Net']:,.0f} Cr", "Inflow 🟢" if L["FII Net"] >= 0 else "Outflow 🔴")
        c2.metric(f"DII net ({dt})", f"₹{L['DII Net']:,.0f} Cr", "Inflow 🟢" if L["DII Net"] >= 0 else "Outflow 🔴")
        c3.metric("Combined institutional net", f"₹{L['FII Net'] + L['DII Net']:,.0f} Cr")
        f_streak = sum(1 for v in flows_df["FII Net"] if (v > 0) == (flows_df["FII Net"].iloc[0] > 0))
        d_streak = sum(1 for v in flows_df["DII Net"] if (v > 0) == (flows_df["DII Net"].iloc[0] > 0))
        st.info(f"📊 **Institutional trend:** FII in **{'Buying 🟢' if flows_df['FII Net'].iloc[0] > 0 else 'Selling 🔴'} streak for {f_streak} sessions** | "
                f"DII in **{'Buying 🟢' if flows_df['DII Net'].iloc[0] > 0 else 'Selling 🔴'} streak for {d_streak} sessions** (source: {src})")
        cum = []
        for lb, k in [("1 Day", 1), ("5 Sessions (1 Week)", 5), ("21 Sessions (1 Month)", 21), ("Last 30 Sessions", min(30, len(flows_df)))]:
            if k <= len(flows_df):
                f_net, d_net = round(flows_df.head(k)["FII Net"].sum()), round(flows_df.head(k)["DII Net"].sum())
                cum.append({"Period": lb, "FII Net (₹ Cr)": f_net, "DII Net (₹ Cr)": d_net, "Total Net (₹ Cr)": f_net + d_net,
                            "Market Sentiment Bias": "Bullish 🟢" if f_net + d_net > 0 else "Defensive / Bearish 🔴"})
        st.dataframe(pd.DataFrame(cum), hide_index=True, **STRETCH)
        st.bar_chart(flows_df.head(20).set_index("Date")[["FII Net", "DII Net"]].sort_index(), **STRETCH)

    # ---------------------------------------------------------------- sector / stock radar
    st.button("🏛️ Which FII / FPI / MF house / DII is buying or selling what, how much, and for how long → open Institutional Holdings",
              key="goto_inst", on_click=ui.go_to, args=(PAGES[9],))
    ui.banner("🎯", "Where big players are deploying money - sectors & stocks, with Buy / Sell probability",
              "For the flow date above: which sectors and stocks look accumulated vs distributed, for 1 Day → 6 Months+.")
    with st.spinner("Scanning the stock universe (first load takes a little while)…"):
        scan = D.scan_master()
    fpi_df, periods, _ = D.fpi_sector()
    if not D.fpi_live(periods):
        st.warning("NSDL sector report unreachable - sector flow component is ILLUSTRATIVE; price/volume footprint below is still computed from live prices.")
    if not scan["results"]:
        st.error("Stock price data load nahi ho paya (Yahoo Finance unreachable). 'Refresh Terminal' dabakar dobara try karein.")
    else:
        mx = D.build_inst_matrix(scan, flows_df, fpi_df)
        hz = st.radio("Prediction horizon", list(D.INST_HORIZONS), horizontal=True, index=1, key="inst_hz")
        tilt = mx["tilt"][hz]
        if L is not None:
            st.caption(f"Flow date {L.Date:%d %b %Y} · FII {L['FII Net']:+,.0f} Cr · DII {L['DII Net']:+,.0f} Cr → market tilt {tilt:+.1f} pts on every sector score "
                       f"(score = {int(D._W[hz][0] * 100)}% price confluence + {int(D._W[hz][1] * 100)}% volume/money-flow footprint + {int(D._W[hz][2] * 100)}% NSDL sector flow & FII/DII tilt).")
        sd = mx["sector"][hz]
        cols = ["Rank", "Sector", "FPI Net (Rs Cr, NSDL)", "Flow bias", "Footprint (CMF avg)", "Buy %", "Sell %", "Conviction %", "Verdict", "Top BUY stocks", "Top SELL stocks"]
        st.dataframe(sd[cols], hide_index=True, column_config={
            "Buy %": st.column_config.ProgressColumn("Buy %", min_value=0, max_value=100, format="%d%%"),
            "Sell %": st.column_config.ProgressColumn("Sell %", min_value=0, max_value=100, format="%d%%"),
            "Conviction %": st.column_config.NumberColumn("Conviction %", format="%d%%")}, **STRETCH)

        sec_sel = st.selectbox("Sector drill-down (stocks inside the sector)", list(sd["Sector"]), key="inst_sec")
        stk = mx["stock"][hz]
        stk = stk[stk["Sector"] == sec_sel].copy()
        piv = pd.DataFrame({h: mx["stock"][h].set_index("Stock")["Buy %"] for h in D.INST_HORIZONS})
        stk = stk.merge(piv.add_prefix("Buy% ").reset_index(), on="Stock", how="left")
        show = ["Stock", "Name", "Buy %", "Sell %", "Footprint", "CMF", "Vol x", "1D %", "Calibrated tech prob", "Status", "LTP", "Entry", "Target", "Stop"] + [f"Buy% {h}" for h in D.INST_HORIZONS]
        st.dataframe(stk[show], hide_index=True, **STRETCH)

        st.markdown("**🔮 Forward predictive matrix (live)**")
        rows = []
        style = {"1 Day": "Intraday: buy 15-min breakout above day open, exit by 3:15 PM.", "1 Week": "Short swing (2-5 days): buy pull-backs to EMA9/21.",
                 "1 Month": "Swing / positional: buy above SMA50, trail below EMA21.", "3 Months": "Accumulate on dips; stay above SMA50.",
                 "6 Months+": "Core portfolio building; add on corrections, hold above SMA200."}
        for h in D.INST_HORIZONS:
            s_ = mx["sector"][h]
            if not len(s_):
                continue
            top, bot = s_.iloc[0], s_.iloc[-1]
            rows.append({"Horizon": h, "Accumulation sector": top["Sector"], "Top BUY stocks": top["Top BUY stocks"], "Buy probability": f"{top['Buy %']}%",
                         "Distribution sector": bot["Sector"], "Top SELL stocks": bot["Top SELL stocks"], "Sell probability": f"{bot['Sell %']}%",
                         "Institutional action": f"{top['Flow bias']} flow, footprint {top['Footprint (CMF avg)']:+.2f}. " + style[h],
                         "_c": max(top["Buy %"], bot["Sell %"])})
        fm = pd.DataFrame(rows)
        fm["Conviction rank"] = [f"#{int(r) + 1} ({c}%)" for r, c in zip(fm["_c"].rank(ascending=False, method="first") - 1, fm["_c"])]
        st.dataframe(fm.drop(columns=["_c"]), hide_index=True, **STRETCH)

        fp = D.todays_footprint(scan)
        st.markdown("**👣 Today's inferred big-player footprint (volume surge ≥1.5x with a ≥0.8% move)**")
        if len(fp):
            st.dataframe(fp, hide_index=True, **STRETCH)
        else:
            st.caption("No stock shows a decisive volume-surge footprint in the latest session.")
        st.caption("Stock-level FII/DII buying is NOT published daily. Sector flows come from NSDL (fortnightly); stock-level accumulation/distribution is inferred from price × volume "
                   "(CMF, OBV, volume surges). Treat as a research lens, not a disclosure.")

    # ---------------------------------------------------------------- NSDL, deals, sectors
    if fpi_df is not None and not fpi_df.empty:
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown("**NSDL sector depository net investment (₹ Crore)**")
            st.dataframe(fpi_df.sort_values("Latest Fortnight", ascending=False), hide_index=True, **STRETCH)
        with c2:
            st.markdown("**Institutional net sector flows**")
            st.bar_chart(fpi_df.set_index("Sector")["Latest Fortnight"], **STRETCH)

    st.markdown("**🤝 Big players' bulk & block deals (high-volume transactions)**")
    deals, dlive = D.bulk_deals()
    if dlive and len(deals):
        st.dataframe(deals.head(15), hide_index=True, **STRETCH)
    else:
        st.warning("NSE deals feed unreachable from this server - showing an ILLUSTRATIVE sample only.")
        st.dataframe(pd.DataFrame([
            {"Date": datetime.today().strftime("%d-%b-%Y"), "Symbol": "TRENT", "Client": "Societe Generale", "Buy/Sell": "BUY", "Qty": "450,000", "Avg Price": "₹3,075.00"},
            {"Date": datetime.today().strftime("%d-%b-%Y"), "Symbol": "KOTAKBANK", "Client": "Morgan Stanley Asia", "Buy/Sell": "BUY", "Qty": "1,200,000", "Avg Price": "₹462.50"},
            {"Date": datetime.today().strftime("%d-%b-%Y"), "Symbol": "TMPV", "Client": "Vanguard Emerging Mkts", "Buy/Sell": "SELL", "Qty": "890,000", "Avg Price": "₹278.20"}]),
            hide_index=True, **STRETCH)

    st.markdown("**⚡ 6-month sector momentum & relative strength**")
    sec_df = D.sectors()
    if not sec_df.empty:
        c1, c2 = st.columns([3, 2])
        with c1:
            st.dataframe(sec_df, hide_index=True, **STRETCH)
        with c2:
            st.bar_chart(sec_df.set_index("Sector")["1M %"], **STRETCH)


# ==============================================================================
# PAGE 2 - Watchlist & pinned
# ==============================================================================
def page_watchlist():
    ui.banner("⭐", "My persistent watchlist & pinned assets", "Live price, signal, probability, status, target and stop for everything you track.")
    wl = st.session_state.watchlist_data
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        new_item = st.text_input("Add to watchlist (stock symbol or mutual-fund name)", placeholder="e.g. INFY, TATAMOTORS, HDFC Mid Cap", key="wl_new")
    with c2:
        item_type = st.selectbox("Asset type", ["Stock / Index", "Mutual Fund"], key="wl_type")
    with c3:
        st.write("")
        if st.button("➕ Add asset", key="wl_add", **STRETCH) and new_item.strip():
            is_f = item_type == "Mutual Fund"
            ui.set_watch(new_item.strip() if is_f else new_item.strip().upper(), True, is_f)
            st.rerun()

    tf = st.radio("Show signals for horizon", E.TF_LABELS, horizontal=True, index=1, key="wl_tf")
    ms = ui.market_now()
    scan = D.scan_master()["results"]
    stocks = wl.get("stocks", [])
    st.markdown(f"#### 📈 Watchlist stocks ({len(stocks)})  {ui.live_chip(ms)}", unsafe_allow_html=True)
    if stocks:
        rows = []
        for sym in stocks:
            res = scan.get(sym) or D.stock_full(D.resolve(sym))
            if not res:
                rows.append({"Stock": sym, "LTP": "n/a"})
                continue
            t = ui.priced(res["tf"][tf])
            rows.append({"Stock": sym, "Pinned": "📌" if sym in wl.get("pinned", []) else "", "LTP": f"₹{res['price']:,.2f}", "1D": f"{res['chg']:+.2f}%",
                         "Signal": t["signal"], "Tier": t["tier"], "Buy %": f"{t['buy_prob']}%", "Sell %": f"{t['sell_prob']}%", "Probability": f"{t['prob']}%", "Status": t["status"],
                         "Entry": t["entry"], "Target": t["target"], "Stop": t["stop"], "Candle": res["pattern"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
        a, b, c = st.columns(3)
        with a:
            sel_open = st.selectbox("Open full analysis", stocks, key="wl_open")
            if st.button("🔍 Full analysis", key="wl_open_btn", type="primary"):
                ui.reset_dialog_state()
                ui.open_detail("stock", sel_open, tf)
        with b:
            sel_remove = st.selectbox("Remove stock", ["Select stock..."] + stocks, key="wl_rm")
            if st.button("🗑️ Remove stock", key="wl_rm_btn") and sel_remove != "Select stock...":
                ui.toggle_watchlist(sel_remove, False)
        with c:
            sel_pin = st.selectbox("Toggle pin", ["Select stock..."] + stocks, key="wl_pin")
            if st.button("📌 Toggle pin", key="wl_pin_btn") and sel_pin != "Select stock...":
                ui.toggle_pin(sel_pin)
    else:
        st.info("Watchlist me koi stock nahi hai. Upar se add karein ya kisi card ke ⭐ button se.")

    funds = wl.get("funds", [])
    st.markdown("---")
    st.markdown(f"#### 💼 Watchlist mutual funds ({len(funds)})")
    mf_tf = tf if tf != "1 Day" else "5 Trading Days"
    for i, fn in enumerate(funds):
        hit = D.resolve_mf(fn)
        r = D.mf_full(hit[0]) if hit else None
        a, b, c, d_, e = st.columns([3.2, 1.6, 1, 1, 1])
        with a:
            if r:
                t = ui.priced(r["tf"][mf_tf])
                st.markdown(f"**{hit[1]}**  \nNAV ₹{r['nav']:,.3f} ({r['chg']:+.2f}%) · {t['signal']} {t['prob']}% · tier {t['tier']} · {t['status']}")
            else:
                st.markdown(f"**{fn}**  \n_NAV data unavailable_")
        with b:
            if r:
                tt = ui.priced(r["tf"][mf_tf])
                st.caption(f"Target NAV {tt['target']:,.2f}  \nStop NAV {tt['stop']:,.2f}")
        with c:
            if st.button("📊 Analysis", key=f"wlf_an_{i}", **STRETCH) and hit:
                ui.reset_dialog_state()
                ui.open_detail("mf", hit[0], mf_tf)
        with d_:
            if st.button("📌 Pinned" if fn in wl.get("pinned", []) else "📌 Pin", key=f"wlf_pin_{i}", **STRETCH):
                ui.toggle_pin(fn)
        with e:
            if st.button("🗑️ Remove", key=f"wlf_rm_{i}", **STRETCH):
                ui.toggle_watchlist(fn, True)
    if not funds:
        st.info("Watchlist me koi Mutual Fund nahi hai. Kisi MF card par ⭐ Watch dabayein.")

    st.markdown("---")
    with st.expander("💾 Backup / restore (important on Streamlit Cloud)"):
        st.caption("On Streamlit Community Cloud the server disk resets when the app restarts, so keep a backup. Download the file and upload it again whenever needed "
                   "(or commit `user_watchlist.json` to your GitHub repo).")
        st.download_button("⬇️ Download watchlist.json", json.dumps(store.normalise(wl), indent=2), "user_watchlist.json", "application/json", key="wl_dl")
        up = st.file_uploader("Restore from watchlist.json", type=["json"], key="wl_up")
        if up is not None and st.button("Apply restore", key="wl_apply"):
            try:
                st.session_state.watchlist_data = store.normalise(json.load(up))
                store.save(st.session_state.watchlist_data)
                st.success("Watchlist restored.")
                st.rerun()
            except Exception:
                st.error("Invalid JSON file.")


# ==============================================================================
# PAGE 3 - Search
# ==============================================================================
def page_search():
    ui.banner("🔍", "Deep asset analysis & multi-timeframe candlestick engine",
              "Any stock, index or mutual fund: Buy/Sell probability, entry / target / stop / exit, candle pattern, strategy, news impact, big-player zones.")
    c1, c2 = st.columns([3, 1])
    with c1:
        query = st.text_input("Search asset (stock, index, sector, or mutual fund)", value=st.session_state.selected_stock,
                              placeholder="e.g. RELIANCE, TCS, NIFTY, BANKNIFTY, Parag Parikh Flexi Cap", key="srch_q")
    with c2:
        stype = st.radio("Asset class", ["Stock / Index", "Mutual Fund"], horizontal=True, key="srch_type")
    if not query:
        return
    ql = query.lower()
    if stype == "Mutual Fund" or any(w in ql for w in ("fund", "direct", "growth")):
        schemes = D.mf_find(query)[:30]
        if not schemes:
            st.warning("Koi mutual fund nahi mila. AMC aur category likhein (e.g. 'Parag Parikh Flexi' ya 'HDFC Mid Cap').")
            return
        schemes.sort(key=lambda x: ("direct" not in x[1].lower(), "growth" not in x[1].lower()))
        names = dict(schemes)
        code = st.selectbox("Select mutual fund scheme", [x[0] for x in schemes], format_func=lambda c: names[c], key="srch_mf_pick")
        ui.mf_detail(code, names[code], kp="srch_mf")
    else:
        ui.stock_detail(query, kp="srch")


# ==============================================================================
# PAGE 4 - Stocks
# ==============================================================================
def page_stocks():
    ms = ui.market_now()
    prof = ui.profile_name()
    c1, c2, c3 = st.columns([3, 1.4, 1.3])
    with c1:
        view = st.radio("Filter setups by", ["Trading style", "Timeframe horizon"], horizontal=True, key="stk_view")
    with c2:
        cat = st.selectbox("Market category", ["All Categories"] + list(UNI), key="stk_cat")
    with c3:
        thr = st.slider("Min probability %", 50, 90, 70, 1, key="stk_thr")
    if view == "Trading style":
        style = st.radio("Style", ["Short Swing", "Swing", "Intraday", "F&O", "Positional", "Long Term"], horizontal=True, key="stk_style")
        tf = E.STYLE_TO_TF[style]
        title = f"{style} setups"
        if style == "F&O" and cat == "All Categories":
            cat = "F&O"
    else:
        tf = st.radio("Timeframe", E.TF_LABELS, horizontal=True, index=1, key="stk_tf")
        title = f"Stock ideas - {tf}"
    strict = st.toggle("Only Tier A+ / A (strict confirmation)", value=False, key="stk_strict",
                       help="Keep only setups where at least 7 of the 8 confirmation gates agree.")
    ui.banner("⚡", title, f"Highest-conviction setups ranked by probability · {TF_DESC[tf]} · up to 8 per section; dashed cards are below {thr}% (lower conviction).")

    with st.spinner("Scanning universe and calibrating probabilities on historical hit-rates…"):
        scan = D.scan_master()
    res = scan["results"]
    if not res:
        st.error("Market data abhi load nahi ho paya (Yahoo Finance unreachable). 'Refresh Terminal' dabakar dobara try karein.")
        return
    syms = [s for s in res if cat == "All Categories" or s in set(UNI[cat].split())]
    H(f'{ui.live_chip(ms)} <span class="small-note">&nbsp;{esc(ms["detail"])} · {len(syms)} stocks scanned ({len(scan["failed"])} symbols had no data) · '
      f'Nifty regime: {"🟢 above 50-DMA" if (scan["regime"] or 0) > 0 else "🔴 below 50-DMA" if (scan["regime"] or 0) < 0 else "⚪ range-bound"} · '
      f'data as of {scan["asof"]:%d %b %Y} · plan: {esc(prof)}</span>')
    all_rows = [(s, res[s], ui.priced(res[s]["tf"][tf])) for s in syms]
    rows = [r for r in all_rows if r[2]["tier"] in ("A+", "A")] if strict else all_rows
    titles = [("Section 1 · expected move 1% - 8%", "smaller, higher-hit-rate moves"), ("Section 2 · expected move 8% - 16%", "bigger swing moves"),
              ("Section 3 · expected move above 16%", "large trend moves")]

    show_named = st.toggle("🏦 Show named big-player deals (NSE bulk/block) on cards", value=True, key="stk_named",
                           help="Adds the exact named FII / MF / DII deals (price, date, amount) next to the inferred zones. Skipped quietly if NSE is unreachable.")
    dmap, dstat = ({}, "")
    if show_named:
        with st.spinner("Loading named bulk / block deals from NSE (first load only)…"):
            dmap, dstat = ID.deal_map(180)
    if show_named:
        st.caption(f"🏦 Named deals: {len(dmap)} stocks with disclosed bulk/block deals in the last 180 days · source: {dstat}")

    def card(r, rank, kp, low):
        ui.stock_card(r[1], r[0], rank, tf, thr, kp, lowconf=low, ms=ms, t=r[2], dmap=dmap)

    kp0 = re.sub(r"\W", "", f"stk{tf}{cat}")
    aplus_radar(all_rows, card, kp0, scan["calib"], tf)
    st.markdown("---")
    for side, head in (("BUY", "🟢 Top Buy setups"), ("SELL", "🔴 Top Sell / Short / Avoid setups")):
        chosen, n_ok = pick_banded(rows, side, thr, E.STOCK_BANDS)
        st.markdown(f"## {head} - {len(chosen)} picks ({n_ok} ≥ {thr}%)")
        if not chosen:
            st.info(f"Is category / horizon me abhi koi {side} signal nahi hai.")
            continue
        render_banded(chosen, n_ok, E.STOCK_BANDS, titles, card, kp0, side, thr)
        flow_ui.picks_map(chosen, tf, f"{kp0}_{side}", dmap)
        st.markdown("---")
    st.caption("Probability = confluence score blended with the measured hit-rate of similar past signals across this universe and the stock itself. "
               "Expected move = distance to Target 1 under the selected trade plan. Click 🔍 Full Analysis for entry, exit, candles, news and big-player zones.")


# ==============================================================================
# PAGE 5 - Mutual funds
# ==============================================================================
def page_mf():
    ms = ui.market_now()
    prof = ui.profile_name()
    c1, c2, c3 = st.columns([3, 1.4, 1.3])
    with c1:
        tfs = {"5 Trading Days (Short Swing)": "5 Trading Days", "2 Weeks": "2 Weeks", "1 Month": "1 Month", "3 Months": "3 Months", "6 Months+": "6 Months+"}
        hz = st.radio("Mutual fund horizon / style", list(tfs), horizontal=True, index=2, key="mf_hz")
        tf = tfs[hz]
    with c2:
        cat = st.selectbox("Category", list(MFU) + ["All Categories (slower)"], key="mf_cat")
    with c3:
        thr = st.slider("Min probability %", 50, 90, 70, 1, key="mf_thr")
    strict = st.toggle("Only Tier A+ / A (strict confirmation)", value=False, key="mf_strict")
    ui.banner("🕒", f"Fund ideas - {hz}", f"NAV-based ranking · {TF_DESC[tf]} · peer-relative momentum, trend and volatility, calibrated on past hit-rates.")
    with st.spinner("Loading NAV histories from AMFI (mfapi.in) and scoring funds…"):
        funds = D.scan_mf_many(list(MFU) if cat.startswith("All") else [cat])
    if not funds:
        st.error("Mutual fund NAV data abhi load nahi ho paya (mfapi.in unreachable). Thodi der baad try karein.")
        return
    H(f'<span class="live-pill live-off"><i></i>NAV declared once a day</span> <span class="small-note">&nbsp;{len(funds)} funds scored · latest NAV '
      f'{max(f["nav_date"] for f in funds):%d %b %Y} · {esc(ms["detail"])} · plan: {esc(prof)}</span>')
    all_rows = [(f["code"], f, ui.priced(f["tf"][tf])) for f in funds]
    rows = [r for r in all_rows if r[2]["tier"] in ("A+", "A")] if strict else all_rows
    titles = [("Section 1 · expected move 1% - 5%", "steady"), ("Section 2 · expected move 5% - 10%", "stronger"), ("Section 3 · expected move above 10%", "high return potential")]

    def card(r, rank, kp, low):
        ui.mf_card(r[1], rank, tf, thr, kp, lowconf=low, ms=ms, t=r[2])

    kp0 = re.sub(r"\W", "", f"mf{tf}{cat}")
    aplus_radar(all_rows, card, kp0, None, tf, funds=True)
    st.markdown("---")
    for side, head in (("BUY", "🟢 Top Buy / Accumulate funds"), ("SELL", "🔴 Top Sell / Reduce funds")):
        chosen, n_ok = pick_banded(rows, side, thr, E.MF_BANDS)
        st.markdown(f"## {head} - {len(chosen)} picks ({n_ok} ≥ {thr}%)")
        if not chosen:
            st.info(f"Is category me abhi koi {side} signal nahi hai.")
            continue
        render_banded(chosen, n_ok, E.MF_BANDS, titles, card, kp0, side, thr)
        flow_ui.picks_map(chosen, tf, f"{kp0}_{side}", None, funds=True)
        st.markdown("---")
    st.caption("ℹ️ A category has a limited number of funds, and one fund cannot be both a Buy and a Sell - choose 'All Categories' for the longest lists. "
               "Mutual-fund 'strike prices' do not exist; the full analysis shows NAV zones and Up / Down NAV reach probabilities instead.")


# ==============================================================================
# PAGE 6 - AI copilot
# ==============================================================================
def _gemini_cfg():
    key = st.session_state.get("gem_key", "")
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            key = ""
    return {"key": key, "model": st.session_state.get("gem_model", "gemini-2.5-flash")} if key else None


def _chat_cards(msg, idx):
    cards = msg.get("cards") or []
    if not cards:
        return
    scan = D.scan_master()["results"]
    cols = st.columns(3)
    shown = 0
    for k, cd in enumerate(cards[:6]):
        tf = cd["tf"]
        with cols[shown % 3]:
            if cd["kind"] == "stock":
                res = scan.get(cd["key"])
                if res:
                    ui.stock_card(res, cd["key"], k + 1, tf, 70, f"chat{idx}_{k}")
                    shown += 1
            else:
                res = D.mf_full(cd["key"])
                if res:
                    ui.mf_card(res, k + 1, tf if tf in res["tf"] else "3 Months", 70, f"chat{idx}_{k}")
                    shown += 1


def page_ai():
    ui.banner("🤖", "AI Quant Market Copilot & screener assistant",
              "Ask in English or Hinglish. Answers come from the live scans (stocks, funds, flows, macro) - and from Gemini if you add a key.")
    st.markdown("**⚡ Quick suggestions**")
    chips = [("🚀 Top 75%+ swing buys", "Mujhe top 5 high accuracy swing buy stocks batao"), ("⚡ Short swing (5 days)", "Konsi stocks me 1 week short swing setup ban raha hai?"),
             ("🔻 Top sell / avoid setups", "top 5 sell setups 1 month"), ("💼 Best MFs for SIP", "Top mutual funds kaunse hain long term SIP ke liye?"),
             ("📊 FII / DII sectors", "FII aur DII abhi kis sector me buy kar rahe hain?"), ("🌍 Macro events", "Forex Factory high impact events kaunse hain?")]
    quick = None
    for row in (chips[:3], chips[3:]):
        cols = st.columns(3)
        for col, (lab, q) in zip(cols, row):
            if col.button(lab, key=f"chip_{lab}", **STRETCH):
                quick = q
    with st.expander("⚙️ Advanced AI settings (optional Google Gemini)"):
        st.text_input("Gemini API key (leave blank to use the built-in engine)", type="password", key="gem_key")
        st.text_input("Gemini model", value="gemini-2.5-flash", key="gem_model")
        st.caption("Free key: aistudio.google.com. On Streamlit Cloud add `GEMINI_API_KEY` under App settings → Secrets so you never paste it again. "
                   "Gemini only receives the numbers produced by this app's scans.")
    for i, msg in enumerate(st.session_state.chat_history):
        with st.chat_message("user" if msg["role"] == "user" else "assistant"):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("note") and msg["note"] != "gemini":
                    st.caption(msg["note"])
                _chat_cards(msg, i)
                if msg.get("note") == "gemini" and msg.get("data_text"):
                    with st.expander("📊 Data the answer is based on"):
                        st.markdown(msg["data_text"])
    prompt = st.chat_input("Ask about any stock, sector, mutual fund, flows, news or your watchlist…")
    prompt = quick or prompt
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.spinner("Scanning live data…"):
            out = C.answer(prompt, ui.chat_actions(), _gemini_cfg())
        st.session_state.chat_history.append({"role": "assistant", "content": out["text"], "cards": out.get("cards", []), "data_text": out.get("data_text", ""), "note": out.get("note", "")})
        st.rerun()
    if len(st.session_state.chat_history) > 1 and st.button("🧹 Clear chat", key="chat_clear"):
        st.session_state.chat_history = st.session_state.chat_history[:1]
        st.rerun()


# ==============================================================================
# PAGE 7 - News & Forex Factory
# ==============================================================================
STATIC_MACRO = [
    ("US Fed Interest Rate Decision (FOMC)", "🔴 HIGH IMPACT", "Upcoming / Active Cycle", "88% impact likelihood", "IT (Export), Metals, Financial Services",
     "TCS, INFY, TECHM, HDFCBANK, JSWSTEEL", "Sectoral Tech Funds, International US Feeder Funds, Banking ETFs",
     "Hawkish Fed means pressure on tech valuations and FII debt outflows. Dovish / rate-cut triggers a relief rally in IT & large caps."),
    ("US CPI Inflation Data (MoM & YoY)", "🔴 HIGH IMPACT", "Monthly Release", "84% impact likelihood", "Information Technology, Real Estate, Dollar Index (USD/INR)",
     "INFY, WIPRO, COFORGE, HINDALCO", "Technology Sector Funds, Flexi Cap Funds with US exposure",
     "Cooling US inflation weakens DXY, which strengthens INR and triggers FII equity buying in emerging markets like Nifty."),
    ("US Non-Farm Payrolls (NFP) & Unemployment Rate", "🔴 HIGH IMPACT", "First Friday of Month", "81% impact likelihood", "Global Growth Equities, Tech Outsourcing",
     "TCS, HCLTECH, LTIM", "IT Sector Mutual Funds, Balanced Advantage Funds",
     "Resilient labour data dampens rate-cut hopes; weak jobs raise recession fears. Keep tight trailing SL on high-beta F&O."),
    ("RBI MPC Monetary Policy & Repo Rate Decision", "🔴 HIGH IMPACT (DOMESTIC)", "Bi-Monthly MPC Meet", "92% impact likelihood", "Banking & Financials, Auto, Real Estate, NBFCs",
     "HDFCBANK, ICICIBANK, SBIN, MARUTI, M&M, DLF, GODREJPROP", "Banking Sector Funds, Dynamic Bond & Gilt Funds, Large & Mid Cap Funds",
     "Dovish stance / rate cut boosts bank margins and auto sales. Buy Bank Nifty on confirmation."),
    ("OPEC+ Crude Oil Production & Pricing Meeting", "🟡 MEDIUM-HIGH IMPACT", "Monthly / Scheduled", "78% impact likelihood", "Oil & Gas, Paints, Aviation, Tyres",
     "ONGC, BPCL, IOC, ASIANPAINT, BERGERPAINT, INDIGO", "Energy Funds, Consumption & Infrastructure Funds",
     "Crude slump reduces India's trade deficit: bullish for Paints and Aviation; bearish for upstream explorers (ONGC)."),
]


def _event_card(a):
    when = a["when"].strftime("%a %d %b, %H:%M IST") if a["when"] else "-"
    hrs = a["hours"]
    cd = "" if hrs is None else (f"in {int(hrs)}h {int((hrs % 1) * 60)}m" if hrs >= 0 else f"released {int(-hrs)}h ago")
    imp_col = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#9ca3af", "Holiday": "#6b7280"}.get(a.get("impact"), "#9ca3af")
    bias_col = {"BULLISH": "#10b981", "BEARISH": "#ef4444"}.get(a["bias"], "#f59e0b")
    ups = sorted({x["scope"] for x in a["assets"] if x["direction"] == "UP"})
    dns = sorted({x["scope"] for x in a["assets"] if x["direction"] == "DOWN"})
    pr = max([x["prob"] for x in a["assets"]] or [a["impact_prob"]])
    fc = f' · forecast <b>{esc(a.get("forecast") or "-")}</b> vs previous <b>{esc(a.get("previous") or "-")}</b>'
    H(f'''<div class="macro-card"><div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
    <span class="macro-title">{esc(a["country"])} · {esc(a["title"])}</span>
    <span style="display:flex;gap:6px;flex-wrap:wrap"><span style="color:{imp_col};font-weight:700;font-size:.78rem;border:1px solid {imp_col};padding:2px 9px;border-radius:12px">{esc(a.get("impact", ""))} impact</span>
    <span style="color:{bias_col};font-weight:700;font-size:.78rem;border:1px solid {bias_col};padding:2px 9px;border-radius:12px">{esc(a["bias"])}</span></span></div>
    <div class="small-note">{when} · {cd}{fc} · <span style="color:#60a5fa;font-weight:600">impact likelihood {a["impact_prob"]}%</span> · {esc(a["rule"])}</div>
    <div style="font-size:.84rem;line-height:1.55;color:#d1d5db;margin-top:6px">
    <div><b style="color:#10b981">▲ Likely UP ({pr}%):</b> {esc(", ".join(ups) or "-")}</div>
    <div><b style="color:#ef4444">▼ Likely DOWN ({pr}%):</b> {esc(", ".join(dns) or "-")}</div>
    <div><b style="color:#3b82f6">Stocks & indices:</b> {esc(a["stocks"])} · {esc(a["indices"])}</div>
    <div><b style="color:#f59e0b">Mutual funds:</b> {esc(a["mfs"])}</div></div>
    <div style="font-size:.82rem;color:#9ca3af;background:#0d1118;border-left:3px solid #f59e0b;padding:8px 12px;margin-top:8px;border-radius:4px">{esc(a["headline"])}<br>💡 <b>Strategic action:</b> {esc(a["action"])}</div></div>''')


def page_news():
    ui.banner("🌍", "Forex Factory & global economic calendar (cross-asset impact predictor)",
              "Real calendar events → impact likelihood, affected sectors / stocks / indices / mutual funds and a suggested action.")
    evs, src = D.ff_calendar()
    label = {"live": "🟢 live Forex Factory feed", "disk-cache": "🟡 last saved copy (feed rate-limited)", "unavailable": "🔴 feed unreachable"}[src]
    st.caption(f"Source: {label}. The free feed refreshes at most every 45 minutes. The weekly feed carries forecast & previous values but not the released 'actual'.")
    if evs:
        an = [M.analyze_event(e) for e in evs]
        c1, c2, c3 = st.columns([2, 2, 1.4])
        imp = c1.multiselect("Impact", ["High", "Medium", "Low", "Holiday"], default=["High", "Medium"], key="ff_imp")
        ccys = sorted({a["country"] for a in an})
        cur = c2.multiselect("Currency / region", ccys, default=[c for c in ccys if c in ("USD", "CNY", "EUR", "GBP", "JPY")] or ccys, key="ff_ccy")
        up_only = c3.toggle("Upcoming only", value=True, key="ff_up")
        sel = [a for a in an if a.get("impact") in imp and a["country"] in cur and (not up_only or a["hours"] is None or a["hours"] > -2)]
        sel.sort(key=lambda a: (a["when"] is None, a["when"]))
        st.caption(f"{len(sel)} events match.")
        for a in sel[:25]:
            _event_card(a)
        if not sel:
            st.info("Filter ke hisab se koi event nahi mila.")
    else:
        st.warning("Forex Factory calendar abhi reachable nahi hai. Neeche static macro playbook dekhein; thodi der baad page refresh karein.")
    with st.expander("📚 Static macro playbook (RBI MPC, FOMC, CPI, NFP, OPEC+) - reference", expanded=not evs):
        for ev in STATIC_MACRO:
            H(f'''<div class="macro-card"><div style="display:flex;justify-content:space-between;align-items:center"><span class="macro-title">{esc(ev[0])}</span>
            <span style="color:#ef4444;font-weight:700;font-size:.8rem;background:rgba(239,68,68,.15);padding:3px 10px;border-radius:12px">{esc(ev[1])}</span></div>
            <div class="small-note">Schedule: {esc(ev[2])} · <span style="color:#60a5fa;font-weight:600">{esc(ev[3])}</span></div>
            <div style="font-size:.84rem;line-height:1.5;color:#d1d5db"><div><b style="color:#f59e0b">Affected sectors:</b> {esc(ev[4])}</div>
            <div><b style="color:#3b82f6">Affected stocks & indices:</b> {esc(ev[5])}</div><div><b style="color:#10b981">Affected mutual funds:</b> {esc(ev[6])}</div></div>
            <div style="font-size:.83rem;color:#9ca3af;background:#0d1118;border-left:3px solid #f59e0b;padding:8px 12px;margin-top:10px;border-radius:4px">💡 <b>Strategic action:</b> {esc(ev[7])}</div></div>''')

    st.markdown("---")
    topic = st.radio("Market news stream", ["Market & Indices", "FII / DII & Flows", "RBI & Monetary Policy", "Global Cues & Wall Street", "Quarterly Results & Earnings"],
                     horizontal=True, key="news_topic")
    qmap = {"Market & Indices": "Sensex Nifty stock market India", "FII / DII & Flows": "FII DII flows India stocks NSE", "RBI & Monetary Policy": "RBI repo rate inflation India economy",
            "Global Cues & Wall Street": "Wall Street US Fed crude oil markets", "Quarterly Results & Earnings": "India quarterly results earnings stocks"}
    items = D.news(qmap[topic])
    if not items:
        st.info("News feed loading… kripya refresh karein.")
    for t, l, s, p in items:
        c = M.classify_news(t)
        H(f'''<div class="news-item"><div style="font-weight:700;font-size:.95rem;margin-bottom:3px"><a href="{esc(l)}" target="_blank" style="color:#60a5fa;text-decoration:none">{esc(t)}</a></div>
        <div class="small-note">{esc(s)} · {esc(p)} · <b>{c["tag"]}</b> · impact likelihood {c["impact"]}% · {esc(c["horizon"])}</div>
        <div style="font-size:.83rem;color:#d1d5db;margin-top:4px"><span style="color:#f59e0b">Sector:</span> {esc(c["sector"])} · <span style="color:#3b82f6">Stocks:</span> {esc(c["stocks"])} · <span style="color:#10b981">MFs:</span> {esc(c["mfs"])}</div>
        <div style="font-size:.8rem;color:#9ca3af;margin-top:3px"><i>Suggested action: {esc(c["action"])}</i></div></div>''')


# ==============================================================================
# PAGE 8 - Validation & reliability
# ==============================================================================
def _half(h):
    return f"{int(h) // 10}-H{int(h) % 10}"


def _fmt_row(name, m):
    if not m.get("n"):
        return {"Tier": name, "Trades": 0, "Hit-rate": "-", "Wins (target first)": "-", "Stopped first": "-", "Expired": "-", "Expectancy (R)": "-", "Profit factor": "-"}
    pf = "∞" if m["pf"] == float("inf") else f"{m['pf']:.2f}"
    return {"Tier": name, "Trades": m["n"], "Hit-rate": f"{m['hit']:.1f}%", "Wins (target first)": f"{m['win']:.1f}%", "Stopped first": f"{m['stop']:.1f}%",
            "Expired": f"{m['exp']:.1f}%", "Expectancy (R)": f"{m['expR']:+.3f}", "Profit factor": pf}


def page_validation():
    ui.banner("🧪", "Validation & reliability - does the signal really work out-of-sample?",
              "Simulates every signal on ~5 years of the whole universe, splits time into in-sample (first 60%) and out-of-sample (last 40%), and reports tier-wise hit-rate and expectancy.")
    st.markdown(
        "**How the test works** - signals are generated at the close; the trade enters at the **next day's open**; target and stop are walked bar by bar "
        "(if both are touched in one bar, the stop is assumed first); unresolved trades exit at the horizon; **costs are deducted**; trades never overlap. "
        "*Expectancy* is the average result per trade in **R** (1R = the stop distance). A plan is only worth trading if expectancy is **positive out-of-sample**, "
        "whatever its hit-rate looks like.")
    c1, c2, c3 = st.columns([1.3, 2.7, 1.2])
    with c1:
        cost = st.slider("Round-trip cost %", 0.0, 0.50, E.COST_PCT, 0.05, key="val_cost", help="Brokerage, taxes and slippage per trade, as % of price.")
    with c2:
        lab = st.radio("Horizon to inspect", E.TF_LABELS, horizontal=True, index=1, key="val_lab")
    with c3:
        st.write("")
        if st.button("▶ Run / refresh validation", key="val_run", type="primary", **STRETCH):
            with st.spinner("Downloading ~5 years of prices and simulating thousands of trades (1-3 minutes the first time)…"):
                st.session_state["val"] = D.validation_run(cost)
    V = st.session_state.get("val")
    if not V or V["agg"].empty:
        st.info("▶ dabakar validation chalayein. Pehli baar 1-3 minute lagta hai; result 1 ghante tak cache rehta hai. "
                "Agar 'Yahoo unreachable' ho to thodi der baad try karein.")
        return
    agg, rel, bases = V["agg"], V["rel"], V["bases"]
    prof = ui.profile_name()
    st.caption(f"{V['n_assets']} assets · data {V['span'][0]:%b %Y} → {V['span'][1]:%b %Y} · in-sample until {V['cutoff']:%d %b %Y}, out-of-sample after · "
               f"cost {V['cost']}% · trade plan: **{prof}** (change it in the header) · {len(agg):,} result cells")
    if lab not in bases:
        st.warning("Is horizon ke liye out-of-sample data kaafi nahi hai (lambe horizon me history kam padti hai).")
        return
    side = st.radio("Direction", ["BUY", "SELL"], horizontal=True, key="val_side")
    base_oos = bases[lab][1] if side == "BUY" else 100 - bases[lab][1]
    base_is = bases[lab][0] if side == "BUY" else 100 - bases[lab][0]

    S = lambda tier, oos, profile=prof, label=lab: E.summarize_val(agg, label=label, side=side, profile=profile, tier=tier, oos=oos)
    a, al = S("A+", True), S("ALL", True)

    # ---------------------------------------------------------------- verdict
    st.markdown(f"### Verdict - {lab} · {side}")
    if a["n"] < 30:
        st.warning(f"Out-of-sample me sirf **{a['n']}** non-overlapping A+ trades hain - itne kam trades se koi bhi nateeja bharose layak nahi hai.")
    else:
        edge_base, edge_all = a["hit"] - base_oos, a["hit"] - al["hit"]
        if edge_base >= 3 and edge_all >= 1 and a["expR"] > 0:
            st.success(f"✅ **Edge confirmed out-of-sample.** A+ hit-rate {a['hit']:.1f}% vs market {base_oos:.1f}% (+{edge_base:.1f} pts) and vs average signal {al['hit']:.1f}% "
                       f"(+{edge_all:.1f} pts); expectancy {a['expR']:+.3f} R per trade over {a['n']} trades.")
        elif a["expR"] > 0 and a["hit"] > base_oos:
            st.info(f"🟡 **Positive, but not clearly better than plain signals.** A+ hit-rate {a['hit']:.1f}% (market {base_oos:.1f}%, average signal {al['hit']:.1f}%), "
                    f"expectancy {a['expR']:+.3f} R over {a['n']} trades.")
        else:
            st.error(f"🔴 **No out-of-sample edge for A+ here.** Hit-rate {a['hit']:.1f}% vs market {base_oos:.1f}%, expectancy {a['expR']:+.3f} R over {a['n']} trades. "
                     "Do not trade this horizon / direction on the strength of the A+ badge.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Market base-rate (OOS)", f"{base_oos:.1f}%", help="How often price simply moved in this direction over the horizon, with no signal at all.")
    m2.metric("All signals (OOS)", f"{al['hit']:.1f}%" if al["n"] else "-", f"{al['hit'] - base_oos:+.1f} pts" if al["n"] else None)
    m3.metric("Tier A+ (OOS)", f"{a['hit']:.1f}%" if a["n"] else "-", f"{a['hit'] - base_oos:+.1f} pts" if a["n"] else None)
    m4.metric("A+ expectancy (OOS)", f"{a['expR']:+.3f} R" if a["n"] else "-")

    # ---------------------------------------------------------------- tiers IS vs OOS
    st.markdown("### Tier-wise results: in-sample vs out-of-sample")
    for nm, oos in (("Out-of-sample (the number that matters)", True), ("In-sample (what the tiers were built around)", False)):
        st.markdown(f"**{nm}**")
        st.dataframe(pd.DataFrame([_fmt_row(t, S(t, oos)) for t in ["A+", "A", "B", "C", "ALL"]]), hide_index=True, **STRETCH)
    st.caption(f"Reading it: if hit-rate and expectancy do not fall from A+ → A → B → C, the extra confirmations are not adding value for this horizon. "
               f"In-sample base-rate was {base_is:.1f}%. Hit-rate = price ended on the right side after the horizon; Wins = target reached before the stop.")

    # ---------------------------------------------------------------- profiles
    st.markdown("### High win-rate mode vs balanced vs trend rider (out-of-sample)")
    tier_sel = st.radio("Signals to include", ["A+", "A", "ALL"], horizontal=True, index=2, key="val_ptier")
    rows = []
    for pn in E.PLAN_PROFILES:
        m = S(tier_sel, True, profile=pn)
        be = E.breakeven_winrate(pn)
        if m["n"]:
            rows.append({"Trade plan": pn, "Break-even win-rate": f"{be:.0f}%", "Trades": m["n"], "Wins (target first)": f"{m['win']:.1f}%", "Stopped first": f"{m['stop']:.1f}%",
                         "Expired": f"{m['exp']:.1f}%", "Expectancy (R)": f"{m['expR']:+.3f}", "Profit factor": "∞" if m["pf"] == float("inf") else f"{m['pf']:.2f}",
                         "Profitable?": "✅ yes" if m["expR"] > 0 else "❌ no"})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
        st.caption("A high win-rate plan wins more often but every loss is twice a win, so it needs a 67% win-rate just to break even. "
                   "Compare the *Expectancy* column, not the win-rate: that is what decides whether money is made.")

    # ---------------------------------------------------------------- all horizons
    st.markdown("### All horizons at a glance (A+ vs all signals, out-of-sample)")
    ov = []
    for tf_ in E.TF_LABELS:
        if tf_ not in bases:
            continue
        b_ = bases[tf_][1] if side == "BUY" else 100 - bases[tf_][1]
        x, y = S("A+", True, label=tf_), S("ALL", True, label=tf_)
        ov.append({"Horizon": tf_, "Market base-rate": f"{b_:.1f}%", "All signals": f"{y['hit']:.1f}% (n={y['n']})" if y["n"] else "-",
                   "Tier A+": f"{x['hit']:.1f}% (n={x['n']})" if x["n"] else "-", "A+ expectancy (R)": f"{x['expR']:+.3f}" if x["n"] else "-",
                   "All-signal expectancy (R)": f"{y['expR']:+.3f}" if y["n"] else "-"})
    st.dataframe(pd.DataFrame(ov), hide_index=True, **STRETCH)

    # ---------------------------------------------------------------- stability
    st.markdown("### Stability over time (half-year buckets)")
    sub = agg[(agg["label"] == lab) & (agg["side"] == side) & (agg["profile"] == prof) & (agg["tier"].isin(["A+", "ALL"]))]
    if len(sub):
        g = sub.groupby(["half", "tier"]).agg(n=("n", "sum"), hits=("hits", "sum"), sumR=("sumR", "sum")).reset_index()
        g["hit"] = g["hits"] / g["n"] * 100
        g["expR"] = g["sumR"] / g["n"]
        pv = g.pivot(index="half", columns="tier", values=["n", "hit", "expR"]).sort_index()
        out = pd.DataFrame({"Period": [_half(h) for h in pv.index]})
        for t_ in ("A+", "ALL"):
            if ("n", t_) in pv.columns:
                out[f"{t_} trades"] = pv[("n", t_)].fillna(0).astype(int).values
                out[f"{t_} hit-rate"] = [f"{v:.1f}%" if pd.notna(v) else "-" for v in pv[("hit", t_)].values]
                out[f"{t_} expectancy (R)"] = [f"{v:+.3f}" if pd.notna(v) else "-" for v in pv[("expR", t_)].values]
        st.dataframe(out, hide_index=True, **STRETCH)
        st.caption("An edge that exists in only one or two half-years is probably a market-regime effect, not a repeatable signal.")

    # ---------------------------------------------------------------- reliability of the displayed probability
    st.markdown("### Is the displayed probability honest? (out-of-sample calibration)")
    rsel = st.radio("Horizon", ["All horizons"] + E.TF_LABELS, horizontal=True, key="val_rel")
    r_ = rel if rsel == "All horizons" else rel[rel["label"] == rsel]
    r_ = r_[r_["side"] == side]
    if len(r_) < 50:
        st.info("Is selection ke liye out-of-sample signals kaafi nahi hain.")
    else:
        bins = [0, 50, 55, 60, 65, 70, 75, 101]
        names = ["<50%", "50-55%", "55-60%", "60-65%", "65-70%", "70-75%", "75%+"]
        hit = r_["hit"].astype(float)
        naive = float(((hit.mean() - hit) ** 2).mean())
        for title, col in (("Probability basis: Blend (model + history)", "pred"), ("Probability basis: Measured only (history)", "pred_m")):
            rr = r_.assign(bucket=pd.cut(r_[col], bins, right=False, labels=names))
            tab = rr.groupby("bucket", observed=True).agg(Signals=("hit", "size"), shown=(col, "mean"), real=("hit", "mean")).reset_index()
            tab["Shown probability"] = tab["shown"].map(lambda v: f"{v:.1f}%")
            tab["Realised hit-rate"] = (tab["real"] * 100).map(lambda v: f"{v:.1f}%")
            tab["Gap (pts)"] = (tab["real"] * 100 - tab["shown"]).map(lambda v: f"{v:+.1f}")
            st.markdown(f"**{title}**")
            st.dataframe(tab.rename(columns={"bucket": "Displayed as"})[["Displayed as", "Signals", "Shown probability", "Realised hit-rate", "Gap (pts)"]], hide_index=True, **STRETCH)
            brier = float(((r_[col] / 100 - hit) ** 2).mean())
            gap = float(hit.mean() * 100 - r_[col].mean())
            (st.success if abs(gap) <= 3 else st.warning)(
                f"Average shown {r_[col].mean():.1f}% vs realised {hit.mean() * 100:.1f}% (gap {gap:+.1f} pts) · Brier {brier:.4f} vs {naive:.4f} for a no-skill forecast "
                "(lower is better; below the no-skill value = the probabilities carry information).")
        st.caption("A negative gap means the displayed probability is optimistic - trust the *realised* column. If the Blend gap is large, switch **Probability basis** "
                   "to *Measured only* in the header. Hit-rate bins were learned on the in-sample period only.")

    st.markdown("---")
    st.caption("Limits of this test: today's index constituents (survivorship bias), daily bars only (no intraday fills), costs are a flat assumption, "
               "and the universe is large-cap-heavy. Past performance, even out-of-sample, does not guarantee future results.")


# ==============================================================================
# Shell
# ==============================================================================# ==============================================================================
# PAGE 9 - Performance Lab: strict chronological out-of-sample validation
# ==============================================================================
def page_performance_lab():
    ui.banner(
        "🧪", "Performance Lab — out-of-sample strategy validation",
        "Test one NSE stock using next-session Open entries, chronological holdout data, ATR target/stop, conservative candle sequencing and trading costs."
    )
    st.info(
        "Important: no backtest can promise an 80–90% win rate. The dashboard's confidence index is not a calibrated future probability. "
        "This lab reports the observed result on later, held-out candles; small samples can look deceptively strong."
    )
    with st.form("performance_lab_form"):
        c1, c2, c3 = st.columns([2, 1.2, 1.2])
        with c1:
            query = st.text_input("NSE stock / index symbol", value=st.session_state.get("lab_symbol", "RELIANCE"), placeholder="RELIANCE, TCS, HDFCBANK")
        with c2:
            horizon = st.selectbox("Trading horizon", list(V.HORIZONS), index=2)
        with c3:
            side_mode = st.selectbox("Direction", ["BUY + SELL", "BUY", "SELL"])
        c4, c5, c6 = st.columns(3)
        with c4:
            threshold = st.slider("Minimum signal score", 20, 90, 40, 5)
            train_fraction = st.slider("History reserved before test", 0.50, 0.85, 0.65, 0.05)
        with c5:
            target_atr = st.slider("Target ATR multiplier", 0.40, 3.00, 1.10, 0.05)
            stop_atr = st.slider("Stop ATR multiplier", 0.20, 2.00, 0.55, 0.05)
        with c6:
            cost_bps = st.number_input("Round-trip costs + slippage (bps)", min_value=0.0, max_value=300.0, value=20.0, step=5.0,
                                        help="20 bps = 0.20% of traded notional in total. Replace this with your actual broker, taxes and slippage estimate.")
            compare_strict = st.checkbox("Compare strict confluence filter", value=True)
        submitted = st.form_submit_button("Run out-of-sample test", type="primary", **STRETCH)

    if horizon == "1 Day":
        st.warning("1 Day uses daily OHLC candles as a same-session proxy; it is not an intraday tick/1-minute/5-minute backtest. The stop-first rule is applied when both levels fall inside one daily candle.")

    if submitted:
        st.session_state.pop("lab_result", None)
        if not query.strip():
            st.error("Enter a stock or index symbol.")
        else:
            try:
                with st.spinner("Downloading price history and running chronological validation…"):
                    symbol = D.resolve(query.strip())
                    resolved, prices = D.hist(symbol)
                    if prices is None or len(prices) < 260:
                        raise ValueError("Price history is unavailable or too short. Try a liquid NSE symbol with at least 260 daily candles.")
                    bench_df = D._download_daily_cached((BENCH,), "5y").get(BENCH)
                    regime, bench = E.market_regime(bench_df)
                    bench_aligned = bench.reindex(prices.index, method="ffill") if bench is not None else None
                    core = V.walk_forward_backtest(
                        prices, horizon_label=horizon, side_mode=side_mode, threshold=threshold,
                        train_fraction=train_fraction, stop_atr=stop_atr, target_atr=target_atr,
                        cost_bps=cost_bps, strict_filter=False, regime=regime,
                        bench=bench_aligned,
                    )
                    strict = None
                    if compare_strict:
                        strict = V.walk_forward_backtest(
                            prices, horizon_label=horizon, side_mode=side_mode, threshold=threshold,
                            train_fraction=train_fraction, stop_atr=stop_atr, target_atr=target_atr,
                            cost_bps=cost_bps, strict_filter=True, regime=regime,
                            bench=bench_aligned,
                        )
                    st.session_state["lab_result"] = {
                        "symbol": resolved, "query": query.strip(), "horizon": horizon,
                        "core": core, "strict": strict,
                    }
                    st.session_state["lab_symbol"] = query.strip()
            except Exception as exc:
                st.session_state.pop("lab_result", None)
                st.error(f"Test could not be completed: {exc}")

    result = st.session_state.get("lab_result")
    if not result:
        st.caption("Run a test to see the held-out results. Yahoo Finance data availability and rate limits may vary on Streamlit Cloud.")
        return

    st.markdown(f"### {result['symbol']} · {result['horizon']}")
    core = result["core"]
    strict = result.get("strict")
    meta = core["metadata"]
    st.caption(
        f"History: {meta['bars']:,} daily candles · Train/warm-up ends {meta['split_date']:%d %b %Y} · "
        f"Test window {meta['test_start']:%d %b %Y} to {meta['test_end']:%d %b %Y} · "
        f"Training calibration trades: {meta['train_calibration_trades']} · Entry: next session Open · "
        f"costs: {meta['cost_bps_round_trip']:.0f} bps round-trip"
    )

    comparison = [{"Model": "Core score rule", **{k: core["metrics"].get(k) for k in ("trades", "win_rate", "ci_low", "ci_high", "target_first_rate", "avg_return", "profit_factor", "max_drawdown", "mean_predicted_win_probability", "brier_score")}}]
    if strict is not None:
        comparison.append({"Model": "Strict confluence filter", **{k: strict["metrics"].get(k) for k in ("trades", "win_rate", "ci_low", "ci_high", "target_first_rate", "avg_return", "profit_factor", "max_drawdown", "mean_predicted_win_probability", "brier_score")}})
    comp = pd.DataFrame(comparison)
    st.markdown("**Held-out result comparison**")
    st.dataframe(
        comp.rename(columns={"win_rate": "Net win rate %", "ci_low": "95% CI low %", "ci_high": "95% CI high %",
                             "target_first_rate": "Target-first %", "avg_return": "Avg net return %",
                             "profit_factor": "Profit factor", "max_drawdown": "Max drawdown %",
                             "mean_predicted_win_probability": "Mean train-calibrated win prob %", "brier_score": "OOS Brier score"}),
        hide_index=True, **STRETCH,
    )

    st.markdown("**Core score rule — test metrics**")
    m = core["metrics"]
    if not m["trades"]:
        st.warning("No eligible trades in the held-out period for these settings. This is a valid result; do not lower the threshold solely to manufacture trades.")
    else:
        ci_text = f"{m['ci_low']:.1f}%–{m['ci_high']:.1f}%" if m["ci_low"] is not None else "-"
        pf_text = "∞" if m["profit_factor"] == float("inf") else (f"{m['profit_factor']:.2f}" if m["profit_factor"] is not None else "-")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Net win rate", f"{m['win_rate']:.1f}%", help="Trades with positive return after the round-trip cost assumption.")
        c2.metric("95% win-rate interval", ci_text, help="Wilson interval; wide intervals indicate that the sample is too small for a precise estimate.")
        c3.metric("Trades", f"{m['trades']}")
        c4.metric("Profit factor", pf_text)
        c5.metric("Max drawdown", f"{m['max_drawdown']:.1f}%")
        c6, c7, c8, c9 = st.columns(4)
        c6.metric("Target-first rate", f"{m['target_first_rate']:.1f}%")
        c7.metric("Average net trade", f"{m['avg_return']:+.2f}%")
        c8.metric("Expectancy", f"{m['expectancy_r']:+.2f} R")
        c9.metric("Compounded test return", f"{m['total_return']:+.2f}%")
        c10, c11 = st.columns(2)
        c10.metric("Train-calibrated win probability", f"{m['mean_predicted_win_probability']:.1f}%" if m["mean_predicted_win_probability"] is not None else "Not enough training trades",
                   help="Estimated only from earlier training-period trades of the same direction; evaluated on the held-out period.")
        c11.metric("OOS Brier score", f"{m['brier_score']:.3f}" if m["brier_score"] is not None else "-",
                   help="Mean squared probability error on held-out trades; lower is better. It is not a win-rate percentage.")
        if not m["calibrated_trades"]:
            st.warning("No calibrated probability is shown because the training segment had fewer than 8 completed trades for this direction.")
        if m["trades"] < 30:
            st.warning("Fewer than 30 trades: the result is statistically fragile. Do not treat the observed win rate as a stable edge.")
        elif m["ci_high"] - m["ci_low"] > 25:
            st.warning("The confidence interval is wide; more independent trades are needed before relying on this estimate.")
        else:
            st.caption("The interval quantifies sampling uncertainty only; it does not remove regime change, survivorship bias or data-source risk.")
        equity = m["equity_curve"]
        if not equity.empty:
            st.markdown("**Trade-by-trade equity curve (start = 1.0)**")
            st.line_chart(equity[["Equity (start=1)"]], **STRETCH)

    chosen = core["trades"]
    if len(chosen):
        st.markdown("**Executed paper-trade ledger (held-out period)**")
        display_cols = ["signal_date", "entry_date", "exit_date", "side", "score", "entry", "target", "stop", "exit",
                        "net_return_pct", "r_multiple", "predicted_win_probability", "calibration_samples", "hold_bars", "exit_reason"]
        show = chosen[display_cols].copy()
        show.columns = ["Signal date", "Entry date", "Exit date", "Side", "Score", "Entry", "Target", "Stop", "Exit",
                        "Net return %", "R multiple", "Train-calibrated win prob %", "Calibration samples", "Bars held", "Exit reason"]
        st.dataframe(show.tail(100), hide_index=True, **STRETCH)
        st.download_button("Download trade ledger (CSV)", data=show.to_csv(index=False).encode("utf-8"),
                           file_name=f"{result['symbol'].replace('.', '_')}_{result['horizon'].replace(' ', '_')}_oos_trades.csv",
                           mime="text/csv")

    st.markdown("**Execution assumptions and limitations**")
    st.caption(
        "The signal is computed after the daily close and enters at the next session's Open. ATR is known at signal time. The win-probability estimate is learned only from completed training-period trades of the same direction and is checked on the later test period. "
        "Opening gaps are filled at the observed Open; if both target and stop fall inside one daily candle, the stop is assumed first. "
        "Round-trip costs are a user-entered approximation, not a live broker charge calculation. The test uses a single non-overlapping position per symbol. "
        "No corporate-action, market-impact, tax-lot or survivorship adjustment is made. SELL is a hypothetical bearish/short-direction test; cash-market shorting is not automatically available for multi-day holding."
    )





ms = ui.market_now()
col_h1, col_hp, col_hb, col_h2 = st.columns([3.4, 1.7, 1.7, 1])
with col_h1:
    H(f'''<div style="display:flex;align-items:center;gap:12px"><span style="font-size:2rem">📈</span><div>
    <h1 style="margin:0;font-size:1.7rem;font-weight:800;color:#fff">TRADER DASHBOARD <span style="font-size:.8rem;color:#f59e0b;background:#2b2210;border:1px solid #78350f;padding:2px 8px;border-radius:6px;vertical-align:middle">PRO QUANT & AI</span></h1>
    <p style="margin:2px 0 0 0;font-size:.82rem;color:#8b949e">Calibrated multi-horizon signals · A+ tier · big-player zones · Up/Down prediction · validated expectancy · AI copilot</p></div></div>''')
with col_hp:
    st.selectbox("Trade plan", list(E.PLAN_PROFILES), key="profile", help="Sets target / stop geometry everywhere. 'High win-rate' wins more often but each loss is bigger than a win - see Validation for the measured expectancy.")
with col_hb:
    st.selectbox("Probability basis", E.PROB_BASES, key="prob_basis",
                 help="Calibrated (default) = isotonic curve fitted on how often similar past signals really worked - monotone and honest. Blend = model confluence + history (higher numbers, optimistic). Measured only = raw history. The Validation page shows which is best calibrated.")
with col_h2:
    st.write("")
    if st.button("🔄 Refresh Terminal", key="refresh", **STRETCH):
        cache_buster()
if ui.profile_name() != E.DEFAULT_PROFILE:
    st.caption(f"⚖️ **{ui.profile_name()}** - break-even win-rate is **{E.breakeven_winrate(ui.profile_name()):.0f}%**. A high hit-rate only helps if expectancy stays positive (🧪 Validation page).")
H(f'<div style="margin:8px 0 4px 0">{ui.live_chip(ms)} <span class="small-note">&nbsp;{esc(ms["detail"])} · '
  f'{datetime.now(ZoneInfo("Asia/Kolkata")):%d %b %Y, %H:%M} IST</span></div>')
ui.render_pinned_quick_bar()

st.session_state.setdefault("nav", PRO_PAGES[0])
pro_ui.keep_alive()
page = st.radio("Navigation", NAV, horizontal=True, key="nav", label_visibility="collapsed")
{PRO_PAGES[0]: pro_ui.page_action_board, PRO_PAGES[1]: pro_ui.page_xray, PRO_PAGES[2]: pro_ui.page_regime, PRO_PAGES[3]: pro_ui.page_risk,
 PRO_PAGES[4]: pro_ui.page_journal, PRO_PAGES[5]: pro_ui.page_labs, PRO_PAGES[6]: pro_ui.page_alerts,
 PAGES[0]: page_market, PAGES[1]: page_watchlist, PAGES[2]: page_search, PAGES[3]: page_stocks,
 PAGES[4]: page_mf, PAGES[5]: page_ai, PAGES[6]: page_news, PAGES[7]: page_validation, PAGES[8]: page_performance_lab,
 PAGES[9]: inst_ui.page_institutions, PAGES[10]: agent_ui.page_agent, PAGES[11]: confluence.page_confluence, PAGES[12]: QS.render, PAGES[13]: rrg_ui.render}[page]()

H('<div style="text-align:center;color:#6b7280;font-size:.78rem;border-top:1px solid #1f2633;padding-top:16px;margin-top:30px">'
  '⚠️ <b>Disclaimer:</b> Signals are computed algorithmically for research (RSI, MACD, moving averages, ATR, volume, NAV momentum) and calibrated on historical hit-rates, '
  'which do not guarantee future results. Big-player zones are inferred from price × volume; true institutional entry prices are only disclosed for bulk/block deals. '
  'This is not SEBI-registered investment advice. Trading and investing involve market risk.</div>')
