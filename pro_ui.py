"""Pro pages: Action Board, Stock X-Ray, Regime & NSE data, Journal, Risk plan, Labs, Alerts.  All numbers come from recs.py / journal.py / risk.py."""
from __future__ import annotations
from datetime import date, datetime

import numpy as np
import pandas as pd
import streamlit as st

import alerts as AL
import data as D
import engine as E
import events as EV
import exits as XT
import journal as J
import meta as MT
import nse_data as N
import ranking as RKG
import recs as R
import regime_plus as RP
import risk as RK
import ui
from knowledge import UNI

H, esc, STRETCH = ui.H, ui.esc, ui.STRETCH
GRADE_ICON = {"TAKE": "🟢 TAKE", "LEAN": "🔵 LEAN", "WATCH": "🟡 WATCH", "EXIT-ONLY": "🟠 EXIT-ONLY", "SKIP": "⚪ SKIP", "AVOID": "🔴 AVOID", "NO SETUP": "➖ NO SETUP"}
STATUS_ICON = {"pass": "✅", "pass-soft": "🟡", "fail": "❌", "block": "🚫", "na": "➖"}
GRADE_HELP = ("🟢 TAKE = passes every check, full size · 🔵 LEAN = tradable but one or two non-critical checks are missing (weekly trend / regime / extra confirmations) - HALF size · "
              "🟡 WATCH = good idea, a critical check (probability / measured edge) is missing - set an alert, do not trade yet · 🟠 EXIT-ONLY = bearish call that cannot be shorted in cash (use to exit/avoid) · "
              "⚪ SKIP = not good enough · 🔴 AVOID = blocked (results due, F&O ban, illiquid, circuit, surveillance)")


# ------------------------------------------------------------------ shared plumbing
DEFAULTS = {"pro_capital": 1_000_000, "pro_risk_pct": 1.0, "pro_min_prob": 58, "pro_auto_prob": True, "pro_mode": "Balanced", "pro_grades": ["TAKE", "LEAN", "WATCH"], "pro_side": "Both", "pro_sector": "All",
            "pro_find": "", "pro_max_pos": 20, "pro_max_n": 8, "pro_heat": 6.0, "pro_sector_cap": 2, "pro_kelly": False, "pro_dd_reduce": 8.0, "pro_dd_pause": 15.0}


def keep_alive():
    """Defaults live in session_state (widgets are drawn WITHOUT their own default, which avoids Streamlit's 'default + session state' warning).
    Re-assigning each run also stops Streamlit from dropping the settings of widgets that are not drawn on the current page."""
    ss = st.session_state
    for k, v in DEFAULTS.items():
        ss.setdefault(k, v)
        ss[k] = ss[k]


@st.cache_data(ttl=1800, show_spinner=False)
def _vix():
    try:
        return D.hist("^INDIAVIX", "2y")[1]
    except Exception:
        return None


def risk_cfg() -> RK.RiskCfg:
    g = st.session_state.get
    return RK.RiskCfg(capital=float(g("pro_capital", 1_000_000)), risk_pct=float(g("pro_risk_pct", 1.0)), max_pos_pct=float(g("pro_max_pos", 20)),
                      max_positions=int(g("pro_max_n", 8)), max_heat_pct=float(g("pro_heat", 6.0)), sector_cap=int(g("pro_sector_cap", 2)),
                      use_kelly=bool(g("pro_kelly", False)), dd_reduce_pct=float(g("pro_dd_reduce", 8.0)), dd_pause_pct=float(g("pro_dd_pause", 15.0)))


def _meta_state():
    ss = st.session_state
    if ss.get("meta_res") and ss["meta_res"].get("ok"):
        return ss["meta_res"].get("scores"), bool(ss["meta_res"].get("meta_ok"))
    df = N.load_df("meta_scores.csv")
    if len(df) and {"symbol", "side", "meta_p", "meta_pass"} <= set(df.columns):
        return df, bool(df["ok"].iloc[0]) if "ok" in df else False
    return None, False


def get_ctx():
    scan = D.scan_master()
    if not scan["results"]:
        return None
    jdf = J.load()
    ms, mok = _meta_state()
    g = st.session_state.get
    min_prob = None if g("pro_auto_prob", True) else int(g("pro_min_prob", 58))      # None = auto: beat the horizon's own base hit-rate by 2 points
    return R.make_ctx(scan, ui.profile_name(), ui.basis_name(), min_prob, risk_cfg(), _vix(), J.demoted_set(jdf), ms, mok, mode=g("pro_mode", R.DEFAULT_MODE))


def _board_cached(ctx_key, ctx):
    return R.build_board(ctx)


def get_board(ctx):
    key = (ctx["scan"].get("asof"), ctx["mode"], ctx["profile"], ctx["basis"], ctx["min_prob"], ctx["cfg"].capital, ctx["cfg"].risk_pct, ctx["cfg"].max_pos_pct,
           len(ctx["demoted"]), bool(ctx["meta_ok"]), len(ctx["deliv"]), len(ctx["oi"]), len(ctx["events"]))
    ss = st.session_state
    if ss.get("_board_key") != key or ss.get("_board") is None:
        ss["_board"], ss["_board_key"] = R.build_board(ctx), key
    return ss["_board"]


def _need_scan():
    with st.spinner("Scanning the stock universe, calibrating probabilities and measuring each setup's out-of-sample edge (first load takes a while)…"):
        ctx = get_ctx()
    if ctx is None:
        st.error("Market data could not be loaded (Yahoo Finance throttled?). Press 🔄 Refresh Terminal in a minute.")
    return ctx


def render_checks(checks):
    if not checks:
        st.caption("No checklist (no qualifying setup).")
        return
    lines = ["| | Check | Detail |", "|---|---|---|"] + [f"| {STATUS_ICON.get(c['status'], '•')} | {c['name']} | {str(c['detail']).replace('|', '/')} |" for c in checks]
    st.markdown("\n".join(lines))


def render_card(row, expanded=False, key=""):
    g = GRADE_ICON.get(row["grade"], row["grade"])
    side_ico = "🟩 BUY" if row["side"] == "BUY" else "🟥 SELL"
    head = f"{g} · {row['stock']} · {side_ico} · {row['strategy']} ({row['tf']}) · tier {row['tier']} · conviction {row['conviction']:.0f}"
    with st.expander(head, expanded=expanded):
        c = st.columns(6)
        c[0].metric("Entry (ref.)", f"{row['entry']:,.2f}"); c[1].metric("Stop-loss", f"{row['stop']:,.2f}", f"-{row['risk_pct']:.1f}%")
        c[2].metric("Target", f"{row['target']:,.2f}", f"+{row['exp_pct']:.1f}%"); c[3].metric("Reward : Risk", f"{row['rr']:.2f}")
        c[4].metric("Probability", f"{row['prob_cal']}%"); c[5].metric("Suggested qty", f"{row['qty']:,}" if row.get("qty") else "-", f"risk ₹{row['risk_rs']:,.0f}" if row.get("qty") else None)
        st.markdown(f"**Setup:** {row['setup']}  \n**How to trade it:** {row['mode_text']}  \n**Hold:** {row['hold']}  \n**Exit rule:** {row['trail']}")
        st.markdown(f"**Measured track record of this kind of signal:** {R.edge_text(row['edge'])}")
        if row["blockers"]:
            st.error("Blocked: " + " | ".join(row["blockers"]))
        render_checks(row["checks"])
        st.caption("Entry price is the signal-day close. Real entry = next session open: skip the trade if it gaps more than ~0.5 ATR beyond the entry (do not chase).")


def board_table(df: pd.DataFrame, key: str):
    if df.empty:
        st.info("Nothing in this view right now - that is a valid answer. Staying in cash is a position.")
        return
    t = pd.DataFrame({"Grade": df["grade"].map(GRADE_ICON), "Stock": df["stock"], "Side": df["side"], "Strategy": df["strategy"], "Tier": df["tier"],
                      "Conviction": df["conviction"], "Prob %": df["prob_cal"], "Entry": df["entry"], "Stop": df["stop"], "Target": df["target"], "R:R": df["rr"],
                      "Exp move %": df["exp_pct"], "Measured edge": df["edge"].map(R.edge_text), "Qty": df["qty"], "How to trade": df["mode_text"], "Why": df["why"]})
    st.dataframe(t, hide_index=True, **STRETCH, column_config={"Conviction": st.column_config.ProgressColumn("Conviction", min_value=0, max_value=100, format="%.0f")})


def regime_strip(ctx):
    g, v, b, f = ctx["regime"], ctx["vix"], ctx["breadth"], ctx["fii"]
    c = st.columns(5)
    c[0].metric("Market regime", g["label"], f"score {g['score']:+.0f}")
    c[1].metric("Position size multiplier", f"x{g['size_mult']:.2f}")
    c[2].metric("India VIX", f"{v['level']}" if v.get("ok") else "n/a", v.get("state") if v.get("ok") else None)
    c[3].metric("Breadth (>50-DMA)", f"{b['above50']:.0f}%" if b.get("ok") else "n/a", f"A/D {b['adv']}:{b['dec']}" if b.get("ok") else None)
    c[4].metric("FII index-fut long %", f"{f['long_ratio']:.0f}%" if f.get("ok") else "n/a", f["state"] if f.get("ok") else "load NSE data")
    st.caption("Why: " + " · ".join(g["reasons"]) + (" · ⚠️ VIX stress: sizes are cut and fresh longs need extra caution." if g.get("stress") else ""))


def _best_available(df: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    """Best-ranked ideas without a blocker (so a tab is never empty) - ordered by grade, then conviction."""
    if df is None or df.empty:
        return pd.DataFrame()
    d = df[(df["grade"].isin(["WATCH", "SKIP", "EXIT-ONLY"])) & (df["blockers"].map(len) == 0) | df["grade"].isin(["TAKE", "LEAN"])]
    if d.empty:
        d = df
    order = {"TAKE": 0, "LEAN": 1, "WATCH": 2, "EXIT-ONLY": 3, "SKIP": 4, "AVOID": 5}
    return d.assign(_o=d["grade"].map(order)).sort_values(["_o", "conviction"], ascending=[True, False]).drop(columns="_o").head(n)


def _health_box(ctx, board):
    """'Why is TAKE empty?' funnel + data health - so a quiet Board is explained, never mysterious."""
    diag = ctx["scan"].get("diag", {})
    n_ok = int(board["grade"].isin(["TAKE", "LEAN"]).sum()) if len(board) else 0
    with st.expander(f"🔍 Why so few / no TAKE? - funnel & system health ({n_ok} TAKE+LEAN ideas right now)", expanded=(n_ok == 0)):
        side = st.radio("Funnel for", ["BUY", "SELL"], horizontal=True, key="pro_funnel_side")
        f = R.funnel(board, side)
        if len(f):
            st.dataframe(f, hide_index=True, **STRETCH)
            top = f.sort_values("Ideas", ascending=False)["Main reason"].value_counts()
            if len(top):
                st.info(f"Most common reason an idea does not become TAKE: **{top.index[0]}**. 'Probability' = the calibrated hit-rate is not high enough above the horizon's base rate; "
                        "'Measured edge' = similar past signals lost money after costs; 'Weekly trend / regime' = higher-timeframe or market mood disagrees.")
        g = ctx["regime"]
        st.caption(f"Market regime now: {g['label']} (score {g['score']:+.0f}) → position size x{g['size_mult']:.2f}. In Risk-off/Cautious markets BUY ideas are capped at LEAN (half size) unless every check passes.")
        if diag:
            ok, tot = diag.get("extras_ok", 0), diag.get("total", 0)
            st.caption(f"Scan health: {ok}/{tot} stocks have full feature data · {diag.get('val_rows', 0)} measured-edge rows · {diag.get('mr_trades', 0)} mean-reversion trades studied.")
            if tot and ok < 0.8 * tot:
                st.warning("Weekly-trend / rank / mean-reversion data is missing for many stocks (those checks are treated as n/a). First errors: " + " | ".join(diag.get("errors", [])[:3]))


# ------------------------------------------------------------------ PAGE: Action Board
def page_action_board():
    ui.banner("🚀", "Action Board - what to buy / sell, for every strategy and time-frame",
              "One checklist for every idea: tier, calibrated probability, MEASURED edge, weekly trend, market regime, rank, delivery %, F&O OI, events, costs, executability.")
    ctx = _need_scan()
    if ctx is None:
        return
    with st.expander("⚙️ Filters & capital settings", expanded=False):
        a, b, c, d = st.columns(4)
        with a:
            st.number_input("Capital (₹)", min_value=50_000, max_value=100_000_000, step=50_000, key="pro_capital")
        with b:
            st.number_input("Risk per trade (% of capital)", min_value=0.1, max_value=5.0, step=0.1, key="pro_risk_pct")
        with c:
            st.checkbox("Auto probability floor (beat the horizon's base hit-rate by 2 pts)", key="pro_auto_prob")
            st.slider("…or manual minimum probability %", 50, 85, step=1, key="pro_min_prob", disabled=bool(st.session_state.get("pro_auto_prob", True)))
        with d:
            st.multiselect("Show grades", ["TAKE", "LEAN", "WATCH", "EXIT-ONLY", "SKIP", "AVOID"], key="pro_grades")
        st.radio("Strictness", list(R.MODES), horizontal=True, key="pro_mode",
                 help="Strict = every check must pass (few ideas). Balanced = weekly trend / regime failures become LEAN (half size). Opportunistic = also lets a missing measured edge / probability through as LEAN. "
                      "TAKE is never given when the measured edge or the probability fails.")
        e, f, g_ = st.columns(3)
        with e:
            st.radio("Direction", ["Both", "BUY", "SELL"], horizontal=True, key="pro_side")
        with f:
            st.selectbox("Sector", ["All"] + sorted({(r.get("sector") or "-") for r in ctx["scan"]["results"].values()}), key="pro_sector")
        with g_:
            st.text_input("Find stock", key="pro_find", placeholder="e.g. TCS")
    ctx = get_ctx()
    board = get_board(ctx)
    regime_strip(ctx)
    if board.empty:
        st.info("No setups at all right now.")
        return
    st.markdown("##### Overview - how many ideas each strategy has today")
    st.dataframe(R.overview(board), hide_index=True, **STRETCH)
    st.caption(GRADE_HELP)
    _health_box(ctx, board)

    grades = st.session_state.get("pro_grades", ["TAKE", "WATCH"])
    side = st.session_state.get("pro_side", "Both")
    sector = st.session_state.get("pro_sector", "All")
    find = str(st.session_state.get("pro_find", "")).strip().upper()
    view = board[board["grade"].isin(grades)]
    all_view = board
    if side != "Both":
        all_view = all_view[all_view["side"] == side]
    if side != "Both":
        view = view[view["side"] == side]
    if sector != "All":
        view = view[view["sector"] == sector]
    if find:
        view = view[view["stock"].str.contains(find, regex=False)]

    tabs = st.tabs(["🌟 Best of all"] + list(R.STRATEGIES) + ["⏱️ By timeframe"])
    with tabs[0]:
        st.markdown("**Top ideas across every strategy** (one line per stock, highest conviction first)")
        top = view.sort_values("conviction", ascending=False).drop_duplicates(["stock", "side"]).head(25)
        if top.empty:
            top = _best_available(all_view).drop_duplicates(["stock", "side"])
            if len(top):
                st.warning("Nothing reaches TAKE / LEAN under the current filters - showing the best-ranked ideas (not trade-ready). Try Strictness = Opportunistic or lower the probability floor.")
        board_table(top, "best")
        for i, (_, r_) in enumerate(top.head(8).iterrows()):
            render_card(r_, expanded=(i == 0), key=f"best{i}")
    for i, s in enumerate(R.STRATEGIES):
        with tabs[i + 1]:
            st.caption(R.STRATEGY_NOTES[s])
            sv = view[view["strategy"] == s]
            if sv.empty:                                    # never leave the tab blank: show the best of what exists and say why it is not trade-ready
                sv = _best_available(all_view[all_view["strategy"] == s])
                if len(sv):
                    st.warning(f"No TAKE / LEAN idea in {s} right now. Below are the best-ranked ideas that exist (grades shown) - they are NOT trade-ready. Open the card to see exactly which check failed.")
            board_table(sv.head(40), s)
            for j, (_, r_) in enumerate(sv.head(10).iterrows()):
                render_card(r_, key=f"{s}{j}")
    with tabs[-1]:
        tf = st.radio("Timeframe", R.TFS, horizontal=True, index=1, key="pro_tf")
        rows = R.candidates(ctx, tf)
        tv = pd.DataFrame(rows)
        if len(tv):
            tv = tv[tv["grade"].isin(grades)]
            if side != "Both":
                tv = tv[tv["side"] == side]
            tv = tv.sort_values(["conviction"], ascending=False)
        if tv.empty:
            tv0 = pd.DataFrame(rows)
            if len(tv0) and side != "Both":
                tv0 = tv0[tv0["side"] == side]
            tv = _best_available(tv0)
            if len(tv):
                st.warning("No TAKE / LEAN idea at this horizon right now - showing the best-ranked ideas (not trade-ready).")
        board_table(tv.head(40) if len(tv) else tv, "tf")
        if len(tv):
            for j, (_, r_) in enumerate(tv.head(8).iterrows()):
                render_card(r_, key=f"tf{j}")

    st.markdown("---")
    a, b, c = st.columns(3)
    take_watch = board[board["grade"].isin(["TAKE", "LEAN", "WATCH"])]
    with a:
        logged = st.button("📒 Log today's TAKE/LEAN/WATCH ideas to the journal", key="pro_log", **STRETCH)
    if logged:
        n = J.log_board(take_watch, date.today(), regime=ctx["regime"]["label"])
        st.success(f"Logged {n} new idea(s). Open the Journal page to see live results as they mature.")
    csv = board.drop(columns=["checks", "edge", "passes", "fails", "blockers"], errors="ignore").to_csv(index=False)
    with b:
        st.download_button("⬇️ Full board (CSV)", csv, "action_board.csv", "text/csv", **STRETCH)
    tk = R.dedupe_for_portfolio(board)
    if len(tk):
        tick = tk[["stock", "side", "qty", "entry", "stop", "target", "strategy", "mode_text"]].rename(columns={"stock": "symbol", "entry": "limit_price", "stop": "stop_loss"})
        with c:
            st.download_button("⬇️ Order tickets for TAKE + LEAN ideas (CSV)", tick.to_csv(index=False), "order_tickets.csv", "text/csv", **STRETCH)
    ui.kind_note("Research output, not advice. Probabilities are measured hit-rates of similar past signals; the 'Measured edge' line shows what the same kind of signal actually delivered "
                 "(net of costs, gap-aware) - mostly on data the model was not tuned on. Verify liquidity, news and your own risk before trading.")


# ------------------------------------------------------------------ PAGE: Stock X-Ray
def page_xray():
    ui.banner("🔬", "Stock X-Ray - one stock, every strategy and timeframe",
              "See at a glance which horizons agree, what the live facts are (rank, delivery, OI, events) and exactly why each call is TAKE / WATCH / SKIP.")
    ctx = _need_scan()
    if ctx is None:
        return
    syms = sorted(ctx["scan"]["results"])
    cur = st.session_state.get("selected_stock", "RELIANCE")
    sym = st.selectbox("Stock", syms, index=syms.index(cur) if cur in syms else 0, key="xray_sym")
    st.session_state.selected_stock = sym
    r = ctx["scan"]["results"][sym]
    x = r.get("x") or {}
    c = st.columns(6)
    c[0].metric(r.get("Name", sym), f"₹{r['price']:,.2f}", f"{r.get('chg', 0):+.2f}%")
    c[1].metric("Sector", (r.get("sector") or "-"))
    c[2].metric("Universe rank", f"{x['rank_pct']:.0f}th pct" if x.get("rank_pct") is not None else "n/a")
    c[3].metric("Weekly trend", "Up" if x.get("wk_up") else ("Down" if x.get("wk_dn") else "Mixed"))
    c[4].metric("RSI-2", f"{x['rsi2']:.0f}" if x.get("rsi2") is not None else "n/a")
    dv = ctx["deliv"]
    c[5].metric("Delivery %", f"{dv.loc[sym, 'deliv_pct']:.0f}%" if len(dv) and sym in dv.index else "n/a", dv.loc[sym, "read"] if len(dv) and sym in dv.index else "load NSE data")
    fl = EV.flags(sym, 10, ctx["today"], ctx["events"], ctx["ban"], ctx["surv"], x.get("circuit"))
    for f in fl:
        (st.error if f["level"] == "block" else st.warning)(f"{f['name']} - {f['detail']}")
    xr = R.xray(ctx, sym)
    if xr.empty:
        st.info("No data for this stock.")
        return
    view = pd.DataFrame({"Strategy": xr["strategy"], "Timeframe": xr["tf"], "Call": xr["side"], "Tier": xr["tier"], "Verdict": xr["grade"].map(GRADE_ICON), "Conviction": xr["conviction"],
                         "Prob %": xr["prob_cal"], "Entry": xr["entry"], "Stop": xr["stop"], "Target": xr["target"], "Why": xr["why"]})
    st.dataframe(view, hide_index=True, **STRETCH, column_config={"Conviction": st.column_config.ProgressColumn("Conviction", min_value=0, max_value=100, format="%.0f")})
    q = ["TAKE", "LEAN", "WATCH"]
    agree_b, agree_s = int(((xr["side"] == "BUY") & xr["grade"].isin(q)).sum()), int(((xr["side"] == "SELL") & xr["grade"].isin(q)).sum())
    st.info(f"Horizon agreement: {agree_b} bullish vs {agree_s} bearish qualifying setup(s). " + ("Clear bullish alignment." if agree_b >= 3 and agree_s == 0 else "Clear bearish alignment." if agree_s >= 3 and agree_b == 0 else "Mixed - trade only the horizon you actually plan to hold."))
    for j, (_, row) in enumerate(xr[xr["kind"] != "none"].iterrows()):
        render_card(row, expanded=(j == 0), key=f"x{j}")
    try:
        import plotly.graph_objects as go
        _, d = D.hist(sym + ".NS", "1y")
        if d is not None and len(d):
            top = xr[(xr["kind"] != "none") & xr["grade"].isin(["TAKE", "LEAN", "WATCH"])].head(1)
            fig = go.Figure(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name=sym))
            if len(top):
                for lab, v, col in (("Entry", top.iloc[0]["entry"], "#58a6ff"), ("Stop", top.iloc[0]["stop"], "#f85149"), ("Target", top.iloc[0]["target"], "#3fb950")):
                    fig.add_hline(y=float(v), line_dash="dot", line_color=col, annotation_text=lab)
            fig.update_layout(height=430, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10), template="plotly_dark", title=f"{sym} - best qualifying setup levels")
            st.plotly_chart(fig, **STRETCH)
    except Exception as e:  # chart is a nicety, never a blocker
        st.caption(f"Chart unavailable: {e}")


# ------------------------------------------------------------------ PAGE: Regime & NSE data
def page_regime():
    ui.banner("🌡️", "Market Regime & NSE Data", "Nifty trend + India VIX + breadth + FII positioning, plus delivery %, F&O open-interest, PCR and data freshness.")
    ctx = _need_scan()
    if ctx is None:
        return
    regime_strip(ctx)
    parts = pd.DataFrame(ctx["regime"]["parts"], columns=["Component", "Points"])
    a, b = st.columns([1, 1])
    with a:
        st.markdown("**How the regime score is built**")
        st.dataframe(parts, hide_index=True, **STRETCH)
        st.caption("Score ≥ +40 Risk-on · ≥ +12 Constructive · ±12 Neutral · ≤ -12 Cautious · ≤ -40 Risk-off. The multiplier scales every suggested position size.")
    with b:
        v = _vix()
        if v is not None and len(v):
            st.markdown("**India VIX (1 year)**")
            st.line_chart(v["Close"].tail(252))
    fresh = N.store_age_hours("delivery_latest.csv")
    st.markdown("##### NSE end-of-day data")
    if fresh is None:
        st.warning("NSE datasets are not loaded yet. They are fetched by the daily job (GitHub Actions) into `data_store/`. Until then delivery %, OI build-up, PCR and FII positioning checks show ➖ (neutral).")
    else:
        st.success(f"NSE data loaded - last updated {fresh:.0f} hours ago.")
    if st.button("🔄 Try fetching NSE data now (may be blocked on cloud servers)", key="pro_nse_refresh"):
        with st.spinner("Fetching from NSE archives…"):
            stt = N.refresh_store()
        st.write(stt or "NSE did not respond from this server - use the scheduled GitHub Action instead.")
    t1, t2, t3, t4 = st.tabs(["Delivery %", "F&O OI build-up", "FII / DII positioning", "Index PCR & max-pain"])
    with t1:
        dv = N.delivery_table()
        if len(dv):
            st.markdown("**Accumulation** (high delivery on up-days)")
            st.dataframe(dv[dv["read"].str.startswith("Accumulation")].sort_values("ratio", ascending=False).head(25)[["symbol", "deliv_pct", "avg_deliv", "ratio", "chg_pct", "turnover_cr"]], hide_index=True, **STRETCH)
            st.markdown("**Distribution** (high delivery on down-days)")
            st.dataframe(dv[dv["read"].str.startswith("Distribution")].sort_values("ratio", ascending=False).head(25)[["symbol", "deliv_pct", "avg_deliv", "ratio", "chg_pct", "turnover_cr"]], hide_index=True, **STRETCH)
        else:
            st.info("No delivery data yet.")
    with t2:
        oi = N.oi_table()
        if len(oi):
            for name in ("Long build-up", "Short build-up", "Short covering", "Long unwinding"):
                st.markdown(f"**{name}**")
                st.dataframe(oi[oi["buildup"] == name].sort_values("oi_chg_pct", ascending=False).head(15)[["symbol", "price_chg_pct", "oi_chg_pct", "oi"]], hide_index=True, **STRETCH)
        else:
            st.info("No F&O OI data yet.")
    with t3:
        p = N.participant_table()
        if len(p):
            piv = p.pivot_table(index="date", columns="client", values="fut_idx_net", aggfunc="last").tail(30)
            st.markdown("**Net index-futures position by participant** (contracts; negative = net short)")
            st.line_chart(piv)
            st.dataframe(p.sort_values("date").groupby("client").tail(1)[["client", "fut_idx_long", "fut_idx_short", "fut_idx_net", "long_ratio", "date"]], hide_index=True, **STRETCH)
        else:
            st.info("No participant OI data yet.")
    with t4:
        pc = N.pcr_table()
        st.dataframe(pc, hide_index=True, **STRETCH) if len(pc) else st.info("No option-chain summary yet.")
        st.caption("PCR > 1.2 is usually read as supportive (put writers), < 0.7 as stretched/bearish. Max-pain is where option writers lose least - an expiry-day magnet, not a forecast.")
    st.markdown("##### Events & surveillance")
    up = st.file_uploader("Upload an events CSV (symbol,date,kind,note) - e.g. your results calendar", type="csv", key="pro_events_up")
    if up is not None:
        try:
            df = pd.read_csv(up)
            N.save_df("events.csv", df)
            st.success(f"Saved {len(df)} events.")
        except Exception as e:
            st.error(f"Could not read the file: {e}")
    ev = EV.load_events()
    st.caption(f"{len(ev)} calendar events loaded · {len(N.fo_ban_set())} stocks in F&O ban · {len(EV.load_surveillance())} on ASM/GSM list (data_store/surveillance.csv: symbol,list)")


# ------------------------------------------------------------------ PAGE: Journal & live scoreboard
def _loader(sym):
    try:
        return D.hist(sym + ".NS", "1y")[1]
    except Exception:
        return None


def page_journal():
    ui.banner("📒", "Signal Journal & Live Scoreboard", "Every logged idea is graded with real later prices. This is the only unbiased measure of the true win-rate - and it switches off strategies that stop working.")
    jdf = J.load()
    a, b, c = st.columns(3)
    with a:
        grade_now = st.button("🧮 Grade open ideas now", key="pro_grade", **STRETCH)
    if grade_now:
        with st.spinner("Fetching prices and grading…"):
            res = J.grade_open(_loader)
        st.success(f"Closed {res['closed']} idea(s); {res['open']} still open.")
        jdf = J.load()
    with b:
        st.download_button("⬇️ Download journal (CSV)", jdf.to_csv(index=False), "signal_journal.csv", "text/csv", **STRETCH)
    with c:
        up = st.file_uploader("Restore / merge journal CSV", type="csv", key="pro_j_up", label_visibility="collapsed")
    if up is not None:
        try:
            new = pd.read_csv(up)
            merged = pd.concat([jdf, new[[x for x in J.COLS if x in new.columns]]]).drop_duplicates("key", keep="last")
            J.save(merged); jdf = J.load(); st.success(f"Journal now has {len(jdf)} rows.")
        except Exception as e:
            st.error(f"Could not merge: {e}")
    st.caption("⚠️ On Streamlit Cloud the app's disk is temporary. For a permanent journal let the GitHub Action (daily_job) log and commit `data_store/signal_journal.csv`, or download/restore it here.")
    closed = J.closed_trades(jdf)
    m = st.columns(5)
    m[0].metric("Logged ideas", len(jdf)); m[1].metric("Closed", len(closed)); m[2].metric("Open", int((jdf["status"] == "OPEN").sum()))
    m[3].metric("Live win rate", f"{closed['win'].mean() * 100:.0f}%" if len(closed) else "n/a")
    m[4].metric("Live expectancy", f"{closed['R'].mean():+.2f} R" if len(closed) else "n/a")
    if closed.empty:
        st.info("No closed ideas yet. Log ideas from the Action Board; they are graded automatically as their holding window ends.")
    else:
        t1, t2, t3 = st.tabs(["By strategy", "By tier / grade", "Decay monitor"])
        with t1:
            st.dataframe(J.scoreboard(jdf, "strategy"), hide_index=True, **STRETCH)
            st.caption("'gap_vs_claim' = live win% minus the probability the app claimed. Persistently negative means the probabilities are too optimistic.")
        with t2:
            st.dataframe(J.scoreboard(jdf, "tier"), hide_index=True, **STRETCH)
            st.dataframe(J.scoreboard(jdf, "grade"), hide_index=True, **STRETCH)
        with t3:
            dm = J.decay_monitor(jdf)
            st.dataframe(dm, hide_index=True, **STRETCH) if len(dm) else st.info("Need more closed trades.")
            st.caption("DEMOTE = last-30-trade expectancy below -0.10R: the Action Board automatically marks that strategy+side as failing a hard check until it recovers.")
        eq = J.paper_equity(jdf, risk_cfg().capital, risk_cfg().risk_pct)
        if len(eq):
            st.markdown("**Paper equity curve** (if every closed idea had risked your set % of capital)")
            st.line_chart(eq)
            ds = RK.drawdown_state(eq, risk_cfg())
            st.metric("Current drawdown", f"{ds['dd_pct']:.1f}%", ds["action"])
    st.markdown("**Open & recent ideas**")
    st.dataframe(jdf.tail(60).iloc[::-1][["date", "symbol", "strategy", "side", "tier", "grade", "prob_cal", "status", "R", "exit_date"]], hide_index=True, **STRETCH)


# ------------------------------------------------------------------ PAGE: Risk & portfolio plan
def page_risk():
    ui.banner("🧮", "Risk Engine & Portfolio Plan", "Position size from the stop distance, scaled by market regime and drawdown; limits on heat, sectors, correlation and liquidity.")
    a, b, c, d = st.columns(4)
    with a:
        st.number_input("Capital (₹)", min_value=50_000, max_value=100_000_000, step=50_000, key="pro_capital")
    with b:
        st.number_input("Risk per trade %", min_value=0.1, max_value=5.0, step=0.1, key="pro_risk_pct")
    with c:
        st.number_input("Max position % of capital", min_value=2, max_value=100, step=1, key="pro_max_pos")
    with d:
        st.number_input("Max open positions", min_value=1, max_value=30, step=1, key="pro_max_n")
    e, f, g_, h = st.columns(4)
    with e:
        st.number_input("Max portfolio heat % (total risk)", min_value=1.0, max_value=30.0, step=0.5, key="pro_heat")
    with f:
        st.number_input("Max positions per sector", min_value=1, max_value=10, step=1, key="pro_sector_cap")
    with g_:
        st.number_input("Halve risk at drawdown %", min_value=2.0, max_value=30.0, step=0.5, key="pro_dd_reduce")
    with h:
        st.number_input("Pause at drawdown %", min_value=5.0, max_value=50.0, step=0.5, key="pro_dd_pause")
    st.checkbox("Use fractional Kelly (25%) from the MEASURED edge, capped at the risk % above", key="pro_kelly")
    ctx = _need_scan()
    if ctx is None:
        return
    ctx = get_ctx()
    board = get_board(ctx)
    regime_strip(ctx)
    cfg = ctx["cfg"]
    eq = J.paper_equity(J.load(), cfg.capital, cfg.risk_pct)
    ds = RK.drawdown_state(eq, cfg)
    st.info(f"Regime multiplier x{ctx['regime']['size_mult']:.2f} · drawdown state: {ds['action']} ({ds['dd_pct']:.1f}%) → effective risk per trade ≈ {cfg.risk_pct * ctx['regime']['size_mult'] * ds['mult']:.2f}%")
    picks = R.dedupe_for_portfolio(board) if len(board) else pd.DataFrame()
    if picks.empty:
        st.warning("No TAKE or LEAN executable ideas right now - hold cash. (Try Strictness = Opportunistic on the Action Board to see more.)")
        return
    orders, s = RK.build_portfolio(picks, cfg, ctx["scan"].get("rets"), ctx["regime"]["size_mult"], ds["mult"], ctx.get("lots"))
    m = st.columns(4)
    m[0].metric("Positions", s["n"]); m[1].metric("Capital deployed", f"₹{s['deployed']:,.0f}", f"{s['deployed_pct']:.0f}%")
    m[2].metric("Portfolio heat", f"{s['heat_pct']:.2f}%"); m[3].metric("Max loss if all stops hit", f"₹{s['max_loss_rs']:,.0f}")
    if len(orders):
        show = orders[["stock", "side", "strategy", "tier", "conviction", "entry", "stop", "target", "qty", "value", "risk_rs", "reward_rs", "capped_by", "mode_text"]]
        st.dataframe(show, hide_index=True, **STRETCH)
        st.download_button("⬇️ Order tickets (CSV)", show.to_csv(index=False), "portfolio_plan.csv", "text/csv")
    if s["skipped"]:
        with st.expander(f"Why {len(s['skipped'])} TAKE idea(s) were not included"):
            st.dataframe(pd.DataFrame(s["skipped"]), hide_index=True, **STRETCH)
    ui.kind_note("Sizing is arithmetic, not a promise: a stop can gap (the simulator charges gap losses honestly). Costs (STT, charges, slippage) are modelled in costs.py - verify against your broker's contract note.")


# ------------------------------------------------------------------ PAGE: Labs
def _subset_prices(ctx, n: int):
    syms = sorted(ctx["scan"]["results"], key=lambda s: -(ctx["scan"]["results"][s].get("turnover_cr") or 0))[:n]
    fr = D.download_daily(tuple(s + ".NS" for s in syms) + (D.BENCH,), "3y")
    bench = fr.pop(D.BENCH, None)
    return {k.replace(".NS", ""): v for k, v in fr.items()}, bench


def page_labs():
    ui.banner("🧪", "Edge Labs", "Test ideas before you trust them: mean-reversion statistics, exit models, cross-sectional ranking, and the ML meta-label filter.")
    ctx = _need_scan()
    if ctx is None:
        return
    t1, t2, t3, t4, t5 = st.tabs(["Mean-Reversion Lab", "Exit-Model Lab", "Rank Lab", "ML Meta-Label Lab", "Cost calculator"])
    with t1:
        mr = ctx["scan"].get("mr_trades")
        if mr is None or len(mr) == 0:
            st.info("No mean-reversion trades in this scan.")
        else:
            rows = []
            for side in ("BUY", "SELL"):
                for k, lab in ((1, "any 1+ setup"), (2, "2+ setups"), (3, "all 3 setups")):
                    for oos in (False, True):
                        g = mr[(mr["side"] == side) & (mr["setups"] >= k) & ((mr["oos"]) if oos else True)]
                        if len(g) >= 20:
                            R_ = g["R"].astype(float)
                            rows.append({"Side": side, "Setups": lab, "Sample": "out-of-sample" if oos else "all 3y", "Trades": len(g), "Win %": round((R_ > 0).mean() * 100, 1),
                                         "Avg R": round(R_.mean(), 3), "PF": round(R_[R_ > 0].sum() / max(-R_[R_ < 0].sum(), 1e-9), 2), "Avg bars": round(g["bars"].mean(), 1)})
            st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
            st.caption("Rule: buy RSI-2<10 / IBS<0.2 / close below lower Bollinger inside an up-trend (SELL mirrored in a down-trend); exit when the close crosses its 5-day average; stop 2xATR; 5-bar time-stop. "
                       "Mean-reversion wins often but wins are small - the expectancy column is what matters.")
    with t2:
        c = st.columns(4)
        with c[0]:
            tf = st.selectbox("Horizon", R.TFS, index=1, key="lab_ex_tf")
        with c[1]:
            n = st.slider("Stocks (most liquid)", 20, 120, 50, 10, key="lab_ex_n")
        with c[2]:
            side = st.radio("Side", ["BUY", "SELL", "Both"], horizontal=True, key="lab_ex_side")
        with c[3]:
            pull = st.checkbox("Also test pullback-limit entry", value=True, key="lab_ex_pull")
        if st.button("Run exit-model comparison", key="lab_ex_run"):
            with st.spinner("Simulating every exit model on the same entries…"):
                prices, bench = _subset_prices(ctx, n)
                frames = XT.prepare(prices, bench, tf)
                tfd = next(t for t in E.TIMEFRAMES if t["label"] == tf)
                tm, sm = E.profile_mults(ui.profile_name())
                models = [m for m in XT.MODELS if m != "rule_sma5"]
                res = XT.compare_models(frames, (lambda s: side in ("Both", s)), tfd["n"], tm, sm, models, ("next_open", "pullback") if pull else ("next_open",))
            st.session_state["lab_ex_res"] = res
        res = st.session_state.get("lab_ex_res")
        if res is not None and len(res):
            st.dataframe(res.round(2), hide_index=True, **STRETCH)
            st.caption("Same signals, different exits. 'Fill %' < 100 means the pullback limit was not reached (those trades simply do not happen). Choose by expectancy and drawdown, not by win-rate alone.")
    with t3:
        n = st.slider("Stocks in the ranking test", 40, 160, 100, 10, key="lab_rk_n")
        c1, c2 = st.columns(2)
        with c1:
            hold = st.selectbox("Rebalance / hold (trading days)", [10, 21, 42], index=1, key="lab_rk_hold")
        with c2:
            lb = st.selectbox("Momentum look-back (days)", [63, 126, 189], index=1, key="lab_rk_lb")
        if st.button("Run quintile back-test", key="lab_rk_run"):
            with st.spinner("Ranking the universe period by period…"):
                prices, _ = _subset_prices(ctx, n)
                closes = pd.DataFrame({k: v["Close"] for k, v in prices.items()})
                st.session_state["lab_rk_res"] = RKG.quintile_backtest(closes, hold=hold, lookback=lb)
        q = st.session_state.get("lab_rk_res")
        if q and q.get("ok"):
            st.dataframe(q["table"], **STRETCH)
            st.metric("Top-minus-bottom quintile spread (avg per period)", f"{q['spread']:+.2f}%", f"t-stat {q['t_stat']:.1f} over {q['n_periods']} periods")
            st.success("Momentum ranking has been monotonic (Q1→Q5) on this sample." if q["monotonic"] else "Not monotonic: ranking edge is weak or noisy on this sample - do not lean on the rank check heavily.")
        elif q is not None:
            st.info("Not enough history for this setting.")
    with t4:
        st.markdown("The rule engine proposes; a small gradient-boosted model estimates whether *this* setup reaches its target before its stop. It is trained with purged walk-forward folds and **only used if it beats the rules out-of-sample**.")
        c = st.columns(3)
        with c[0]:
            tf = st.selectbox("Horizon", R.TFS, index=1, key="lab_ml_tf")
        with c[1]:
            n = st.slider("Stocks", 30, 160, 100, 10, key="lab_ml_n")
        with c[2]:
            go_ml = st.button("Train & validate", key="lab_ml_run")
        if go_ml:
            prog = st.progress(0.0)
            prices, bench = _subset_prices(ctx, n)
            res = MT.run(prices, bench, tf, ui.profile_name(), progress=lambda f, m: prog.progress(min(f, 1.0), m))
            st.session_state["meta_res"] = res
            if res.get("ok") and len(res.get("scores", [])):
                sc = res["scores"].copy(); sc["tf"] = tf; sc["ok"] = res["meta_ok"]
                N.save_df("meta_scores.csv", sc)
        res = st.session_state.get("meta_res")
        if res and res.get("ok"):
            (st.success if res["meta_ok"] else st.warning)(res["verdict"])
            m = st.columns(4)
            m[0].metric("Out-of-sample AUC", f"{res['auc']:.3f}", "0.50 = coin flip"); m[1].metric("Win-rate lift (filtered vs all)", f"{res['lift_win']:+.1f} pts")
            m[2].metric("OOS trades", res["n_oos"]); m[3].metric("Training rows", res["n_train_rows"])
            st.dataframe(res["report"].round(3), hide_index=True, **STRETCH)
            st.caption("ML scores are attached to Short-Swing ideas on the Action Board only when the filter is validated. Horizon used for live scoring: " + res["tf"])
        elif res:
            st.info(res.get("reason", "Could not train."))
    with t5:
        cs = __import__("costs")
        c = st.columns(4)
        with c[0]:
            prod = st.selectbox("Product", list(cs.PRODUCTS), key="lab_cost_prod")
        with c[1]:
            val = st.number_input("Trade value (₹)", 10_000, 50_000_000, 200_000, 10_000, key="lab_cost_val")
        with c[2]:
            adv = st.number_input("Stock avg daily traded value (₹ Cr)", 0.5, 5000.0, 50.0, 0.5, key="lab_cost_adv")
        with c[3]:
            atr = st.number_input("Daily ATR %", 0.3, 8.0, 1.8, 0.1, key="lab_cost_atr")
        st.metric("Round-trip cost", f"{cs.round_trip_cost_pct(prod, val, adv * 1e7, atr):.3f}%", f"charges {cs.charges_pct(prod, val):.3f}% + slippage {2 * cs.slippage_bps(val, adv * 1e7, atr) / 100:.3f}%")
        st.caption("Delivery STT is 0.10% on BOTH sides, so a delivery round trip costs ≥ 0.22% before slippage - far more than the 0.10% most dashboards assume. Rates are constants in costs.py.")


# ------------------------------------------------------------------ PAGE: Alerts & automation
def page_alerts():
    ui.banner("🔔", "Alerts & Automation", "Telegram / e-mail daily plan, and the GitHub Action that keeps data, journal and alerts running even when this app is closed.")
    try:
        sec = st.secrets
    except Exception:
        sec = None
    cfg = AL.get_cfg(sec)
    ok = AL.configured(cfg)
    c = st.columns(2)
    c[0].metric("Telegram", "configured" if ok["telegram"] else "not configured")
    c[1].metric("E-mail", "configured" if ok["email"] else "not configured")
    ctx = _need_scan()
    if ctx is None:
        return
    board = get_board(ctx)
    digest = AL.format_digest(board, ctx["regime"])
    st.text_area("Digest preview", digest, height=260, key="pro_digest")
    a, b = st.columns(2)
    with a:
        tg = st.button("Send to Telegram", key="pro_tg", disabled=not ok["telegram"], **STRETCH)
    with b:
        ml = st.button("Send by e-mail", key="pro_mail", disabled=not ok["email"], **STRETCH)
    if tg:
        st.write(AL.send_telegram(digest, cfg))
    if ml:
        st.write(AL.send_email("Trader Dashboard - daily plan", digest, cfg))
    st.markdown("""
**Setup (5 minutes)**
1. Telegram: talk to **@BotFather** → `/newbot` → copy the token. Send any message to your bot, then open `https://api.telegram.org/bot<TOKEN>/getUpdates` to read your `chat.id`.
2. GitHub repo → *Settings → Secrets and variables → Actions* → add `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` (optional: `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `ALERT_EMAIL_TO`).
3. Same secrets in Streamlit Cloud → *App settings → Secrets* (TOML: `TELEGRAM_BOT_TOKEN = "..."`) if you want the buttons above to work.
4. The workflow `.github/workflows/daily_job.yml` runs on weekdays: **9:00 AM IST** pre-market plan and **7:00 PM IST** end-of-day job (fetch NSE data → scan → log ideas → grade old ideas → alert → commit `data_store/`).
5. Use *Actions → Daily job → Run workflow* to test it once manually.
""")
