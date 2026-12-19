"""Unified Confluence Radar: a Trader Dashboard signal (tier + calibrated probability) is only 'confluence' when the Quant Screener
checks (signal box, smart-money flow, breakout) point the same way. Two independent systems agreeing filters out many false signals."""
import numpy as np
import pandas as pd
import streamlit as st

import data as D
import engine as E
import quant_screener as Q
import ui
from knowledge import BENCH, UNI

SMF = ["Bearish", "Neutral", "Bullish"]


def qs_view(d):
    x = Q.ind(d, "1d"); b, s = Q.signals(x, Q.levels(x, "1d")); up, dn = Q.breakouts(x); r = x.iloc[-1]
    return dict(bull=sum(b.values()), bear=sum(s.values()), smf=int(r.smf), bo="BO" if up.iloc[-3:].any() else "BD" if dn.iloc[-3:].any() else "-",
                rvol=round(float(r.Volume / r.vavg), 2) if r.vavg > 0 else 0.0)


def build(rows, data, need=3):
    """rows = [(symbol, priced tf row)]; data = {symbol: daily OHLCV}. One dict per stock with a verdict."""
    out = []
    for sym, t in rows:
        d = data.get(sym)
        if d is None or len(d) < 60: continue
        try: q = qs_view(d)
        except Exception: continue
        sd = 1 if t["signal"] == "BUY" else -1
        mine, opp = (q["bull"], q["bear"]) if sd > 0 else (q["bear"], q["bull"])
        verdict = "✅ Confluence" if mine >= need and q["smf"] * sd >= 0 else "⚠️ Conflict" if opp > mine and q["smf"] * sd < 0 else "➖ Partial"
        out.append({"Stock": sym, "Signal": t["signal"], "Tier": t.get("tier", "-"), "Prob %": t.get("prob"), "Entry": t.get("entry"),
                    "Target": t.get("target"), "Stop": t.get("stop"), "QS checks": "%d/5" % mine, "Smart money": SMF[q["smf"] + 1],
                    "Breakout (3 bars)": q["bo"], "RVOL": q["rvol"], "Verdict": verdict})
    return out


GROUPS = ("TD signal only", "TD + Quant Screener agree", "TD signal, Quant Screener NOT confirming")


def qs_series(d):
    """Quant Screener checks for every daily bar (vectorised; same definitions as Q.signals on the 1d timeframe) -> bull, bear, smf."""
    x = Q.ind(d, "1d"); c = x.Close
    hh, ll = x.High.rolling(20).max().shift(1), x.Low.rolling(20).min().shift(1); dh, dl = x.High.rolling(20).max(), x.Low.rolling(20).min()
    bull = pd.concat([c > hh, x.Volume > 1.5 * x.vavg, c > x.High.shift(1), (c - dl) / (dh - dl).clip(lower=1e-9) >= .7, (c > hh) & (c.shift(1) > hh)], axis=1).sum(axis=1)
    bear = pd.concat([c < ll, c < x.vwap, c <= x.Low.shift(1).rolling(19).min(), c < x.Low.shift(1), (c < ll) & (c.shift(1) < ll)], axis=1).sum(axis=1)
    return bull.values, bear.values, x.smf.values


def backtest(frames, bench_df, tf_label, profile, tier_min, need):
    """Past performance of every historical Trader Dashboard signal (tier >= tier_min) split by whether the Quant Screener confirmed it.
    Same trade simulator as the Validation page: next-open entry, plan target / stop, stop first on ambiguous bars, costs, non-overlapping."""
    tf = E.TF_BY_LABEL[tf_label]; fam, n = tf["family"], tf["n"]; tm, sm = E.profile_mults(profile)
    regime, bench = E.market_regime(bench_df); acc = {g: [] for g in GROUPS}
    for sym, df in frames.items():
        if len(df) < 260: continue
        try:
            d = E.ind(df); fl = E.pattern_flags(d); b = None if bench is None else bench.reindex(d.index, method="ffill")
            sc = E.family_scores(d, fl, regime, b)[fam]; g = E.gate_frame(d, fl, sc, regime, b, fam); qb, qe, qm = qs_series(df)
            if len(qb) != len(d): continue
        except Exception: continue
        for side in ("BUY", "SELL"):
            sd = 1 if side == "BUY" else -1
            pos = np.where(E.tier_codes(g[side], sc, side) >= tier_min)[0]
            ok = ((qb if sd > 0 else qe)[pos] >= need) & (qm[pos] * sd >= 0)
            for gname, p in ((GROUPS[0], pos), (GROUPS[1], pos[ok]), (GROUPS[2], pos[~ok])):
                p = p[E.declutter_mask(p, n)] if len(p) else p
                r = E.simulate_signals(d, p, side, n, tm, sm)
                if r: acc[gname].append((d.index[r["pos"]].values, r["R"], r["out"], r["hit"], r["ret"]))
    dates = np.concatenate([a[0] for v in acc.values() for a in v]) if any(acc.values()) else np.array([])
    cut = np.sort(dates)[int(.6 * len(dates))] if len(dates) else None
    rows = []
    for gname, parts in acc.items():
        for per in ("All history", "Out-of-sample (last 40%)"):
            sel = [(a[1], a[2], a[3], a[4]) if per == "All history" else tuple(z[a[0] >= cut] for z in a[1:]) for a in parts]
            if not sel: continue
            m = E.trade_metrics(*[np.concatenate([z[i] for z in sel]) for i in range(4)])
            if m["n"] == 0: continue
            rows.append({"Group": gname, "Period": per, "Trades": m["n"], "Target hit %": round(m["win"], 1), "Stopped %": round(m["loss"], 1), "Expired %": round(m["expired"], 1),
                         "Profitable at exit %": round(m["hit"], 1), "Expectancy (R)": round(m["expR"], 3), "Profit factor": round(min(m["pf"], 99.0), 2), "Avg return %": round(m["avg"], 2)})
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600, show_spinner=False)
def run_backtest(cat, tf_label, profile, tier_min, need):
    frames = D.download_daily(tuple(s + ".NS" for s in UNI[cat].split()), "3y"); bench = D.download_daily((BENCH,), "3y").get(BENCH)
    if not frames or bench is None: raise RuntimeError("market data unavailable")   # failures are never cached
    return backtest(frames, bench, tf_label, profile, tier_min, need), len(frames)


def backtest_ui(tf, need):
    with st.expander("📈 Past win-rate & expectancy: does confluence really help? (backtest)"):
        a, b, c = st.columns(3)
        cat = a.selectbox("Universe", list(UNI), key="cf_bt_cat"); tname = b.selectbox("Min Trader Dashboard tier", ["A+", "A", "B"], index=2, key="cf_bt_tier")
        prof = c.selectbox("Trade plan", list(E.PLAN_PROFILES), key="cf_bt_plan")
        st.caption("Replays ~3 years of every Trader Dashboard signal on the %s universe for horizon **%s**, and splits them by whether the Quant Screener (≥ %d of 5 checks + smart money) confirmed. "
                   "Break-even win-rate for this plan: %.0f%%." % (cat, tf, need, E.breakeven_winrate(prof)))
        if st.button("▶ Run backtest (1-3 minutes)", key="cf_bt_run"):
            with st.spinner("Downloading 3 years of data and replaying signals…"):
                try: st.session_state["cf_bt"] = dict(zip(("df", "n"), run_backtest(cat, tf, prof, {"A+": 3, "A": 2, "B": 1}[tname], need)), tf=tf, cat=cat)
                except Exception as e: st.error("Backtest could not run: %s. Press Refresh Terminal and retry." % e)
        r = st.session_state.get("cf_bt")
        if not r: return
        df = r["df"]; st.caption("Result for %s · %s · %d stocks" % (r["cat"], r["tf"], r["n"]))
        if df.empty: st.info("No historical signals met these filters. Lower the tier or the Quant Screener checks."); return
        st.dataframe(df, hide_index=True, **ui.STRETCH)
        o = df[df.Period.str.startswith("Out")].set_index("Group")
        if GROUPS[0] in o.index and GROUPS[1] in o.index:
            a1, b1 = o.loc[GROUPS[0]], o.loc[GROUPS[1]]; gain = b1["Expectancy (R)"] - a1["Expectancy (R)"]
            if b1["Trades"] >= 30 and gain > 0.02: st.success("Out-of-sample: confluence expectancy %.3f R vs %.3f R for the TD signal alone (+%.3f R) on %d trades. Confluence helped in this test." % (b1["Expectancy (R)"], a1["Expectancy (R)"], gain, b1["Trades"]))
            else: st.warning("Out-of-sample: confluence %.3f R (%d trades) vs TD alone %.3f R. No clear improvement, or too few trades (<30) to trust. Do not rely on it." % (b1["Expectancy (R)"], b1["Trades"], a1["Expectancy (R)"]))
        st.caption("Expectancy in R = average profit per trade in units of the risk taken; positive means the plan made money on average. Past results do not guarantee future results.")


def page_confluence():
    ui.banner("🧭", "Unified Confluence Radar", "Trader Dashboard tier / probability + Quant Screener signal box, smart-money flow and breakouts must agree")
    c1, c2, c3 = st.columns([3, 2, 2])
    tf = c1.radio("Horizon", E.TF_LABELS, horizontal=True, index=1, key="cf_tf")
    tiers = c2.multiselect("Trader Dashboard tiers", ["A+", "A", "B", "C"], default=["A+", "A", "B"], key="cf_tiers")
    need = c3.slider("Min Quant Screener checks (of 5)", 2, 5, 3, key="cf_need")
    backtest_ui(tf, need)
    with st.spinner("Loading Trader Dashboard scan…"):
        res = D.scan_master()["results"]
    if not res:
        st.error("Market data abhi load nahi ho paya. 'Refresh Terminal' dabakar dobara try karein."); return
    rows = [(s, ui.priced(r["tf"][tf])) for s, r in res.items()]
    rows = [(s, t) for s, t in rows if t["signal"] in ("BUY", "SELL") and t["tier"] in tiers]
    if not rows:
        st.info("No BUY / SELL setups for these tiers on this horizon right now."); return
    with st.spinner("Running Quant Screener checks on %d setups…" % len(rows)):
        data, src, _ = Q.get_bulk(tuple(sorted(s for s, _ in rows)), "1d", "2y")
    df = pd.DataFrame(build(rows, data, need))
    st.caption("Quant Screener data: %s · %d of %d setups checked · horizon: %s" % (src, len(data), len(rows), tf))
    if df.empty:
        st.warning("Quant Screener data could not be loaded for these stocks. Press Refresh Terminal."); return
    for title, sig in (("🟢 BUY confluence", "BUY"), ("🔴 SELL confluence", "SELL")):
        x = df[(df.Signal == sig) & (df.Verdict == "✅ Confluence")].sort_values("Prob %", ascending=False)
        st.subheader("%s (%d)" % (title, len(x)))
        st.dataframe(x.drop(columns="Verdict"), hide_index=True, **ui.STRETCH) if len(x) else st.caption("None right now.")
    with st.expander("⚠️ Partial / conflicting setups (the two systems do not agree)"):
        st.dataframe(df[df.Verdict != "✅ Confluence"].sort_values(["Verdict", "Prob %"], ascending=[True, False]), hide_index=True, **ui.STRETCH)
    st.caption("Agreement filters out weak setups but also shrinks the list. It does not guarantee a win: check the 🧪 Validation page for measured expectancy.")
