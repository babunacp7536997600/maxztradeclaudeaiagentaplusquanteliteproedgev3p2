"""
Action Board engine: turns the raw scan into ONE consistent, explainable recommendation list for every strategy and time-frame.

Each candidate passes through the same checklist (technical tier, calibrated probability, MEASURED out-of-sample edge, weekly trend, market regime,
cross-sectional rank, delivery %, F&O OI build-up, liquidity & costs, events / surveillance / circuit, executability, live decay monitor, ML filter)
and ends as  TAKE / WATCH / SKIP / AVOID  with the reasons written out.
"""
from __future__ import annotations
import math
from datetime import date

import numpy as np
import pandas as pd

import costs
import engine as E
import events as EV
import execution as XE
import nse_data as N
import regime_plus as RP
import risk as RK

# strategy -> (kind, timeframe label)
STRATEGIES = {
    "Intraday": ("td", "1 Day"), "Short Swing": ("td", "5 Trading Days"), "F&O": ("td", "2 Weeks"), "Swing": ("td", "2-5 Weeks"),
    "Positional": ("td", "3 Months"), "Long Term": ("td", "6 Months+"), "Mean-Reversion": ("mr", "5 Trading Days"), "Momentum Leaders": ("rank", "1 Month"),
}
STRATEGY_NOTES = {
    "Intraday": "Same-day trade (square off by 3:15 PM). Uses daily-bar statistics - time the entry on a 15-min chart.",
    "Short Swing": "Hold ~1 week. Trend + momentum continuation.", "F&O": "~2 weeks, F&O stocks only. SELL = stock futures.",
    "Swing": "2-5 weeks trend trade.", "Positional": "~3 months, weekly-chart trend.", "Long Term": "6 months+ investing, weekly/monthly trend.",
    "Mean-Reversion": "Buy sharp dips inside an up-trend (RSI-2 / IBS / Bollinger); exit when price closes back above its 5-day average. Higher win-rate, smaller wins.",
    "Momentum Leaders": "Top-decile relative-strength leaders in a confirmed up-trend (cross-sectional momentum). ~1 month.",
}
TFS = [t["label"] for t in E.TIMEFRAMES]
# Strictness modes.  HARD fail -> at best WATCH.  MEDIUM fail -> at best LEAN (half size).  Everything else is SOFT (counted).
MODES = {
    "Strict": {"hard": {"edge", "weekly", "regime", "decay", "cost", "prob"}, "medium": set(), "lean": False},
    "Balanced": {"hard": {"edge", "decay", "cost", "prob"}, "medium": {"weekly", "regime"}, "lean": True},
    "Opportunistic": {"hard": {"decay", "cost"}, "medium": {"edge", "prob", "weekly", "regime"}, "lean": True},
}
DEFAULT_MODE = "Balanced"
LEAN_SIZE = 0.5                      # LEAN ideas are sized at half of a TAKE idea
SOFT = {"rank", "delivery", "oi", "liquidity", "meta", "tier"}
CHECK_LABEL = {"tier": "Technical tier", "prob": "Probability", "edge": "Measured edge", "weekly": "Weekly trend", "regime": "Market regime", "rank": "Rank",
               "delivery": "Delivery %", "oi": "F&O OI", "liquidity": "Liquidity", "cost": "Costs", "decay": "Live record", "meta": "ML filter", "event": "Events"}


def make_ctx(scan: dict, profile: str, basis: str, min_prob: int | None = None, cfg: RK.RiskCfg | None = None, vix_df: pd.DataFrame | None = None,
             demoted: set | None = None, meta_scores: pd.DataFrame | None = None, meta_ok: bool = False, today: date | None = None, mode: str = DEFAULT_MODE) -> dict:
    """min_prob=None -> AUTO floor: the signal must beat the horizon's own base hit-rate by 2 points (never below 50 %)."""
    deliv = N.delivery_table()
    oi = N.oi_table()
    part = N.participant_table()
    lots = N.fno_lots()
    if lots:
        XE.set_fno_lots(lots)
    br = RP.breadth(list(scan["results"].values()))
    vix = RP.vix_state(vix_df["Close"] if vix_df is not None and len(vix_df) else None)
    fii = RP.fii_state(part)
    reg = RP.composite(int(scan.get("regime_state", 0)), vix, br, fii)
    ms = {}
    if meta_scores is not None and len(meta_scores):
        ms = {(r.symbol, r.side): (r.meta_p, bool(r.meta_pass)) for r in meta_scores.itertuples()}
    return {"scan": scan, "profile": profile, "basis": basis, "min_prob": min_prob, "mode": mode if mode in MODES else DEFAULT_MODE, "cfg": cfg or RK.RiskCfg(), "today": today or date.today(),
            "deliv": deliv.set_index("symbol") if len(deliv) else pd.DataFrame(), "oi": oi.set_index("symbol") if len(oi) else pd.DataFrame(),
            "events": EV.load_events(), "ban": N.fo_ban_set(), "surv": EV.load_surveillance(), "demoted": demoted or set(),
            "meta": ms, "meta_ok": meta_ok, "regime": reg, "breadth": br, "vix": vix, "fii": fii, "lots": lots,
            "val": scan.get("val_agg", pd.DataFrame()), "mr": scan.get("mr_trades", pd.DataFrame())}


def base_rate(ctx, label: str, side: str) -> float:
    """Hit-rate of 'price is higher/lower after n days' with NO signal (from the scan's calibration)."""
    try:
        b = float(ctx["scan"]["calib"][label]["base_up"])
    except Exception:
        b = 53.0
    return b if side == "BUY" else 100.0 - b


def prob_floor(ctx, label: str, side: str, kind: str = "td") -> tuple[float, str]:
    if ctx["min_prob"] is not None:
        return float(ctx["min_prob"]), "manual floor"
    if kind == "mr":
        return 50.0, "auto: reversion win-rate must beat a coin flip"
    b = base_rate(ctx, label, side)
    return max(50.0, round(b + 2.0, 1)), f"auto: base hit-rate {b:.0f}% + 2 pts"


# ------------------------------------------------------------------ measured edge lookups
def edge_for(ctx, label: str, side: str, tier: str) -> dict:
    val = ctx["val"]
    if val is None or len(val) == 0:
        return {"n": 0}
    tb = tier if tier in ("A+", "A", "B") else "ALL"
    for oos in (True, None):
        s = E.summarize_val(val, label=label, side=side, profile=ctx["profile"], tier=tb, oos=oos)
        if s.get("n", 0) >= 30:
            return {**s, "scope": "out-of-sample (last 40%)" if oos else "full 3y (in-sample)", "tier_used": tb}
    return {"n": 0}


def mr_edge(ctx, side: str, setups: int) -> dict:
    t = ctx["mr"]
    if t is None or len(t) == 0:
        return {"n": 0}
    for oos in (True, None):
        m = (t["side"] == side) & (t["setups"] >= max(setups, 1) if setups >= 2 else t["setups"] >= 1)
        if oos:
            m &= t["oos"]
        g = t[m]
        if len(g) >= 30:
            R = g["R"].astype(float).values
            neg = float(-R[R < 0].sum())
            return {"n": int(len(R)), "win": float((R > 0).mean() * 100), "expR": float(R.mean()), "pf": float(R[R > 0].sum() / neg) if neg > 0 else float("inf"),
                    "scope": "out-of-sample (last 40%)" if oos else "full 3y (in-sample)", "avg_bars": float(g["bars"].mean())}
    return {"n": 0}


def edge_text(e: dict) -> str:
    if not e or e.get("n", 0) == 0:
        return "no measured edge yet (too few historical signals)"
    pf = "inf" if e["pf"] == float("inf") else f"{e['pf']:.2f}"
    return f"{e['win']:.0f}% win · {e['expR']:+.2f}R/trade · PF {pf} · n={e['n']} · {e['scope']}"


# ------------------------------------------------------------------ checklist
def _chk(name, status, detail, key):
    return {"name": name, "status": status, "detail": detail, "key": key}          # status: pass | fail | na | block


def _side_ok_regime(ctx, side):
    g = ctx["regime"]
    if side == "BUY":
        return g["buy_ok"] and g["label"] not in ("Risk-off",), f"market {g['label']} (score {g['score']:+.0f})"
    return g["sell_ok"] and g["label"] not in ("Risk-on",), f"market {g['label']} (score {g['score']:+.0f})"


def checklist(row: dict, r: dict, ctx: dict) -> list[dict]:
    x, side, sym, strat = r.get("x") or {}, row["side"], row["stock"], row["strategy"]
    out = []
    # 1 technical tier + probability
    tier = row["tier"]
    out.append(_chk("Technical tier", "pass" if tier in ("A+", "A") else ("fail" if tier in ("C", "-") else "pass-soft"), f"{tier} ({row.get('gates_pass', '-')}/8 gates)" if row.get("kind") == "td" else f"{tier} ({row.get('setups', 0)} concurrent setup(s))", "tier"))
    fl, why_fl = prob_floor(ctx, row["lbl"], side, row.get("kind", "td"))
    row["prob_floor"] = fl
    out.append(_chk("Calibrated probability", "pass" if row["prob_cal"] >= fl else "fail", f"{row['prob_cal']}% vs needed {fl:.0f}% ({why_fl})", "prob"))
    # 2 measured edge
    e = row["edge"]
    if e.get("n", 0) >= 30:
        out.append(_chk("Measured edge (this horizon & tier)", "pass" if e["expR"] > 0 else "fail", edge_text(e), "edge"))
    else:
        out.append(_chk("Measured edge (this horizon & tier)", "na", "not enough history to verify", "edge"))
    # 3 weekly trend
    if strat == "Intraday":
        out.append(_chk("Weekly trend aligned", "na", "not required for same-day trades", "weekly"))
    else:
        if not x:
            out.append(_chk("Weekly trend aligned", "na", "feature data unavailable for this stock", "weekly"))
        else:
            ok = x.get("wk_up") if side == "BUY" else x.get("wk_dn")
            out.append(_chk("Weekly trend aligned", "pass" if ok else "fail", "weekly chart " + ("agrees" if ok else "does not agree") + f" with the {side}", "weekly"))
    # 4 regime
    ok, det = _side_ok_regime(ctx, side)
    out.append(_chk("Market regime supports it", "pass" if ok else "fail", det + ("" if ok else f" - size cut to x{ctx['regime']['size_mult']:.2f}"), "regime"))
    # 5 rank
    rp = x.get("rank_pct")
    if strat in ("Intraday", "Mean-Reversion") or rp is None:
        out.append(_chk("Relative-strength rank", "na", "not used for this strategy", "rank"))
    else:
        ok = rp >= 60 if side == "BUY" else rp <= 40
        out.append(_chk("Relative-strength rank", "pass" if ok else "fail", f"{rp:.0f}th percentile of the universe", "rank"))
    # 6 delivery
    dv = ctx["deliv"]
    if len(dv) and sym in dv.index and strat != "Long Term":
        rd = dv.loc[sym]
        good = (rd["read"].startswith("Accumulation") or rd["ratio"] >= 1.0) if side == "BUY" else (rd["read"].startswith("Distribution") or rd["ratio"] >= 1.0 and rd["chg_pct"] < 0)
        bad = rd["read"].startswith("Distribution") if side == "BUY" else rd["read"].startswith("Accumulation")
        out.append(_chk("Delivery % confirms", "fail" if bad else ("pass" if good else "na"), f"{rd['deliv_pct']:.0f}% delivered vs {rd['avg_deliv']:.0f}% average - {rd['read']}", "delivery"))
    else:
        out.append(_chk("Delivery % confirms", "na", "NSE delivery data not loaded (run the daily job)", "delivery"))
    # 7 OI buildup
    oi = ctx["oi"]
    if len(oi) and sym in oi.index:
        b = oi.loc[sym, "buildup"]
        good = b in (("Long build-up", "Short covering") if side == "BUY" else ("Short build-up", "Long unwinding"))
        bad = b in (("Short build-up",) if side == "BUY" else ("Long build-up",))
        out.append(_chk("F&O open-interest agrees", "fail" if bad else ("pass" if good else "na"), f"{b} (price {oi.loc[sym, 'price_chg_pct']:+.1f}%, OI {oi.loc[sym, 'oi_chg_pct']:+.1f}%)", "oi"))
    else:
        out.append(_chk("F&O open-interest agrees", "na", "no F&O OI data for this stock", "oi"))
    # 8 liquidity & cost coverage
    tc = r.get("turnover_cr")
    if tc is not None and tc < 2:
        out.append(_chk("Liquidity", "block", f"avg turnover only Rs {tc:.1f} Cr/day - slippage and exit risk", "liquidity"))
    else:
        out.append(_chk("Liquidity", "pass" if (tc or 0) >= 10 else "fail", f"avg turnover Rs {tc or 0:.0f} Cr/day", "liquidity"))
    cost = row["cost_pct"]
    cov = row["exp_pct"] / max(cost, 0.01)
    out.append(_chk("Target covers costs", "pass" if cov >= 4 else "fail", f"expected move {row['exp_pct']:.1f}% vs round-trip cost {cost:.2f}% ({cov:.1f}x)", "cost"))
    # 9 events
    for f in EV.flags(sym, row["n_bars"], ctx["today"], ctx["events"], ctx["ban"], ctx["surv"], x.get("circuit")):
        out.append(_chk(f["name"], "block" if f["level"] == "block" else "fail", f["detail"], "event"))
    # 10 executability
    ex = XE.executable(sym, side, strat)
    out.append(_chk("Executable in India", "block" if ex["block"] else "pass", ex["text"], "exec"))
    # 11 decay monitor
    if (strat, side) in ctx["demoted"]:
        out.append(_chk("Live track record", "fail", "this strategy+side is DEMOTED by the live journal (recent expectancy negative)", "decay"))
    # 12 ML filter
    m = ctx["meta"].get((sym, side))
    if m and ctx["meta_ok"] and row.get("kind") == "td" and strat == "Short Swing":
        out.append(_chk("ML meta-label filter", "pass" if m[1] else "fail", f"ML win-probability {m[0]:.0f}% ({'above' if m[1] else 'below'} the OOS-validated cut)", "meta"))
    return out


def grade(row: dict, checks: list[dict], mode: str = DEFAULT_MODE) -> tuple[str, list[str], list[str], list[str]]:
    m = MODES.get(mode, MODES[DEFAULT_MODE])
    blockers = [f"{c['name']}: {c['detail']}" for c in checks if c["status"] == "block"]
    failing = [c for c in checks if c["status"] == "fail"]
    hard_f = [c for c in failing if c["key"] in m["hard"]]
    med_f = [c for c in failing if c["key"] in m["medium"]]
    soft_f = [c for c in failing if c["key"] not in m["hard"] and c["key"] not in m["medium"]]
    passes = [f"{c['name']}: {c['detail']}" for c in checks if c["status"] in ("pass", "pass-soft")]
    fails = [f"{c['name']}: {c['detail']}" for c in hard_f + med_f + soft_f]
    tier = row["tier"]
    e = row["edge"]
    verified = e.get("n", 0) >= 100 and e.get("expR", 0) > 0
    only_exec = bool(blockers) and all(c["key"] == "exec" for c in checks if c["status"] == "block")
    ns = len(soft_f)
    if blockers and not only_exec:
        g = "AVOID"
    elif tier in ("C", "-") or any(c["key"] == "tier" and c["status"] == "fail" for c in checks):
        g = "SKIP"
    elif hard_f:
        g = "WATCH" if (len(hard_f) == 1 and ns <= 2) else "SKIP"
    elif med_f:
        g = "LEAN" if (m["lean"] and ns <= 2) else "WATCH"
    elif ns <= 1 and (tier in ("A+", "A") or (tier == "B" and verified)):
        g = "TAKE"
    elif ns <= 2 and m["lean"]:
        g = "LEAN"
    elif ns <= 2:
        g = "WATCH"
    else:
        g = "WATCH" if ns == 3 else "SKIP"
    if only_exec and g in ("TAKE", "LEAN", "WATCH"):
        g = "EXIT-ONLY"                      # bearish call that cannot be shorted in cash: useful only to exit / avoid a holding
    elif only_exec:
        g = "SKIP"
    return g, passes, fails, blockers


def conviction(row: dict, checks: list[dict]) -> float:
    st = {c["key"]: c["status"] for c in checks}
    p = np.clip((row["prob_cal"] - 50) / 35, 0, 1) * 35
    t = {"A+": 20, "A": 15, "B": 8}.get(row["tier"], 0)
    e = row["edge"]
    ed = float(np.clip(e["expR"] / 0.3, -1, 1)) * 15 if e.get("n", 0) >= 30 else 0.0
    sc = p + t + ed
    sc += 8 * (st.get("weekly") == "pass") + 7 * (st.get("regime") == "pass") + 7 * (st.get("rank") == "pass") + 3 * (st.get("delivery") == "pass") \
        + 3 * (st.get("oi") == "pass") + 4 * (st.get("meta") == "pass") - 8 * (st.get("decay") == "fail")
    return float(np.clip(round(sc, 1), 0, 100))


def _why(passes, fails, n=3):
    keep = [p for p in passes if not p.startswith(("Technical tier", "Executable"))][:n]
    return " · ".join(keep) if keep else "-"


# ------------------------------------------------------------------ candidates
def _row_from_td(r: dict, t: dict, strategy: str, side: str, ctx: dict) -> dict:
    tp = E.apply_profile(t, ctx["profile"], ctx["basis"])
    x = r.get("x") or {}
    fno = XE.is_fno(r["Stock"])
    prod = costs.product_for(strategy, side, fno)
    ref_val = ctx["cfg"].capital * ctx["cfg"].max_pos_pct / 100
    cost = costs.round_trip_cost_pct(prod, ref_val, x.get("adv_value"), r.get("atrp") or 1.5)
    row = {"kind": "td", "stock": r["Stock"], "name": r.get("Name", r["Stock"]), "sector": (r.get("sector") or "-"), "price": r["price"], "chg": r.get("chg", 0.0),
           "strategy": strategy, "tf": t["label"], "side": side, "tier": t["tier"], "gates_pass": t.get("gates_pass"), "score": t["score"],
           "prob_cal": int(tp["prob"]),
           "prob_blend": int(t["prob"]), "entry": tp["entry"], "stop": tp["stop"], "target": tp["target"], "target2": tp["target2"], "exp_pct": tp["exp_pct"],
           "risk_pct": tp["risk_pct"], "rr": round(tp["exp_pct"] / max(tp["risk_pct"], 1e-9), 2), "hold": t["hold"], "trail": t["trail"], "setup": t["strategy"],
           "lbl": t["label"], "n_bars": t["n"], "model": "fixed", "product": prod, "cost_pct": cost, "adv_value": x.get("adv_value"), "turnover_cr": r.get("turnover_cr")}
    row["edge"] = edge_for(ctx, t["label"], side, t["tier"])
    row["edge_win"] = (row["edge"]["win"] / 100.0) if row["edge"].get("n", 0) >= 30 else None
    tm, sm = E.profile_mults(ctx["profile"])
    row["edge_payoff"] = tm / sm
    return row


def _finish(row: dict, r: dict, ctx: dict) -> dict:
    checks = checklist(row, r, ctx)
    g, passes, fails, blockers = grade(row, checks, ctx["mode"])
    row.update({"checks": checks, "grade": g, "conviction": conviction(row, checks), "passes": passes, "fails": fails, "blockers": blockers})
    row["why"] = _why(passes, fails)
    ex = XE.executable(row["stock"], row["side"], row["strategy"])
    row["mode_text"], row["mode"], row["executable"] = ex["text"], ex["mode"], ex["ok"]
    m = ctx["meta"].get((row["stock"], row["side"]))
    row["meta_p"] = m[0] if m else None
    z = RK.position_size(row["entry"], row["stop"], ctx["cfg"], ctx["regime"]["size_mult"] * (LEAN_SIZE if g == "LEAN" else 1.0), 1.0, row.get("adv_value"), XE.lot_size(row["stock"]) if ex["mode"] == "futures" else None,
                         row.get("edge_win"), row.get("edge_payoff"))
    row["qty"], row["risk_rs"], row["value"] = z["qty"], z["risk_rs"], z["value"]
    return row


def candidates(ctx: dict, key: str, include_wait: bool = False) -> list[dict]:
    """key = a strategy name (STRATEGIES) or a timeframe label.  Returns finished rows (all grades)."""
    scan = ctx["scan"]
    kind, label = STRATEGIES.get(key, ("td", key))
    strategy = key if key in STRATEGIES else next((s for s, (k, l) in STRATEGIES.items() if k == "td" and l == key), E.TIMEFRAMES[TFS.index(key)]["style"])
    rows = []
    for sym, r in scan["results"].items():
        x = r.get("x") or {}
        if kind == "td":
            t = r["tf"].get(label)
            if not t:
                continue
            side = t["signal"] if t["signal"] != "WAIT" else None
            if side is None:
                continue
            if key == "F&O" and not XE.is_fno(sym):
                continue
            rows.append(_finish(_row_from_td(r, t, strategy, side, ctx), r, ctx))
        elif kind == "mr":
            for side, lst in (("BUY", x.get("mr_buy")), ("SELL", x.get("mr_sell"))):
                if not lst:
                    continue
                rows.append(_finish(_mr_row(r, x, side, lst, ctx), r, ctx))
        elif kind == "rank":
            t = r["tf"].get("1 Month")
            rp = x.get("rank_pct")
            if not t or rp is None:
                continue
            if t["signal"] == "BUY" and rp >= 80 and x.get("above50"):
                rows.append(_finish(_row_from_td(r, t, "Momentum Leaders", "BUY", ctx), r, ctx))
            elif t["signal"] == "SELL" and rp <= 20 and not x.get("above50"):
                rows.append(_finish(_row_from_td(r, t, "Momentum Leaders", "SELL", ctx), r, ctx))
    return rows


def _mr_row(r: dict, x: dict, side: str, setups: list, ctx: dict) -> dict:
    sd = 1 if side == "BUY" else -1
    a = float(r["atr"]) if r.get("atr") else r["price"] * 0.02
    entry = round(float(r["price"]), 2)
    stop = round(entry - sd * 2.0 * a, 2)
    sma5 = x.get("sma5", entry)
    tgt = round(max(sma5, entry + 0.5 * a) if side == "BUY" else min(sma5, entry - 0.5 * a), 2)
    k = len(setups)
    tier = {3: "A+", 2: "A", 1: "B"}.get(k, "B")
    e = mr_edge(ctx, side, k)
    fno = XE.is_fno(r["Stock"])
    prod = costs.product_for("Mean-Reversion", side, fno)
    cost = costs.round_trip_cost_pct(prod, ctx["cfg"].capital * ctx["cfg"].max_pos_pct / 100, x.get("adv_value"), r.get("atrp") or 1.5)
    prob = int(round(e["win"])) if e.get("n", 0) >= 30 else 50
    risk_pct = abs(entry - stop) / entry * 100
    exp_pct = abs(tgt - entry) / entry * 100
    return {"kind": "mr", "stock": r["Stock"], "name": r.get("Name", r["Stock"]), "sector": (r.get("sector") or "-"), "price": r["price"], "chg": r.get("chg", 0.0),
            "strategy": "Mean-Reversion", "tf": "2-5 days", "side": side, "tier": tier, "setups": k, "score": k * 33, "prob_cal": prob, "prob_blend": prob,
            "entry": entry, "stop": stop, "target": tgt, "target2": tgt, "exp_pct": round(exp_pct, 2), "risk_pct": round(risk_pct, 2),
            "rr": round(exp_pct / max(risk_pct, 1e-9), 2), "hold": "Max 5 sessions", "trail": "Exit at the close when price closes back through its 5-day average; hard stop 2xATR; time-stop after 5 sessions",
            "setup": "+".join({"rsi2": "RSI-2", "ibs": "IBS", "bb": "Bollinger"}[s] for s in setups) + f" ({'oversold' if side == 'BUY' else 'overbought'} {'in up' if side == 'BUY' else 'in down'}-trend)",
            "lbl": "5 Trading Days", "n_bars": 5, "model": "rule_sma5", "product": prod, "cost_pct": cost, "adv_value": x.get("adv_value"), "turnover_cr": r.get("turnover_cr"),
            "edge": e, "edge_win": (e["win"] / 100.0) if e.get("n", 0) >= 30 else None, "edge_payoff": max(exp_pct / max(risk_pct, 1e-9), 0.3)}


def build_board(ctx: dict, keys=None) -> pd.DataFrame:
    keys = keys or list(STRATEGIES)
    rows = []
    for k in keys:
        rows += candidates(ctx, k)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    order = {"TAKE": 0, "LEAN": 1, "WATCH": 2, "EXIT-ONLY": 3, "SKIP": 4, "AVOID": 5}
    df["_g"] = df["grade"].map(order)
    return df.sort_values(["_g", "conviction"], ascending=[True, False]).drop(columns="_g").reset_index(drop=True)


def dedupe_for_portfolio(board: pd.DataFrame, include_lean: bool = True) -> pd.DataFrame:
    """One position per stock+side: the highest-conviction TAKE (and LEAN, at half size) across all strategies."""
    grades = ["TAKE", "LEAN"] if include_lean else ["TAKE"]
    t = board[board["grade"].isin(grades) & board["executable"]].sort_values(["grade", "conviction"], ascending=[True, False])
    return t.drop_duplicates(["stock", "side"]).reset_index(drop=True)


def overview(board: pd.DataFrame) -> pd.DataFrame:
    """Strategy x grade counts (BUY/SELL) for the matrix on top of the Board."""
    if board.empty:
        return pd.DataFrame()
    rows = []
    for s in STRATEGIES:
        b = board[board["strategy"] == s]
        rows.append({"Strategy": s, "Timeframe": STRATEGIES[s][1] if STRATEGIES[s][0] == "td" else ("2-5 days" if s == "Mean-Reversion" else "1 Month"),
                     "TAKE buy": int(((b.grade == "TAKE") & (b.side == "BUY")).sum()), "TAKE sell": int(((b.grade == "TAKE") & (b.side == "SELL")).sum()),
                     "LEAN": int((b.grade == "LEAN").sum()), "WATCH": int((b.grade == "WATCH").sum()), "Exit-only": int((b.grade == "EXIT-ONLY").sum()), "SKIP/AVOID": int(b.grade.isin(["SKIP", "AVOID"]).sum())})
    return pd.DataFrame(rows)


def xray(ctx: dict, symbol: str) -> pd.DataFrame:
    """Every strategy and timeframe for ONE stock (including 'no setup' rows) - the single-stock decision matrix."""
    sym = symbol.upper()
    r = ctx["scan"]["results"].get(sym)
    if not r:
        return pd.DataFrame()
    rows = []
    for key in list(STRATEGIES) + [l for l in TFS if l not in [v[1] for v in STRATEGIES.values()]]:
        kind, label = STRATEGIES.get(key, ("td", key))
        sub = ctx["scan"]["results"]
        ctx2 = {**ctx, "scan": {**ctx["scan"], "results": {sym: r}}}
        got = candidates(ctx2, key)
        if got:
            rows += got
        else:
            t = r["tf"].get(label) if kind in ("td", "rank") else None
            rows.append({"stock": sym, "strategy": key if key in STRATEGIES else (t or {}).get("style", key), "tf": label, "side": "-", "tier": "-", "grade": "NO SETUP",
                         "conviction": 0.0, "prob_cal": (t or {}).get("prob"), "why": "no qualifying signal at this horizon right now", "checks": [], "passes": [], "fails": [], "blockers": [],
                         "entry": None, "stop": None, "target": None, "edge": {"n": 0}, "mode_text": "-", "kind": "none"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ diagnostics: "why is TAKE empty?"
def funnel(board: pd.DataFrame, side: str | None = None) -> pd.DataFrame:
    """Per strategy: how many ideas existed and which check removed them (a row can fail several).  Lets the user SEE why TAKE is empty."""
    if board is None or board.empty:
        return pd.DataFrame()
    b = board if side is None else board[board["side"] == side]
    rows = []
    for strat in R_ORDER:
        g = b[b["strategy"] == strat]
        if g.empty:
            continue
        cnt = {k: 0 for k in ("tier", "prob", "edge", "weekly", "regime", "rank", "cost", "decay", "event", "liquidity", "exec")}
        for chk in g["checks"]:
            seen = set()
            for c in chk:
                if c["status"] in ("fail", "block") and c["key"] in cnt and c["key"] not in seen:
                    cnt[c["key"]] += 1; seen.add(c["key"])
        main = max(cnt, key=cnt.get) if max(cnt.values()) > 0 else None
        rows.append({"Strategy": strat, "Ideas": len(g), "Fail: tier": cnt["tier"], "Fail: probability": cnt["prob"], "Fail: measured edge": cnt["edge"], "Fail: weekly trend": cnt["weekly"],
                     "Fail: regime": cnt["regime"], "Fail: rank": cnt["rank"], "Blocked (events/liquidity/exec)": cnt["event"] + cnt["exec"] + cnt["liquidity"],
                     "TAKE": int((g.grade == "TAKE").sum()), "LEAN": int((g.grade == "LEAN").sum()), "WATCH": int((g.grade == "WATCH").sum()),
                     "Main reason": CHECK_LABEL.get(main, "-") if main else "-"})
    return pd.DataFrame(rows)


R_ORDER = list(STRATEGIES)
