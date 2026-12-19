"""
Live signal journal = the only unbiased win-rate measurement.  Every recommendation is logged with its levels, then graded with real later
prices (gap-aware).  The scoreboard compares LIVE results with the claimed probability and the decay monitor demotes strategies that stop working.
Stored as a plain CSV (data_store/signal_journal.csv) so a GitHub Action can append to it and commit - Streamlit Cloud's own disk is ephemeral.
"""
from __future__ import annotations
import os
from datetime import date

import numpy as np
import pandas as pd

import exits as X
import nse_data as N

COLS = ["key", "date", "symbol", "strategy", "tf", "side", "tier", "grade", "conviction", "prob_cal", "ref_price", "stop_dist", "tgt_dist", "n_bars",
        "model", "product", "regime", "meta_p", "qty", "status", "entry_date", "entry_px", "exit_date", "exit_px", "R", "bars", "cost_pct"]
STR_COLS = ["key", "date", "symbol", "strategy", "tf", "side", "tier", "grade", "model", "product", "regime", "status", "entry_date", "exit_date"]
CLOSED = ("TARGET", "STOP", "GAP-STOP", "GAP-TARGET", "RULE", "EXPIRED")


def jpath() -> str:
    return N.path("signal_journal.csv")


def load(path: str | None = None) -> pd.DataFrame:
    try:
        df = pd.read_csv(path or jpath(), dtype={c: object for c in STR_COLS})
    except Exception:
        return pd.DataFrame({c: pd.Series(dtype=object if c in STR_COLS else float) for c in COLS})
    for c in COLS:
        if c not in df:
            df[c] = pd.Series(dtype=object) if c in STR_COLS else np.nan
    return df[COLS]


def save(df: pd.DataFrame, path: str | None = None):
    p = path or jpath()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    df[COLS].to_csv(p, index=False)


def log_board(board: pd.DataFrame, when: date | None = None, grades=("TAKE", "LEAN", "WATCH"), regime: str = "", path: str | None = None) -> int:
    """Append today's recommendations (deduplicated by date+symbol+strategy+side).  Returns number of new rows."""
    if board is None or board.empty:
        return 0
    when = when or date.today()
    cur = load(path)
    b = board[board["grade"].isin(grades)]
    rows = []
    for _, r in b.iterrows():
        key = f"{when}|{r['stock']}|{r['strategy']}|{r['side']}"
        if (cur["key"] == key).any():
            continue
        rows.append({"key": key, "date": str(when), "symbol": r["stock"], "strategy": r["strategy"], "tf": r.get("tf", ""), "side": r["side"],
                     "tier": r.get("tier", ""), "grade": r["grade"], "conviction": r.get("conviction"), "prob_cal": r.get("prob_cal"),
                     "ref_price": r["entry"], "stop_dist": abs(float(r["entry"]) - float(r["stop"])), "tgt_dist": abs(float(r["target"]) - float(r["entry"])),
                     "n_bars": int(r.get("n_bars", 5)), "model": r.get("model", "fixed"), "product": r.get("product", "delivery"), "regime": regime,
                     "meta_p": r.get("meta_p"), "qty": r.get("qty"), "status": "OPEN", "cost_pct": r.get("cost_pct", np.nan)})
    if not rows:
        return 0
    new = pd.DataFrame(rows)
    for c in COLS:
        if c not in new:
            new[c] = np.nan
    save(new[COLS] if cur.empty else pd.concat([cur, new[COLS]], ignore_index=True), path)
    return len(rows)


def grade_open(price_loader, path: str | None = None, cost_pct: float = 0.25) -> dict:
    """price_loader(symbol) -> daily OHLC DataFrame (or None).  Grades every OPEN row with the bars that came after the signal date."""
    df = load(path)
    if df.empty:
        return {"closed": 0, "open": 0}
    closed = 0
    for i, r in df[df["status"] == "OPEN"].iterrows():
        d = price_loader(r["symbol"])
        if d is None or len(d) < 3:
            continue
        idx = d.index.tz_localize(None) if getattr(d.index, "tz", None) is not None else d.index
        after = np.where(idx > pd.Timestamp(r["date"]))[0]
        if len(after) == 0:
            continue
        j0 = int(after[0])
        O, H, L, C = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close"))
        S5 = pd.Series(C).rolling(5).mean().values
        sd = 1 if r["side"] == "BUY" else -1
        e = O[j0]
        risk = float(r["stop_dist"])
        if risk <= 0:
            continue
        n = int(r["n_bars"])
        full_last = j0 + n - 1
        last = min(full_last, len(C) - 1)
        model = r["model"] if isinstance(r["model"], str) else "fixed"
        stop = e - sd * risk
        tgt = None if model in ("chandelier", "rule_sma5") else e + sd * float(r["tgt_dist"])
        R, reason, bars = X.walk(O, H, L, C, S5, j0, last, e, sd, stop, tgt, risk, model, 2.5, risk / 1.0, complete=(last == full_last))
        if reason == "open":
            df.loc[i, ["entry_date", "entry_px"]] = [str(idx[j0].date()), float(e)]
            continue
        cp = float(r["cost_pct"]) if pd.notna(r["cost_pct"]) else cost_pct
        R -= cp / 100.0 * e / risk
        status = {"stop": "STOP", "target": "TARGET", "gap-stop": "GAP-STOP", "gap-target": "GAP-TARGET", "rule": "RULE", "time": "EXPIRED"}[reason]
        jx = j0 + bars - 1
        df.loc[i, ["status", "entry_date", "entry_px", "exit_date", "exit_px", "R", "bars"]] = [status, str(idx[j0].date()), float(e), str(idx[jx].date()),
                                                                                                    float(C[jx]) if reason in ("time", "rule") else np.nan, float(R), int(bars)]
        closed += 1
    save(df, path)
    return {"closed": closed, "open": int((df["status"] == "OPEN").sum())}


def closed_trades(df: pd.DataFrame) -> pd.DataFrame:
    c = df[df["status"].isin(CLOSED)].copy()
    c["R"] = pd.to_numeric(c["R"], errors="coerce")
    c["win"] = c["R"] > 0
    return c.dropna(subset=["R"]).sort_values("exit_date")


def scoreboard(df: pd.DataFrame, by: str = "strategy") -> pd.DataFrame:
    c = closed_trades(df)
    if c.empty:
        return pd.DataFrame()
    g = c.groupby(by)
    out = g.agg(trades=("R", "size"), win_pct=("win", lambda s: s.mean() * 100), expR=("R", "mean"), claimed_prob=("prob_cal", "mean"),
                avg_bars=("bars", "mean")).reset_index()
    neg = g["R"].apply(lambda s: -s[s < 0].sum()).values
    pos = g["R"].apply(lambda s: s[s > 0].sum()).values
    out["pf"] = np.where(neg > 0, pos / np.where(neg > 0, neg, 1), np.inf)
    out["gap_vs_claim"] = out["win_pct"] - out["claimed_prob"]
    return out.round(2).sort_values("expR", ascending=False)


def decay_monitor(df: pd.DataFrame, window: int = 30, min_n: int = 15) -> pd.DataFrame:
    """Rolling live expectancy per (strategy, side).  DEMOTE = recent expectancy clearly negative; WATCH = fading."""
    c = closed_trades(df)
    rows = []
    for (st, sd), g in c.groupby(["strategy", "side"]):
        g = g.tail(window)
        n = len(g)
        ex, wr = float(g["R"].mean()), float(g["win"].mean() * 100)
        status = "LEARNING" if n < min_n else ("DEMOTE" if ex < -0.10 else ("WATCH" if ex < 0.05 else "OK"))
        rows.append({"strategy": st, "side": sd, "recent_trades": n, "recent_win_pct": round(wr, 1), "recent_expR": round(ex, 3), "status": status})
    return pd.DataFrame(rows)


def demoted_set(df: pd.DataFrame) -> set:
    m = decay_monitor(df)
    return set(zip(m[m["status"] == "DEMOTE"]["strategy"], m[m["status"] == "DEMOTE"]["side"])) if len(m) else set()


def paper_equity(df: pd.DataFrame, capital: float = 1_000_000.0, risk_pct: float = 1.0) -> pd.Series:
    """Equity curve if every closed trade had risked `risk_pct` % of the then-current capital."""
    c = closed_trades(df)
    if c.empty:
        return pd.Series(dtype=float)
    eq = capital * np.cumprod(1 + risk_pct / 100.0 * c["R"].values)
    return pd.Series(eq, index=pd.to_datetime(c["exit_date"]))
