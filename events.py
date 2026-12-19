"""Event / surveillance filter: results dates, ex-dividend, F&O ban, ASM/GSM.  Gap risk around these is the #1 cause of -3R..-6R losses."""
from __future__ import annotations
import json
import re
from datetime import date, datetime

import pandas as pd

import nse_data as N

RESULT_RX = re.compile(r"financial result|quarterly result|audited|unaudited|results", re.I)


def load_events() -> pd.DataFrame:
    """data_store/events.csv: symbol,date,kind,note  (written by the daily job or uploaded by the user)."""
    df = N.load_df("events.csv")
    if df.empty or not {"symbol", "date"} <= set(df.columns):
        return pd.DataFrame(columns=["symbol", "date", "kind", "note"])
    df["symbol"] = df["symbol"].astype(str).str.upper().str.strip()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "kind" not in df:
        df["kind"] = "Results"
    if "note" not in df:
        df["note"] = ""
    return df.dropna(subset=["date"])


def load_surveillance() -> dict:
    """data_store/surveillance.csv: symbol,list  (e.g. ASM-LT-1, GSM-3) - maintained by the user or the job."""
    df = N.load_df("surveillance.csv")
    return dict(zip(df["symbol"].astype(str).str.upper(), df["list"].astype(str))) if {"symbol", "list"} <= set(df.columns) else {}


def parse_calendar_json(payload) -> pd.DataFrame:
    """NSE event-calendar / board-meetings JSON (list of dicts, key names vary) -> symbol,date,kind,note."""
    rows = payload if isinstance(payload, list) else (payload.get("data") or payload.get("rows") or [] if isinstance(payload, dict) else [])
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        g = lambda *k: next((r[x] for x in k if r.get(x)), "")
        sym, dt = str(g("symbol", "bm_symbol", "sm_symbol")).upper().strip(), g("date", "bm_date", "meetingDate", "bm_timestamp")
        text = " ".join(str(g(k)) for k in ("purpose", "bm_purpose", "bm_desc", "desc", "description"))
        d = pd.to_datetime(dt, format="mixed", errors="coerce")
        if sym and pd.notna(d):
            kind = "Results" if RESULT_RX.search(text) else ("Dividend" if re.search("dividend", text, re.I) else "Board meeting")
            out.append({"symbol": sym, "date": d.strftime("%Y-%m-%d"), "kind": kind, "note": text.strip()[:140]})
    return pd.DataFrame(out, columns=["symbol", "date", "kind", "note"])


def fetch_calendar() -> pd.DataFrame:
    """Best effort pull of NSE's corporate event calendar (needs a cookie; often blocked from cloud IPs -> run it in the daily job)."""
    import requests
    s = requests.Session()
    s.headers.update(N.UA)
    s.get("https://www.nseindia.com", timeout=15)
    for url in ("https://www.nseindia.com/api/event-calendar?index=equities", "https://www.nseindia.com/api/corporates-board-meetings?index=equities"):
        try:
            r = s.get(url, timeout=20, headers={"Referer": "https://www.nseindia.com/"})
            df = parse_calendar_json(json.loads(r.text))
            if len(df):
                return df
        except Exception:
            continue
    return pd.DataFrame(columns=["symbol", "date", "kind", "note"])


def flags(symbol: str, hold_bars: int, today: date | None = None, events: pd.DataFrame | None = None, ban: set | None = None,
          surv: dict | None = None, circuit: dict | None = None) -> list[dict]:
    """-> list of {name, level('block'|'warn'), detail}.  `hold_bars` = planned holding period in trading bars (calendar days ~ bars*1.45)."""
    today = today or date.today()
    sym = symbol.upper()
    out = []
    cal_days = int(round(hold_bars * 1.45)) + 1
    ev = events if events is not None else load_events()
    if len(ev):
        m = ev[(ev["symbol"] == sym) & (ev["date"].dt.date >= today) & (ev["date"].dt.date <= today + pd.Timedelta(days=cal_days))]
        for _, r in m.sort_values("date").iterrows():
            gap = (r["date"].date() - today).days
            out.append({"name": f"{r['kind']} on {r['date']:%d %b}", "level": "block" if r["kind"] == "Results" else "warn",
                        "detail": f"in {gap} day(s), inside the {hold_bars}-bar holding window - overnight gap risk"})
    if sym in (ban if ban is not None else N.fo_ban_set()):
        out.append({"name": "F&O ban period", "level": "block", "detail": "stock is in the F&O ban list (OI > 95% of MWPL) - fresh positions restricted"})
    sv = surv if surv is not None else load_surveillance()
    if sym in sv:
        out.append({"name": f"Surveillance: {sv[sym]}", "level": "block", "detail": "ASM/GSM framework: higher margins / trade-for-trade - poor liquidity & sharp circuits"})
    if circuit and circuit.get("locked_recent"):
        out.append({"name": "Circuit-locked recently", "level": "block" if circuit.get("locked_today") else "warn",
                    "detail": f"{circuit.get('locks', 0)} circuit-lock day(s) in the last 10 sessions - you may not be able to exit"})
    return out
