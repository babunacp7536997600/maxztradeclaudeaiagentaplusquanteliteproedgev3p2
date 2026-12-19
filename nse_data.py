"""
NSE end-of-day datasets that the Yahoo feed does not have: DELIVERY %, F&O OI build-up, PCR / max-pain, FII/DII index-futures positioning,
F&O ban list and official lot sizes.

Design: NSE often blocks cloud IPs (Streamlit Cloud).  So the heavy fetch runs in GitHub Actions (pipeline/daily_job.py -> refresh_store()),
writes small CSVs into  data_store/  and the app only READS them.  Every parser is column-name tolerant and every loader returns an
empty frame / None instead of raising, so a missing or renamed file degrades one signal - never the app.
"""
from __future__ import annotations
import io
import os
import re
import zipfile
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("TD_DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_store"))
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
      "Accept": "text/csv,application/json,*/*", "Accept-Language": "en-US,en;q=0.9"}

URLS = {
    "delivery": "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{dmy}.csv",
    "participant_oi": "https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{dmy}.csv",
    "fo_bhav": "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip",
    "fo_ban": "https://nsearchives.nseindia.com/content/fo/fo_secban.csv",
    "fo_lots": "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv",
}


# ------------------------------------------------------------------ small helpers
def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_") for c in df.columns]
    return df


def _num(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.replace(",", "").str.strip().replace({"-": np.nan, "": np.nan}), errors="coerce")


def _read_csv(text: str, **kw) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), skipinitialspace=True, **kw)


def path(name: str) -> str:
    return os.path.join(DATA_DIR, name)


def load_df(name: str, **kw) -> pd.DataFrame:
    try:
        return pd.read_csv(path(name), **kw)
    except Exception:
        return pd.DataFrame()


def save_df(name: str, df: pd.DataFrame):
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(path(name), index=False)


def store_age_hours(name: str = "delivery_latest.csv"):
    try:
        return (datetime.now().timestamp() - os.path.getmtime(path(name))) / 3600.0
    except Exception:
        return None


# ------------------------------------------------------------------ parsers (pure, unit-tested)
def parse_delivery(text: str) -> pd.DataFrame:
    """sec_bhavdata_full_*.csv -> symbol, date, close, volume, turnover_cr, deliv_qty, deliv_pct (EQ series only)."""
    df = _norm_cols(_read_csv(text))
    if "series" in df:
        df = df[df["series"].astype(str).str.strip().isin(["EQ", "BE", "SM"])]
    pick = lambda *c: next((x for x in c if x in df.columns), None)
    cp, vq, tq, dq, dp, dt = pick("close_price", "close"), pick("ttl_trd_qnty", "total_traded_quantity"), pick("turnover_lacs", "turnover"), \
        pick("deliv_qty", "delivery_quantity"), pick("deliv_per", "deliv_percentage", "delivery_percentage"), pick("date1", "date")
    if not (cp and dp):
        return pd.DataFrame()
    out = pd.DataFrame({"symbol": df["symbol"].astype(str).str.strip().str.upper(), "close": _num(df[cp]).values})
    out["date"] = pd.to_datetime(df[dt], format="mixed", errors="coerce").dt.strftime("%Y-%m-%d") if dt else ""
    out["volume"] = _num(df[vq]).values if vq else np.nan
    out["turnover_cr"] = (_num(df[tq]).values / 100.0) if tq else np.nan        # lakhs -> crore
    out["deliv_qty"] = _num(df[dq]).values if dq else np.nan
    out["deliv_pct"] = _num(df[dp]).values
    return out.dropna(subset=["deliv_pct"]).reset_index(drop=True)


def parse_participant_oi(text: str) -> pd.DataFrame:
    """fao_participant_oi_*.csv -> one row per client type with index-futures long/short, net and long-ratio."""
    lines = [l for l in text.splitlines() if l.strip()]
    hdr = next((i for i, l in enumerate(lines) if "client" in l.lower() and "long" in l.lower()), None)
    if hdr is None:
        return pd.DataFrame()
    df = _norm_cols(_read_csv("\n".join(lines[hdr:])))
    ct = next((c for c in df.columns if c.startswith("client")), None)
    fl, fs = next((c for c in df.columns if "future_index_long" in c), None), next((c for c in df.columns if "future_index_short" in c), None)
    if not (ct and fl and fs):
        return pd.DataFrame()
    out = pd.DataFrame({"client": df[ct].astype(str).str.strip().str.upper(), "fut_idx_long": _num(df[fl]).values, "fut_idx_short": _num(df[fs]).values})
    for k, a, b in (("opt_call_long", "option_index_call_long", None), ("opt_put_long", "option_index_put_long", None),
                    ("opt_call_short", "option_index_call_short", None), ("opt_put_short", "option_index_put_short", None)):
        col = next((c for c in df.columns if c == a), None)
        out[k] = _num(df[col]).values if col else np.nan
    out["fut_idx_net"] = out["fut_idx_long"] - out["fut_idx_short"]
    out["long_ratio"] = out["fut_idx_long"] / (out["fut_idx_long"] + out["fut_idx_short"]).replace(0, np.nan) * 100
    return out[out["client"].isin(["CLIENT", "DII", "FII", "PRO"])].reset_index(drop=True)


def parse_fo_bhav(text: str) -> pd.DataFrame:
    """UDiFF F&O bhavcopy -> symbol, instr(STF/IDF/STO/IDO), expiry, strike, opt, close, prev_close, oi, chg_oi, volume."""
    df = _norm_cols(_read_csv(text))
    g = lambda *c: next((x for x in c if x in df.columns), None)
    sym, ins, exp, stk, opt = g("tckrsymb", "symbol"), g("fininstrmtp", "instrument"), g("xprydt", "expiry_dt"), g("strkpric", "strike_pr"), g("optntp", "option_typ")
    cl, pv, oi, ch, vol = g("clspric", "close"), g("prvsclsgpric", "prvsclspric", "prev_close"), g("opnintrst", "open_int"), g("chnginopnintrst", "chg_in_oi"), g("ttltradgvol", "contracts")
    if not (sym and ins and exp and cl and oi):
        return pd.DataFrame()
    out = pd.DataFrame({"symbol": df[sym].astype(str).str.strip().str.upper(), "instr": df[ins].astype(str).str.strip().str.upper(),
                        "expiry": pd.to_datetime(df[exp], format="mixed", errors="coerce"),
                        "strike": _num(df[stk]).values if stk else np.nan, "opt": df[opt].astype(str).str.strip().str.upper() if opt else "",
                        "close": _num(df[cl]).values, "prev_close": _num(df[pv]).values if pv else np.nan,
                        "oi": _num(df[oi]).values, "chg_oi": _num(df[ch]).values if ch else np.nan, "volume": _num(df[vol]).values if vol else np.nan})
    return out.dropna(subset=["expiry"]).reset_index(drop=True)


def oi_buildup(fo: pd.DataFrame) -> pd.DataFrame:
    """Near-month STOCK futures: price change vs OI change -> Long build-up / Short build-up / Short covering / Long unwinding."""
    if fo is None or fo.empty:
        return pd.DataFrame()
    f = fo[fo["instr"].isin(["STF", "FUTSTK"])].copy()
    if f.empty:
        return pd.DataFrame()
    f = f.sort_values(["symbol", "expiry"]).groupby("symbol").head(1)
    f["price_chg_pct"] = (f["close"] / f["prev_close"] - 1) * 100
    base = (f["oi"] - f["chg_oi"]).replace(0, np.nan)
    f["oi_chg_pct"] = f["chg_oi"] / base * 100
    up, oiu = f["price_chg_pct"] > 0, f["oi_chg_pct"] > 0
    f["buildup"] = np.select([up & oiu, ~up & oiu, up & ~oiu, ~up & ~oiu], ["Long build-up", "Short build-up", "Short covering", "Long unwinding"], "n/a")
    f.loc[f[["price_chg_pct", "oi_chg_pct"]].isna().any(axis=1), "buildup"] = "n/a"
    return f[["symbol", "price_chg_pct", "oi_chg_pct", "oi", "buildup"]].reset_index(drop=True)


def pcr_maxpain(fo: pd.DataFrame, underlying: str = "NIFTY") -> dict:
    """OI put/call ratio and max-pain strike of the nearest expiry of an index option series."""
    if fo is None or fo.empty:
        return {}
    o = fo[(fo["symbol"] == underlying) & fo["instr"].isin(["IDO", "OPTIDX"]) & fo["opt"].isin(["CE", "PE"])]
    if o.empty:
        return {}
    o = o[o["expiry"] == o["expiry"].min()]
    ce, pe = o[o["opt"] == "CE"], o[o["opt"] == "PE"]
    if ce["oi"].sum() <= 0:
        return {}
    strikes = np.sort(o["strike"].dropna().unique())
    pain = []
    for k in strikes:
        pay = ((k - ce["strike"]).clip(lower=0) * ce["oi"]).sum() + ((pe["strike"] - k).clip(lower=0) * pe["oi"]).sum()
        pain.append(pay)
    return {"underlying": underlying, "expiry": o["expiry"].min().strftime("%Y-%m-%d"), "pcr": float(pe["oi"].sum() / ce["oi"].sum()),
            "max_pain": float(strikes[int(np.argmin(pain))]) if len(strikes) else None,
            "top_call_oi_strike": float(ce.loc[ce["oi"].idxmax(), "strike"]), "top_put_oi_strike": float(pe.loc[pe["oi"].idxmax(), "strike"])}


def parse_fo_ban(text: str) -> list[str]:
    return sorted({m.group(1).upper() for l in text.splitlines() for m in [re.match(r"^\s*\d+\s*,\s*([A-Za-z0-9&\-]+)\s*$", l)] if m})


def parse_fo_lots(text: str) -> dict:
    """fo_mktlots.csv -> {symbol: lot size of the first listed expiry}."""
    out = {}
    for l in text.splitlines():
        parts = [p.strip() for p in l.split(",")]
        if len(parts) < 3 or parts[1].upper() in ("SYMBOL", ""):
            continue
        lot = next((int(p) for p in parts[2:] if p.isdigit()), None)
        if lot:
            out[parts[1].upper()] = lot
    return out


# ------------------------------------------------------------------ network (best effort)
def _get(url: str, timeout: int = 20, binary: bool = False):
    import requests
    r = requests.get(url, headers=UA, timeout=timeout)
    if r.status_code != 200 or not r.content:
        raise ConnectionError(f"{r.status_code} {url}")
    return r.content if binary else r.text


def _business_days_back(max_back: int = 8, start: date | None = None):
    d = start or date.today()
    for _ in range(max_back):
        if d.weekday() < 5:
            yield d
        d -= timedelta(days=1)


def fetch_latest(kind: str, max_back: int = 8, start: date | None = None):
    """Walk back over business days until NSE has the file.  -> (parsed_text_or_bytes, date) or (None, None)."""
    for d in _business_days_back(max_back, start):
        url = URLS[kind].format(dmy=d.strftime("%d%m%Y"), ymd=d.strftime("%Y%m%d"))
        try:
            raw = _get(url, binary=kind == "fo_bhav")
            if kind == "fo_bhav":
                z = zipfile.ZipFile(io.BytesIO(raw))
                raw = z.read(z.namelist()[0]).decode("utf-8", "ignore")
            return raw, d
        except Exception:
            continue
    return None, None


def refresh_store(max_history_days: int = 25) -> dict:
    """Fetch every dataset once and write data_store/*.csv.  Returns a status dict (used by the daily job and the Data page)."""
    status = {}
    # delivery (+ rolling history for the 20-day average)
    raw, d = fetch_latest("delivery")
    if raw:
        cur = parse_delivery(raw)
        if len(cur):
            cur["date"] = d.strftime("%Y-%m-%d")
            hist = load_df("delivery_history.csv")
            hist = pd.concat([hist, cur[["symbol", "date", "close", "turnover_cr", "deliv_pct"]]]).drop_duplicates(["symbol", "date"])
            keep = sorted(hist["date"].unique())[-max_history_days:]
            save_df("delivery_history.csv", hist[hist["date"].isin(keep)])
            save_df("delivery_latest.csv", cur)
            status["delivery"] = f"{len(cur)} symbols, {d}"
    raw, d = fetch_latest("participant_oi")
    if raw:
        p = parse_participant_oi(raw)
        if len(p):
            p["date"] = d.strftime("%Y-%m-%d")
            hist = load_df("participant_oi_history.csv")
            save_df("participant_oi_history.csv", pd.concat([hist, p]).drop_duplicates(["client", "date"]).tail(400))
            status["participant_oi"] = str(d)
    raw, d = fetch_latest("fo_bhav")
    if raw:
        fo = parse_fo_bhav(raw)
        bu = oi_buildup(fo)
        if len(bu):
            bu["date"] = d.strftime("%Y-%m-%d"); save_df("oi_buildup.csv", bu); status["oi_buildup"] = f"{len(bu)} stocks, {d}"
        pm = [pcr_maxpain(fo, u) for u in ("NIFTY", "BANKNIFTY")]
        pm = [x for x in pm if x]
        if pm:
            save_df("pcr.csv", pd.DataFrame(pm).assign(date=d.strftime("%Y-%m-%d"))); status["pcr"] = str(d)
    raw, _ = fetch_latest("fo_ban", max_back=1)
    if raw:
        save_df("fo_ban.csv", pd.DataFrame({"symbol": parse_fo_ban(raw)})); status["fo_ban"] = "ok"
    raw, _ = fetch_latest("fo_lots", max_back=1)
    if raw:
        lots = parse_fo_lots(raw)
        if lots:
            save_df("fo_lots.csv", pd.DataFrame({"symbol": list(lots), "lot": list(lots.values())})); status["fo_lots"] = f"{len(lots)} F&O stocks"
    return status


# ------------------------------------------------------------------ readers used by the app
def delivery_table() -> pd.DataFrame:
    """Per symbol: latest delivery %, 20-day average, ratio and a 'accumulation / distribution' read."""
    h = load_df("delivery_history.csv")
    if h.empty:
        return pd.DataFrame()
    h = h.sort_values("date")
    g = h.groupby("symbol")
    last = g.tail(1).set_index("symbol")
    avg = g["deliv_pct"].mean().rename("avg_deliv")
    out = last[["deliv_pct", "close", "turnover_cr", "date"]].join(avg)
    prev_close = g["close"].apply(lambda s: s.iloc[-2] if len(s) > 1 else np.nan)
    out["chg_pct"] = (out["close"] / prev_close.reindex(out.index) - 1) * 100
    out["ratio"] = out["deliv_pct"] / out["avg_deliv"].replace(0, np.nan)
    out["read"] = np.select([(out["ratio"] >= 1.15) & (out["chg_pct"] > 0), (out["ratio"] >= 1.15) & (out["chg_pct"] < 0)],
                            ["Accumulation (high delivery on up-day)", "Distribution (high delivery on down-day)"], "Normal")
    return out.reset_index()


def oi_table() -> pd.DataFrame:
    return load_df("oi_buildup.csv")


def participant_table() -> pd.DataFrame:
    return load_df("participant_oi_history.csv")


def fno_lots() -> dict:
    d = load_df("fo_lots.csv")
    return dict(zip(d["symbol"], d["lot"])) if len(d) else {}


def fo_ban_set() -> set:
    d = load_df("fo_ban.csv")
    return set(d["symbol"].astype(str).str.upper()) if len(d) else set()


def pcr_table() -> pd.DataFrame:
    return load_df("pcr.csv")
