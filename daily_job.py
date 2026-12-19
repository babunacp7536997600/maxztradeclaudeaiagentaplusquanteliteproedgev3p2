"""
Daily automation (run by GitHub Actions, or locally:  python pipeline/daily_job.py --mode eod).

  --mode eod      : fetch NSE data -> scan universe -> build Action Board -> log TAKE/WATCH ideas -> grade old ideas -> (optional) ML scores -> alert -> files in data_store/
  --mode morning  : rebuild the board from the latest data and send the pre-market plan (no journal writes)
Everything it writes lives in data_store/ so the workflow can commit it back to the repo and the Streamlit app can read it.
"""
from __future__ import annotations
import argparse
import logging
import os
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
logging.getLogger("streamlit").setLevel(logging.ERROR)
os.environ.setdefault("STREAMLIT_LOGGER_LEVEL", "error")

import pandas as pd  # noqa: E402

import alerts as AL  # noqa: E402
import data as D  # noqa: E402
import engine as E  # noqa: E402
import events as EV  # noqa: E402
import journal as J  # noqa: E402
import nse_data as N  # noqa: E402
import recs as R  # noqa: E402
import risk as RK  # noqa: E402


def _vix():
    try:
        return D.hist("^INDIAVIX", "2y")[1]
    except Exception:
        return None


def _loader(sym):
    try:
        return D.hist(sym + ".NS", "1y")[1]
    except Exception:
        return None


def run(mode: str = "eod", capital: float = 1_000_000, send: bool = True, train_meta: bool = False) -> dict:
    out: dict = {"mode": mode, "date": str(date.today())}
    if mode == "eod":
        out["nse"] = N.refresh_store()
        try:
            cal = EV.fetch_calendar()
            if len(cal):
                old = N.load_df("events.csv")
                N.save_df("events.csv", pd.concat([old, cal]).drop_duplicates(["symbol", "date", "kind"]).tail(5000))
                out["events"] = len(cal)
        except Exception as e:                              # NSE blocks some networks - never fail the whole job for it
            out["events"] = f"skipped ({e})"
    scan = D.scan_master()
    if not scan["results"]:
        out["error"] = "no market data"
        return out
    jdf = J.load()
    meta_scores, meta_ok = None, False
    ms = N.load_df("meta_scores.csv")
    if len(ms):
        meta_scores, meta_ok = ms, bool(ms["ok"].iloc[0]) if "ok" in ms else False
    if mode == "eod" and train_meta:
        try:
            import meta as MT
            syms = sorted(scan["results"], key=lambda s: -(scan["results"][s].get("turnover_cr") or 0))[:120]
            fr = D.download_daily(tuple(s + ".NS" for s in syms) + (D.BENCH,), "3y")
            bench = fr.pop(D.BENCH, None)
            res = MT.run({k.replace(".NS", ""): v for k, v in fr.items()}, bench, "5 Trading Days")
            if res.get("ok") and len(res["scores"]):
                sc = res["scores"].assign(tf="5 Trading Days", ok=res["meta_ok"])
                N.save_df("meta_scores.csv", sc)
                meta_scores, meta_ok = sc, res["meta_ok"]
            out["meta"] = {"ok": res.get("meta_ok"), "auc": round(res.get("auc", 0), 3)}
        except Exception as e:
            out["meta"] = f"skipped ({e})"
    ctx = R.make_ctx(scan, E.DEFAULT_PROFILE, E.PROB_BASES[0], None, RK.RiskCfg(capital=capital), _vix(), J.demoted_set(jdf), meta_scores, meta_ok)
    board = R.build_board(ctx)
    out["board"] = {"rows": int(len(board)), "take": int((board["grade"] == "TAKE").sum()) if len(board) else 0, "lean": int((board["grade"] == "LEAN").sum()) if len(board) else 0}
    note = ""
    if mode == "eod":
        out["graded"] = J.grade_open(_loader)
        out["logged"] = J.log_board(board[board["grade"].isin(["TAKE", "LEAN", "WATCH"])] if len(board) else board, date.today(), regime=ctx["regime"]["label"])
        jdf = J.load()
        c = J.closed_trades(jdf)
        if len(c):
            note = f"Live record: {len(c)} closed ideas · win {c['win'].mean() * 100:.0f}% · expectancy {c['R'].mean():+.2f}R"
        board.drop(columns=["checks", "edge", "passes", "fails", "blockers"], errors="ignore").to_csv(N.path("latest_board.csv"), index=False)
    if send:
        digest = AL.format_digest(board, ctx["regime"], "Trader Dashboard - " + ("end-of-day plan for tomorrow" if mode == "eod" else "pre-market plan"), journal_note=note)
        res = AL.notify("Trader Dashboard - daily plan", digest, AL.get_cfg())
        out["alerts"] = {k: v[1] for k, v in res.items()}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eod", "morning"], default="eod")
    ap.add_argument("--capital", type=float, default=1_000_000)
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--train-meta", action="store_true", help="also train + validate the ML meta-label filter (slower)")
    a = ap.parse_args()
    print(run(a.mode, a.capital, not a.no_send, a.train_meta))
