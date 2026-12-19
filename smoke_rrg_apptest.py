"""
Runs the RRG page with the REAL Streamlit runtime (streamlit.testing AppTest) against a fake Yahoo / mfapi.in / NSE
(deterministic synthetic prices, no internet).  Clicks through the real widgets: horizon, exchange, the three selection blocks,
Run, display filters, time-travel.  Fails on any exception shown in the app.
Run:  python tests/smoke_rrg_apptest.py
"""
import hashlib
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import yfinance as yf

IST = "Asia/Kolkata"


def _seed(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def _index(interval, period):
    end = pd.Timestamp.now(tz=IST).normalize()
    if interval in ("1m", "5m", "15m", "30m", "60m", "1h"):
        days = {"1m": 5, "5m": 21, "15m": 21, "30m": 21, "60m": 120, "1h": 120}[interval]
        mins = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "60m": 60, "1h": 60}[interval]
        n = {"1m": 375, "5m": 75, "15m": 25, "30m": 13, "60m": 7, "1h": 7}[interval]
        parts = []
        for d in pd.bdate_range(end=end - pd.Timedelta(days=1), periods=days):
            parts.append(pd.date_range(d + pd.Timedelta(hours=9, minutes=15), periods=n, freq=f"{mins}min", tz=IST))
        return parts[0].append(parts[1:])
    if interval == "1wk":
        return pd.date_range(end=end, periods=260, freq="W-MON", tz=IST)
    if interval == "1mo":
        return pd.date_range(end=end, periods=121, freq="MS", tz=IST)
    return pd.bdate_range(end=end, periods=520, tz=IST)


class FakeTicker:
    def __init__(self, sym):
        self.sym = sym
        self.info = {}

    def history(self, period="1y", interval="1d", auto_adjust=False, **kw):
        if self.sym.startswith("ZZZ") or "NOPE" in self.sym:
            return pd.DataFrame()
        idx = _index(interval, period)
        n = len(idx)
        rng = np.random.default_rng(_seed(self.sym))
        t = np.arange(n)
        cyc = rng.uniform(0.02, 0.08) * np.sin(2 * np.pi * t / rng.uniform(60, 200) + rng.uniform(0, 6))
        mkt = np.random.default_rng(1).normal(0.0002, 0.004, n).cumsum()
        c = 100 * np.exp(mkt + (0 if self.sym in ("^NSEI", "^BSESN") else cyc + rng.normal(0, 0.003, n).cumsum()))
        o = np.r_[c[0], c[:-1]]
        return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.002, "Low": np.minimum(o, c) * 0.998, "Close": c,
                             "Volume": rng.integers(1000, 9000, n).astype(float)}, index=idx)


class FakeSearch:
    def __init__(self, q, max_results=10):
        self.quotes = [{"shortname": "Zomato Ltd", "symbol": "ETERNAL.NS"}, {"shortname": "Zomato Ltd BSE", "symbol": "543320.BO"}] if "zom" in q.lower() else []


def _nav(code):
    rng = np.random.default_rng(int(code))
    idx = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=1500)
    s = pd.Series(50 * np.exp(np.cumsum(rng.normal(0.0004, 0.008, len(idx)))), index=idx)
    return "Equity Scheme", s, f"Fake Fund {code} - Direct Plan - Growth"


def install_fakes():
    import data as D
    import quant_screener as QS
    yf.Ticker = FakeTicker
    yf.Search = FakeSearch
    QS.CD = tempfile.mkdtemp(prefix="qs_rrg_")
    D._mf_search_raw = lambda q: [(119551, "Parag Parikh Flexi Cap Fund - Direct Plan - Growth"),
                                  (119552, "Parag Parikh Flexi Cap Fund - Regular Plan - IDCW"),
                                  (120503, "Nippon India Small Cap Fund - Direct Plan - Growth")] if "a" in q.lower() else []
    D._mf_nav_raw3 = _nav
    import requests

    def boom(*a, **k):
        raise requests.ConnectionError("offline test")
    requests.get = boom


def app():
    import sys as _s
    import os as _o
    _s.path.insert(0, _o.environ["RRG_ROOT"])
    _o.environ.setdefault("RRG_FAKES", "1")
    import smoke_rrg_apptest as T
    T.install_fakes()
    import rrg_ui
    rrg_ui.render()


def _errors(at):
    return [e.value for e in at.exception]


def main():
    from streamlit.testing.v1 import AppTest
    os.environ["RRG_ROOT"] = os.path.join(ROOT, "tests")
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    sys.path.insert(0, ROOT)
    at = AppTest.from_function(app, default_timeout=180).run()
    assert not _errors(at), _errors(at)
    assert any("Run RRG" in b.label for b in at.button), "Run button missing"
    n_checks = 0

    def run_and_check(label, min_rows=1):
        nonlocal n_checks
        at.button(key="rrg_run").click().run()
        assert not _errors(at), (label, _errors(at))
        bad = [e.value for e in at.error if not (e.value.startswith("Predicted to move down") or "WORSE than the naive" in e.value)]   # those two are styled result boxes
        assert not bad, (label, bad)
        charts = at.get("plotly_chart")
        assert len(charts) >= 2, (label, "expected the RRG chart and the prediction chart, got %d" % len(charts))
        dfs = at.dataframe
        assert len(dfs) >= 2, (label, "expected movement + prediction tables")
        assert len(dfs[0].value) >= min_rows, (label, "movement table has only %d rows, expected >= %d" % (len(dfs[0].value), min_rows))
        n_checks += 1
        print("  ok:", label, "| charts:", len(charts), "| tables:", len(dfs), "| assets table rows:", len(dfs[0].value))

    # 1. default: all sectors, 1 Day, NSE
    run_and_check("1 Day · all sectors (NSE)", 14)

    # 2. every horizon with sectors + a few stocks + industries + indices
    at.checkbox(key="rrg_all_ind").check()
    at.checkbox(key="rrg_all_idx").check()
    at.multiselect(key="rrg_stocks").select("RELIANCE — Reliance Industries").select("TCS — Tata Consultancy Services")
    at.multiselect(key="rrg_mf_sel").run()
    for h in ["1 Min", "5 Min", "10 Min", "15 Min", "30 Min", "1 Hour", "4 Hour", "1 Day", "5 Trading Days (1 Week)",
              "2-3 Weeks", "1 Month", "3 Months", "6 Months", "6 Months+"]:
        at.radio(key="rrg_horizon").set_value(h).run()
        run_and_check(h, 40)          # 15 sectors + 24 industries + 7 indices + 2 stocks (minus benchmark / no-data)

    # 3. mutual funds + search (daily horizon), tail / prediction sliders
    at.radio(key="rrg_horizon").set_value("1 Month").run()
    at.text_input(key="rrg_mf_q").set_value("parag").run()
    opts = list(at.multiselect(key="rrg_mf_sel").options)
    assert any("119551" in o for o in opts), opts
    assert not any("IDCW" in o for o in opts), "Direct-Growth filter should hide IDCW plans"
    at.multiselect(key="rrg_mf_sel").select(next(o for o in opts if "119551" in o)).run()
    at.slider(key="rrg_tail").set_value(15).run()
    at.slider(key="rrg_k").set_value(8).run()
    run_and_check("1 Month · sectors+industries+indices+stocks+MF · tail 15 · k 8", 45)
    assert any(v == "MF" for v in at.dataframe[0].value["Type"]), "mutual fund missing from the movement table"

    # 4. intraday with MF selected -> MF skipped with a note, no crash
    at.radio(key="rrg_horizon").set_value("15 Min").run()
    run_and_check("15 Min with MF selected", 40)
    assert any("Mutual funds were skipped" in i.value for i in at.info), "MF skip note missing"

    # 5. BSE
    at.radio(key="rrg_exch").set_value("BSE").run()
    assert at.selectbox(key="rrg_bench").value == "Nifty 50" or at.selectbox(key="rrg_bench").value == "Sensex"
    at.radio(key="rrg_horizon").set_value("1 Day").run()
    run_and_check("BSE · 1 Day", 5)

    # 6. remote stock search + display controls + time travel
    at.text_input(key="rrg_stock_q").set_value("zomato").run()
    sopts = list(at.multiselect(key="rrg_stocks").options)
    assert any(o.startswith("ETERNAL") for o in sopts), sopts[:5]
    at.slider(key="rrg_back").set_value(10).run()
    assert not _errors(at), _errors(at)
    at.multiselect(key="rrg_quads").set_value(["Leading", "Improving"]).run()
    assert not _errors(at), _errors(at)
    at.radio(key="rrg_color").set_value("Asset").run()
    at.radio(key="rrg_labels").set_value("None").run()
    assert not _errors(at), _errors(at)

    # 7. nothing selected -> friendly warning
    for key in ("rrg_all_sec", "rrg_all_ind", "rrg_all_idx"):
        at.checkbox(key=key).uncheck()
    at.multiselect(key="rrg_stocks").set_value([])
    at.multiselect(key="rrg_mf_sel").set_value([])
    at.run()
    at.button(key="rrg_run").click().run()
    assert any("Select at least one" in w.value for w in at.warning), [w.value for w in at.warning]
    assert not _errors(at), _errors(at)

    # 8. asset without data is reported, not fatal
    at.checkbox(key="rrg_all_sec").check()
    at.multiselect(key="rrg_stocks").set_value([])
    at.run()
    print("\nALL RRG UI CHECKS PASSED (%d runs)" % n_checks)


if __name__ == "__main__":
    main()
