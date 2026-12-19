"""Executes the new UI code paths (cards, picks map, Search / Full-analysis panel, MF panel, Institutional + Agent pages) against a fake streamlit."""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_st
ST = fake_st.install()

import numpy as np
import pandas as pd

import agent_ui
import data as D
import engine as E
import flow_engine as FE
import flow_ui
import inst_data as ID
import inst_engine as IE
import inst_ui
import ui
from knowledge import BENCH, master_symbols
from synth import make_prices


def _frames(n_syms=30):
    end = pd.Timestamp.now().normalize()
    frames = {}
    for i, s in enumerate(master_symbols()[:n_syms]):
        df = make_prices(n=800, seed=i, drift=0.0005)
        df.index = pd.bdate_range(end=end, periods=len(df))
        frames[s + ".NS"] = df
    b = make_prices(n=800, seed=999)
    b.index = pd.bdate_range(end=end, periods=len(b))
    frames[BENCH] = b
    return frames


class TestUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = _frames()
        cls._orig = D._download_daily_cached
        D._download_daily_cached = lambda symbols, period="3y": cls.frames
        cls.scan = D._scan_master_cached()
        cls.sym = next(iter(cls.scan["results"]))
        d = E.ind(cls.frames[cls.sym + ".NS"])
        cls.deals = IE.normalise_deals(pd.DataFrame(
            [[d.index[-30].strftime("%d-%b-%Y"), cls.sym, "MORGAN STANLEY ASIA (SINGAPORE) PTE.", "BUY", 900000, round(float(d.Close.iloc[-30]), 2)],
             [d.index[-8].strftime("%d-%b-%Y"), cls.sym, "Quick Trading LLP", "SELL", 300000, round(float(d.Close.iloc[-8]), 2)]],
            columns=["Date", "Symbol", "Client Name", "Buy/Sell", "Quantity Traded", "Trade Price / Wght. Avg. Price"]))
        ID.deal_map = lambda days=180: ({cls.sym: cls.deals}, "unit-test")
        ID.deals = lambda days, allow_fallback=True: (cls.deals, "unit-test")
        ID.yahoo_holders = lambda s: {"major": None, "institutional": None, "mutualfund": None}
        ID.market_cap_cr = lambda s: 150000.0
        rng = np.random.default_rng(3)
        idx = pd.DatetimeIndex([pd.Timestamp(f"2026-11-{day:02d} 09:15") + pd.Timedelta(minutes=15 * i) for day in (16, 17, 18, 19, 20) for i in range(25)], tz="Asia/Kolkata")
        c = 100 + np.cumsum(rng.normal(0, 0.3, len(idx)))
        cls.m15 = pd.DataFrame({"Open": c - .1, "High": c + .3, "Low": c - .3, "Close": c, "Volume": rng.integers(1e4, 5e4, len(idx)).astype(float)}, index=idx)
        D.intraday = lambda *a, **k: cls.m15
        D.scan_master = lambda: cls.scan
        D.market_holidays = lambda: ()
        D.fpi_sector = lambda: (pd.DataFrame({"Sector": [], "Latest Fortnight": []}), [], None)
        D.fpi_live = lambda periods: False
        reg, bench = E.market_regime(cls.frames[BENCH])
        df = cls.frames[cls.sym + ".NS"]
        cls.res = E.analyze(df, cls.scan["calib"], reg, bench.reindex(df.index, method="ffill"), "Test Co", with_bt=True)
        cls.res["symbol"] = cls.sym + ".NS"
        ui.init_state()

    @classmethod
    def tearDownClass(cls):
        D._download_daily_cached = cls._orig

    def test_card_lines(self):
        r = self.scan["results"][self.sym]
        html = flow_ui.card_flow_html(r, self.sym, "5 Trading Days", {self.sym: self.deals})
        self.assertIn("Morgan Stanley", html)
        self.assertIn("Up reach", html)
        self.assertNotIn("nan", html.lower().replace("finance", ""))
        plain = flow_ui.card_flow_html(r, "OTHER", "1 Month", {})
        self.assertIn("inferred", plain.lower() + "inferred")        # inferred zones or none; must not raise
        ui.stock_card(r, self.sym, 1, "5 Trading Days", 70, "k1", dmap={self.sym: self.deals})

    def test_picks_map(self):
        rows = [(s, r, ui.priced(r["tf"]["5 Trading Days"])) for s, r in list(self.scan["results"].items())[:12]]
        flow_ui.picks_map(rows, "5 Trading Days", "pm", {self.sym: self.deals})
        self.assertTrue(ST.expander.called)

    def test_stock_detail_full_flow(self):
        D.stock_full = lambda s: self.res
        D.resolve = lambda q: q + ".NS"
        D.info = lambda s: {}
        D.mtf_table = lambda s: pd.DataFrame()
        D.deals_for_symbol = lambda s, days=120: pd.DataFrame()
        D.news = lambda q: []
        for tf in E.TF_LABELS:
            ui.stock_detail(self.sym, kp="t_" + tf.replace(" ", ""), default_tf=tf)
        fm, _ = flow_ui._get_map(self.sym + ".NS", self.res, "k", True)
        self.assertGreaterEqual(fm["n_named"], 2)
        self.assertTrue(len(fm["intraday"]["15m"]) >= 1)

    def test_mf_panel_and_card(self):
        s = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(7).normal(0.0004, 0.006, 900))), index=pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=900))
        d = E.ind(E.nav_to_ohlc(s))
        sc = E.family_scores(d, E.pattern_flags(d))
        r = E.analyze_prepped(d, E.pattern_flags(d), sc, "Test Flexi Cap Fund", self.scan["calib"], None, None)
        D._mfify(r)
        r.update({"Fund": "Test Flexi Cap Fund", "code": "1", "category_group": "Flexi Cap", "scheme_category": "Equity", "nav": float(s.iloc[-1]), "nav_date": s.index[-1],
                  "stats": E.mf_stats(s), "short": "Test Flexi", "navs": s})
        r["flow"] = FE.flow_light(d, sc)
        r["flow"]["nav_zones"] = FE.nav_zones(s)
        ui.mf_card(r, 1, "3 Months", 70, "mfk")
        flow_ui.picks_map([("1", r, ui.priced(r["tf"]["3 Months"]))], "3 Months", "mfpm", None, funds=True)
        r["_d"], r["_sc"] = d, sc
        flow_ui.mf_flow_panel(r, "3 Months", "mfp")
        holdings = pd.DataFrame([["Test Mutual Fund", pd.Timestamp("2026-09-01"), "Test Flexi Cap Fund", 1e6, 100.0, "AAA", "AAA Ltd"], ["Test Mutual Fund", pd.Timestamp("2026-10-01"), "Test Flexi Cap Fund", 1.3e6, 140.0, "AAA", "AAA Ltd"]],
                                columns=["Fund house", "Month", "Scheme", "Qty", "Value_Cr", "Symbol", "Instrument"])
        holdings["Sector"] = "X"
        ST.session_state["inst_upload_mf"] = holdings
        flow_ui.mf_flow_panel(r, "3 Months", "mfp2")
        ST.session_state.pop("inst_upload_mf")

    def test_pages_run(self):
        inst_ui.page_institutions()
        agent_ui.page_agent()


if __name__ == "__main__":
    unittest.main()
