"""Executes every NEW page of app.py (fake streamlit + synthetic market) and checks the Action Board content end-to-end."""
import os, pickle, runpy, sys, time, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
import fake_st
ST = fake_st.install()
import mock_network
mock_network.install()
import pandas as pd
import data as D

_PK = os.environ.get("TD_SCAN_PICKLE")          # developer shortcut: reuse a pickled scan
_SCAN = pickle.load(open(_PK, "rb")) if _PK and os.path.exists(_PK) else D.scan_master()
D.scan_master = lambda: _SCAN

PRO = ["🚀 Action Board", "🔬 Stock X-Ray", "🌡️ Regime & NSE Data", "🧮 Risk & Portfolio", "📒 Journal & Scoreboard", "🧪 Edge Labs", "🔔 Alerts & Automation"]


class TestProPages(unittest.TestCase):
    def run_page(self, page, **state):
        D.scan_master = lambda: _SCAN               # other test modules also patch scan_master at import time - pin ours
        ST.reset_mock()
        base = ST.radio.side_effect
        ST.radio.side_effect = lambda label, options, index=0, key=None, **k: page if key == "nav" else list(options)[index]
        ST.session_state.update(state)
        try:
            runpy.run_path(os.path.join(ROOT, "app.py"), run_name="__main__")
        finally:
            ST.radio.side_effect = base
        return ST

    def test_every_pro_page_executes(self):
        for pg in PRO:
            t = time.time()
            st = self.run_page(pg)
            md = " ".join(str(c.args[0]) for c in st.markdown.call_args_list if c.args)
            self.assertNotIn("Traceback", md, pg)
            self.assertFalse(st.exception.called, pg)
            print(f"  ok {pg} [{time.time() - t:.1f}s]")

    def test_action_board_content(self):
        st = self.run_page(PRO[0], pro_grades=["TAKE", "WATCH", "EXIT-ONLY", "SKIP", "AVOID"])
        titles = " ".join(str(c.args[0]) for c in st.expander.call_args_list if c.args)
        self.assertIn("conviction", titles)
        tabs = [c.args[0] for c in st.tabs.call_args_list if c.args]
        self.assertTrue(any("Mean-Reversion" in t for lab in tabs for t in lab))
        self.assertTrue(st.dataframe.called)

    def test_xray_shows_matrix(self):
        st = self.run_page(PRO[1], selected_stock="TCS")
        frames = [c.args[0] for c in st.dataframe.call_args_list if c.args and hasattr(c.args[0], "columns")]
        self.assertTrue(any("Verdict" in f.columns for f in frames))

    def test_board_invariants(self):
        import engine as E, recs as R
        ctx = R.make_ctx(_SCAN, E.DEFAULT_PROFILE, E.PROB_BASES[0], 58)
        b = R.build_board(ctx)
        self.assertTrue(len(b) > 0)
        take = b[b.grade == "TAKE"]
        self.assertTrue((take.prob_cal >= 58).all())                         # never TAKE below the probability floor
        self.assertTrue((take.blockers.map(len) == 0).all())                 # never TAKE with a blocker
        self.assertTrue(take.executable.all())                               # never TAKE something that cannot be traded
        sells = b[(b.side == "SELL") & (b.strategy != "Intraday") & (~b["mode"].isin(["futures", "intraday"]))]
        self.assertFalse((sells.grade.isin(["TAKE", "WATCH"])).any())        # cash-stock multi-day SELLs are EXIT-ONLY at best
        buys = b[b.side == "BUY"]
        self.assertTrue(((buys.stop < buys.entry) & (buys.target > buys.entry)).all())
        s = b[b.side == "SELL"]
        self.assertTrue(((s.stop > s.entry) & (s.target < s.entry)).all())
        pf = R.dedupe_for_portfolio(b)
        self.assertEqual(len(pf), len(pf.drop_duplicates(["stock", "side"])))

    def test_modes_lean_and_never_take_without_edge(self):
        import engine as E, recs as R
        res = {}
        for mode in R.MODES:
            ctx = R.make_ctx(_SCAN, E.DEFAULT_PROFILE, E.PROB_BASES[0], None, mode=mode)            # None = auto probability floor
            res[mode] = R.build_board(ctx)
            tk = res[mode][res[mode].grade == "TAKE"]
            for chks in tk["checks"]:                                                               # TAKE can never carry a failed prob / edge / decay / cost check
                self.assertFalse([c for c in chks if c["status"] == "fail" and c["key"] in ("prob", "edge", "decay", "cost")])
            ln = res[mode][res[mode].grade == "LEAN"]
            if mode == "Strict":
                self.assertEqual(len(ln), 0)
            if mode == "Balanced":
                for chks in ln["checks"]:                                                           # in Balanced a LEAN has passed prob/edge/decay/cost
                    self.assertFalse([c for c in chks if c["status"] == "fail" and c["key"] in ("prob", "edge", "decay", "cost")])
        n = lambda m: int(res[m].grade.isin(["TAKE", "LEAN"]).sum())
        self.assertGreaterEqual(n("Balanced"), n("Strict")); self.assertGreaterEqual(n("Opportunistic"), n("Balanced"))
        buys = res["Balanced"][(res["Balanced"].side == "BUY") & res["Balanced"].grade.isin(["TAKE", "LEAN"])]
        self.assertGreaterEqual(buys.strategy.nunique(), 3, "BUY recommendations must show up across several strategies/horizons")
        lean = res["Balanced"][res["Balanced"].grade == "LEAN"]
        self.assertTrue((lean["qty"] >= 0).all())

    def test_risk_off_does_not_blank_the_board(self):
        import engine as E, recs as R
        vix = D.hist("^INDIAVIX", "2y")[1]                                   # mock VIX level is absurdly high -> stress -> Risk-off
        ctx = R.make_ctx(_SCAN, E.DEFAULT_PROFILE, E.PROB_BASES[0], None, vix_df=vix, mode="Balanced")
        self.assertEqual(ctx["regime"]["label"], "Risk-off")
        b = R.build_board(ctx)
        buys = b[b.side == "BUY"]
        self.assertEqual(int((buys.grade == "TAKE").sum()), 0)               # full-size TAKE needs the regime to agree...
        self.assertGreater(int((buys.grade == "LEAN").sum()), 0)             # ...but good ideas still surface, at half size
        lean = buys[buys.grade == "LEAN"].iloc[0]
        self.assertLessEqual(lean["risk_rs"], 1_000_000 * 0.01 * 0.25 * 0.5 + 1)        # x0.25 regime x0.5 lean

    def test_funnel_and_best_available(self):
        import engine as E, recs as R, pro_ui
        ctx = R.make_ctx(_SCAN, E.DEFAULT_PROFILE, E.PROB_BASES[0], None)
        b = R.build_board(ctx)
        f = R.funnel(b, "BUY")
        self.assertEqual(int(f["TAKE"].sum()), int(((b.side == "BUY") & (b.grade == "TAKE")).sum()))
        self.assertTrue((f["Ideas"] > 0).all()); self.assertIn("Main reason", f.columns)
        only_watch = b[(b.grade == "SKIP") | (b.grade == "WATCH")]
        ba = pro_ui._best_available(only_watch)
        self.assertTrue(len(ba) > 0 and len(ba) <= 8)


if __name__ == "__main__":
    unittest.main()


import contextlib


@contextlib.contextmanager
def press(*keys):
    """Make only the buttons with these keys return True (the global refresh button must stay False)."""
    ST.button.side_effect = lambda label, key=None, **k: key in keys
    try:
        yield
    finally:
        ST.button.side_effect = None
        ST.button.return_value = False


class TestProActions(unittest.TestCase):
    """Button-driven paths (journal log/grade, labs, ML, daily job) - the fake streamlit returns False for buttons unless told otherwise."""
    def setUp(self):
        self.t = TestProPages()
        self.t.run_page = TestProPages.run_page.__get__(self.t)

    def test_log_then_grade_then_scoreboard(self):
        import journal as J
        with press("pro_log"):
            self.t.run_page(PRO[0])                                   # logs TAKE/WATCH ideas
        df = J.load()
        self.assertGreater(len(df), 0)
        n_before = len(df)
        with press("pro_log"):
            self.t.run_page(PRO[0])
        self.assertEqual(len(J.load()), n_before)                     # idempotent for the same day
        with press("pro_grade"):
            self.t.run_page(PRO[4])                                   # grades (mock prices end today -> nothing matures yet)
        self.assertIn("status", J.load().columns)

    def test_labs_all_buttons(self):
        t = time.time()
        with press("lab_ex_run", "lab_rk_run", "lab_ml_run"):
            st = self.t.run_page(PRO[5])
        self.assertFalse(st.exception.called)
        res = ST.session_state.get("meta_res")
        self.assertTrue(res and res.get("ok"))
        self.assertTrue(0.45 < res["auc"] < 0.80)                     # the mock market has real trend regimes, so a modest edge is plausible (pure noise -> test_journal_risk)
        self.assertEqual(len(res["report"]), 5)
        self.assertGreater(len(ST.session_state.get("lab_ex_res")), 3)
        self.assertTrue(ST.session_state.get("lab_rk_res") is not None)
        print(f"  labs with every button pressed: {time.time() - t:.1f}s")

    def test_risk_page_builds_plan(self):
        st = self.t.run_page(PRO[3])
        frames = [c.args[0] for c in st.dataframe.call_args_list if c.args and hasattr(c.args[0], "columns")]
        self.assertTrue(any({"qty", "risk_rs"} <= set(f.columns) for f in frames) or st.warning.called)

    def test_risk_page_with_take_ideas_renders_orders(self):
        import pro_ui
        old = pro_ui._vix
        pro_ui._vix = lambda: None                                      # the mock VIX is a random price level; without it the regime allows longs
        try:
            ST.session_state["_board"] = None
            st = self.t.run_page(PRO[3])
        finally:
            pro_ui._vix = old
        frames = [c.args[0] for c in st.dataframe.call_args_list if c.args and hasattr(c.args[0], "columns")]
        orders = [f for f in frames if {"qty", "risk_rs", "reward_rs"} <= set(f.columns)]
        self.assertTrue(orders, "expected a portfolio table")
        o = orders[0]
        self.assertTrue((o["qty"] > 0).all()); self.assertLessEqual(len(o), 8)
        self.assertLessEqual(float(o["risk_rs"].sum()), 0.06 * 1_000_000 + 1)       # portfolio heat cap

    def test_daily_job_runs_offline(self):
        sys.path.insert(0, os.path.join(ROOT, "pipeline"))
        import importlib
        job = importlib.import_module("daily_job")
        out = job.run("eod", send=False)
        self.assertNotIn("error", out)
        self.assertIn("board", out); self.assertIn("graded", out)
        out2 = job.run("morning", send=False)
        self.assertEqual(out2["mode"], "morning")
