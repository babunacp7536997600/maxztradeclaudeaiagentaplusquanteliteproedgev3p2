"""Offline checks of the RRG engine (maths, tails, prediction, walk-forward) and of the data-building part of rrg_ui (no network)."""
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import rrg_engine as R

IDX = pd.bdate_range("2023-01-02", periods=500)


def bench_series(seed=1):
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(IDX)))), index=IDX)


def rotating_asset(bench, period=80, amp=0.10):
    t = np.arange(len(bench))
    return bench * np.exp(amp * np.sin(2 * np.pi * t / period))


class TestEngine(unittest.TestCase):
    def test_quadrants(self):
        self.assertEqual(R.quad(101, 101), "Leading")
        self.assertEqual(R.quad(101, 99), "Weakening")
        self.assertEqual(R.quad(99, 99), "Lagging")
        self.assertEqual(R.quad(99, 101), "Improving")
        self.assertEqual(R.quad(100, 100), "Leading")

    def test_rotation_is_clockwise(self):
        b = bench_series()
        p = R.HORIZONS["5 Trading Days (1 Week)"]
        rr = R.rrg_series(rotating_asset(b), b, p["W"], p["M"], p["S"])
        self.assertGreater(len(rr), 300)
        qs = [R.quad(x, y) for x, y in zip(rr["ratio"], rr["mom"])]
        path = [qs[0]] + [q for a, q in zip(qs, qs[1:]) if q != a]
        nxt = {"Leading": "Weakening", "Weakening": "Lagging", "Lagging": "Improving", "Improving": "Leading"}
        self.assertGreaterEqual(len(path), 5)
        self.assertTrue(all(nxt[a] == c for a, c in zip(path, path[1:])), path)

    def test_outperformer_is_right_of_100_and_benchmark_itself_is_flat(self):
        b = bench_series()
        up = b * np.exp(np.linspace(0, 0.5, len(b)))            # steadily outperforming
        rr = R.rrg_series(up, b, 20, 5, 3)
        self.assertGreater(rr["ratio"].iloc[-1], 100)
        flat = R.rrg_series(b, b, 20, 5, 3)
        self.assertEqual(len(flat), 0)                          # zero-variance RS: nothing to draw, never NaN/inf

    def test_short_history_returns_empty(self):
        b = bench_series()
        self.assertEqual(len(R.rrg_series(b.iloc[:40], b.iloc[:40] * 1.01, 20, 5, 3)), 0)

    def test_tail_positions_length_step_and_time_travel(self):
        self.assertEqual(R.tail_positions(100, 12, 1), list(range(88, 100)))
        self.assertEqual(R.tail_positions(100, 12, 2), list(range(77, 100, 2)))      # always ends on the latest bar
        self.assertEqual(R.tail_positions(100, 12, 1, back=10), list(range(78, 90)))
        self.assertEqual(len(R.tail_positions(5, 12, 1)), 5)
        for n in (R.TAIL_MIN, R.TAIL_DEFAULT, R.TAIL_MAX):
            self.assertEqual(len(R.make_tail(pd.DataFrame({"ratio": range(200), "mom": range(200)}), n, 1)), n)

    def test_movement_reports_origin_and_since(self):
        t = pd.DataFrame({"ratio": [99, 99.5, 100.5, 101, 101.2], "mom": [99, 100.5, 101, 101.2, 101.4]},
                         index=pd.bdate_range("2026-01-01", periods=5))
        m = R.movement(t)
        self.assertEqual(m["quadrant"], "Leading")
        self.assertEqual(m["came_from"], "Improving")
        self.assertEqual(m["bars_in"], 3)
        self.assertEqual(m["path"], "Lagging → Improving → Leading")
        self.assertEqual(m["since"], t.index[2])

    def test_bar_alignment_between_yahoo_and_nav(self):
        b = bench_series()
        aware = b.copy()
        aware.index = aware.index.tz_localize("Asia/Kolkata")
        for bar in ("1d", "1wk", "1mo"):
            a, n = R.to_bar_index(aware, bar), R.to_bar_index(b, bar)
            self.assertEqual(len(pd.concat([a, n], axis=1, join="inner")), len(n), bar)

    def test_basket_has_no_jump_when_a_stock_joins_late(self):
        rng = np.random.default_rng(3)
        cl = {f"S{i}": pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))), index=IDX[:300]) for i in range(3)}
        cl["LATE"] = cl["S0"].iloc[150:] * 5
        bk = R.basket_series(cl)
        self.assertLess(bk.pct_change().abs().max(), 0.08)
        self.assertEqual(len(R.basket_series({"only": cl["S0"]})), 0)      # one name is not a basket

    def test_prediction_probabilities_and_determinism(self):
        b = bench_series()
        rr = R.rrg_series(rotating_asset(b), b, 20, 5, 3)
        p1, p2 = R.predict(rr, 1, 5, "X"), R.predict(rr, 1, 5, "X")
        self.assertTrue(p1["ok"])
        self.assertAlmostEqual(sum(p1["probs"].values()), 100.0, places=6)
        self.assertEqual(p1["probs"], p2["probs"])                          # same asset -> same answer on every rerun
        self.assertEqual(p1["path"].shape, (5, 2))
        self.assertIn(p1["quadrant"], R.QUADS)
        self.assertFalse(R.predict(rr.iloc[:10], 1, 5, "X")["ok"])

    def test_forecast_never_explodes(self):
        S = np.array([[2.0 * i, 1.0 * i] for i in range(1, 40)], dtype=float)    # runaway trend
        A, c, _ = R.fit_var(S)
        self.assertLessEqual(float(np.max(np.abs(np.linalg.eigvals(A)))), 0.97 + 1e-9)

    def test_walk_forward_beats_naive_on_a_real_rotation_and_direction_is_not_or_ed(self):
        b = bench_series()
        rr = R.rrg_series(rotating_asset(b), b, 20, 5, 3)
        s = R.summarize_walk_forward(R.walk_forward(rr, 1, 5, "X"))
        self.assertGreaterEqual(s["n"], 30)
        self.assertGreater(s["model"], s["naive"])
        self.assertGreater(s["direction"], 60)
        self.assertLess(s["direction"], 100.1)
        self.assertEqual(R.summarize_walk_forward([]), {"n": 0})

    def test_outlook_and_conviction(self):
        self.assertEqual(R.outlook("Improving", "Leading")[0], "Positive")
        self.assertEqual(R.outlook("Weakening", "Lagging")[0], "Negative")
        self.assertEqual(R.conviction(80), "High")
        self.assertEqual(R.conviction(55), "Moderate")
        self.assertIn("toss-up", R.conviction(40))
        for a in R.QUADS:
            for c in R.QUADS:
                self.assertIn(R.outlook(a, c)[0], ("Positive", "Mixed", "Caution", "Negative"))

    def test_horizon_table_is_complete_and_feasible(self):
        wanted = ["1 Min", "5 Min", "10 Min", "15 Min", "30 Min", "1 Hour", "4 Hour", "1 Day", "5 Trading Days (1 Week)",
                  "2-3 Weeks", "1 Month", "3 Months", "6 Months", "6 Months+"]
        self.assertEqual(list(R.HORIZONS), wanted)
        for h, p in R.HORIZONS.items():
            for k in ("bar", "per", "W", "M", "S", "step", "intra", "tail_unit"):
                self.assertIn(k, p, h)
            warm = p["S"] + p["W"] + p["M"] + max(10, p["W"] // 2) + R.MIN_FIT * p["step"]
            self.assertLess(warm + R.TAIL_MAX * p["step"], {"1m": 1800, "5m": 1300, "10m": 650, "15m": 400, "30m": 250, "1h": 800, "4h": 240,
                                                             "1d": 480, "1wk": 250, "1mo": 115}[p["bar"]] * 1.0 + 60, h)
            self.assertIsInstance(R.horizon_text(h), str)

    def test_short_name_and_universe(self):
        self.assertEqual(R.short_name("Parag Parikh Flexi Cap Fund - Direct Plan - Growth"), "Parag Parikh Flexi Cap")
        self.assertLessEqual(len(R.short_name("A" * 80)), 24)
        self.assertGreaterEqual(len(R.INDUSTRIES), 20)
        for k, v in R.INDUSTRIES.items():
            self.assertGreaterEqual(len(v), 2, k)


class TestRrgUiData(unittest.TestCase):
    """run_rrg with Yahoo replaced by synthetic candles."""

    @classmethod
    def setUpClass(cls):
        import quant_screener as QS
        import rrg_ui as U
        cls.QS, cls.U = QS, U

    def _fake_fetch(self, sym, iv, per=None):
        if sym.startswith("ZZZ"):
            return pd.DataFrame(), "NO DATA", 0
        rng = np.random.default_rng(abs(hash(sym)) % (2 ** 32))
        n = 600 if iv in ("1d",) else 400
        idx = pd.bdate_range(end=pd.Timestamp("2026-12-18"), periods=n, tz="Asia/Kolkata") if iv in ("1d", "1wk", "1mo") \
            else pd.date_range("2026-12-01 09:15", periods=n, freq="5min", tz="Asia/Kolkata")
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)) * (0.3 if sym.startswith("^") else 1))
        return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1.0}, index=idx), "LIVE", 1.0

    def _cfg(self, **kw):
        base = dict(horizon="1 Day", exch="NSE", bench="Nifty 50", bench_t="^NSEI", sectors={"Nifty IT": "^CNXIT", "Nifty Bank": "^NSEBANK"},
                    industries=["Pharma"], indices={"Nifty 50": "^NSEI"}, stocks=["RELIANCE", "ZZZNONE"], mfs={})
        base.update(kw)
        return base

    def test_run_builds_all_kinds_and_reports_missing(self):
        with mock.patch.object(self.QS, "fetch", self._fake_fetch), mock.patch.object(self.U.st, "session_state", {}, create=True):
            res = self.U.run_rrg(self._cfg())
            self.assertIsNone(res["error"])
            kinds = {a["kind"] for a in res["assets"].values()}
            self.assertEqual(kinds, {"Sector", "Industry", "Stock"})
            self.assertTrue(any("ZZZNONE" in x for x in res["no_data"]))
            self.assertTrue(any("benchmark itself" in n for n in res["note"]))
            items, cut = self.U._build_items(res, 12, 5, 0)
            self.assertEqual(len(items), len(res["assets"]))
            self.assertTrue(all(len(it["tail"]) == 12 for it in items))
            back, _ = self.U._build_items(res, 12, 5, 7)                       # time travel
            self.assertEqual(len(back[0]["tail"]), 12)
            self.assertLess(back[0]["tail"].index[-1], items[0]["tail"].index[-1])
            mdf, pdf = self.U._movement_df(items, False), self.U._pred_df(items, 5, "trading day")
            self.assertEqual(len(mdf), len(items))
            self.assertIn("Came from", mdf.columns)
            self.assertIn("Conviction", pdf.columns)
            self.U.make_figure(items, color_by="Quadrant", labels="All", focus=[], overlay_pred=True, intra=False)
            self.U.make_figure(items, color_by="Asset", labels="None", focus=[items[0]["name"]], overlay_pred=True, pred_mode=True, intra=False)

    def test_intraday_skips_funds_and_missing_benchmark_is_an_error(self):
        with mock.patch.object(self.QS, "fetch", self._fake_fetch), mock.patch.object(self.U.st, "session_state", {}, create=True):
            res = self.U.run_rrg(self._cfg(horizon="5 Min", mfs={"1": "Some Fund"}))
            self.assertTrue(any("Mutual funds were skipped" in n for n in res["note"]))
            res = self.U.run_rrg(self._cfg(bench_t="ZZZBENCH"))
            self.assertIn("has no data", res["error"])

    def test_mutual_fund_and_selection_helpers(self):
        U = self.U
        nav = pd.Series(50 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.0004, 0.008, 900))), index=pd.bdate_range(end="2026-12-18", periods=900))
        with mock.patch.object(self.QS, "fetch", self._fake_fetch), mock.patch.object(U, "load_mf", lambda codes: {"119551": (nav, "Parag Parikh Flexi Cap Fund - Direct Plan - Growth")}), \
                mock.patch.object(U.st, "session_state", {}, create=True):
            res = U.run_rrg(self._cfg(horizon="1 Month", mfs={"119551": "Parag Parikh Flexi Cap Fund"}, sectors={}, industries=[], indices={}, stocks=[]))
            self.assertEqual([a["kind"] for a in res["assets"].values()], ["MF"])
            self.assertEqual(list(res["assets"].values())[0]["short"], "Parag Parikh Flexi Cap")
        self.assertEqual(U.sym_of("RELIANCE — Reliance Industries"), "RELIANCE")
        self.assertEqual(U.code_of("Parag Parikh Flexi Cap Fund  [119551]"), "119551")
        self.assertTrue(U.is_direct_growth("X Fund - Direct Plan - Growth"))
        self.assertFalse(U.is_direct_growth("X Fund - Direct Plan - IDCW"))
        self.assertFalse(U.is_direct_growth("X Fund - Regular Plan - Growth"))
        self.assertGreater(len(U.indices_for("NSE")), 4)
        self.assertEqual(set(U.sectors_for("BSE")), set(R.BSE_SECTORS))


if __name__ == "__main__":
    unittest.main()
