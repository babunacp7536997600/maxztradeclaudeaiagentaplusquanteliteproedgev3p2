"""Footprint + order-book engine: volume conservation, buy/sell classification, sub-bar rebuild vs model fallback, imbalances, depth parsers and the modelled ladder."""
import json, os, subprocess, sys, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
import footprint as F
import orderbook as O


def minute_bars(n_days=2, seed=1, p0=1500.0, drift=0.0):
    rng = np.random.default_rng(seed)
    st = []
    for d in pd.bdate_range("2026-11-02", periods=n_days):
        st += list(pd.date_range(d + pd.Timedelta(hours=9, minutes=15), d + pd.Timedelta(hours=15, minutes=29), freq="1min"))
    idx = pd.DatetimeIndex(st).tz_localize("Asia/Kolkata")
    c = p0 * np.exp(np.cumsum(rng.normal(drift, 0.0004, len(idx))))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + 0.1; l = np.minimum(o, c) - 0.1
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": rng.integers(500, 3000, len(idx)).astype(float)}, index=idx)


def aggregate(sub, rule):
    return sub.resample(rule, offset="9h15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Close"])


class TestFootprint(unittest.TestCase):
    def setUp(self):
        self.sub = minute_bars(3)
        self.par = aggregate(self.sub, "15min")

    def test_volume_conserved_per_candle_with_subbars(self):
        fp = F.build(self.par, self.sub, "15m", 30)
        self.assertEqual(fp.quality["sub-bars"], len(fp.src))
        np.testing.assert_allclose(fp.ask.sum(0) + fp.bid.sum(0), self.par.tail(30)["Volume"].values, rtol=1e-9)
        self.assertTrue((fp.ask >= 0).all() and (fp.bid >= 0).all())

    def test_cells_stay_inside_the_candle_range(self):
        fp = F.build(self.par, self.sub, "15m", 20)
        for j in range(fp.ask.shape[1]):
            rows = fp.rows[(fp.ask[:, j] + fp.bid[:, j]) > 0]
            self.assertGreaterEqual(rows.min(), fp.bars["Low"].iloc[j] - fp.row_size)
            self.assertLessEqual(rows.max(), fp.bars["High"].iloc[j] + fp.row_size)
            self.assertGreaterEqual(fp.poc[j], rows.min()); self.assertLessEqual(fp.poc[j], rows.max())
            self.assertLessEqual(fp.val[j], fp.poc[j] + 1e-9); self.assertGreaterEqual(fp.vah[j], fp.poc[j] - 1e-9)

    def test_model_fallback_when_no_subbars_and_partial_coverage(self):
        fp = F.build(self.par, None, "15m", 25)
        self.assertEqual(fp.quality["sub-bars"], 0); self.assertEqual(fp.quality["model"], len(fp.src))
        np.testing.assert_allclose(fp.ask.sum(0) + fp.bid.sum(0), self.par.tail(25)["Volume"].values, rtol=1e-9)
        cut = self.par.index[-12]                                   # sub-bars exist only for the last 12 candles
        fp2 = F.build(self.par, self.sub[self.sub.index >= cut], "15m", 25)
        self.assertEqual(fp2.src[:-12].count("model"), len(fp2.src[:-12]))
        self.assertGreaterEqual(fp2.src[-12:].count("sub-bars"), 11)

    def test_buyers_dominate_a_rising_tape_and_sellers_a_falling_one(self):
        up = aggregate(minute_bars(2, seed=3, drift=0.0006), "15min"); dn = aggregate(minute_bars(2, seed=3, drift=-0.0006), "15min")
        su, sd = minute_bars(2, seed=3, drift=0.0006), minute_bars(2, seed=3, drift=-0.0006)
        fu, fd = F.build(up, su, "15m", 24), F.build(dn, sd, "15m", 24)
        self.assertGreater(fu.delta.sum(), 0); self.assertLess(fd.delta.sum(), 0)
        self.assertAlmostEqual(float(fu.cvd[-1]), float(fu.delta.sum()), places=4)

    def test_zero_volume_index_returns_none(self):
        z = self.par.copy(); z["Volume"] = 0.0
        self.assertIsNone(F.build(z, None, "15m", 20))

    def test_imbalance_rule_is_diagonal(self):
        fp = F.build(self.par, self.sub, "15m", 20)
        r = fp.ask.shape[0]
        for j in range(fp.ask.shape[1]):
            for i in range(1, r):
                if fp.imb_buy[i, j]:
                    self.assertGreaterEqual(fp.ask[i, j], fp.imb_ratio * fp.bid[i - 1, j] - 1e-6)
            for i in range(r - 1):
                if fp.imb_sell[i, j]:
                    self.assertGreaterEqual(fp.bid[i, j], fp.imb_ratio * fp.ask[i + 1, j] - 1e-6)

    def test_row_size_and_every_timeframe_mapping(self):
        self.assertEqual(F.auto_row_size(100, 102.6, 26), 0.1); self.assertEqual(F.auto_row_size(100, 160, 26), 2.5)
        self.assertGreaterEqual(F.auto_row_size(100, 100.001, 26), 0.05)
        for tf in ("1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d", "1wk", "1mo"):
            self.assertIn(tf, F.SUB); self.assertIn(tf, F.MINUTES)
            demo = F.demo_bars(tf, 80)
            fp = F.build(demo, None, tf, 30)
            self.assertIsNotNone(fp, tf); self.assertEqual(fp.ask.shape[1], 30)
            np.testing.assert_allclose(fp.vol, demo.tail(30)["Volume"].values, rtol=1e-9)

    def test_reads_detect_absorption_and_divergence(self):
        fp = F.build(self.par, self.sub, "15m", 20)
        fp.bars.iloc[-1, fp.bars.columns.get_loc("Close")] = float(fp.bars["Open"].iloc[-1]) - 1.0
        fp.delta[-1] = abs(fp.delta[-1]) + 1000
        txt = " ".join(F.reads(fp))
        self.assertIn("Absorption", txt)
        self.assertTrue(len(F.reads(F.build(self.par, None, "15m", 20))) >= 1)
        self.assertEqual(len(F.summary_table(fp)), 20)

    def test_figures_build_with_real_plotly(self):
        """Run in a clean interpreter: the offline UI tests replace plotly with a mock in this process."""
        code = (
            "import sys; sys.path.insert(0, %r)\n" % ROOT +
            "import footprint as F, orderbook as O, json\n"
            "d = F.demo_bars('5m', 120); fp = F.build(d, F.demo_bars('1m', 600, seed=2, start_price=float(d.Close.iloc[0])), '5m', 30)\n"
            "fig = F.figure(fp, 'T'); assert len(fig.data) >= 8; json.loads(fig.to_json())\n"
            "assert F.figure(fp, 'T', show_numbers=False, color_by='volume') is not None\n"
            "m = O.estimate(d, '5m', levels=10); f1 = O.dom_figure(m); f2 = O.depth_figure(m); json.loads(f1.to_json()); json.loads(f2.to_json())\n"
            "print('OK', len(fig.data))\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        self.assertIn("OK", r.stdout, r.stderr[-800:])


class TestOrderBook(unittest.TestCase):
    def test_parsers_accept_common_shapes(self):
        a = O.parse_depth({"depth": {"buy": [{"price": 100, "quantity": 50, "orders": 2}, {"price": 99.95, "quantity": 30}], "sell": [{"price": 100.05, "quantity": 70}]}})
        b = O.parse_depth('{"bids":[[99.9,10],[99.85,20]],"asks":[[100.0,5]]}')
        c = O.parse_depth("side,price,qty\nbid,99.9,10\nask,100.0,5\n")
        d = O.parse_depth("price,bid_qty,ask_qty\n100,10,0\n100.05,0,12")
        e = O.parse_depth([{"price": 100, "bidQty": 9, "askQty": 0}, {"price": 100.05, "bidQty": 0, "askQty": 4}])
        for df in (a, b, c, d, e):
            self.assertTrue(len(df) >= 2); self.assertListEqual(list(df.columns), O.COLS)
            self.assertTrue((df["price"].diff().dropna() < 0).all())                     # descending ladder
        s = O.summary(a); self.assertEqual(s["best_bid"], 100.0); self.assertEqual(s["best_ask"], 100.05); self.assertAlmostEqual(s["spread"], 0.05)
        self.assertEqual(O.parse_depth("garbage {").shape[0], 0); self.assertEqual(O.parse_depth("").shape[0], 0)
        self.assertEqual(O.summary(pd.DataFrame(columns=O.COLS)), {})

    def test_modelled_ladder_invariants_for_every_timeframe(self):
        for tf in ("1m", "5m", "15m", "1h", "1d"):
            bars = F.demo_bars(tf, 150)
            for lv in (5, 10, 20):
                m = O.estimate(bars, tf, levels=lv)
                self.assertEqual(int((m["bid_qty"] > 0).sum()), lv); self.assertEqual(int((m["ask_qty"] > 0).sum()), lv)
                s = O.summary(m, 5)
                self.assertLess(s["best_bid"], s["best_ask"]); self.assertGreaterEqual(s["spread"], 0.05 - 1e-9)
                self.assertTrue((m[["bid_qty", "ask_qty"]] >= 0).all().all()); self.assertTrue(m.attrs.get("modelled"))
                self.assertTrue((m["price"].diff().dropna() < 0).all())

    def test_flow_tilts_the_modelled_book(self):
        rising = minute_bars(1, seed=5, drift=0.0008); falling = minute_bars(1, seed=5, drift=-0.0008)
        sr, sf = O.summary(O.estimate(rising, "1m", levels=5)), O.summary(O.estimate(falling, "1m", levels=5))
        self.assertGreater(sr["imbalance_pct"], sf["imbalance_pct"])
        self.assertGreater(O.estimate(rising, "1m", levels=5).attrs["imbalance_input"], 0)

    def test_modelled_depth_is_volume_aware_and_deterministic(self):
        b = minute_bars(1, seed=2)
        self.assertTrue(O.estimate(b, "1m", levels=5).equals(O.estimate(b, "1m", levels=5)))
        big = b.copy(); big["Volume"] *= 10
        self.assertGreater(O.estimate(big, "1m")["bid_qty"].sum(), 5 * O.estimate(b, "1m")["bid_qty"].sum())
        self.assertEqual(len(O.estimate(b.head(3), "1m")), 0)


if __name__ == "__main__":
    unittest.main()
