"""Offline checks of the merged Quant Screener module + confluence logic on synthetic data (no network)."""
import os, sys, unittest
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import quant_screener as Q
import confluence

def synth(idx, seed=1):
    r = np.random.default_rng(seed); c = 100 * np.exp(np.cumsum(r.normal(0, .004, len(idx)))); o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * (1 + abs(r.normal(0, .002, len(idx)))), "Low": np.minimum(o, c) * (1 - abs(r.normal(0, .002, len(idx)))),
                         "Close": c, "Volume": r.integers(1000, 9000, len(idx)).astype(float)}, index=idx)

INTRA = pd.DatetimeIndex([]).append([pd.date_range("2026-11-%02d 09:15" % (2 + k), periods=75, freq="5min", tz="Asia/Kolkata") for k in range(5)])
DAILY = pd.bdate_range("2025-01-01", periods=520, tz="Asia/Kolkata")
ALL = {k: True for k in Q.render.__code__.co_consts if False} or dict.fromkeys(["box", "bo", "vwap", "smf", "ob", "sr", "zones", "vp", "delta", "orb", "pd", "vd"], True)

class T(unittest.TestCase):
    def test_chart_all_layers_and_none(self):
        for iv, idx in (("5m", INTRA), ("1d", DAILY)):
            d = Q.ind(synth(idx), iv).tail(400)
            for o in (ALL, dict.fromkeys(ALL, False)):
                self.assertIsNotNone(Q.chart(d, iv, o))   # real plotly when run alone; the suite's fake_st may mock plotly
    def test_signals(self):
        d = Q.ind(synth(INTRA), "5m"); b, s = Q.signals(d, Q.levels(d, "5m"))
        self.assertEqual(list(b), ["Breakout", "Volume", "PDH", "Range", "Brk Confirm"]); self.assertEqual(list(s), ["Breakout", "VWAP", "DL", "PDL", "Brk Confirm"])
    def test_scanners(self):
        d = synth(DAILY); Q.swing(d); Q.hz("X", d, 20); Q.hz("X", d, 250)
        t = Q.rtable({("Stock", "1d"): d, ("Index", "1d"): synth(DAILY, 2)}, [("1M", "1d", 22), ("1Y", "1d", 250)])
        self.assertEqual(len(t), 2)
    def test_confluence(self):
        row = {"signal": "BUY", "tier": "A", "prob": 70, "entry": 1, "stop": 1, "target": 1}
        out = confluence.build([("X", row)], {"X": synth(DAILY)}, 3)
        self.assertEqual(len(out), 1); self.assertIn(out[0]["Verdict"], ("✅ Confluence", "⚠️ Conflict", "➖ Partial"))

class T2(unittest.TestCase):
    def test_tv_payload_json(self):
        import json
        for iv, idx in (("5m", INTRA), ("1d", DAILY)):
            pl = Q.tv_payload(Q.ind(synth(idx), iv).tail(400), iv, dict(sym="X", src="LIVE", open=True, upd="10:00:00"))
            json.dumps(pl); self.assertEqual(len(pl["t"]), len(pl["c"])); self.assertEqual(len(pl["eng"]), 4); self.assertIn("b", pl["bx"])
    def test_qs_series_matches_signal_box(self):
        d = synth(DAILY, 3); qb, qe, qm = confluence.qs_series(d); x = Q.ind(d, "1d"); b, s_ = Q.signals(x, Q.levels(x, "1d"))
        self.assertEqual(int(qb[-1]), sum(b.values())); self.assertEqual(int(qe[-1]), sum(s_.values())); self.assertEqual(int(qm[-1]), int(x.smf.iloc[-1]))
    def test_backtest_runs(self):
        import engine as E
        fr = {"S%d.NS" % i: synth(pd.bdate_range("2022-01-03", periods=700), i) for i in range(4)}
        df = confluence.backtest(fr, synth(pd.bdate_range("2022-01-03", periods=700), 9), "5 Trading Days", E.DEFAULT_PROFILE, 0, 1)
        self.assertIsInstance(df, pd.DataFrame)
        if len(df): self.assertIn("Expectancy (R)", df.columns)

class T3(unittest.TestCase):
    def test_timeframes_and_resample(self):
        self.assertEqual(Q.TFS, ["1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d", "1wk", "1mo"])
        d5 = synth(INTRA); d10 = Q.resample(d5, "10min", "5min"); self.assertEqual(len(d10), 5 * 38); self.assertEqual(d10.index[0].strftime("%H:%M"), "09:15")
        self.assertAlmostEqual(d10.Volume.sum(), d5.Volume.sum()); self.assertEqual(d10.High.iloc[0], d5.High.iloc[:2].max())
        h1 = pd.DatetimeIndex([]).append([pd.date_range("2026-11-%02d 09:15" % (2 + k), periods=7, freq="1h", tz="Asia/Kolkata") for k in range(5)])
        d4 = Q.resample(synth(h1), "4h", "9h15min"); self.assertEqual(len(d4), 10); self.assertEqual(d4.index[0].strftime("%H:%M"), "09:15"); self.assertEqual(d4.index[1].strftime("%H:%M"), "13:15")
        for iv, df in (("10m", d10), ("4h", d4)):
            xx = Q.ind(df, iv); Q.signals(xx, Q.levels(xx, iv)); Q.chart(xx, iv, ALL)
    def test_tidy_drops_nan_rows(self):
        d = synth(DAILY); d.iloc[-1, :] = np.nan; self.assertEqual(len(Q.tidy(d)), len(d) - 1); self.assertFalse(Q.tidy(d).isna().any().any())
    def test_indicator_settings(self):
        self.assertEqual(Q.calc_cfg({"smf": {"ema": 1000}, "ob": {"max": "x"}})["smf"]["ema"], 100); self.assertEqual(Q.calc_cfg()["ob"]["max"], 4)
        d = synth(INTRA); m = dict(sym="X", src="LIVE", open=True, upd="-")
        a = Q.tv_payload(Q.ind(d, "5m").tail(400), "5m", m); c = Q.tv_payload(Q.ind(d, "5m", 21).tail(400), "5m", m, {"smf": {"ema": 21}, "ob": {"max": 1}, "bo": {"n": 10}})
        self.assertEqual(c["calc"]["smf"]["ema"], 21); self.assertLessEqual(len(c["ob"]), 1); self.assertNotEqual(a["em"], c["em"])

if __name__ == "__main__": unittest.main()
