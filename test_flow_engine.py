import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import engine as E
import flow_engine as FE
import inst_engine as IE
from synth import make_prices


def prep(seed=5, n=900, drift=0.0006):
    df = make_prices(n=n, seed=seed, drift=drift)
    reg, b = E.market_regime(make_prices(n=n, seed=99))
    d = E.ind(df)
    sc = E.family_scores(d, E.pattern_flags(d), reg, b.reindex(d.index, method="ffill"))
    return d, sc


def deals_for(d, rows):
    raw = pd.DataFrame([[d.index[i].strftime("%d-%b-%Y"), "TEST", name, side, qty, round(float(d.Close.iloc[i]), 2)] for i, name, side, qty in rows],
                       columns=["Date", "Symbol", "Client Name", "Buy/Sell", "Quantity Traded", "Trade Price / Wght. Avg. Price"])
    return IE.normalise_deals(raw)


class TestOrderFlow(unittest.TestCase):
    def setUp(self):
        self.d, self.sc = prep()
        self.bf = FE.buy_fraction(self.d)

    def test_buy_fraction_bounds_and_direction(self):
        self.assertTrue(((self.bf >= 0) & (self.bf <= 1)).all())
        up = self.d["Close"] > self.d["Open"] * 1.01
        dn = self.d["Close"] < self.d["Open"] * 0.99
        self.assertGreater(self.bf[up].mean(), self.bf[dn].mean() + 0.2)

    def test_profile_consistency(self):
        p = FE.profile_delta(self.d.tail(120), self.bf, 40)
        np.testing.assert_allclose(p["buy"] + p["sell"], p["total"], rtol=1e-9)
        self.assertAlmostEqual(p["total"].sum(), float(self.d["Volume"].tail(120).sum()), delta=1.0)
        self.assertTrue(p["val"] <= p["poc"] <= p["vah"])
        self.assertTrue(p["edges"][0] <= p["poc"] <= p["edges"][-1])

    def test_imbalance_and_cvd(self):
        p = FE.profile_delta(self.d.tail(120), self.bf, 40)
        for z in FE.imbalances(p):
            self.assertIn(z["side"], ("BUY", "SELL"))
            self.assertLess(z["low"], z["high"])
        cv = FE.cvd_stats(self.d, self.bf)
        self.assertIn(cv["state"], ("Buyers in control", "Sellers in control", "Balanced"))
        self.assertEqual(len(cv["series"]), 180)

    def test_no_lookahead_in_zone_conditions(self):
        t = len(self.d) - 60
        full = FE.zone_conditions(self.d, self.bf)
        cut = self.d.iloc[: t + 1]
        part = FE.zone_conditions(cut, FE.buy_fraction(cut))
        self.assertEqual(bool(full[0].iloc[t]), bool(part[0].iloc[t]))
        self.assertEqual(bool(full[1].iloc[t]), bool(part[1].iloc[t]))


class TestAnchors(unittest.TestCase):
    def setUp(self):
        self.d, self.sc = prep()
        self.bf = FE.buy_fraction(self.d)
        self.ltp = float(self.d.Close.iloc[-1])

    def test_planted_accumulation_cluster_is_found_with_since_date(self):
        d = self.d.copy()
        base = float(d.Close.iloc[-80]) * 0.93
        idx = list(range(-70, -62))
        for k, i in enumerate(idx):
            d.iloc[i, d.columns.get_loc("Open")] = base * 0.995
            d.iloc[i, d.columns.get_loc("Low")] = base * 0.99
            d.iloc[i, d.columns.get_loc("High")] = base * 1.012
            d.iloc[i, d.columns.get_loc("Close")] = base * 1.010
            d.iloc[i, d.columns.get_loc("Volume")] = float(d["Volume"].median()) * 6
        d = E.ind(d[["Open", "High", "Low", "Close", "Volume"]])
        bf = FE.buy_fraction(d)
        cl = FE.inferred_clusters(d, bf, 120, "BUY")
        self.assertTrue(cl)
        top = cl[0]
        self.assertTrue(abs(top["VWAP"] / base - 1) < 0.03, (top["VWAP"], base))
        self.assertTrue(d.index[idx[0]] <= top["Since"] <= d.index[idx[2]], top["Since"])   # first qualifying bar of the planted phase
        self.assertTrue(top["Last activity"] <= d.index[idx[-1]])
        self.assertEqual(top["Grade"], 0)

    def test_deal_anchor_exact(self):
        deals = deals_for(self.d, [(-40, "MORGAN STANLEY ASIA (SINGAPORE) PTE.", "BUY", 1_000_000), (-35, "MORGAN STANLEY ASIA (SINGAPORE) PTE.", "BUY", 500_000)])
        a = FE.anchors_from_deals(deals)
        self.assertEqual(len(a), 1)
        r = a[0]
        self.assertEqual(r["Grade"], 3)
        self.assertEqual(r["Since"], self.d.index[-40])
        self.assertEqual(r["Last activity"], self.d.index[-35])
        px = deals["Price"].values
        qty = deals["Qty"].values
        self.assertAlmostEqual(r["VWAP"], float((px * qty).sum() / qty.sum()), places=6)
        self.assertAlmostEqual(r["Amount ₹Cr"], round(float((px * qty).sum() / 1e7), 1), places=1)

    def test_mf_month_band_and_shareholding_band(self):
        d = self.d
        m1, m2 = pd.Timestamp(d.index[-100]).to_period("M").to_timestamp(), pd.Timestamp(d.index[-60]).to_period("M").to_timestamp()
        h = pd.DataFrame([["XYZ Mutual Fund", m1, 1_000_000.0, 100.0, "TEST", "S", "i"], ["XYZ Mutual Fund", m2, 1_400_000.0, 140.0, "TEST", "S", "i"]],
                         columns=["Fund house", "Month", "Qty", "Value_Cr", "Symbol", "Scheme", "Instrument"])
        a, holders = FE.anchors_from_mf(h, "TEST", d)
        self.assertEqual(len(holders), 1)
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0]["Side"], "BUY")
        mm = d.loc[m2:(m2 + pd.offsets.MonthEnd(0))]
        self.assertTrue(float(mm["Low"].min()) <= a[0]["Price low"] <= a[0]["Price high"] <= float(mm["High"].max()))
        self.assertEqual(a[0]["Grade"], 2)
        sh = pd.DataFrame({"Category": ["FIIs"] * 3, "Quarter": pd.to_datetime([d.index[-200], d.index[-137], d.index[-74]]), "Pct": [10.0, 11.0, 10.2]})
        sh["Category"] = sh["Category"].map(IE._norm_cat)
        s = FE.anchors_from_shareholding(sh, d, 100_000)
        self.assertEqual([x["Side"] for x in s], ["BUY", "SELL"])
        self.assertAlmostEqual(s[0]["Amount ₹Cr"], 1000.0, places=0)

    def test_support_resistance_and_trapped_buyers(self):
        ltp, atr = self.ltp, float(self.d.ATR.iloc[-1])
        mk = lambda side, lo, hi, g=3: FE._anchor("P", "FII/FPI", side, g, lo, (lo + hi) / 2, hi, "2026-01-01", "2026-01-05", 10.0)
        a = pd.DataFrame([mk("BUY", ltp * 0.95, ltp * 0.97), mk("BUY", ltp * 1.05, ltp * 1.07), mk("SELL", ltp * 1.10, ltp * 1.12)])
        a["Vs LTP"], a["P&L % at LTP"], a["Distance % (VWAP vs LTP)"] = "", 0.0, 0.0
        sr = FE.support_resistance(a, ltp, atr)
        self.assertEqual(len(sr["support"]), 1)
        self.assertEqual(len(sr["resistance"]), 2)
        self.assertTrue(any("trapped" in str(x["Note"]) for x in sr["resistance"]))


class TestViews(unittest.TestCase):
    def test_flow_map_all_horizons(self):
        d, sc = prep()
        deals = deals_for(d, [(-40, "SBI MUTUAL FUND - SBI CONTRA FUND", "BUY", 900_000), (-12, "Some Seller Capital", "SELL", 400_000)])
        fm = FE.flow_map(d, sc, symbol="TEST", deals=deals)
        self.assertEqual(set(fm["views"]), set(FE.HORIZONS))
        for lab, v in fm["views"].items():
            self.assertLess(v["down25"], v["down50"] + 1e-9)
            self.assertGreater(v["up25"], v["up50"] - 1e-9)
            self.assertTrue(all(0 <= r["Touch prob %"] <= 100 for r in v["up"] + v["down"]))
            probs = [r["Touch prob %"] for r in v["up"]]
            self.assertEqual(probs, sorted(probs, reverse=True))
            self.assertIn(v["bias"], ("UP / BUY", "DOWN / SELL", "BALANCED"))
        self.assertGreaterEqual(fm["n_named"], 2)

    def test_flow_light_and_nav_zones(self):
        d, sc = prep()
        fl = FE.flow_light(d, sc)
        self.assertTrue(fl["ok"])
        self.assertEqual(set(fl["hz"]), set(FE.HORIZONS))
        nz = FE.nav_zones(d["Close"])
        z = nz["3 Months"]
        self.assertTrue(z["low"] <= z["poc"] <= z["high"])
        self.assertIn(z["state"], ("above", "inside", "below"))
        nav = E.ind(E.nav_to_ohlc(d["Close"]))
        self.assertTrue(FE.flow_light(nav, E.family_scores(nav, E.pattern_flags(nav)))["ok"])

    def test_intraday_sessions(self):
        rng = np.random.default_rng(1)
        idx = pd.DatetimeIndex([pd.Timestamp(f"2026-11-{day:02d} 09:15") + pd.Timedelta(minutes=15 * i) for day in (16, 17, 18, 19, 20) for i in range(25)], tz="Asia/Kolkata")
        c = 100 + np.cumsum(rng.normal(0, 0.3, len(idx)))
        df = pd.DataFrame({"Open": c - 0.1, "High": c + 0.3, "Low": c - 0.3, "Close": c, "Volume": rng.integers(1e4, 5e4, len(idx)).astype(float)}, index=idx)
        s = FE.intraday_sessions(df)
        self.assertEqual(len(s), 5)
        self.assertTrue(all(x["profile"]["val"] <= x["poc"] <= x["profile"]["vah"] for x in s))
        self.assertEqual(FE.intraday_sessions(None), [])




class TestFastCurve(unittest.TestCase):
    def test_identical_to_engine_touch_curve(self):
        d, sc = prep(seed=11)
        for lab in FE.HORIZONS:
            t = FE.HZ[lab]
            a, b = E.touch_curve(d, sc[t["family"]], t["n"]), FE.touch_curve_fast(d, sc[t["family"]], t["n"])
            self.assertEqual(a["n"], b["n"])
            np.testing.assert_allclose(a["up"], b["up"], atol=1e-9)
            np.testing.assert_allclose(a["down"], b["down"], atol=1e-9)

    def test_cond_curve_monotone_and_bounded(self):
        d, sc = prep(seed=12)
        bf = FE.buy_fraction(d)
        sup, res, _, _ = FE.zone_conditions(d, bf)
        for m in (sup, res):
            c = FE.cond_touch_curve(d, 10, m)
            for side in ("up", "down"):
                self.assertTrue((np.diff(c[side]) <= 1e-9).all())
                self.assertTrue(((c[side] >= 0) & (c[side] <= 100)).all())


if __name__ == "__main__":
    unittest.main()
