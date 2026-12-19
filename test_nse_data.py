"""Parsers are tested on small fixtures that mimic the public NSE file layouts (column names tolerant, extra spaces, title lines)."""
import os, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pandas as pd
import nse_data as N

DELIV = """SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER
TCS, EQ, 15-Dec-2026, 4000.00, 4010, 4050, 3990, 4040, 4045.5, 4030, 1200000, 48360.0, 80000, 700000, 58.33
INFY, EQ, 15-Dec-2026, 1500.00, 1500, 1520, 1490, 1510, 1512, 1505, 3000000, 45150.0, 90000, 900000, 30.00
JUNK, N1, 15-Dec-2026, 10, 10, 10, 10, 10, 10, 10, 100, 1.0, 5, -, -
"""
PART = """Participant wise Open Interest (no. of contracts) in Futures & Options as on 15-Dec-2026
Client Type,Future Index Long,Future Index Short,Future Stock Long,Future Stock Short,Option Index Call Long,Option Index Put Long,Option Index Call Short,Option Index Put Short
Client,100000,150000,1,1,5,5,5,5
DII,20000,60000,1,1,5,5,5,5
FII,120000,80000,1,1,5,5,5,5
Pro,60000,50000,1,1,5,5,5,5
TOTAL,300000,340000,4,4,20,20,20,20
"""
FO = """TradDt,TckrSymb,FinInstrmTp,XpryDt,StrkPric,OptnTp,ClsPric,PrvsClsgPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol
2026-12-15,TCS,STF,2026-12-31,,,4050,4000,1100,100,500
2026-12-15,TCS,STF,2027-01-28,,,4060,4010,100,10,50
2026-12-15,INFY,STF,2026-12-31,,,1490,1510,2000,300,900
2026-12-15,SBIN,STF,2026-12-31,,,800,790,1500,-200,700
2026-12-15,WIPRO,STF,2026-12-31,,,300,310,900,-100,400
2026-12-15,NIFTY,IDO,2026-12-17,25000,CE,100,90,1000,10,1
2026-12-15,NIFTY,IDO,2026-12-17,25100,CE,60,55,3000,10,1
2026-12-15,NIFTY,IDO,2026-12-17,24900,PE,70,65,2000,10,1
2026-12-15,NIFTY,IDO,2026-12-17,24800,PE,40,45,4000,10,1
2026-12-15,NIFTY,IDO,2027-01-28,25000,CE,300,290,500,10,1
"""


class TestParsers(unittest.TestCase):
    def test_delivery(self):
        d = N.parse_delivery(DELIV)
        self.assertEqual(set(d.symbol), {"TCS", "INFY"})
        self.assertAlmostEqual(float(d[d.symbol == "TCS"].deliv_pct.iloc[0]), 58.33)
        self.assertAlmostEqual(float(d[d.symbol == "TCS"].turnover_cr.iloc[0]), 483.6)

    def test_participant(self):
        p = N.parse_participant_oi(PART)
        fii = p[p.client == "FII"].iloc[0]
        self.assertEqual(fii.fut_idx_net, 40000)
        self.assertAlmostEqual(fii.long_ratio, 60.0)
        self.assertEqual(set(p.client), {"CLIENT", "DII", "FII", "PRO"})

    def test_buildup_and_pcr(self):
        fo = N.parse_fo_bhav(FO)
        b = N.oi_buildup(fo).set_index("symbol")
        self.assertEqual(b.loc["TCS", "buildup"], "Long build-up")        # price up, OI up (near month only)
        self.assertEqual(b.loc["INFY", "buildup"], "Short build-up")
        self.assertEqual(b.loc["SBIN", "buildup"], "Short covering")
        self.assertEqual(b.loc["WIPRO", "buildup"], "Long unwinding")
        pm = N.pcr_maxpain(fo, "NIFTY")
        self.assertAlmostEqual(pm["pcr"], 6000 / 4000)
        self.assertEqual(pm["expiry"], "2026-12-17")
        self.assertIn(pm["max_pain"], (24900.0, 25000.0, 25100.0, 24800.0))

    def test_ban_lots(self):
        self.assertEqual(N.parse_fo_ban("Securities in Ban For Trade Date 15-DEC-2026:\n1,RBLBANK\n2,IDEA\n"), ["IDEA", "RBLBANK"])
        lots = N.parse_fo_lots("UNDERLYING ,SYMBOL ,DEC-26 ,JAN-27\nTata Consultancy,TCS ,175,175\nSymbol,SYMBOL,x\n")
        self.assertEqual(lots, {"TCS": 175})

    def test_store_round_trip_and_tables(self):
        old = N.DATA_DIR
        N.DATA_DIR = tempfile.mkdtemp()
        try:
            h = pd.DataFrame({"symbol": ["TCS"] * 3, "date": ["2026-12-11", "2026-12-14", "2026-12-15"], "close": [100, 101, 103],
                              "turnover_cr": [50, 50, 60], "deliv_pct": [40, 40, 60]})
            N.save_df("delivery_history.csv", h)
            t = N.delivery_table().iloc[0]
            self.assertAlmostEqual(t.avg_deliv, 46.666, places=2)
            self.assertTrue(t.read.startswith("Accumulation"))
            self.assertEqual(N.fno_lots(), {})
            self.assertEqual(N.fo_ban_set(), set())
        finally:
            N.DATA_DIR = old


if __name__ == "__main__":
    unittest.main()


class TestEventsRegime(unittest.TestCase):
    def test_events_flags(self):
        import events as EV
        ev = pd.DataFrame({"symbol": ["TCS", "INFY"], "date": pd.to_datetime(["2026-12-18", "2027-03-01"]), "kind": ["Results", "Results"], "note": ["", ""]})
        f = EV.flags("TCS", 5, today=pd.Timestamp("2026-12-16").date(), events=ev, ban=set(), surv={})
        self.assertEqual(f[0]["level"], "block")
        self.assertEqual(EV.flags("INFY", 5, today=pd.Timestamp("2026-12-16").date(), events=ev, ban=set(), surv={}), [])
        f2 = EV.flags("XYZ", 5, events=ev, ban={"XYZ"}, surv={"XYZ": "ASM-1"})
        self.assertEqual({x["level"] for x in f2}, {"block"})
        df = EV.parse_calendar_json([{"symbol": "TCS", "date": "18-Dec-2026", "purpose": "Financial Results/Dividend"}, {"bm_symbol": "ITC", "bm_date": "20-Dec-2026", "bm_desc": "Fund raising"}])
        self.assertEqual(list(df.kind), ["Results", "Board meeting"])

    def test_regime_composite(self):
        import regime_plus as R
        import numpy as np
        vix = R.vix_state(pd.Series(np.r_[np.full(300, 14.0), [14, 14, 15, 16, 30, 32]]))
        self.assertEqual(vix["state"], "stress")
        up = R.composite(1, {"ok": True, "state": "calm", "level": 12, "pct": 20}, {"ok": True, "above50": 75, "adv": 100, "dec": 40}, {"ok": True, "long_ratio": 60, "state": "bullish"})
        dn = R.composite(-1, vix, {"ok": True, "above50": 20, "adv": 30, "dec": 110}, {"ok": True, "long_ratio": 30, "state": "bearish"})
        self.assertEqual(up["label"], "Risk-on"); self.assertEqual(dn["label"], "Risk-off")
        self.assertGreater(up["size_mult"], dn["size_mult"]); self.assertTrue(up["buy_ok"]); self.assertFalse(dn["buy_ok"]); self.assertTrue(dn["sell_ok"])
