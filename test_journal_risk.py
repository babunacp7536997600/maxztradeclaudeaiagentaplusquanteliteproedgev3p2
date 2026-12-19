import os, sys, tempfile, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
import numpy as np, pandas as pd
import engine as E, exits as X, journal as J, risk as K, ranking as RK, alerts as AL, edge_features as F, calibration as CAL, stats_tools as ST, costs, execution
from synth import make_prices


class TestEngineFixes(unittest.TestCase):
    def test_gap_through_stop_is_not_minus_one_r(self):
        idx = pd.bdate_range("2024-01-01", periods=40)
        o = np.full(40, 100.0)
        d = pd.DataFrame({"Open": o, "High": o + 1, "Low": o - 1, "Close": o, "Volume": 1e6}, index=idx); d["ATR"] = 2.0
        d.loc[idx[12], ["Open", "High", "Low", "Close"]] = [85, 86, 84, 85]
        r = E.simulate_signals(d, [10], "BUY", 5, 1.1, 0.55, cost_pct=0.0)
        self.assertLess(float(r["R"][0]), -5.0)                       # fills at the gapped open, not at the stop
        legacy = E.simulate_signals(d, [10], "BUY", 5, 1.1, 0.55, cost_pct=0.0, gap_aware=False)
        self.assertAlmostEqual(float(legacy["R"][0]), -1.0)

    def test_exit_simulator_matches_engine_for_fixed_plan(self):
        d = E.ind(make_prices(n=1200, seed=5, drift=0.0004))
        pos = np.where(np.arange(len(d)) % 17 == 0)[0][20:-10]
        a = E.simulate_signals(d, pos, "BUY", 5, 1.1, 0.55, cost_pct=0.0)
        b = X.simulate(d, pos, "BUY", 5, 1.1, 0.55, "fixed", cost_pct=0.0, declutter=False)
        self.assertLess(float(np.abs(a["R"] - b["R"].values).max()), 1e-9)

    def test_all_exit_models_run_and_pullback_can_miss(self):
        d = E.ind(make_prices(n=1000, seed=6, drift=0.0003))
        pos = np.where(np.arange(len(d)) % 11 == 0)[0][25:-10]
        for m in X.MODELS:
            self.assertGreater(len(X.simulate(d, pos, "BUY", 5, 1.1, 0.55, m, cost_pct=0.1)), 5)
        self.assertLess(X.summarize(X.simulate(d, pos, "BUY", 5, 1.1, 0.55, "fixed", "pullback"))["fill"], 100.0)

    def test_isotonic_is_monotone_and_costs(self):
        rng = np.random.default_rng(2); s = rng.uniform(30, 100, 4000); h = (rng.uniform(0, 1, 4000) < 0.45 + s / 300).astype(float)
        b = CAL.new_bins(); CAL.add_bins(b, "BUY", s, h); m = CAL.fit(b["BUY"])
        self.assertTrue(np.all(np.diff(m["p"]) >= -1e-9))
        self.assertGreater(costs.charges_pct("delivery"), 0.2)          # STT alone is 0.2 % round trip
        self.assertLess(costs.charges_pct("intraday"), costs.charges_pct("delivery"))
        self.assertGreater(costs.slippage_bps(5e6, 1e8), costs.slippage_bps(1e5, 1e8))
        lo, hi = ST.cluster_bootstrap(rng.normal(0.1, 1, 400), np.repeat(np.arange(40), 10), "mean"); self.assertLess(lo, 0.1 + 0.3); self.assertLess(lo, hi)

    def test_execution_flags(self):
        self.assertTrue(execution.executable("ZZZNOFNO", "BUY", "Swing")["ok"])
        self.assertFalse(execution.executable("ZZZNOFNO", "SELL", "Swing")["ok"])
        self.assertTrue(execution.executable("ZZZNOFNO", "SELL", "Intraday")["ok"])
        self.assertEqual(execution.executable("RELIANCE", "SELL", "F&O")["mode"], "futures")


class TestFastValidation(unittest.TestCase):
    def test_fast_equals_reference(self):
        d = E.ind(make_prices(n=900, seed=11, drift=0.0004)); fl = E.pattern_flags(d)
        bench = make_prices(n=900, seed=12); reg, b = E.market_regime(bench); bb = b.reindex(d.index, method="ffill")
        sc = E.family_scores(d, fl, reg, bb); gates = {f: E.gate_frame(d, fl, sc[f], reg, bb, f) for f in E.FAMILIES}
        cutoff = d.index[int(len(d) * 0.6)]
        ref, _ = E.validate_symbol(d, sc, gates, cutoff, 0.25, tiers=("A+", "A", "B", "ALL"))
        fast = E.validate_symbol_fast(d, sc, gates, cutoff, 0.25, tiers=("A+", "A", "B", "ALL"))
        keys = E.VAL_KEYS
        a = ref.sort_values(keys).reset_index(drop=True); c = fast.sort_values(keys).reset_index(drop=True)
        self.assertEqual(len(a), len(c))
        for col in ("n", "wins", "stops", "exps", "hits"):
            self.assertTrue((a[col].values == c[col].values).all(), col)
        for col in ("sumR", "posR", "negR", "sumRet"):
            self.assertLess(float(np.abs(a[col].values - c[col].values).max()), 1e-6, col)


class TestRiskRanking(unittest.TestCase):
    def test_position_size_and_caps(self):
        cfg = K.RiskCfg(capital=1_000_000, risk_pct=1.0, max_pos_pct=10)
        self.assertEqual(K.position_size(100, 95, K.RiskCfg(max_pos_pct=50))["qty"], 2000)       # 10,000 risk / 5 per share
        z = K.position_size(100, 95, cfg)                               # same trade but a 10% position cap -> 1000 shares
        self.assertEqual(z["qty"], 1000); self.assertIn("max position", z["capped_by"])
        z2 = K.position_size(100, 98, cfg, regime_mult=0.5, adv_value=1e6)
        self.assertLessEqual(z2["value"], 1e6 * 0.02 + 100)
        self.assertEqual(K.position_size(100, 100, cfg)["qty"], 0)
        self.assertGreater(K.kelly_fraction(0.6, 1.5), 0); self.assertEqual(K.kelly_fraction(0.3, 1.0), 0.0)
        self.assertEqual(K.drawdown_state(pd.Series([100, 120, 108]), cfg)["action"], "Risk halved")
        self.assertEqual(K.drawdown_state(pd.Series([100, 120, 95]), cfg)["action"], "PAUSE new trades")

    def test_portfolio_limits(self):
        picks = pd.DataFrame({"stock": list("ABCDE"), "sector": ["X", "X", "X", "Y", "Z"], "side": "BUY", "entry": 100.0, "stop": 95.0, "target": 110.0})
        rng = np.random.default_rng(0); base = rng.normal(0, 1, 200)
        rets = {"A": base, "B": base + 0.01 * rng.normal(size=200), "C": rng.normal(size=200), "D": rng.normal(size=200), "E": rng.normal(size=200)}
        orders, s = K.build_portfolio(picks, K.RiskCfg(sector_cap=2, max_positions=4, max_heat_pct=3.0), rets)
        names = list(orders["stock"])
        self.assertIn("A", names); self.assertNotIn("B", names)           # B is a clone of A
        self.assertLessEqual(s["heat_pct"], 3.0 + 1e-9)
        self.assertTrue(any("correlated" in x["reason"] for x in s["skipped"]))

    def test_rank_and_quintiles(self):
        res = {f"S{i}": {"sector": "A" if i % 2 else "B", "x": {"mom_12_1": i, "rs63": i, "rs126": i, "vol_adj_mom": i, "trend_r2": i / 40}} for i in range(40)}
        df = RK.rank_universe(res)
        self.assertEqual(df.iloc[0]["symbol"], "S39")
        idx = pd.bdate_range("2020-01-01", periods=900)
        rng = np.random.default_rng(1)
        drift = np.linspace(-0.001, 0.001, 60)       # persistent momentum: higher drift stocks keep winning
        closes = pd.DataFrame({f"s{i}": 100 * np.exp(np.cumsum(rng.normal(drift[i], 0.01, 900))) for i in range(60)}, index=idx)
        q = RK.quintile_backtest(closes)
        self.assertTrue(q["ok"]); self.assertGreater(q["spread"], 0)


class TestJournal(unittest.TestCase):
    def test_log_grade_scoreboard_decay(self):
        tmp = os.path.join(tempfile.mkdtemp(), "j.csv")
        idx = pd.bdate_range("2026-01-01", periods=30)
        px = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1}, index=idx)
        px.loc[idx[8]:, ["High"]] = 108.0            # AAA: target hit after entry
        px.loc[idx[8]:, ["Open", "Low", "Close"]] = [103.0, 102.0, 106.0]
        board = pd.DataFrame([
            {"stock": "AAA", "strategy": "Swing", "tf": "1 Month", "side": "BUY", "tier": "A", "grade": "TAKE", "conviction": 80, "prob_cal": 66, "entry": 100.0, "stop": 96.0, "target": 105.0, "n_bars": 8},
            {"stock": "BBB", "strategy": "Swing", "tf": "1 Month", "side": "BUY", "tier": "B", "grade": "SKIP", "conviction": 40, "prob_cal": 55, "entry": 100.0, "stop": 96.0, "target": 105.0, "n_bars": 8}])
        self.assertEqual(J.log_board(board, pd.Timestamp("2026-01-09").date(), path=tmp), 1)
        self.assertEqual(J.log_board(board, pd.Timestamp("2026-01-09").date(), path=tmp), 0)      # no duplicates
        # signal on 2026-01-09 (bar 8), entry = next open (bar 9) 103 -> gaps through the 105 target? bar 9 high 108 >= 107 target(103+5): target
        r = J.grade_open(lambda s: px, path=tmp)
        df = J.load(tmp)
        self.assertEqual(r["closed"], 1); self.assertIn(df.iloc[0]["status"], ("TARGET", "GAP-TARGET"))
        self.assertGreater(float(df.iloc[0]["R"]), 0)
        sb = J.scoreboard(df); self.assertEqual(int(sb.iloc[0]["trades"]), 1)
        fake = pd.DataFrame({"strategy": "S", "side": "BUY", "status": "STOP", "R": [-1.0] * 20, "exit_date": pd.bdate_range("2026-02-01", periods=20).astype(str), "prob_cal": 60, "bars": 3})
        self.assertIn(("S", "BUY"), J.demoted_set(fake))
        self.assertTrue(len(J.paper_equity(fake)) == 20 and J.paper_equity(fake).iloc[-1] < 1_000_000)

    def test_alerts_digest_and_config(self):
        b = pd.DataFrame([{"stock": "TCS", "strategy": "Swing", "side": "BUY", "tier": "A", "prob_cal": 65, "entry": 4000.0, "stop": 3900.0, "target": 4200.0, "grade": "TAKE", "conviction": 70, "why": "weekly up", "mode_text": "Delivery"}])
        t = AL.format_digest(b, {"label": "Risk-on", "score": 50, "size_mult": 1.0})
        self.assertIn("TCS", t); self.assertIn("Risk-on", t)
        self.assertFalse(AL.configured({})["telegram"]); self.assertFalse(AL.send_telegram("x", {})[0])

    def test_features(self):
        d = E.ind(make_prices(n=900, seed=3)); x = F.extras(d, make_prices(n=900, seed=8)["Close"])
        for k in ("wk_up", "above50", "rsi2", "mom_12_1", "rs63", "circuit"):
            self.assertIn(k, x)
        a, b = F.weekly_alignment(d), F.weekly_alignment(d.iloc[:-30])
        self.assertTrue((a.iloc[:len(b) - 6] == b.iloc[:-6]).all().all())        # no look-ahead


if __name__ == "__main__":
    unittest.main()


class TestMeta(unittest.TestCase):
    def test_meta_label_says_no_on_noise_and_runs_end_to_end(self):
        import meta as M
        prices = {f"S{i}": make_prices(n=1100, seed=40 + i, drift=0.0002) for i in range(24)}
        bench = make_prices(n=1100, seed=999, drift=0.0003)
        res = M.run(prices, bench, "5 Trading Days")
        self.assertTrue(res["ok"])
        self.assertGreater(res["n_oos"], 150)
        self.assertLess(res["auc"], 0.58)                 # no real edge exists in random walks -> AUC must stay near 0.5
        self.assertFalse(res["meta_ok"])                  # ...and the filter must NOT be switched on
        self.assertEqual(len(res["report"]), 5)
        self.assertTrue({"symbol", "side", "meta_p", "meta_pass"} <= set(res["scores"].columns))

    def test_meta_label_detects_a_planted_edge(self):
        import meta as M
        rng = np.random.default_rng(3); n = 6000
        X = pd.DataFrame(rng.normal(size=(n, len(M.FEATS))), columns=M.FEATS)
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(-0.2 + 1.2 * X["rsi_dir"] + 0.8 * X["wk_align"])))).astype(int)
        data = X.assign(y=y, R=np.where(y == 1, 1.0, -1.0), keep=True, date=pd.bdate_range("2020-01-01", periods=n // 4).repeat(4)[:n], symbol="S", side="BUY")
        r = M.walk_forward(data, 5)
        self.assertTrue(r["meta_ok"]); self.assertGreater(r["auc"], 0.7)
