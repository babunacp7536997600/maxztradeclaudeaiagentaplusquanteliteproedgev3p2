"""
ML meta-labeling.  The rule engine proposes a trade; a small gradient-boosted model estimates "will THIS setup reach its target before its stop?"
and is used only as a FILTER.  Trained with purged, embargoed walk-forward folds; reported on out-of-sample trades only; probabilities are
isotonic-calibrated.  `ok` is True only if the filter beats the unfiltered rule set out-of-sample - on pure noise it must (and does) say NO.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

import calibration as CAL
import edge_features as F
import engine as E
import stats_tools as ST

FEATS = ["is_buy", "score_abs", "npass", "g0", "g1", "g2", "g3", "g4", "g5", "g6", "g7", "rsi_dir", "ret5_dir", "ret20_dir", "ret63_dir", "ext_dir", "cmf_dir",
         "obv_dir", "atrp", "vol_spike", "bb_width", "dd52", "rs63_dir", "wk_align", "regime_dir"]


def feature_frame(d, fl, sc, gates, b, regime, fam: str, side: str) -> pd.DataFrame:
    sd = 1.0 if side == "BUY" else -1.0
    wk = F.weekly_alignment(d)
    g = gates[fam][side]
    X = pd.DataFrame(index=d.index)
    X["is_buy"] = 1.0 if side == "BUY" else 0.0
    X["score_abs"] = sc[fam].abs()
    gv = g.astype(float)
    X["npass"] = gv.sum(axis=1)
    for i, c in enumerate(list(gv.columns)[:8]):
        X[f"g{i}"] = gv[c]
    X["rsi_dir"] = d["RSI"] if side == "BUY" else 100 - d["RSI"]
    for k in ("RET5", "RET20", "RET63"):
        X[f"{k.lower()}_dir"] = sd * d[k]
    X["ext_dir"], X["cmf_dir"], X["obv_dir"] = sd * d["EXT"], sd * d["CMF20"], sd * d["OBV_SLOPE"]
    X["atrp"], X["vol_spike"], X["bb_width"], X["dd52"] = d["ATRP"], d["VOL_SPIKE"], d["BB_WIDTH"], d["DD52"]
    X["rs63_dir"] = sd * (d["RET63"] - b["RET63"]) if (b is not None and "RET63" in b) else 0.0
    X["wk_align"] = (wk["wk_up"] if side == "BUY" else wk["wk_dn"]).astype(float)
    X["regime_dir"] = sd * (regime.reindex(d.index, method="ffill").fillna(0.0) if regime is not None else 0.0)
    return X[FEATS].astype(float)


def build_dataset(prices: dict, bench_df, tf_label: str, profile: str = E.DEFAULT_PROFILE, thr: float = 30.0, cost_pct: float = E.COST_PCT, progress=None):
    tf = next(t for t in E.TIMEFRAMES if t["label"] == tf_label)
    n, fam = tf["n"], tf["family"]
    tm, sm = E.profile_mults(profile)
    regime, bench = E.market_regime(bench_df)
    rows, current = [], []
    items = list(prices.items())
    for k, (sym, df) in enumerate(items):
        if progress and k % 10 == 0:
            progress(k / max(len(items), 1), f"Preparing {sym}")
        if len(df) < 300:
            continue
        try:
            d = E.ind(df); fl = E.pattern_flags(d)
            b = None if bench is None else bench.reindex(d.index, method="ffill")
            sc = E.family_scores(d, fl, regime, b)
            gates = {fam: E.gate_frame(d, fl, sc[fam], regime, b, fam)}
        except Exception:
            continue
        s = sc[fam].values.astype(float)
        for side in ("BUY", "SELL"):
            sig = (s >= thr) if side == "BUY" else (s <= -thr)
            if not sig.any():
                continue
            Xf = feature_frame(d, fl, sc, gates, b, regime, fam, side)
            pos = np.where(sig)[0]
            sim = E.simulate_signals(d, pos, side, n, tm, sm, cost_pct)
            if sim is not None:
                p = sim["pos"]
                keep = np.zeros(len(p), bool)
                keep[E.declutter_mask(p, n)] = True
                part = Xf.iloc[p].copy()
                part["y"] = (sim["out"] == 1).astype(int); part["R"] = sim["R"]; part["keep"] = keep
                part["date"] = d.index[p]; part["symbol"] = sym; part["side"] = side
                rows.append(part)
            if sig[-1]:
                cur = Xf.iloc[[-1]].copy(); cur["symbol"] = sym; cur["side"] = side
                current.append(cur)
    data = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    cur = pd.concat(current, ignore_index=True) if current else pd.DataFrame()
    return data, cur, n


def _model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120, min_samples_leaf=80, l2_regularization=2.0, random_state=0)


def walk_forward(data: pd.DataFrame, n_bars: int, n_folds: int = 4, keep_q: float = 0.60, min_train: int = 800) -> dict:
    """Purged expanding-window walk-forward.  Returns OOS predictions + the report the UI shows."""
    from sklearn.metrics import roc_auc_score
    if data.empty or data["y"].nunique() < 2:
        return {"ok": False, "reason": "not enough signals"}
    dates = np.sort(data["date"].unique())
    chunks = np.array_split(dates, n_folds + 1)
    emb = pd.Timedelta(days=int(n_bars * 1.6) + 2)
    oos = []
    for k in range(1, n_folds + 1):
        test_start = chunks[k][0]
        te = data[data["date"].isin(chunks[k])]
        tr = data[data["date"] < (test_start - emb)]          # purge: training labels must have resolved before the test period starts
        if len(tr) < min_train or tr["y"].nunique() < 2 or te.empty:
            continue
        m = _model().fit(tr[FEATS], tr["y"])
        te = te.copy(); te["p"] = m.predict_proba(te[FEATS])[:, 1]; te["fold"] = k
        oos.append(te)
    if not oos:
        return {"ok": False, "reason": "not enough history for walk-forward folds"}
    o = pd.concat(oos, ignore_index=True)
    ok_rows = o[o["keep"]]                                      # non-overlapping trades only for the report
    auc = float(roc_auc_score(ok_rows["y"], ok_rows["p"])) if ok_rows["y"].nunique() > 1 else 0.5
    thr = float(ok_rows["p"].quantile(keep_q))
    cl = ST.week_clusters(ok_rows["date"])
    ok_rows = ok_rows.assign(cl=cl)

    def stat(df):
        if df.empty:
            return {"n": 0, "win": np.nan, "expR": np.nan, "exp_low": None}
        lo, _ = ST.cluster_bootstrap(df["R"].values, df["cl"].values, "mean")
        return {"n": int(len(df)), "win": float(df["y"].mean() * 100), "expR": float(df["R"].mean()), "exp_low": lo}

    base = stat(ok_rows)
    filt = stat(ok_rows[ok_rows["p"] >= thr])
    rows = [{"Filter": "All rule signals (no ML)", **base}]
    for q in (0.5, 0.6, 0.7, 0.8):
        t = float(ok_rows["p"].quantile(q))
        rows.append({"Filter": f"Top {int((1 - q) * 100)}% by ML score" + ("  ← used" if abs(q - keep_q) < 1e-9 else ""), **stat(ok_rows[ok_rows["p"] >= t])})
    lift = (filt["win"] - base["win"]) if filt["n"] else 0.0
    ok = bool(auc >= 0.53 and lift >= 2.0 and filt["n"] >= 150 and filt["expR"] > base["expR"] and (filt["exp_low"] is not None and filt["exp_low"] > -0.05))
    cal = CAL.isotonic_map(ok_rows["p"].values, ok_rows["y"].values)
    final = _model().fit(data[FEATS], data["y"])
    return {"ok": True, "meta_ok": ok, "auc": auc, "lift_win": float(lift), "threshold": thr, "report": pd.DataFrame(rows), "model": final, "calib": cal,
            "n_oos": int(len(ok_rows)), "n_train_rows": int(len(data)), "base": base, "filtered": filt, "oos": o,
            "verdict": ("Filter adds value out-of-sample - shown as an extra check on the Action Board." if ok else
                        "No reliable out-of-sample improvement - the ML score is NOT used to upgrade or reject setups.")}


def score_current(res: dict, cur: pd.DataFrame) -> pd.DataFrame:
    if not res.get("ok") or cur is None or cur.empty:
        return pd.DataFrame(columns=["symbol", "side", "meta_p", "meta_pass"])
    p = res["model"].predict_proba(cur[FEATS])[:, 1]
    pc = res["calib"](p)
    return pd.DataFrame({"symbol": cur["symbol"].values, "side": cur["side"].values, "meta_p": np.round(pc * 100, 1), "meta_pass": p >= res["threshold"]})


def run(prices: dict, bench_df, tf_label: str, profile: str = E.DEFAULT_PROFILE, progress=None) -> dict:
    data, cur, n = build_dataset(prices, bench_df, tf_label, profile, progress=progress)
    res = walk_forward(data, n)
    res["scores"] = score_current(res, cur) if res.get("ok") else pd.DataFrame()
    res["tf"] = tf_label
    return res
