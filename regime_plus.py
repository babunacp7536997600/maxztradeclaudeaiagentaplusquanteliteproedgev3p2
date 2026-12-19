"""Market regime v2: Nifty trend + India VIX + breadth + FII index-futures positioning  ->  one score, a label and a position-size multiplier."""
from __future__ import annotations
import numpy as np
import pandas as pd


def vix_state(close: pd.Series | None) -> dict:
    """close = daily India VIX history (>=60 bars).  Percentile rank over the last year + 5-day spike."""
    if close is None or len(close) < 60:
        return {"ok": False, "state": "n/a", "level": None, "pct": None, "spike": None}
    c = close.dropna().astype(float)
    last = float(c.iloc[-1])
    win = c.tail(252)
    pct = float((win < last).mean() * 100)
    spike = float(last / c.iloc[-6] - 1) * 100 if len(c) > 6 else 0.0
    state = "stress" if (last >= 22 or pct >= 85 or spike >= 20) else ("calm" if (last <= 14 and pct <= 40) else "normal")
    return {"ok": True, "state": state, "level": round(last, 2), "pct": round(pct, 0), "spike": round(spike, 1)}


def breadth(results: list[dict]) -> dict:
    """From the scan: share of stocks above their 50/200-day averages, advance/decline, near 52-week highs."""
    rows = [r for r in results if r.get("x")]
    if not rows:
        return {"ok": False}
    a50 = np.mean([r["x"].get("above50", False) for r in rows]) * 100
    a200 = np.mean([r["x"].get("above200", False) for r in rows]) * 100
    ch = np.array([r.get("chg", 0.0) or 0.0 for r in rows])
    adv, dec = int((ch > 0).sum()), int((ch < 0).sum())
    nh = np.mean([r["x"].get("near_high", False) for r in rows]) * 100
    return {"ok": True, "n": len(rows), "above50": round(float(a50), 1), "above200": round(float(a200), 1), "adv": adv, "dec": dec,
            "adr": round(adv / max(dec, 1), 2), "near_high": round(float(nh), 1)}


def fii_state(part: pd.DataFrame | None) -> dict:
    """FII index-futures long ratio and 5-session change in net position."""
    if part is None or part.empty:
        return {"ok": False}
    f = part[part["client"] == "FII"].sort_values("date")
    if f.empty:
        return {"ok": False}
    last = f.iloc[-1]
    chg5 = float(last["fut_idx_net"] - f.iloc[-6]["fut_idx_net"]) if len(f) > 5 else None
    lr = float(last["long_ratio"])
    return {"ok": True, "long_ratio": round(lr, 1), "net": int(last["fut_idx_net"]), "chg5": chg5,
            "state": "bullish" if lr >= 55 else ("bearish" if lr <= 40 else "neutral"), "date": str(last.get("date", ""))}


LABELS = [(40, "Risk-on", 1.0), (12, "Constructive", 0.85), (-12, "Neutral", 0.6), (-40, "Cautious", 0.4), (-101, "Risk-off", 0.25)]


def composite(nifty_state: int, vix: dict, br: dict, fii: dict) -> dict:
    """nifty_state: +1 up-trend, 0 mixed, -1 down-trend (engine.market_regime).  Components are shown so the verdict is auditable."""
    parts, reasons = [], []
    parts.append(("Nifty trend", 30 * nifty_state))
    reasons.append(f"Nifty trend {'up' if nifty_state > 0 else 'down' if nifty_state < 0 else 'mixed'}")
    if br.get("ok"):
        v = float(np.clip((br["above50"] - 50) / 50 * 30, -30, 30)); parts.append(("Breadth (>50DMA)", v))
        reasons.append(f"{br['above50']:.0f}% of stocks above 50-DMA, A/D {br['adv']}:{br['dec']}")
    if vix.get("ok"):
        v = {"calm": 12, "normal": 0, "stress": -28}[vix["state"]]; parts.append(("India VIX", v))
        reasons.append(f"VIX {vix['level']} ({vix['state']}, {vix['pct']:.0f}th pct of 1y)")
    if fii.get("ok"):
        v = {"bullish": 15, "neutral": 0, "bearish": -15}[fii["state"]]; parts.append(("FII index futures", v))
        reasons.append(f"FII index-futures long ratio {fii['long_ratio']}%")
    score = float(sum(v for _, v in parts))
    label, mult = next((l, m) for thr, l, m in LABELS if score >= thr)
    return {"score": round(score, 1), "label": label, "size_mult": mult, "parts": parts, "reasons": reasons,
            "buy_ok": score > -40, "sell_ok": score < 40, "stress": vix.get("state") == "stress"}
