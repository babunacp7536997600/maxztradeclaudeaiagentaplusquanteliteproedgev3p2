"""Risk engine: position sizing from the stop distance, fractional Kelly from MEASURED edge, regime scaling, liquidity cap,
portfolio heat, sector and correlation limits, and a drawdown circuit-breaker."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np
import pandas as pd


@dataclass
class RiskCfg:
    capital: float = 1_000_000.0
    risk_pct: float = 1.0            # % of capital risked per trade (distance entry->stop)
    max_pos_pct: float = 20.0        # max value of one position, % of capital
    max_positions: int = 8
    max_heat_pct: float = 6.0        # total open risk, % of capital
    sector_cap: int = 2              # max positions per sector
    adv_cap_pct: float = 2.0         # max order size as % of the stock's average daily traded value
    corr_cap: float = 0.80           # skip a pick whose 6-month return correlation with a chosen one exceeds this
    use_kelly: bool = False
    kelly_frac: float = 0.25
    dd_reduce_pct: float = 8.0       # drawdown that halves risk
    dd_pause_pct: float = 15.0       # drawdown that pauses new trades


def kelly_fraction(win_p: float, payoff_b: float) -> float:
    """Full-Kelly fraction of capital to risk per 1R loss. win_p in 0..1, payoff_b = avg win R / avg loss R."""
    if payoff_b <= 0 or not (0 < win_p < 1):
        return 0.0
    return max(0.0, win_p - (1 - win_p) / payoff_b)


def position_size(entry: float, stop: float, cfg: RiskCfg, regime_mult: float = 1.0, dd_mult: float = 1.0, adv_value: float | None = None,
                  lot: int | None = None, win_p: float | None = None, payoff_b: float | None = None) -> dict:
    risk_per_share = abs(entry - stop)
    if entry <= 0 or risk_per_share <= 0:
        return {"qty": 0, "capped_by": "invalid stop", "risk_rs": 0.0, "value": 0.0, "risk_pct_used": 0.0}
    rp = cfg.risk_pct
    if cfg.use_kelly and win_p is not None and payoff_b:
        rp = min(rp, kelly_fraction(win_p, payoff_b) * cfg.kelly_frac * 100)
    rp *= regime_mult * dd_mult
    budget = cfg.capital * rp / 100.0
    qty = budget / risk_per_share
    cap = "risk budget"
    lim = cfg.capital * cfg.max_pos_pct / 100.0 / entry
    if lim < qty:
        qty, cap = lim, f"max position {cfg.max_pos_pct:.0f}%"
    if adv_value:
        liq = adv_value * cfg.adv_cap_pct / 100.0 / entry
        if liq < qty:
            qty, cap = liq, f"liquidity ({cfg.adv_cap_pct:.0f}% of ADV)"
    if lot:
        qty = math.floor(qty / lot) * lot
    else:
        qty = math.floor(qty)
    qty = int(max(qty, 0))
    return {"qty": qty, "capped_by": cap if qty else "too small for 1 unit/lot", "risk_rs": round(qty * risk_per_share, 2), "value": round(qty * entry, 2),
            "risk_pct_used": round(rp, 3)}


def drawdown_state(equity: pd.Series | None, cfg: RiskCfg) -> dict:
    if equity is None or len(equity) < 2:
        return {"dd_pct": 0.0, "mult": 1.0, "action": "normal"}
    e = equity.astype(float)
    dd = float((e.iloc[-1] / e.cummax().iloc[-1] - 1) * 100)
    if -dd >= cfg.dd_pause_pct:
        return {"dd_pct": dd, "mult": 0.0, "action": "PAUSE new trades"}
    if -dd >= cfg.dd_reduce_pct:
        return {"dd_pct": dd, "mult": 0.5, "action": "Risk halved"}
    return {"dd_pct": dd, "mult": 1.0, "action": "normal"}


def build_portfolio(picks: pd.DataFrame, cfg: RiskCfg, rets: dict | None = None, regime_mult: float = 1.0, dd_mult: float = 1.0,
                    lots: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """picks must be sorted best-first and have: stock, sector, side, entry, stop, target, adv_value (optional), edge_win, edge_payoff (optional)."""
    chosen, skipped, heat = [], [], 0.0
    sector_n: dict = {}
    for _, p in picks.iterrows():
        sym = p["stock"]
        why = None
        if len(chosen) >= cfg.max_positions:
            why = "max positions reached"
        elif dd_mult <= 0:
            why = "drawdown breaker: paused"
        elif sector_n.get(p.get("sector"), 0) >= cfg.sector_cap:
            why = f"sector cap ({p.get('sector')})"
        else:
            if rets:
                for c in chosen:
                    a, b = rets.get(sym), rets.get(c["stock"])
                    if a is not None and b is not None:
                        k = min(len(a), len(b))
                        if k > 40 and abs(np.corrcoef(a[-k:], b[-k:])[0, 1]) > cfg.corr_cap:
                            why = f"correlated with {c['stock']}"
                            break
        if why is None:
            lot = (lots or {}).get(sym) if p.get("side") == "SELL" and p.get("mode") == "futures" else None
            z = position_size(float(p["entry"]), float(p["stop"]), cfg, regime_mult, dd_mult, p.get("adv_value"), lot, p.get("edge_win"), p.get("edge_payoff"))
            if z["qty"] <= 0:
                why = z["capped_by"]
            elif heat + z["risk_rs"] / cfg.capital * 100 > cfg.max_heat_pct + 1e-9:
                why = f"portfolio heat > {cfg.max_heat_pct:.0f}%"
            else:
                heat += z["risk_rs"] / cfg.capital * 100
                sector_n[p.get("sector")] = sector_n.get(p.get("sector"), 0) + 1
                sd = 1 if p["side"] == "BUY" else -1
                chosen.append({**p.to_dict(), **z, "reward_rs": round(z["qty"] * abs(float(p["target"]) - float(p["entry"])), 2), "lots": (z["qty"] // lot) if lot else None})
        if why:
            skipped.append({"stock": sym, "side": p.get("side"), "reason": why})
    orders = pd.DataFrame(chosen)
    summ = {"n": len(chosen), "heat_pct": round(heat, 2), "deployed": float(orders["value"].sum()) if len(orders) else 0.0,
            "deployed_pct": round(float(orders["value"].sum()) / cfg.capital * 100, 1) if len(orders) else 0.0,
            "max_loss_rs": float(orders["risk_rs"].sum()) if len(orders) else 0.0, "skipped": skipped}
    return orders, summ
