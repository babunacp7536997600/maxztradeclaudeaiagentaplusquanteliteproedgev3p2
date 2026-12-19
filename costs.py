"""
India trading-cost model + liquidity-aware slippage.

The old app assumed a flat 0.10 % round trip.  For DELIVERY trades the statutory STT alone is 0.10 % on EACH side, so the real
round trip is ~0.22-0.30 %.  Rates below are module constants (they change with Union Budgets / SEBI circulars) -
check them against your broker's contract note and edit here if needed.
"""
from __future__ import annotations
import math

# fractions of traded value (0.001 = 0.10 %)
RATES = {
    "delivery": dict(stt_buy=0.00100, stt_sell=0.00100, stamp_buy=0.00015, txn=0.0000297, brokerage_pct=0.0, brokerage_flat=0.0),
    "intraday": dict(stt_buy=0.0, stt_sell=0.00025, stamp_buy=0.00003, txn=0.0000297, brokerage_pct=0.0003, brokerage_flat=20.0),
    "futures":  dict(stt_buy=0.0, stt_sell=0.00020, stamp_buy=0.00002, txn=0.0000183, brokerage_pct=0.0003, brokerage_flat=20.0),
}
SEBI_FEE = 0.000001
GST = 0.18
PRODUCTS = tuple(RATES)


def charges_pct(product: str = "delivery", trade_value: float = 100_000.0) -> float:
    """Statutory + brokerage charges for one BUY + one SELL of `trade_value` each, as % of trade value."""
    r = RATES.get(product, RATES["delivery"])
    tv = max(float(trade_value), 1.0)
    brok_side = min(r["brokerage_flat"], r["brokerage_pct"] * tv) if (r["brokerage_flat"] and r["brokerage_pct"]) else r["brokerage_pct"] * tv
    txn = r["txn"] * tv
    per_side_gst = GST * (brok_side + txn + SEBI_FEE * tv)
    total = (r["stt_buy"] + r["stt_sell"] + r["stamp_buy"] + 2 * SEBI_FEE) * tv + 2 * (brok_side + txn) + 2 * per_side_gst
    return round(total / tv * 100, 4)


def slippage_bps(trade_value: float, adv_value: float | None = None, atr_pct: float = 1.5) -> float:
    """One-way slippage in bps: 2 bps half-spread floor + square-root market impact  0.1 * daily_vol * sqrt(Q / ADV)."""
    base = 2.0
    if not adv_value or adv_value <= 0:
        return base + 3.0                         # unknown liquidity: be conservative
    part = max(trade_value, 0.0) / adv_value
    impact = 0.1 * (atr_pct / 100.0) * math.sqrt(part) * 10_000
    return round(base + impact, 2)


def round_trip_cost_pct(product: str = "delivery", trade_value: float = 100_000.0, adv_value: float | None = None, atr_pct: float = 1.5) -> float:
    """Total round-trip cost in % of price = charges + 2 x slippage."""
    return round(charges_pct(product, trade_value) + 2 * slippage_bps(trade_value, adv_value, atr_pct) / 100.0, 4)


def product_for(strategy: str, side: str, is_fno: bool) -> str:
    """Which product a signal is realistically traded in (SELL of a multi-day idea only exists via futures)."""
    if strategy in ("Intraday",):
        return "intraday"
    if side == "SELL" and is_fno:
        return "futures"
    return "delivery"
