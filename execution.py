"""Can this signal actually be traded in the Indian cash/F&O market?  (SELL of a multi-day idea on a cash stock is NOT executable.)"""
from __future__ import annotations
import knowledge as K

try:
    FNO = set(K.UNI.get("F&O", "").split()) | set(K.UNI.get("Largecap", "").split())   # approximate fallback; official NSE list overrides via set_fno_lots
except Exception:                       # pragma: no cover
    FNO = set()

_LOTS: dict[str, int] = {}


def set_fno_lots(lots: dict | None):
    """Override F&O membership / lot sizes with the official NSE list (loaded by nse_data) - lot sizes change, so never hard-code them."""
    global FNO
    if lots:
        _LOTS.clear(); _LOTS.update({k.upper(): int(v) for k, v in lots.items()})
        FNO = set(_LOTS) | {s for s in FNO if not _LOTS}


def is_fno(symbol: str) -> bool:
    return symbol.upper() in FNO


def lot_size(symbol: str):
    return _LOTS.get(symbol.upper())


def executable(symbol: str, side: str, strategy: str) -> dict:
    """-> {ok, mode, text, block}.  mode in {'delivery','intraday','futures','exit-only'}."""
    fno = is_fno(symbol)
    if side == "BUY":
        mode = "intraday" if strategy == "Intraday" else "delivery"
        return {"ok": True, "mode": mode, "block": False, "text": "Intraday long (square off same day)" if mode == "intraday" else "Delivery buy (cash market)"}
    if strategy == "Intraday":
        return {"ok": True, "mode": "intraday", "block": False, "text": "Intraday short (MIS) - square off same day"}
    if fno:
        lot = lot_size(symbol)
        return {"ok": True, "mode": "futures", "block": False,
                "text": "Short via stock futures" + (f" (lot {lot})" if lot else " (check lot size)") + " - needs margin; or exit longs"}
    return {"ok": False, "mode": "exit-only", "block": True,
            "text": "Not executable as a multi-day SELL: delivery shorting is not allowed for non-F&O stocks - use it only to EXIT/AVOID a holding"}
