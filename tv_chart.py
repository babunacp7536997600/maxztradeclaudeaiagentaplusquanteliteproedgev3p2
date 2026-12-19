"""TradingView-style live chart: a Streamlit custom component (TradingView Lightweight Charts, Apache-2.0, vendored in tv_component/)."""
import os
try:
    import streamlit.components.v1 as components
    _C = components.declare_component("qs_tv_chart", path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tv_component"))
except Exception:   # e.g. mocked streamlit in the offline test-suite
    _C = None


def tv_chart(payload, key="qs_tv_chart"):
    """Renders / updates the chart without remounting the iframe (zoom, indicators and scroll position survive live refreshes).
    Returns {'tf': '15m', ...} when the user clicks a timeframe button inside the chart, else None."""
    return _C(payload=payload, default=None, key=key) if _C else None
