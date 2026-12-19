"""
A tiny stand-in for streamlit / plotly so UI functions can be EXECUTED offline in CI (no browser, no rendering):
every st.* call is recorded by a MagicMock, widgets return their defaults, session_state is a dict with attribute access.
It catches Python errors (KeyError, TypeError, bad f-strings, wrong column names) in the UI code paths - not visual problems.
"""
import sys
import types
from unittest.mock import MagicMock


class SessionState(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v


_INSTALLED = None


def install():
    global _INSTALLED
    if _INSTALLED is not None and sys.modules.get("streamlit") is _INSTALLED:
        return _INSTALLED        # idempotent: every test module must share ONE fake, because imported modules keep a reference to it
    for name in ("yfinance", "feedparser"):
        try:
            __import__(name)
        except Exception:
            sys.modules[name] = types.SimpleNamespace(Ticker=lambda *a, **k: None, parse=lambda *a, **k: types.SimpleNamespace(entries=[]))
    st = MagicMock(name="streamlit")
    st.__version__ = "1.52.0"
    st.session_state = SessionState()
    st.secrets = {}

    def cache_data(*a, **k):
        def deco(fn):
            fn.clear = lambda: None
            return fn
        return deco(a[0]) if a and callable(a[0]) else deco
    st.cache_data = cache_data
    st.cache_resource = cache_data
    st.columns.side_effect = lambda spec, **k: [MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.tabs.side_effect = lambda labels: [MagicMock() for _ in labels]
    st.checkbox.side_effect = lambda label, value=False, **k: value
    st.toggle.side_effect = lambda label, value=False, **k: value
    st.selectbox.side_effect = lambda label, options, index=0, **k: list(options)[index] if len(list(options)) else None
    st.radio.side_effect = lambda label, options, index=0, **k: list(options)[index]
    st.slider.side_effect = lambda label, a=0, b=100, value=None, *r, **k: value if value is not None else a
    st.button.return_value = False
    st.form_submit_button.return_value = False
    st.text_input.side_effect = lambda label, value="", **k: value
    st.number_input.side_effect = lambda label, min_value=None, max_value=None, value=None, *a, **k: value if value is not None else min_value
    st.file_uploader.return_value = None
    st.multiselect.side_effect = lambda label, options, default=None, **k: list(default or [])
    try:                                    # never write journals / NSE files into the real data_store during tests
        import tempfile
        import nse_data as _N
        _N.DATA_DIR = tempfile.mkdtemp(prefix="td_data_")
    except Exception:
        pass
    sys.modules["streamlit"] = st
    _INSTALLED = st
    for mod in ("plotly", "plotly.graph_objects", "plotly.subplots", "plotly.express"):
        sys.modules[mod] = MagicMock(name=mod)
    return st
