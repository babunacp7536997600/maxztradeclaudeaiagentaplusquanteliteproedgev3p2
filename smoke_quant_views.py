"""Real-Streamlit (AppTest) check of the Quant Screener Footprint + Order-book views on EVERY time-frame, live and then OFFLINE (network cut, cache only).
Run:  python tests/smoke_quant_views.py"""
import os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
import mock_network
mock_network.install()
import nse_data
nse_data.DATA_DIR = tempfile.mkdtemp(prefix="td_qv_")
import streamlit as st
from streamlit.testing.v1 import AppTest
import yfinance as yf
import quant_screener as Q

APP = os.path.join(ROOT, "app.py")
ok = True


def check(at, label, min_charts=0):
    global ok
    errs = [e.value for e in at.error]
    good = not at.exception and not [e for e in errs if "No (or too little)" in e or "Traceback" in e] and len(at.get("plotly_chart")) >= min_charts
    ok &= good
    print(("  ✓ " if good else "  ✗ ") + label + ("" if good else "  -> %s %s charts=%d" % ([str(x.value)[:160] for x in at.exception], errs[:2], len(at.get("plotly_chart")))))


at = AppTest.from_file(APP, default_timeout=240); at.run()
at.radio(key="nav").set_value("📊 Quant Screener").run()
check(at, "Quant Screener opens (price chart view)")
for view, need in (("👣 Footprint", 1), ("📚 Order book", 2)):
    at.radio(key="qs_view").set_value(view).run()
    for tf in Q.TFS:
        at.radio(key="qs_tf").set_value(tf).run()
        check(at, "%s · %s · LIVE" % (view, tf), need)

# ---- offline: cut the network, wipe Streamlit's memory cache, keep the disk cache written above
class Dead:
    def __init__(self, *a, **k): pass
    def history(self, **k): raise ConnectionError("network down")
    @property
    def info(self): raise ConnectionError("network down")
yf.Ticker = Dead
st.cache_data.clear()
at2 = AppTest.from_file(APP, default_timeout=240); at2.run()
at2.radio(key="nav").set_value("📊 Quant Screener").run()
for view, need in (("👣 Footprint", 1), ("📚 Order book", 2)):
    at2.radio(key="qs_view").set_value(view).run()
    for tf in Q.TFS:
        at2.radio(key="qs_tf").set_value(tf).run()
        offline_tag = any("OFFLINE" in c.value or "Offline" in c.value for c in list(at2.caption) + list(at2.warning))
        check(at2, "%s · %s · OFFLINE (cached)%s" % (view, tf, "" if offline_tag else "  [no offline tag!]"), need)
        ok &= offline_tag
# ---- never-cached symbol offline: clear message, demo opt-in works
at2.radio(key="qs_view").set_value("👣 Footprint").run()
at2.text_input[0].set_value("NEVERSEENXYZ").run()
errs = [e.value for e in at2.error]
print("  ✓ unseen symbol offline shows a clear message" if any("cache it" in e for e in errs) else "  ✗ no clear offline message: %s" % errs[:2]); ok &= any("cache it" in e for e in errs)
print("ALL OK" if ok else "FAILURES"); sys.exit(0 if ok else 1)
