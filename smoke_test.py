"""
Offline smoke test: runs every page of the app against synthetic data and fails on any exception.
    python tests/smoke_test.py
"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
import mock_network
mock_network.install()
from streamlit.testing.v1 import AppTest

APP = os.path.join(ROOT, "app.py")
PAGES = ["🏠 Market & FII Radar", "⭐ Watchlist & Pinned", "🔍 Search & Multi-TF Engine", "🎯 Stocks (High Conviction)",
         "💼 Mutual Funds (Ranked)", "🤖 AI Quant Copilot", "📰 News & Forex Factory", "🧪 Validation & Reliability",
         "🧪 Performance Lab", "🏛️ Institutional Holdings", "🧠 AI Precision Agent"]

def check(at, label):
    if at.exception:
        print(f"  ✗ {label}")
        for e in at.exception:
            print("    ", str(e.value)[:600]); print("    ", "\n".join(e.stack_trace[-6:]) if e.stack_trace else "")
        return False
    print(f"  ✓ {label}")
    return True

PRO = ["🚀 Action Board", "🔬 Stock X-Ray", "🌡️ Regime & NSE Data", "🧮 Risk & Portfolio", "📒 Journal & Scoreboard", "🧪 Edge Labs", "🔔 Alerts & Automation"]
import tempfile
import nse_data
nse_data.DATA_DIR = tempfile.mkdtemp(prefix="td_smoke_")      # keep the real data_store clean

ok = True
t0 = time.time()
at = AppTest.from_file(APP, default_timeout=240)
at.run(); ok &= check(at, f"cold start (lands on the Action Board) [{time.time()-t0:.1f}s]")
for pg in PRO:
    t = time.time()
    at.radio(key="nav").set_value(pg).run()
    ok &= check(at, f"{pg} [{time.time()-t:.1f}s]")
at.radio(key="nav").set_value("🚀 Action Board").run()
for key in ("pro_log",):
    t = time.time(); at.button(key=key).click().run(); ok &= check(at, f"Action Board: {key} [{time.time()-t:.1f}s]")
at.radio(key="nav").set_value("🧪 Edge Labs").run()
for key in ("lab_ex_run", "lab_rk_run", "lab_ml_run"):
    t = time.time(); at.button(key=key).click().run(); ok &= check(at, f"Edge Labs: {key} [{time.time()-t:.1f}s]")
at.radio(key="nav").set_value("📒 Journal & Scoreboard").run()
t = time.time(); at.button(key="pro_grade").click().run(); ok &= check(at, f"Journal: grade [{time.time()-t:.1f}s]")
for pg in PAGES[1:]:
    t = time.time()
    at.radio(key="nav").set_value(pg).run()
    ok &= check(at, f"{pg} [{time.time()-t:.1f}s]")
# validation page: run the heavy simulation once and render every section
at.radio(key="nav").set_value("🧪 Validation & Reliability").run()
t = time.time(); at.button(key="val_run").click().run()
ok &= check(at, f"Validation run [{time.time()-t:.1f}s]")
for lab in ("5 Trading Days", "3 Months"):
    at.radio(key="val_lab").set_value(lab).run(); ok &= check(at, f"Validation {lab}")
print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
