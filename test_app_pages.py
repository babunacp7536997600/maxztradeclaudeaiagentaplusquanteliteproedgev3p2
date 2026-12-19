"""Runs the real app.py page by page against a fake streamlit + the synthetic mock network (no internet, no browser)."""
import os, runpy, sys, time, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import fake_st
ST = fake_st.install()
import mock_network

mock_network.install()
import data as D
_SCAN = D.scan_master()          # one synthetic scan (~20 s) shared by every page run
D.scan_master = lambda: _SCAN

PAGES = ["🏠 Market & FII Radar", "⭐ Watchlist & Pinned", "🔍 Search & Multi-TF Engine", "🎯 Stocks (High Conviction)",
         "💼 Mutual Funds (Ranked)", "🤖 AI Quant Copilot", "📰 News & Forex Factory", "🧪 Validation & Reliability",
         "🧪 Performance Lab", "🏛️ Institutional Holdings", "🧠 AI Precision Agent"]


class TestAppPages(unittest.TestCase):
    def run_page(self, page, **state):
        ST.reset_mock()
        base = ST.radio.side_effect
        ST.radio.side_effect = lambda label, options, index=0, key=None, **k: page if key == "nav" else list(options)[index]
        ST.session_state.update(state)
        try:
            runpy.run_path(os.path.join(ROOT, "app.py"), run_name="__main__")
        finally:
            ST.radio.side_effect = base
        return ST

    def test_every_page_executes(self):
        for pg in PAGES:
            if pg.startswith("🧪 Validation"):
                continue                      # heavy 5-year simulation: covered by tests/smoke_test.py
            t = time.time()
            st = self.run_page(pg)
            md = " ".join(str(c.args[0]) for c in st.markdown.call_args_list if c.args)
            self.assertNotIn("Traceback", md, pg)
            print(f"  ok {pg} [{time.time() - t:.1f}s]")

    def test_stocks_page_shows_flow_lines_and_map(self):
        st = self.run_page("🎯 Stocks (High Conviction)")
        md = " ".join(str(c.args[0]) for c in st.markdown.call_args_list if c.args)
        self.assertIn("Buy-side zone", md)
        self.assertIn("Up reach", md)
        titles = " ".join(str(c.args[0]) for c in st.expander.call_args_list if c.args)
        self.assertIn("Big-player map for the picks above", titles)

    def test_mf_page_shows_nav_zone_lines(self):
        st = self.run_page("💼 Mutual Funds (Ranked)")
        md = " ".join(str(c.args[0]) for c in st.markdown.call_args_list if c.args)
        self.assertIn("NAV acceptance zone", md)


if __name__ == "__main__":
    unittest.main()
