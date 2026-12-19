(function () {
  "use strict";
  const $ = id => document.getElementById(id);
  const send = (type, o) => window.parent.postMessage(Object.assign({isStreamlitMessage: true, type: type}, o || {}), "*");
  const TFS = ["1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d", "1wk", "1mo"], TL = {"1h": "1H", "4h": "4H", "1d": "1D", "1wk": "1W", "1mo": "1M"};
  const LAYERS = [["box", "Signal box (Bullish / Bearish)"], ["bo", "Breakouts"], ["vwap", "VWAP"], ["smf", "Smart Money Flow"], ["ob", "Order Blocks"], ["sr", "Support / Resistance"],
    ["zones", "Big players Buy / Sell zones"], ["vp", "Footprint profile (volume at price)"], ["delta", "Delta (footprint)"], ["orb", "ORB / Range levels"], ["pd", "PDH / PDL / Day H-L"],
    ["vd", "Volume divergence"], ["vol", "Volume"], ["eng", "Engines"], ["tfl", "Titan Flow flips"]];
  const DEF = {box: 1, bo: 1, vwap: 1, smf: 1, ob: 1, sr: 1, zones: 1, vp: 0, delta: 0, orb: 1, pd: 1, vd: 1, vol: 1, eng: 1, tfl: 0};
  // field = [key, label, type n|c, default, min, max, step, recalc(1 = Python recalculates)]
  const C = (k, l, d, a, b, s) => [k, l, "n", d, a, b, s, 1], V = (k, l, d, a, b, s) => [k, l, "n", d, a, b, s, 0], K = (k, l, d) => [k, l, "c", d, 0, 0, 0, 0];
  const SCHEMA = {
    box: [C("volx", "Volume x average (Bullish 'Volume')", 1.5, .5, 5, .1), C("rp", "Range position % (Bullish 'Range')", 70, 50, 95, 5)],
    bo: [C("n", "Breakout lookback (bars)", 20, 5, 100, 1), C("vm", "Volume x average", 1.2, .5, 5, .1), K("up", "Breakout color", "#22c55e"), K("dn", "Breakdown color", "#ef4444")],
    vwap: [K("color", "Color", "#38bdf8"), V("w", "Line width", 2, 1, 5, 1)],
    smf: [C("ema", "EMA length", 9, 2, 100, 1), K("up", "Bullish color", "#22c55e"), K("dn", "Bearish color", "#f43f5e"), V("op", "Cloud opacity", .28, .05, .8, .01), K("ec", "EMA line color", "#f59e0b")],
    ob: [C("atr", "Impulse size (x ATR)", 2, 1, 6, .5), C("max", "Max blocks", 4, 1, 15, 1), K("up", "Bull color", "#22c55e"), K("dn", "Bear color", "#ef4444"), V("op", "Opacity", .3, .05, .8, .01)],
    sr: [C("k", "Pivot strength (bars)", 5, 2, 15, 1), C("max", "Max levels", 6, 2, 12, 1), K("up", "Support color", "#22c55e"), K("dn", "Resistance color", "#ef4444")],
    zones: [C("vm", "Min volume x average per bin", 1.5, 1, 4, .1), C("dom", "Buy / Sell dominance %", 58, 50, 90, 1), K("up", "Buy zone color", "#22c55e"), K("dn", "Sell zone color", "#ef4444"), V("op", "Opacity", .13, .03, .5, .01)],
    vp: [C("bins", "Price bins", 30, 10, 60, 1), V("op", "Opacity", .45, .1, .9, .05)],
    delta: [K("up", "Positive color", "#22c55e"), K("dn", "Negative color", "#ef4444")],
    orb: [C("min", "Opening range (minutes, intraday)", 15, 5, 60, 5), K("color", "Line color", "#22d3ee")],
    pd: [K("color", "PDH / PDL color", "#f59e0b"), K("dh", "Day high color", "#ef4444"), K("dl", "Day low color", "#22c55e")],
    vd: [C("k", "Pivot strength (bars)", 3, 2, 10, 1), K("color", "Line color", "#facc15")],
    vol: [V("op", "Opacity", .45, .1, .9, .05)], tfl: [K("up", "Flip up color", "#22c55e"), K("dn", "Flip down color", "#ef4444")], eng: []};
  let sL = {}, sC = {}; try { sL = JSON.parse(localStorage.getItem("qsLayers") || "{}"); sC = JSON.parse(localStorage.getItem("qsCfg") || "{}"); } catch (e) {}
  const L = {}, CFG = {};
  LAYERS.forEach(a => { const k = a[0]; L[k] = k in sL ? !!sL[k] : !!DEF[k]; CFG[k] = {}; SCHEMA[k].forEach(f => { const v = (sC[k] || {})[f[0]]; CFG[k][f[0]] = v === undefined ? f[3] : v; }); });
  const rgba = (h, a) => { const n = parseInt(h.slice(1), 16); return "rgba(" + (n >> 16) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + a + ")"; };
  const calc = () => { const o = {}; LAYERS.forEach(a => SCHEMA[a[0]].forEach(f => { if (f[7]) (o[a[0]] = o[a[0]] || {})[f[0]] = +CFG[a[0]][f[0]]; })); return o; };
  const same = (a, b) => LAYERS.every(l => SCHEMA[l[0]].every(f => !f[7] || Math.abs(+((a[l[0]] || {})[f[0]]) - +((b[l[0]] || {})[f[0]])) < 1e-9));
  const saveL = () => { try { localStorage.setItem("qsLayers", JSON.stringify(L)); } catch (e) {} };
  const saveC = () => { try { localStorage.setItem("qsCfg", JSON.stringify(CFG)); } catch (e) {} };

  const wrap = $("chart"), cv = $("ov"), ctx = cv.getContext("2d");
  const chart = LightweightCharts.createChart(wrap, {
    layout: {background: {type: "solid", color: "#0b0e14"}, textColor: "#9aa4b2"}, grid: {vertLines: {color: "#131a26"}, horzLines: {color: "#131a26"}},
    rightPriceScale: {borderColor: "#222b3a", scaleMargins: {top: .06, bottom: .24}}, timeScale: {borderColor: "#222b3a", timeVisible: true, secondsVisible: false, rightOffset: 8}});
  const candle = chart.addCandlestickSeries({upColor: "#22c55e", downColor: "#ef4444", borderVisible: false, wickUpColor: "#22c55e", wickDownColor: "#ef4444"});
  const vol = chart.addHistogramSeries({priceFormat: {type: "volume"}, priceScaleId: "vol", lastValueVisible: false, priceLineVisible: false});
  chart.priceScale("vol").applyOptions({scaleMargins: {top: .78, bottom: .12}});
  const dlt = chart.addHistogramSeries({priceScaleId: "dlt", lastValueVisible: false, priceLineVisible: false});
  chart.priceScale("dlt").applyOptions({scaleMargins: {top: .90, bottom: 0}});
  const lopt = c => ({color: c, lineWidth: 2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false});
  const vwapS = chart.addLineSeries(lopt("#38bdf8")), emaS = chart.addLineSeries(Object.assign(lopt("#f59e0b"), {lineWidth: 1}));
  let P = null, prevKey = "", PL = [], dirty = true, open = null, sent = null, timer = null;

  function sync() {
    clearTimeout(timer);
    timer = setTimeout(() => { if (P && (!sent || !same(sent, calc()))) { sent = calc(); send("streamlit:setComponentValue", {value: {tf: P.tf, cfg: sent, n: Date.now()}, dataType: "json"}); } }, 450);
  }
  function menuHTML() {
    return LAYERS.map(a => { const k = a[0]; let h = '<div class="mr"><label><input type="checkbox" data-k="' + k + '"' + (L[k] ? " checked" : "") + "> " + a[1] + "</label>" +
      (SCHEMA[k].length ? '<span class="gear" data-g="' + k + '" title="Settings">⚙</span>' : "") + "</div>";
      if (open === k) h += '<div class="set">' + SCHEMA[k].map(f => '<div class="sr"><span>' + f[1] + (f[7] ? " ↻" : "") + '</span><input data-s="' + k + "." + f[0] + '" data-c="' + f[7] + '" type="' +
        (f[2] === "c" ? "color" : "number") + '" value="' + CFG[k][f[0]] + '"' + (f[2] === "n" ? ' min="' + f[4] + '" max="' + f[5] + '" step="' + f[6] + '"' : "") + "></div>").join("") +
        '<span class="rs" data-r="' + k + '">Reset to default</span></div>';
      return h; }).join("") + '<div class="mr"><span class="rs" data-r="*">Reset all indicators</span></div><div class="hint">↻ = recalculates the indicator (takes a moment)</div>';
  }
  const buildMenu = () => { $("menu").innerHTML = menuHTML(); };
  function pills() {
    $("pills").innerHTML = LAYERS.filter(a => L[a[0]]).map(a => '<span class="pill"><span data-k="' + a[0] + '" title="Hide">' + a[1].split(" (")[0] + " 👁</span>" +
      (SCHEMA[a[0]].length ? ' <span data-g="' + a[0] + '" title="Settings">⚙</span>' : "") + "</span>").join("");
  }
  function visual() { if (!P) return; layers(); setSeries(); lines(); marks(); engines(); dirty = true; }
  function changed() { saveL(); visual(); if (P) box(); pills(); buildMenu(); dirty = true; }
  function setVal(t) {
    const p = t.dataset.s.split("."), v = t.type === "number" ? parseFloat(t.value) : t.value; if (t.type === "number" && isNaN(v)) return;
    CFG[p[0]][p[1]] = v; saveC(); visual(); if (t.dataset.c === "1") sync();
  }
  function reset(k) { (k === "*" ? LAYERS.map(a => a[0]) : [k]).forEach(l => SCHEMA[l].forEach(f => { CFG[l][f[0]] = f[3]; })); saveC(); buildMenu(); visual(); sync(); }
  $("menu").addEventListener("click", e => { const d = e.target.dataset || {}; if (d.g) { open = open === d.g ? null : d.g; buildMenu(); } else if (d.r) reset(d.r); });
  $("menu").addEventListener("change", e => { const t = e.target, d = t.dataset || {}; if (d.k) { L[d.k] = t.checked; changed(); } else if (d.s) setVal(t); });
  $("menu").addEventListener("input", e => { const t = e.target; if (t.dataset && t.dataset.s && t.dataset.c !== "1") setVal(t); });
  $("pills").addEventListener("click", e => { const d = e.target.dataset || {}; if (d.k) { L[d.k] = false; changed(); } else if (d.g) { open = d.g; $("menu").classList.add("show"); buildMenu(); } });
  $("fx").onclick = () => $("menu").classList.toggle("show");
  $("tfs").innerHTML = TFS.map(t => '<span class="tf" data-t="' + t + '">' + (TL[t] || t) + "</span>").join("");
  $("tfs").addEventListener("click", e => {
    const t = (e.target.dataset || {}).t; if (t && P && t !== P.tf) { send("streamlit:setComponentValue", {value: {tf: t, cfg: calc(), n: Date.now()}, dataType: "json"}); mark(t); }
  });
  const mark = t => document.querySelectorAll(".tf").forEach(x => x.classList.toggle("on", x.dataset.t === t));

  function layers() {
    vwapS.applyOptions({visible: !!L.vwap, color: CFG.vwap.color, lineWidth: +CFG.vwap.w}); emaS.applyOptions({visible: !!L.smf, color: CFG.smf.ec});
    vol.applyOptions({visible: !!L.vol}); dlt.applyOptions({visible: !!L.delta});
  }
  function setSeries() {
    const t = P.t, vu = rgba("#22c55e", +CFG.vol.op), vd = rgba("#ef4444", +CFG.vol.op);
    vol.setData(t.map((x, i) => ({time: x, value: P.v[i] || 0, color: P.c[i] >= P.o[i] ? vu : vd})));
    dlt.setData(t.map((x, i) => ({time: x, value: P.dl[i] || 0, color: (P.dl[i] || 0) >= 0 ? CFG.delta.up : CFG.delta.dn})));
  }
  function lcol(v) { return v.g === "pd" ? (v.t === "Day high" ? CFG.pd.dh : v.t === "Day low" ? CFG.pd.dl : CFG.pd.color) : v.g === "orb" ? CFG.orb.color : (v.t === "Support" ? CFG.sr.up : CFG.sr.dn); }
  function lines() {
    PL.forEach(x => candle.removePriceLine(x)); PL = [];
    (P.lv || []).forEach(v => { if (L[v.g]) PL.push(candle.createPriceLine({price: v.p, color: lcol(v), lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: v.t})); });
  }
  function marks() {
    const m = (P.mk || []).filter(a => L[a[3]]).map(a => ({time: a[0], position: a[1] ? "belowBar" : "aboveBar", color: CFG[a[3]][a[1] ? "up" : "dn"],
      shape: a[1] ? "arrowUp" : "arrowDown", text: a[2]})).sort((x, y) => x.time - y.time);
    candle.setMarkers(m);
  }
  function box() {
    const b = $("sbox"); if (!L.box || !P.bx) { b.style.display = "none"; return; }
    const one = (o, t, c) => '<div class="bx"><b style="color:' + c + '">' + t + " " + Object.values(o).filter(Boolean).length + "/5</b>" +
      Object.keys(o).map(k => "<div><span>" + k + '</span><i class="' + (o[k] ? "y" : "n") + '">' + (o[k] ? "YES" : "NO") + "</i></div>").join("") + "</div>";
    b.innerHTML = one(P.bx.b, "BULLISH", "#22c55e") + one(P.bx.s, "BEARISH", "#ef4444") + '<div class="foot">Not a Buy/Sell signal · ' + P.tf + "</div>"; b.style.display = "flex";
  }
  function engines() { $("eng").innerHTML = L.eng ? (P.eng || []).map(e => '<span class="ep ' + (e.k > 0 ? "g" : e.k < 0 ? "r" : "") + '">' + e.n + ": " + e.v + "</span>").join("") : ""; }
  function status() {
    const m = P.meta || {}; $("ttl").textContent = m.sym || "";
    $("st").innerHTML = '<span style="color:' + (m.open ? "#22c55e" : "#f59e0b") + '">● ' + (m.open ? "LIVE" : "MARKET CLOSED") + "</span> · " + (m.src || "") + " · " + (m.upd || "") +
      ' IST<a href="https://www.tradingview.com/" target="_blank" rel="noopener">Charts by TradingView Lightweight Charts™</a>';
  }
  function legend(b) {
    if (!b) return; const c = b.close >= b.open ? "#4ade80" : "#f87171";
    $("ohlc").innerHTML = '<span style="color:' + c + '">O ' + b.open.toFixed(2) + "  H " + b.high.toFixed(2) + "  L " + b.low.toFixed(2) + "  C " + b.close.toFixed(2) + "  (" + ((b.close / b.open - 1) * 100).toFixed(2) + "%)</span>";
  }
  chart.subscribeCrosshairMove(p => { const b = p.seriesData && p.seriesData.get(candle); if (b) legend(b); else if (P) legend({open: P.o[P.o.length - 1], high: P.h[P.h.length - 1], low: P.l[P.l.length - 1], close: P.c[P.c.length - 1]}); });

  function onData(p) {
    const key = p.meta.sym + "|" + p.meta.tf, first = key !== prevKey, vr = chart.timeScale().getVisibleLogicalRange(), oldLen = P ? P.t.length : 0, t = p.t;
    P = p; P.tf = p.meta.tf; prevKey = key;
    candle.setData(t.map((x, i) => ({time: x, open: p.o[i], high: p.h[i], low: p.l[i], close: p.c[i]}))); setSeries();
    const ln = a => t.map((x, i) => a[i] == null ? null : {time: x, value: a[i]}).filter(Boolean);
    vwapS.setData(ln(p.vw)); emaS.setData(ln(p.em));
    if (first || !vr) chart.timeScale().setVisibleLogicalRange({from: Math.max(0, t.length - 150), to: t.length + 6});
    else { const sh = t.length - oldLen, atEnd = vr.to >= oldLen - 1.5; chart.timeScale().setVisibleLogicalRange(atEnd ? {from: vr.from + sh, to: vr.to + sh} : vr); }
    layers(); lines(); marks(); box(); engines(); status(); pills(); if (!$("menu").classList.contains("show") || first) buildMenu(); mark(P.tf);
    legend({open: p.o[t.length - 1], high: p.h[t.length - 1], low: p.l[t.length - 1], close: p.c[t.length - 1]}); dirty = true;
    if (p.calc && !same(p.calc, calc())) sync(); else sent = calc();   // saved calculation settings differ from what Python used -> ask Python to recompute
  }

  function draw() {
    const w = wrap.clientWidth, h = wrap.clientHeight, dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.width = w + "px"; cv.style.height = h + "px"; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h); if (!P) return;
    const ts = chart.timeScale(), X = t => ts.timeToCoordinate(t), Y = p => candle.priceToCoordinate(p), rx = w - chart.priceScale("right").width();
    const rect = (x0, ya, x1, yb, c) => { ctx.fillStyle = c; ctx.fillRect(x0, Math.min(ya, yb), x1 - x0, Math.abs(yb - ya)); };
    ctx.font = "10px sans-serif";
    if (L.zones) (P.zn || []).forEach(z => { const a = Y(z.hi), b = Y(z.lo); if (a == null || b == null) return; const c = z.s > 0 ? CFG.zones.up : CFG.zones.dn;
      rect(0, a, rx, b, rgba(c, +CFG.zones.op)); ctx.fillStyle = c; ctx.fillText(z.s > 0 ? "Big players BUY zone" : "Big players SELL zone", rx - 125, Math.min(a, b) + 11); });
    if (L.smf) for (let i = 0; i < P.t.length - 1; i++) {
      const s = P.sm[i]; if (!s || s !== P.sm[i + 1]) continue; const a = P.vw[i], b = P.vw[i + 1], c = P.em[i], d = P.em[i + 1]; if (a == null || b == null || c == null || d == null) continue;
      const x0 = X(P.t[i]), x1 = X(P.t[i + 1]); if (x0 == null || x1 == null || x1 < 0 || x0 > rx) continue; const y = [Y(a), Y(b), Y(d), Y(c)]; if (y.some(v => v == null)) continue;
      ctx.fillStyle = rgba(s > 0 ? CFG.smf.up : CFG.smf.dn, +CFG.smf.op); ctx.beginPath(); ctx.moveTo(x0, y[0]); ctx.lineTo(x1, y[1]); ctx.lineTo(x1, y[2]); ctx.lineTo(x0, y[3]); ctx.closePath(); ctx.fill(); }
    if (L.ob) (P.ob || []).forEach(o => { let x0 = X(o.t0), x1 = o.op ? rx : X(o.t1); const a = Y(o.hi), b = Y(o.lo); if (x0 == null) x0 = 0; if (x1 == null) x1 = rx; if (a == null || b == null) return;
      rect(x0, a, Math.max(x1, x0 + 2), b, rgba(o.s > 0 ? CFG.ob.up : CFG.ob.dn, +CFG.ob.op)); ctx.fillStyle = "#cbd5e1"; ctx.fillText(o.s > 0 ? "Bull OB" : "Bear OB", Math.max(x0, 0) + 3, Math.min(a, b) + 10); });
    if (L.vp && P.vp) { const v = P.vp, tot = v.b.map((x, i) => x + v.s[i]), mx = Math.max.apply(null, tot) || 1, pw = rx * .16; let k = 0;
      tot.forEach((t, i) => { if (t > tot[k]) k = i; const a = Y(v.e[i + 1]), b = Y(v.e[i]); if (a == null || b == null) return; rect(rx - pw * t / mx, a, rx, b - 1, rgba(v.b[i] >= v.s[i] ? "#22c55e" : "#ef4444", +CFG.vp.op)); });
      const py = Y((v.e[k] + v.e[k + 1]) / 2); if (py != null) { ctx.strokeStyle = "#facc15"; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(rx - pw, py); ctx.lineTo(rx, py); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = "#facc15"; ctx.fillText("POC", rx - pw - 26, py + 3); } }
    if (L.vd) (P.vd || []).forEach(v => { const x0 = X(v.t0), x1 = X(v.t1), y0 = Y(v.p0), y1 = Y(v.p1); if (x0 == null || x1 == null || y0 == null || y1 == null) return;
      ctx.strokeStyle = CFG.vd.color; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = CFG.vd.color; ctx.fillText(v.n, x1 + 4, y1 - 4); });
  }
  let sig = "";
  (function loop() {
    requestAnimationFrame(loop); if (!P) return; const n = P.t.length, ts = chart.timeScale();
    const s = [ts.timeToCoordinate(P.t[0]), ts.timeToCoordinate(P.t[n - 1]), candle.priceToCoordinate(P.c[n - 1]), candle.priceToCoordinate(P.c[0]), wrap.clientWidth, wrap.clientHeight].join();
    if (dirty || s !== sig) { sig = s; dirty = false; draw(); }
  })();
  new ResizeObserver(() => { chart.applyOptions({width: wrap.clientWidth, height: wrap.clientHeight}); dirty = true; }).observe(wrap);
  window.addEventListener("message", e => { if (e.data && e.data.type === "streamlit:render" && e.data.args && e.data.args.payload) onData(e.data.args.payload); });
  pills(); buildMenu();
  send("streamlit:componentReady", {apiVersion: 1}); send("streamlit:setFrameHeight", {height: 760});
})();
