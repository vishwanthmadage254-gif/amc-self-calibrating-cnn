"""
Standalone Full-Screen Web Dashboard for PYNQ-Z2 Self-Calibrating INT8 AMC CNN
-------------------------------------------------------------------------------
Runs directly on the PYNQ-Z2 board with ZERO external web libraries (pure Python
http.server + NumPy + HTML5 Canvas — works 100% offline over direct Ethernet!).

Open in Chrome on your laptop:
    http://169.254.238.99:5000
"""

import json
import time
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BASE_DIR = Path(__file__).resolve().parent
SPS, SPF, FS = 8, 1024, 200e3

# Optional PYNQ-Z2 physical LED control
PYNQ_BASE = None
try:
    from pynq.overlays.base import BaseOverlay
    PYNQ_BASE = BaseOverlay("base.bit")
    print("[OK] PYNQ-Z2 BaseOverlay loaded — physical LEDs LD0-LD3 + RGB LD4 enabled!")
except Exception as e:
    print(f"[INFO] Running without physical LED overlay ({e})")


def make_rrc(rolloff=0.35, span=4, sps=8):
    n = span * sps
    t = np.arange(-n // 2, n // 2 + 1, dtype=np.float64) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if ti == 0.0:
            h[i] = 1.0 + rolloff * (4.0 / np.pi - 1.0)
        elif abs(abs(4.0 * rolloff * ti) - 1.0) < 1e-12:
            h[i] = (rolloff / np.sqrt(2.0)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * rolloff))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * rolloff))
            )
        else:
            h[i] = (
                np.sin(np.pi * ti * (1 - rolloff))
                + 4 * rolloff * ti * np.cos(np.pi * ti * (1 + rolloff))
            ) / (np.pi * ti * (1 - (4 * rolloff * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


RRC_TAPS = make_rrc(0.35, 4, SPS)


def generate_live_rf(mod_type, snr_db, gain, dc_i, dc_q, cfo_hz, fading_on):
    n_sym = int(np.ceil(SPF / SPS)) + 12
    if mod_type in ("2FSK", "4FSK"):
        m = 2 if mod_type == "2FSK" else 4
        levels = np.arange(-(m - 1), m, 2, dtype=np.float64)
        freq_seq = np.repeat(np.random.choice(levels, size=n_sym), SPS)
        h_idx = 0.75 / (m / 2.0)
        tx = np.exp(1j * np.cumsum(np.pi * h_idx * freq_seq / SPS))[:SPF]
    else:
        if mod_type == "BPSK":
            syms = np.exp(1j * np.pi * np.random.randint(0, 2, n_sym))
        elif mod_type == "QPSK":
            syms = np.exp(1j * (np.pi / 2 * np.random.randint(0, 4, n_sym) + np.pi / 4))
        elif mod_type == "8PSK":
            syms = np.exp(1j * (2 * np.pi / 8 * np.random.randint(0, 8, n_sym)))
        elif mod_type == "16QAM":
            lv = np.array([-3.0, -1.0, 1.0, 3.0])
            syms = (np.random.choice(lv, n_sym) + 1j * np.random.choice(lv, n_sym)) / np.sqrt(10.0)
        elif mod_type == "64QAM":
            lv = np.arange(-7.0, 8.0, 2.0)
            syms = (np.random.choice(lv, n_sym) + 1j * np.random.choice(lv, n_sym)) / np.sqrt(42.0)
        elif mod_type == "PAM4":
            lv = np.array([-3.0, -1.0, 1.0, 3.0]) / np.sqrt(5.0)
            syms = np.random.choice(lv, n_sym).astype(np.complex128)
        else:
            syms = np.exp(1j * np.pi * np.random.randint(0, 2, n_sym))
        up = np.zeros(n_sym * SPS, dtype=np.complex128)
        up[::SPS] = syms
        shaped = np.convolve(up, RRC_TAPS, mode="same")
        tx = shaped[4 * SPS : 4 * SPS + SPF]

    x = tx / (np.sqrt(np.mean(np.abs(tx) ** 2)) + 1e-12)
    if fading_on:
        pdp = np.array([1.0, 0.35, 0.12])
        pdp /= pdp.sum()
        taps = np.sqrt(pdp / 2.0) * (np.random.randn(3) + 1j * np.random.randn(3))
        taps /= np.sqrt(np.sum(np.abs(taps) ** 2)) + 1e-12
        x = np.convolve(x, taps, mode="same")

    t = np.arange(SPF) / FS
    x = x * np.exp(1j * (np.random.uniform(-np.pi, np.pi) + 2 * np.pi * cfo_hz * t))
    sig_p = np.mean(np.abs(x) ** 2)
    noise_p = sig_p / (10.0 ** (snr_db / 10.0))
    x = x + np.sqrt(noise_p / 2.0) * (np.random.randn(SPF) + 1j * np.random.randn(SPF))
    x = gain * x + (dc_i + 1j * dc_q)
    return x.astype(np.complex64)


class AMC_INT8_Engine:
    def __init__(self, json_path):
        meta = json.loads(Path(json_path).read_text())
        self.mod_classes = meta["modClasses"]
        self.layers = []
        for L in meta["layers"]:
            shape = tuple(L["shape"])
            w = np.array(L["w_int8"], dtype=np.int8)
            if w.shape != shape:
                w = w.reshape(shape, order="F")
            self.layers.append({
                "type": L["type"],
                "w_int8": w,
                "w_scale": np.array(L["w_scale"], dtype=np.float32).reshape(-1),
                "bias": np.array(L["bias_f32"], dtype=np.float32).reshape(-1),
            })

    def predict(self, x_complex, use_calibration=True):
        t0 = time.perf_counter()
        dc_est = np.mean(x_complex)
        x_dc = x_complex - dc_est
        rms_est = float(np.sqrt(np.mean(np.abs(x_dc) ** 2)) + 1e-12)
        if use_calibration:
            x_proc = (x_dc / rms_est).astype(np.complex64)
        else:
            x_proc = x_complex

        x = np.stack([x_proc.real, x_proc.imag], axis=0).astype(np.float32)
        for L in self.layers:
            if L["type"] == "conv2d_fused":
                _, K, Cin, Cout = L["w_int8"].shape
                pad_l = (K - 1) // 2
                pad_r = K - 1 - pad_l
                xp = np.pad(x, ((0, 0), (pad_l, pad_r)), mode="constant")
                wf = L["w_int8"][0].astype(np.float32) * L["w_scale"].reshape(1, 1, Cout)
                wins = sliding_window_view(xp, window_shape=K, axis=1)
                x = np.maximum(
                    np.tensordot(wf, wins, axes=([0, 1], [2, 0])) + L["bias"].reshape(Cout, 1),
                    0.0,
                )
                C, W = x.shape
                x = x[:, : (W // 2) * 2].reshape(C, W // 2, 2).max(axis=2)
            elif L["type"] == "fc":
                x = np.mean(x, axis=1)
                wf = L["w_int8"].astype(np.float32) * L["w_scale"].reshape(-1, 1)
                logits = wf @ x + L["bias"]

        dt_ms = (time.perf_counter() - t0) * 1000.0
        e = np.exp(logits - np.max(logits))
        probs = e / np.sum(e)
        pred_idx = int(np.argmax(probs))
        return self.mod_classes[pred_idx], pred_idx, probs, x_proc, dc_est, rms_est, dt_ms


ENGINES = {}
if (BASE_DIR / "amc_model_int8.json").exists():
    ENGINES["4class"] = AMC_INT8_Engine(BASE_DIR / "amc_model_int8.json")
if (BASE_DIR / "amc_v2_8class_int8.json").exists():
    ENGINES["8class"] = AMC_INT8_Engine(BASE_DIR / "amc_v2_8class_int8.json")

LED_LOCK = threading.Lock()


def update_board_leds(pred_idx, is_correct):
    if PYNQ_BASE is None:
        return
    with LED_LOCK:
        for l in range(4):
            PYNQ_BASE.leds[l].off()
        PYNQ_BASE.leds[pred_idx % 4].on()
        PYNQ_BASE.rgbleds[4].write(2 if is_correct else 4)  # 2=GREEN, 4=RED


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PYNQ-Z2 Live Self-Calibrating AMC RF Lab</title>
<style>
  :root { --bg:#070d1a; --card:#101a2e; --bdr:#223252; --txt:#e2e8f0; --muted:#94a3b8; --blue:#38bdf8; --green:#10b981; --red:#ef4444; --amber:#f59e0b; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif; background:var(--bg); color:var(--txt); padding:16px 20px 30px; }
  .top { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; margin-bottom:14px; border-bottom:1px solid var(--bdr); padding-bottom:12px; }
  .title { font-size:1.3rem; font-weight:800; display:flex; align-items:center; gap:10px; }
  .dot { width:11px; height:11px; border-radius:50%; background:var(--green); box-shadow:0 0 12px var(--green); }
  .pill { font-size:0.78rem; padding:4px 10px; border-radius:999px; background:rgba(56,189,248,0.14); color:var(--blue); border:1px solid rgba(56,189,248,0.35); font-weight:600; }
  .controls { background:var(--card); border:1px solid var(--bdr); border-radius:14px; padding:14px 16px; margin-bottom:16px; display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px 18px; }
  .ctrl label { display:flex; justify-content:space-between; font-size:0.82rem; color:var(--muted); margin-bottom:4px; font-weight:600; }
  .ctrl label span { color:#fff; font-variant-numeric:tabular-nums; }
  input[type=range] { width:100%; accent-color:var(--blue); cursor:pointer; }
  .btn-row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; grid-column:1 / -1; }
  button { border:1px solid var(--bdr); background:#182642; color:#fff; padding:8px 14px; border-radius:9px; font-weight:700; font-size:0.84rem; cursor:pointer; transition:all .15s; }
  button:hover { border-color:var(--blue); }
  button.active { background:var(--blue); color:#070d1a; border-color:var(--blue); }
  button.cal-on { background:var(--green); color:#052e16; border-color:var(--green); }
  button.cal-off { background:var(--red); color:#fff; border-color:var(--red); }
  button.stream-on { background:var(--amber); color:#070d1a; border-color:var(--amber); }
  .banner { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; background:var(--card); border:2px solid var(--bdr); border-radius:14px; padding:14px 20px; margin-bottom:16px; }
  .banner.ok { border-color:var(--green); background:rgba(16,185,129,0.09); }
  .banner.bad { border-color:var(--red); background:rgba(239,68,68,0.10); }
  .pred-big { font-size:1.75rem; font-weight:900; letter-spacing:0.5px; }
  .stats { display:flex; gap:20px; flex-wrap:wrap; font-size:0.88rem; color:var(--muted); }
  .stats strong { color:#fff; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; }
  .panel { background:var(--card); border:1px solid var(--bdr); border-radius:14px; padding:12px; }
  .panel h3 { font-size:0.88rem; color:var(--muted); margin-bottom:8px; display:flex; justify-content:space-between; }
  canvas { width:100%; height:250px; background:#050914; border-radius:10px; display:block; }
</style>
</head>
<body>
<div class="top">
  <div class="title"><span class="dot"></span> PYNQ-Z2 Live Self-Calibrating INT8 AMC Dashboard</div>
  <div><span class="pill">Zynq-7020 Hardware</span> <span class="pill" id="ledInfo">LEDs LD0–LD3 + RGB LD4 Active</span></div>
</div>

<div class="controls">
  <div class="btn-row">
    <strong style="font-size:0.82rem;color:var(--muted)">MODEL:</strong>
    <button id="m4" class="active" onclick="setModel('4class')">4-Class (21.6 KB INT8)</button>
    <button id="m8" onclick="setModel('8class')">8-Class Multi-Fading (117.6 KB INT8)</button>
    <span style="flex:1"></span>
    <button id="calBtn" class="cal-on" onclick="toggleCal()">Self-Calibration: ON</button>
    <button id="fadeBtn" onclick="toggleFade()">Multipath Fading: OFF</button>
    <button id="streamBtn" onclick="toggleStream()">Auto-Stream: OFF</button>
    <button onclick="runOnce()" style="background:#2563eb;border-color:#2563eb">Transmit New Burst</button>
  </div>
  <div class="btn-row" id="modBtns"></div>

  <div class="ctrl"><label>SNR <span id="v_snr">12 dB</span></label><input id="snr" type="range" min="-6" max="20" step="2" value="12" oninput="sync()"></div>
  <div class="ctrl"><label>Receiver Gain <span id="v_gain">2.50×</span></label><input id="gain" type="range" min="0.2" max="4.0" step="0.1" value="2.5" oninput="sync()"></div>
  <div class="ctrl"><label>I/Q DC Offset (I) <span id="v_dci">+0.40</span></label><input id="dci" type="range" min="-0.8" max="0.8" step="0.05" value="0.40" oninput="sync()"></div>
  <div class="ctrl"><label>I/Q DC Offset (Q) <span id="v_dcq">-0.35</span></label><input id="dcq" type="range" min="-0.8" max="0.8" step="0.05" value="-0.35" oninput="sync()"></div>
  <div class="ctrl"><label>Carrier Freq Offset <span id="v_cfo">60 Hz</span></label><input id="cfo" type="range" min="-200" max="200" step="20" value="60" oninput="sync()"></div>
</div>

<div id="banner" class="banner ok">
  <div>
    <div style="font-size:0.78rem;color:var(--muted);text-transform:uppercase">INT8 CNN Prediction</div>
    <div class="pred-big" id="predText">Loading...</div>
  </div>
  <div class="stats">
    <div>Transmitted: <strong id="st_tx">-</strong></div>
    <div>Confidence: <strong id="st_conf">-</strong></div>
    <div>Est. DC Offset: <strong id="st_dc">-</strong></div>
    <div>Est. RMS Gain: <strong id="st_rms">-</strong></div>
    <div>PYNQ Latency: <strong id="st_lat">-</strong></div>
  </div>
</div>

<div class="grid">
  <div class="panel"><h3><span>1. Raw Impaired I/Q Constellation</span><span style="color:var(--red)">Before Calibration</span></h3><canvas id="cRaw" width="420" height="280"></canvas></div>
  <div class="panel"><h3><span>2. Signal Fed to INT8 CNN</span><span id="calTag" style="color:var(--green)">Self-Calibrated</span></h3><canvas id="cCal" width="420" height="280"></canvas></div>
  <div class="panel"><h3><span>3. Baseband RF Power Spectrum (FFT)</span><span>fs = 200 kHz</span></h3><canvas id="cPsd" width="420" height="280"></canvas></div>
  <div class="panel"><h3><span>4. INT8 Softmax Class Probabilities</span><span>Live Output</span></h3><canvas id="cBar" width="420" height="280"></canvas></div>
</div>

<script>
const CLASSES = { "4class": ["BPSK","QPSK","8PSK","16QAM"], "8class": ["BPSK","QPSK","8PSK","16QAM","64QAM","PAM4","2FSK","4FSK"] };
let state = { model:"4class", mod:"16QAM", cal:true, fade:false, stream:false };
let timer = null;

function renderModButtons() {
  const box = document.getElementById("modBtns");
  box.innerHTML = '<strong style="font-size:0.82rem;color:var(--muted)">TRANSMIT:</strong>';
  CLASSES[state.model].forEach(m => {
    const b = document.createElement("button");
    b.textContent = m;
    if (m === state.mod) b.className = "active";
    b.onclick = () => { state.mod = m; renderModButtons(); runOnce(); };
    box.appendChild(b);
  });
}

function setModel(m) {
  state.model = m;
  document.getElementById("m4").className = m==="4class" ? "active" : "";
  document.getElementById("m8").className = m==="8class" ? "active" : "";
  if (!CLASSES[m].includes(state.mod)) state.mod = CLASSES[m][0];
  renderModButtons(); runOnce();
}
function toggleCal() {
  state.cal = !state.cal;
  const b = document.getElementById("calBtn");
  b.textContent = state.cal ? "Self-Calibration: ON" : "Self-Calibration: OFF (RAW)";
  b.className = state.cal ? "cal-on" : "cal-off";
  document.getElementById("calTag").textContent = state.cal ? "Self-Calibrated" : "Uncalibrated (Bypassed)";
  document.getElementById("calTag").style.color = state.cal ? "var(--green)" : "var(--amber)";
  runOnce();
}
function toggleFade() {
  state.fade = !state.fade;
  const b = document.getElementById("fadeBtn");
  b.textContent = state.fade ? "Multipath Fading: ON" : "Multipath Fading: OFF";
  b.className = state.fade ? "active" : "";
  runOnce();
}
function toggleStream() {
  state.stream = !state.stream;
  const b = document.getElementById("streamBtn");
  b.textContent = state.stream ? "Auto-Stream: ON" : "Auto-Stream: OFF";
  b.className = state.stream ? "stream-on" : "";
  if (state.stream) timer = setInterval(runOnce, 700);
  else clearInterval(timer);
}
function sync() {
  document.getElementById("v_snr").textContent = document.getElementById("snr").value + " dB";
  document.getElementById("v_gain").textContent = parseFloat(document.getElementById("gain").value).toFixed(2) + "×";
  document.getElementById("v_dci").textContent = parseFloat(document.getElementById("dci").value).toFixed(2);
  document.getElementById("v_dcq").textContent = parseFloat(document.getElementById("dcq").value).toFixed(2);
  document.getElementById("v_cfo").textContent = document.getElementById("cfo").value + " Hz";
  runOnce();
}

function drawConstellation(id, ptsI, ptsQ, color, scaleLim) {
  const cv = document.getElementById(id), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, cx = W/2, cy = H/2, R = Math.min(W,H)*0.42;
  ctx.clearRect(0,0,W,H);
  ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0,cy); ctx.lineTo(W,cy); ctx.moveTo(cx,0); ctx.lineTo(cx,H); ctx.stroke();
  ctx.beginPath(); ctx.arc(cx,cy,R/scaleLim,0,Math.PI*2); ctx.stroke();
  ctx.fillStyle = color;
  for (let i=0; i<ptsI.length; i++) {
    const x = cx + (ptsI[i]/scaleLim)*R, y = cy - (ptsQ[i]/scaleLim)*R;
    ctx.beginPath(); ctx.arc(x,y,2.8,0,Math.PI*2); ctx.fill();
  }
}

function drawPsd(id, psd) {
  const cv = document.getElementById(id), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0,0,W,H);
  ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
  for (let g=1; g<=4; g++) { const y = H*g/5; ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(W,y); ctx.stroke(); }
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let i=0; i<psd.length; i++) {
    const x = (i/(psd.length-1))*W;
    const norm = Math.max(-55, Math.min(0, psd[i]));
    const y = H - ((norm + 55)/55)*(H - 20) - 10;
    if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
  }
  ctx.stroke();
}

function drawBars(id, classes, probs, pred, ok) {
  const cv = document.getElementById(id), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pad = 34;
  ctx.clearRect(0,0,W,H);
  const bw = (W - 2*pad) / classes.length;
  classes.forEach((c, i) => {
    const p = probs[i]*100, bh = (p/100)*(H - 65);
    const x = pad + i*bw + 6, y = H - 30 - bh, w = Math.max(12, bw - 12);
    ctx.fillStyle = (c===pred) ? (ok ? "#10b981" : "#ef4444") : "#334155";
    ctx.fillRect(x, y, w, bh);
    ctx.fillStyle = "#e2e8f0"; ctx.font = "bold 11px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(c, x + w/2, H - 10);
    ctx.fillText(p.toFixed(0)+"%", x + w/2, y - 6);
  });
}

async function runOnce() {
  const q = new URLSearchParams({
    model: state.model, mod: state.mod,
    snr: document.getElementById("snr").value,
    gain: document.getElementById("gain").value,
    dci: document.getElementById("dci").value,
    dcq: document.getElementById("dcq").value,
    cfo: document.getElementById("cfo").value,
    fade: state.fade ? "1" : "0",
    cal: state.cal ? "1" : "0"
  });
  const res = await fetch("/api/infer?" + q.toString());
  const d = await res.json();
  const ok = d.pred === d.tx;
  const bn = document.getElementById("banner");
  bn.className = "banner " + (ok ? "ok" : "bad");
  document.getElementById("predText").innerHTML = d.pred + (ok ? ' <span style="color:var(--green);font-size:1rem">✓ CORRECT</span>' : ' <span style="color:var(--red);font-size:1rem">✗ FOOLED!</span>');
  document.getElementById("st_tx").textContent = d.tx;
  document.getElementById("st_conf").textContent = (Math.max(...d.probs)*100).toFixed(1) + "%";
  document.getElementById("st_dc").textContent = `(${d.dc_i.toFixed(2)}, ${d.dc_q.toFixed(2)})`;
  document.getElementById("st_rms").textContent = d.rms.toFixed(2) + "×";
  document.getElementById("st_lat").textContent = d.latency_ms.toFixed(2) + " ms";

  const maxRaw = Math.max(2.5, ...d.raw_i.map(Math.abs), ...d.raw_q.map(Math.abs)) * 1.1;
  const maxCal = state.cal ? 2.5 : maxRaw;
  drawConstellation("cRaw", d.raw_i, d.raw_q, "#ef4444", maxRaw);
  drawConstellation("cCal", d.cal_i, d.cal_q, state.cal ? "#10b981" : "#f59e0b", maxCal);
  drawPsd("cPsd", d.psd);
  drawBars("cBar", d.classes, d.probs, d.pred, ok);
}

renderModButtons();
runOnce();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return  # Keep terminal clean

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/api/infer"):
            from urllib.parse import urlparse, parse_qs
            qs = parse_qs(urlparse(self.path).query)
            mkey = qs.get("model", ["4class"])[0]
            if mkey not in ENGINES:
                mkey = next(iter(ENGINES))
            eng = ENGINES[mkey]
            mod = qs.get("mod", [eng.mod_classes[0]])[0]
            snr = float(qs.get("snr", ["12"])[0])
            gain = float(qs.get("gain", ["2.5"])[0])
            dci = float(qs.get("dci", ["0.4"])[0])
            dcq = float(qs.get("dcq", ["-0.35"])[0])
            cfo = float(qs.get("cfo", ["60"])[0])
            fade = qs.get("fade", ["0"])[0] == "1"
            cal = qs.get("cal", ["1"])[0] == "1"

            raw_iq = generate_live_rf(mod, snr, gain, dci, dcq, cfo, fade)
            pred, pred_idx, probs, proc_iq, dc_est, rms_est, dt_ms = eng.predict(raw_iq, use_calibration=cal)
            update_board_leds(pred_idx, pred == mod)

            psd = 20.0 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(proc_iq))) + 1e-6)
            psd = psd - np.max(psd)

            resp = json.dumps({
                "tx": mod,
                "pred": pred,
                "classes": eng.mod_classes,
                "probs": [float(p) for p in probs],
                "dc_i": float(dc_est.real),
                "dc_q": float(dc_est.imag),
                "rms": float(rms_est),
                "latency_ms": float(dt_ms),
                "raw_i": [float(v) for v in raw_iq.real[::SPS]],
                "raw_q": [float(v) for v in raw_iq.imag[::SPS]],
                "cal_i": [float(v) for v in proc_iq.real[::SPS]],
                "cal_q": [float(v) for v in proc_iq.imag[::SPS]],
                "psd": [float(v) for v in psd[::4]],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
        else:
            self.send_error(404)


if __name__ == "__main__":
    server = HTTPServer(("0.0.0.0", 5000), Handler)
    print("============================================================")
    print(" PYNQ-Z2 Live AMC Web Dashboard running on port 5000!")
    print(" Open in Chrome: http://169.254.238.99:5000")
    print("============================================================")
    server.serve_forever()
