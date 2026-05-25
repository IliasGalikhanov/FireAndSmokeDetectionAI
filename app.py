"""
Fire & Smoke Detection — Web Interface
=======================================
Требования:
    pip install ultralytics flask pillow opencv-python

Запуск:
    python app.py --model "путь/к/best.pt"

Затем открой браузер: http://localhost:5000
"""

import argparse
import base64
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request
from ultralytics import YOLO

# ─── АРГУМЕНТЫ ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--model", default="runs/train/fire_smoke_v2/weights/best.pt")
parser.add_argument("--conf",  type=float, default=0.35)
parser.add_argument("--port",  type=int,   default=5000)
args, _ = parser.parse_known_args()

app   = Flask(__name__)
model = None

CLASS_COLORS = {
    "fire":  (0,   60,  255),
    "smoke": (180, 180, 180),
}
DEFAULT_COLOR = (0, 200, 0)

# ─── HTML ─────────────────────────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="kk">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>🔥 Өт пен түтін детекциясы</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: #0d0d0d; color: #f0f0f0;
    min-height: 100vh; display: flex; flex-direction: column; align-items: center;
  }
  header {
    width: 100%; padding: 20px 40px;
    background: linear-gradient(135deg, #1a0000, #3d0000);
    border-bottom: 2px solid #ff3300;
    display: flex; align-items: center; gap: 14px;
  }
  header h1 { font-size: 1.6rem; font-weight: 700; }
  header .sub { font-size: .8rem; color: #ff9966; margin-top: 2px; }

  .tabs {
    display: flex; gap: 0; margin: 28px 0 0 0;
    border-bottom: 2px solid #2e2e2e; width: 100%; max-width: 1100px; padding: 0 24px;
  }
  .tab {
    padding: 10px 28px; cursor: pointer; font-weight: 600; font-size: .95rem;
    color: #777; border-bottom: 3px solid transparent; margin-bottom: -2px;
    transition: color .2s, border-color .2s;
  }
  .tab.active { color: #ff6633; border-color: #ff3300; }
  .tab:hover  { color: #ccc; }

  .tab-content { display: none; width: 100%; max-width: 1100px; padding: 24px; }
  .tab-content.active { display: block; }

  .container { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
  @media (max-width: 720px) { .container { grid-template-columns: 1fr; } }

  .panel {
    background: #1a1a1a; border: 1px solid #2e2e2e;
    border-radius: 16px; padding: 24px;
  }
  .panel h2 {
    font-size: .9rem; font-weight: 600; color: #ff6633;
    margin-bottom: 16px; text-transform: uppercase; letter-spacing: .05em;
  }

  #dropzone {
    border: 2px dashed #444; border-radius: 12px;
    padding: 36px 20px; text-align: center; cursor: pointer; position: relative;
    transition: border-color .2s, background .2s;
  }
  #dropzone:hover, #dropzone.drag-over { border-color: #ff3300; background: #1f0000; }
  #dropzone input[type=file] { position: absolute; inset: 0; opacity: 0; cursor: pointer; }
  #dropzone .icon { font-size: 2.5rem; margin-bottom: 8px; }
  #dropzone p { color: #888; font-size: .85rem; }
  #dropzone p strong { color: #ccc; }

  #preview-wrap { margin-top: 16px; display: none; }
  #preview-img  { width: 100%; border-radius: 10px; border: 1px solid #333; }
  #file-name    { margin-top: 6px; font-size: .75rem; color: #777; text-align: center; }

  label.ctrl-label { font-size: .78rem; color: #999; display: block; margin: 14px 0 5px; }
  input[type=range] { width: 100%; accent-color: #ff3300; }
  .conf-val { color: #ff9966; font-weight: 600; }

  .btn-primary {
    margin-top: 18px; width: 100%; padding: 13px;
    background: linear-gradient(135deg, #cc0000, #ff4400);
    color: #fff; font-size: .95rem; font-weight: 700;
    border: none; border-radius: 10px; cursor: pointer;
    transition: opacity .2s, transform .1s;
  }
  .btn-primary:hover   { opacity: .88; }
  .btn-primary:active  { transform: scale(.98); }
  .btn-primary:disabled { opacity: .4; cursor: not-allowed; }

  .btn-secondary {
    width: 100%; padding: 11px; margin-top: 10px;
    background: #1f1f1f; color: #ccc;
    border: 1px solid #444; border-radius: 10px; cursor: pointer;
    font-size: .88rem; transition: border-color .2s, color .2s;
  }
  .btn-secondary:hover { border-color: #ff3300; color: #fff; }
  .btn-secondary:disabled { opacity: .4; cursor: not-allowed; }

  .spinner {
    display: none; width: 32px; height: 32px;
    border: 3px solid #333; border-top-color: #ff3300;
    border-radius: 50%; animation: spin .8s linear infinite;
    margin: 16px auto 0;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  #result-img-wrap { display: none; }
  #result-img { width: 100%; border-radius: 10px; border: 1px solid #333; }

  .badge-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
  .badge { padding: 5px 12px; border-radius: 20px; font-size: .82rem; font-weight: 700; }
  .badge-fire  { background: #4d0000; color: #ff4422; border: 1px solid #ff3300; }
  .badge-smoke { background: #1c1c1c; color: #aaa;    border: 1px solid #555; }
  .badge-safe  { background: #002200; color: #44cc66; border: 1px solid #339944; }

  .stats { margin-top: 14px; }
  .stat-row {
    display: flex; justify-content: space-between;
    padding: 5px 0; border-bottom: 1px solid #222; font-size: .82rem;
  }
  .stat-row span:last-child { color: #ff9966; font-weight: 600; }

  #alert-banner {
    display: none; margin-top: 14px; padding: 12px 16px;
    border-radius: 10px; font-weight: 700; font-size: .95rem; text-align: center;
  }
  .alert-fire { background: #3d0000; color: #ff3300; border: 1px solid #ff3300; }
  .alert-safe { background: #002200; color: #44cc66; border: 1px solid #339944; }
  .time-label { font-size: .72rem; color: #555; margin-top: 8px; text-align: right; }

  .stream-wrap {
    position: relative; background: #111; border-radius: 12px;
    overflow: hidden; border: 1px solid #333; min-height: 260px;
    display: flex; align-items: center; justify-content: center;
  }
  #stream-img { width: 100%; display: none; border-radius: 12px; }
  .stream-placeholder { text-align: center; color: #555; padding: 40px 20px; }
  .stream-placeholder .icon { font-size: 3rem; margin-bottom: 10px; }

  .live-badge {
    display: none; position: absolute; top: 10px; left: 10px;
    background: #cc0000; color: #fff; font-size: .72rem; font-weight: 700;
    padding: 3px 10px; border-radius: 20px;
    animation: blink 1.2s ease-in-out infinite;
  }
  @keyframes blink { 0%,100%{opacity:1} 50%{opacity:.3} }

  #stream-alert {
    display: none; position: absolute; bottom: 10px; left: 10px; right: 10px;
    padding: 10px 14px; border-radius: 8px;
    font-weight: 700; font-size: .9rem; text-align: center;
  }

  select.cam-select {
    width: 100%; padding: 8px 10px; margin-top: 8px;
    background: #1a1a1a; color: #ccc; border: 1px solid #444;
    border-radius: 8px; font-size: .85rem; outline: none;
  }
  select.cam-select:focus { border-color: #ff3300; }
</style>
</head>
<body>

<header>
  <div style="font-size:2rem">🔥</div>
  <div>
    <h1>Өт детекциясы AI</h1>
    <div class="sub">YOLOv8 — Ерте өт пен түтін анықтау жүйесі</div>
  </div>
</header>

<div class="tabs">
  <div class="tab active" onclick="switchTab('photo')">📷 Сурет</div>
  <div class="tab"        onclick="switchTab('stream')">🎥 Камера (нақты уақыт)</div>
</div>

<!-- ФОТО -->
<div class="tab-content active" id="tab-photo">
  <div class="container">
    <div class="panel">
      <h2>📁 Суретті жүктеу</h2>
      <div id="dropzone">
        <input type="file" id="file-input" accept="image/*">
        <div class="icon">🖼️</div>
        <p><strong>Файлды сүйреп әнетіңіз</strong> немесе таңдау үшін басыңыз</p>
        <p>PNG, JPG, JPEG, WEBP</p>
      </div>
      <div id="preview-wrap">
        <img id="preview-img" src="" alt="preview">
        <p id="file-name"></p>
      </div>
      <label class="ctrl-label">Сенім деңгейі: <span class="conf-val" id="conf-label">0.35</span></label>
      <input type="range" id="conf-slider" min="0.10" max="0.90" step="0.05" value="0.35">
      <button class="btn-primary" id="btn-detect" disabled>🔍 Талдау</button>
      <div class="spinner" id="spinner"></div>
    </div>
    <div class="panel">
      <h2>📊 Нәтиже</h2>
      <div id="result-img-wrap"><img id="result-img" src="" alt="result"></div>
      <div id="alert-banner"></div>
      <div class="badge-row" id="badges"></div>
      <div class="stats" id="stats" style="display:none">
        <div class="stat-row"><span>Анықталған объектілер</span><span id="s-count">—</span></div>
        <div class="stat-row"><span>Өт (fire)</span>       <span id="s-fire">—</span></div>
        <div class="stat-row"><span>Түтін (smoke)</span>        <span id="s-smoke">—</span></div>
        <div class="stat-row"><span>Макс. сенім</span>  <span id="s-conf">—</span></div>
        <div class="stat-row"><span>Өндеу уақыты</span>    <span id="s-time">—</span></div>
      </div>
      <p class="time-label" id="ts"></p>
    </div>
  </div>
</div>

<!-- СТРИМ -->
<div class="tab-content" id="tab-stream">
  <div class="container">
    <div class="panel">
      <h2>⚙️ Камераны басқару</h2>
      <label class="ctrl-label">Видео көзі:</label>
      <select class="cam-select" id="cam-source">
        <option value="0">Камера 0 (ішінде орнатылған)</option>
        <option value="1">Камера 1 (сыртқы)</option>
        <option value="2">Камера 2</option>
      </select>
      <label class="ctrl-label">Сенім деңгейі: <span class="conf-val" id="stream-conf-label">0.35</span></label>
      <input type="range" id="stream-conf-slider" min="0.10" max="0.90" step="0.05" value="0.35">
      <button class="btn-primary" id="btn-stream-toggle" onclick="toggleStream()">▶ Анықтауды бастау</button>
      <button class="btn-secondary" id="btn-snapshot" onclick="takeSnapshot()" disabled>📸 Скриншотты сақтау</button>

      <div class="stats" id="stream-stats-box" style="display:none;margin-top:20px">
        <div class="stat-row"><span>Өт (fire)</span>       <span id="ss-fire">—</span></div>
        <div class="stat-row"><span>Түтін (smoke)</span>        <span id="ss-smoke">—</span></div>
        <div class="stat-row"><span>Макс. сенім</span>  <span id="ss-conf">—</span></div>
        <div class="stat-row"><span>Қорытындыға түсу уақыты</span>    <span id="ss-time">—</span></div>
        <div class="stat-row"><span>FPS</span>                <span id="ss-fps">—</span></div>
      </div>
    </div>

    <div class="panel">
      <h2>🎥 Видео ағыны</h2>
      <div class="stream-wrap" id="stream-wrap">
        <div class="stream-placeholder" id="stream-placeholder">
          <div class="icon">📷</div>
          <p>«Анықтауды бастау» түймесін басыңыз<br>камерадан талдауды бастау үшін</p>
        </div>
        <img id="stream-img" src="" alt="stream">
        <div class="live-badge" id="live-badge">● LIVE</div>
        <div id="stream-alert"></div>
      </div>
    </div>
  </div>
</div>

<script>
function switchTab(name) {
  document.querySelectorAll('.tab').forEach((t, i) => {
    t.classList.toggle('active', (i===0 && name==='photo') || (i===1 && name==='stream'));
  });
  document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (name !== 'stream' && streamRunning) stopStream();
}

// Қазақ тілінің өндеулері

// ── ФОТО ──────────────────────────────────────────────────────────────────────
const dropzone    = document.getElementById('dropzone');
const fileInput   = document.getElementById('file-input');
const previewWrap = document.getElementById('preview-wrap');
const previewImg  = document.getElementById('preview-img');
const fileName    = document.getElementById('file-name');
const btnDetect   = document.getElementById('btn-detect');
const spinner     = document.getElementById('spinner');
const confSlider  = document.getElementById('conf-slider');
const confLabel   = document.getElementById('conf-label');
let selectedFile  = null;

dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('drag-over'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag-over'));
dropzone.addEventListener('drop', e => {
  e.preventDefault(); dropzone.classList.remove('drag-over');
  if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => { if (fileInput.files[0]) loadFile(fileInput.files[0]); });
confSlider.addEventListener('input', () => confLabel.textContent = parseFloat(confSlider.value).toFixed(2));

function loadFile(file) {
  selectedFile = file;
  previewImg.src = URL.createObjectURL(file);
  fileName.textContent = file.name;
  previewWrap.style.display = 'block';
  btnDetect.disabled = false;
}

btnDetect.addEventListener('click', () => { if (selectedFile) detectPhoto(selectedFile); });

async function detectPhoto(file) {
  btnDetect.disabled = true;
  spinner.style.display = 'block';
  clearResult();
  const fd = new FormData();
  fd.append('file', file);
  fd.append('conf', confSlider.value);
  try {
    const res  = await fetch('/detect', { method: 'POST', body: fd });
    const data = await res.json();
    if (data.error) { alert('Қате: ' + data.error); return; }
    showResult(data);
  } catch(e) { alert('Қате: ' + e); }
  finally { btnDetect.disabled = false; spinner.style.display = 'none'; }
}

function clearResult() {
  document.getElementById('result-img-wrap').style.display = 'none';
  document.getElementById('alert-banner').style.display = 'none';
  document.getElementById('badges').innerHTML = '';
  document.getElementById('stats').style.display = 'none';
}

function showResult(data) {
  document.getElementById('result-img').src = 'data:image/jpeg;base64,' + data.image_b64;
  document.getElementById('result-img-wrap').style.display = 'block';
  const banner = document.getElementById('alert-banner');
  banner.textContent   = data.fire_detected ? '🔥 ҚАУІПСІЗДІК! Өт / түтін анықталды!' : '✅ Мәселе жоқ.';
  banner.className     = data.fire_detected ? 'alert-fire' : 'alert-safe';
  banner.style.display = 'block';
  const br = document.getElementById('badges');
  if (data.fire_count  > 0) br.innerHTML += `<span class="badge badge-fire">🔥 Fire ×${data.fire_count}</span>`;
  if (data.smoke_count > 0) br.innerHTML += `<span class="badge badge-smoke">💨 Smoke ×${data.smoke_count}</span>`;
  if (!data.fire_detected)  br.innerHTML += `<span class="badge badge-safe">✅ Safe</span>`;
  document.getElementById('s-count').textContent = data.total_detections;
  document.getElementById('s-fire').textContent  = data.fire_count;
  document.getElementById('s-smoke').textContent = data.smoke_count;
  document.getElementById('s-conf').textContent  = data.max_conf ? (data.max_conf*100).toFixed(1)+'%' : '—';
  document.getElementById('s-time').textContent  = data.inference_ms + ' мс';
  document.getElementById('stats').style.display = 'block';
  document.getElementById('ts').textContent = 'Талдау орындалды: ' + new Date().toLocaleString('kk');
}

// ── СТРИМ ─────────────────────────────────────────────────────────────────────
let streamRunning  = false;
let streamInterval = null;
let fpsCounter     = 0;
let fpsTimer       = null;
let currentConf    = 0.35;

const streamConfSlider = document.getElementById('stream-conf-slider');
const streamConfLabel  = document.getElementById('stream-conf-label');
streamConfSlider.addEventListener('input', () => {
  currentConf = parseFloat(streamConfSlider.value);
  streamConfLabel.textContent = currentConf.toFixed(2);
});

async function toggleStream() {
  if (streamRunning) { stopStream(); return; }
  const camId = parseInt(document.getElementById('cam-source').value);
  currentConf = parseFloat(streamConfSlider.value);

  document.getElementById('btn-stream-toggle').textContent = '⏳ Бастау...';
  document.getElementById('btn-stream-toggle').disabled = true;

  const res  = await fetch('/stream/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ cam_id: camId, conf: currentConf })
  });
  const data = await res.json();

  document.getElementById('btn-stream-toggle').disabled = false;

  if (data.error) {
    alert('Камераны бастау қатесі: ' + data.error);
    document.getElementById('btn-stream-toggle').textContent = '▶ Анықтауды бастау';
    return;
  }

  streamRunning = true;
  document.getElementById('btn-stream-toggle').textContent = '⏹ Тоқтату';
  document.getElementById('btn-snapshot').disabled = false;
  document.getElementById('stream-placeholder').style.display = 'none';
  document.getElementById('stream-img').style.display = 'block';
  document.getElementById('live-badge').style.display = 'block';
  document.getElementById('stream-stats-box').style.display = 'block';

  streamInterval = setInterval(fetchFrame, 150);
  fpsCounter = 0;
  fpsTimer = setInterval(() => {
    document.getElementById('ss-fps').textContent = fpsCounter + ' fps';
    fpsCounter = 0;
  }, 1000);
}

function stopStream() {
  streamRunning = false;
  clearInterval(streamInterval);
  clearInterval(fpsTimer);
  fetch('/stream/stop', { method: 'POST' });
  document.getElementById('btn-stream-toggle').textContent = '▶ Анықтауды бастау';
  document.getElementById('btn-snapshot').disabled = true;
  document.getElementById('stream-img').style.display = 'none';
  document.getElementById('stream-placeholder').style.display = 'block';
  document.getElementById('live-badge').style.display = 'none';
  document.getElementById('stream-alert').style.display = 'none';
  document.getElementById('stream-stats-box').style.display = 'none';
}

async function fetchFrame() {
  if (!streamRunning) return;
  try {
    const res  = await fetch(`/stream/frame?conf=${currentConf}`);
    if (!res.ok) return;
    const data = await res.json();
    if (data.frame_b64) {
      document.getElementById('stream-img').src = 'data:image/jpeg;base64,' + data.frame_b64;
      fpsCounter++;
    }
    document.getElementById('ss-fire').textContent  = data.fire_count  ?? '—';
    document.getElementById('ss-smoke').textContent = data.smoke_count ?? '—';
    document.getElementById('ss-conf').textContent  = data.max_conf ? (data.max_conf*100).toFixed(1)+'%' : '—';
    document.getElementById('ss-time').textContent  = (data.inference_ms ?? '—') + ' мс';
    const sa = document.getElementById('stream-alert');
    if (data.fire_detected) {
      sa.textContent   = '🔥 ҚАУІПСІЗДІК! Өт / түтін анықталды!';
      sa.style.cssText = 'display:block;background:#3d0000;color:#ff3300;border:1px solid #ff3300;padding:10px 14px;border-radius:8px;font-weight:700;text-align:center;position:absolute;bottom:10px;left:10px;right:10px;';
    } else {
      sa.style.display = 'none';
    }
  } catch(e) { /* игнорируем */ }
}

function takeSnapshot() {
  const img = document.getElementById('stream-img');
  if (!img.src || img.src === window.location.href) return;
  const a = document.createElement('a');
  a.href     = img.src;
  a.download = 'snapshot_' + new Date().toISOString().replace(/[:.]/g, '-') + '.jpg';
  a.click();
}
</script>
</body>
</html>
"""

# ─── МОДЕЛЬ ───────────────────────────────────────────────────────────────────
def get_model():
    global model
    if model is None:
        mp = Path(args.model)
        if not mp.exists():
            raise FileNotFoundError(f"Модель не найдена: {mp.resolve()}")
        print(f"[INFO] Загружаем модель: {mp}")
        model = YOLO(str(mp))
    return model


def annotate_frame(frame, conf_threshold):
    mdl = get_model()
    t0  = time.perf_counter()
    results = mdl.predict(frame, conf=conf_threshold, verbose=False)[0]
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    fire_count = smoke_count = 0
    max_conf_val = 0.0
    annotated = frame.copy()

    for box in results.boxes:
        cls_id   = int(box.cls[0])
        conf_val = float(box.conf[0])
        cls_name = mdl.names.get(cls_id, str(cls_id)).lower()
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)
        label = f"{cls_name} {conf_val:.0%}"
        max_conf_val = max(max_conf_val, conf_val)
        if "fire"  in cls_name: fire_count  += 1
        elif "smoke" in cls_name: smoke_count += 1
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(annotated, (x1, y1-th-8), (x1+tw+4, y1), color, -1)
        cv2.putText(annotated, label, (x1+2, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    total = fire_count + smoke_count
    return annotated, {
        "fire_count": fire_count, "smoke_count": smoke_count,
        "total": total, "fire_detected": total > 0,
        "max_conf": round(max_conf_val, 4) if total > 0 else None,
        "inference_ms": elapsed_ms,
    }


# ─── СТРИМ-БУФЕР ──────────────────────────────────────────────────────────────
_frame_lock      = threading.Lock()
_last_frame      = None
_last_stats      = {}
_cap             = None
_capture_running = False


def _capture_loop(cam_id: int, conf: float):
    global _cap, _last_frame, _last_stats, _capture_running

    # Пробуем открыть камеру (CAP_DSHOW быстрее на Windows)
    _cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
    if not _cap.isOpened():
        _cap = cv2.VideoCapture(cam_id)
    _cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    _cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while _capture_running:
        ret, frame = _cap.read()
        if not ret:
            time.sleep(0.05)
            continue
        annotated, stats = annotate_frame(frame, conf)
        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with _frame_lock:
            _last_frame = buf.tobytes()
            _last_stats = stats

    _cap.release()
    _cap = None


# ─── FLASK ROUTES ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/detect", methods=["POST"])
def detect():
    if "file" not in request.files:
        return jsonify({"error": "Файл құрылмады"}), 400
    file = request.files["file"]
    conf = float(request.form.get("conf", args.conf))
    nparr = np.frombuffer(file.read(), np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Суретті декодтау сәтсіз болды"}), 400
    try:
        annotated, stats = annotate_frame(img, conf)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 500
    _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return jsonify({**stats, "total_detections": stats["total"],
                    "image_b64": base64.b64encode(buf.tobytes()).decode()})


@app.route("/stream/start", methods=["POST"])
def stream_start():
    global _capture_running
    data   = request.get_json(force=True)
    cam_id = int(data.get("cam_id", 0))
    conf   = float(data.get("conf", args.conf))

    if _capture_running:
        return jsonify({"status": "already running"})

    _capture_running = True
    t = threading.Thread(target=_capture_loop, args=(cam_id, conf), daemon=True)
    t.start()

    # ждём первый кадр до 4 секунд
    for _ in range(40):
        with _frame_lock:
            if _last_frame:
                return jsonify({"status": "ok"})
        time.sleep(0.1)

    _capture_running = False
    return jsonify({"error": "Камера ашылмады. Камера индексін тексеріңіз."}), 500


@app.route("/stream/stop", methods=["POST"])
def stream_stop():
    global _capture_running
    _capture_running = False
    return jsonify({"status": "stopped"})


@app.route("/stream/frame")
def stream_frame():
    with _frame_lock:
        frame_bytes = _last_frame
        stats       = dict(_last_stats)
    if not frame_bytes:
        return jsonify({"error": "кадр жоқ"}), 503
    return jsonify({**stats, "frame_b64": base64.b64encode(frame_bytes).decode()})


if __name__ == "__main__":
    print(f"🔥 Өт анықтау веб-қосымшасы")
    print(f"   Модель : {args.model}")
    print(f"   URL    : http://localhost:{args.port}")
    print(f"   Сенім  : {args.conf}\n")
    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)