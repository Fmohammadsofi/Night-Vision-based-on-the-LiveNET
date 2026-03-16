"""
LIVENet Web Interface — Flask app for testing dark image enhancement.

Usage:
    pip install flask
    python app.py
    Open http://localhost:5000
"""

import os
import io
import base64
import sys

import torch
import torchvision.transforms as T
from PIL import Image
from flask import Flask, request, jsonify, render_template_string

# Add parent directory to path so we can import model
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import LIVENet

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
CKPT_PATH = os.environ.get('CKPT_PATH', 'C:/Users/kim/Desktop/CAIM Lab/Night Vision/checkpoints/best.pth') #C:\Users\kim\Desktop\CAIM Lab\Night Vision\checkpoints\best.pth
BASE_CH   = int(os.environ.get('BASE_CH', 32))
LSDB_RANK = int(os.environ.get('LSDB_RANK', 32))
MAX_DIM   = 1024   # resize large images to avoid OOM

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ─────────────────────────────────────────────────────────────────────────────
# Load model once at startup
# ─────────────────────────────────────────────────────────────────────────────
print(f"Loading LIVENet from: {CKPT_PATH}")
print(f"Device: {device}")

model = LIVENet(base_ch=BASE_CH, lsdb_rank=LSDB_RANK).to(device)
ckpt  = torch.load(CKPT_PATH, map_location=device)
model.load_state_dict(ckpt.get('model', ckpt))
model.eval()
print("Model loaded successfully!")

# ─────────────────────────────────────────────────────────────────────────────
# Inference helper
# ─────────────────────────────────────────────────────────────────────────────

def enhance(pil_img: Image.Image):
    """Run LIVENet on a PIL image, return enhanced PIL image + intermediates."""
    # Resize if too large
    w, h = pil_img.size
    if max(w, h) > MAX_DIM:
        scale = MAX_DIM / max(w, h)
        pil_img = pil_img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    to_tensor = T.ToTensor()
    img_t = to_tensor(pil_img).unsqueeze(0).to(device)   # (1,3,H,W)

    with torch.no_grad():
        preds = model(img_t)

    def to_pil(t, mode='RGB'):
        t = t.squeeze(0).cpu().clamp(0, 1)
        if t.shape[0] == 1:
            t = t.repeat(3, 1, 1)
        return T.ToPILImage()(t)

    return {
        'enhanced':     to_pil(preds['enhanced']),
        'gray':         to_pil(preds['gray']),
        'trans_map':    to_pil(preds['trans_map']),
        'coarse_rgb':   to_pil(preds['coarse_rgb']),
        'denoised_rgb': to_pil(preds['denoised_rgb']),
    }


def pil_to_b64(img: Image.Image, fmt='PNG') -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


# ─────────────────────────────────────────────────────────────────────────────
# HTML template (single-file, no external files needed)
# ─────────────────────────────────────────────────────────────────────────────

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LIVENet — Night Vision Enhancer</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

  :root {
    --bg:       #080c12;
    --surface:  #0e1420;
    --border:   #1c2535;
    --accent:   #00e5ff;
    --accent2:  #7b61ff;
    --text:     #e2e8f0;
    --muted:    #64748b;
    --success:  #00e5a0;
    --danger:   #ff4d6d;
    --glow:     0 0 30px rgba(0,229,255,0.15);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Syne', sans-serif;
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* Background grid */
  body::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
      linear-gradient(rgba(0,229,255,0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,229,255,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
  }

  .container {
    position: relative;
    z-index: 1;
    max-width: 1200px;
    margin: 0 auto;
    padding: 0 24px 80px;
  }

  /* ── Header ── */
  header {
    padding: 48px 0 40px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 48px;
    display: flex;
    align-items: center;
    gap: 20px;
  }

  .logo-icon {
    width: 48px; height: 48px;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 22px;
    box-shadow: var(--glow);
    flex-shrink: 0;
  }

  .header-text h1 {
    font-size: 28px;
    font-weight: 800;
    letter-spacing: -0.5px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }

  .header-text p {
    color: var(--muted);
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    margin-top: 4px;
  }

  .device-badge {
    margin-left: auto;
    padding: 6px 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 100px;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: var(--accent);
    display: flex; align-items: center; gap: 6px;
  }

  .device-badge::before {
    content: '';
    width: 7px; height: 7px;
    background: var(--success);
    border-radius: 50%;
    box-shadow: 0 0 6px var(--success);
    animation: pulse 2s infinite;
  }

  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
  }

  /* ── Upload Zone ── */
  .upload-zone {
    border: 2px dashed var(--border);
    border-radius: 16px;
    padding: 60px 40px;
    text-align: center;
    cursor: pointer;
    transition: all 0.3s ease;
    background: var(--surface);
    position: relative;
    overflow: hidden;
  }

  .upload-zone:hover, .upload-zone.drag-over {
    border-color: var(--accent);
    box-shadow: var(--glow), inset 0 0 40px rgba(0,229,255,0.03);
  }

  .upload-zone input {
    position: absolute; inset: 0;
    opacity: 0; cursor: pointer; width: 100%; height: 100%;
  }

  .upload-icon {
    font-size: 48px;
    margin-bottom: 16px;
    display: block;
    filter: grayscale(0.5);
  }

  .upload-zone h3 {
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 8px;
  }

  .upload-zone p {
    color: var(--muted);
    font-size: 14px;
    font-family: 'Space Mono', monospace;
  }

  /* ── Enhance Button ── */
  .btn-enhance {
    width: 100%;
    margin-top: 20px;
    padding: 16px;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    color: #000;
    border: none;
    border-radius: 12px;
    font-family: 'Syne', sans-serif;
    font-size: 16px;
    font-weight: 800;
    letter-spacing: 1px;
    cursor: pointer;
    transition: all 0.3s ease;
    text-transform: uppercase;
    display: none;
  }

  .btn-enhance:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 30px rgba(0,229,255,0.3);
  }

  .btn-enhance:active { transform: translateY(0); }
  .btn-enhance:disabled {
    opacity: 0.5;
    cursor: not-allowed;
    transform: none;
  }

  /* ── Progress ── */
  .progress-bar {
    display: none;
    margin-top: 16px;
    height: 4px;
    background: var(--border);
    border-radius: 2px;
    overflow: hidden;
  }

  .progress-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    border-radius: 2px;
    animation: progress-anim 1.5s ease-in-out infinite;
    width: 40%;
  }

  @keyframes progress-anim {
    0%   { transform: translateX(-100%); }
    100% { transform: translateX(350%); }
  }

  /* ── Results ── */
  .results { display: none; margin-top: 48px; }

  .results-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 24px;
  }

  .results-header h2 {
    font-size: 22px;
    font-weight: 800;
  }

  .btn-download {
    padding: 10px 20px;
    background: transparent;
    border: 1px solid var(--accent);
    color: var(--accent);
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    cursor: pointer;
    transition: all 0.2s;
    text-decoration: none;
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }

  .btn-download:hover {
    background: var(--accent);
    color: #000;
  }

  /* ── Comparison Slider ── */
  .comparison-wrap {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
    margin-bottom: 32px;
  }

  .comparison-label {
    padding: 16px 20px;
    border-bottom: 1px solid var(--border);
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 2px;
    display: flex;
    justify-content: space-between;
  }

  .comparison-label span { color: var(--accent); }

  .slider-container {
    position: relative;
    cursor: col-resize;
    user-select: none;
    overflow: hidden;
    max-height: 500px;
  }

  .slider-container img {
    display: block;
    width: 100%;
    height: auto;
    max-height: 500px;
    object-fit: contain;
    background: #000;
  }

  .slider-overlay {
    position: absolute;
    top: 0; left: 0;
    width: 50%;
    height: 100%;
    overflow: hidden;
    border-right: 2px solid var(--accent);
  }

  .slider-overlay img {
    position: absolute;
    top: 0; left: 0;
    width: 200%;  /* trick: double width so right half shows original full image */
    max-height: none;
  }

  .slider-handle {
    position: absolute;
    top: 50%; left: 50%;
    transform: translate(-50%, -50%);
    width: 40px; height: 40px;
    background: var(--accent);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px;
    color: #000;
    box-shadow: 0 0 20px rgba(0,229,255,0.5);
    pointer-events: none;
    z-index: 10;
  }

  .slider-line {
    position: absolute;
    top: 0;
    left: 50%;
    transform: translateX(-50%);
    width: 2px;
    height: 100%;
    background: var(--accent);
    pointer-events: none;
    z-index: 9;
  }

  /* ── Intermediates Grid ── */
  .section-title {
    font-size: 14px;
    font-family: 'Space Mono', monospace;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 16px;
  }

  .intermediates-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 16px;
    margin-bottom: 48px;
  }

  .inter-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    transition: all 0.2s;
  }

  .inter-card:hover {
    border-color: var(--accent2);
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(123,97,255,0.15);
  }

  .inter-card img {
    width: 100%;
    aspect-ratio: 4/3;
    object-fit: cover;
    display: block;
    background: #000;
  }

  .inter-card-label {
    padding: 10px 14px;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    border-top: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .inter-card-label::before {
    content: '';
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--accent2);
    flex-shrink: 0;
  }

  /* ── Error ── */
  .error-box {
    display: none;
    margin-top: 16px;
    padding: 14px 18px;
    background: rgba(255,77,109,0.1);
    border: 1px solid rgba(255,77,109,0.3);
    border-radius: 8px;
    color: var(--danger);
    font-family: 'Space Mono', monospace;
    font-size: 12px;
  }

  /* ── Preview ── */
  #preview-wrap {
    display: none;
    margin-top: 20px;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--border);
    max-height: 300px;
  }

  #preview-img {
    width: 100%;
    max-height: 300px;
    object-fit: contain;
    background: #000;
    display: block;
  }

  /* ── Responsive ── */
  @media (max-width: 600px) {
    .intermediates-grid { grid-template-columns: 1fr 1fr; }
    header { flex-wrap: wrap; }
    .device-badge { margin-left: 0; }
  }
</style>
</head>
<body>
<div class="container">

  <!-- Header -->
  <header>
    <div class="logo-icon">🌙</div>
    <div class="header-text">
      <h1>LIVENet</h1>
      <p>Low-Light Image Enhancement · WACV 2024</p>
    </div>
    <div class="device-badge" id="device-badge">{{ device }}</div>
  </header>

  <!-- Upload -->
  <div class="upload-zone" id="drop-zone">
    <input type="file" id="file-input" accept="image/*">
    <span class="upload-icon">🌑</span>
    <h3>Drop a dark image here</h3>
    <p>PNG · JPG · BMP · TIFF &nbsp;|&nbsp; Any resolution</p>
  </div>

  <!-- Preview -->
  <div id="preview-wrap">
    <img id="preview-img" src="" alt="Input preview">
  </div>

  <!-- Enhance button -->
  <button class="btn-enhance" id="btn-enhance" onclick="runEnhance()">
    ⚡ Enhance Image
  </button>

  <!-- Progress -->
  <div class="progress-bar" id="progress">
    <div class="progress-fill"></div>
  </div>

  <!-- Error -->
  <div class="error-box" id="error-box"></div>

  <!-- Results -->
  <div class="results" id="results">

    <div class="results-header">
      <h2>Enhancement Results</h2>
      <a id="download-btn" href="#" download="enhanced.png" class="btn-download">
        ⬇ Download Enhanced
      </a>
    </div>

    <!-- Before / After slider -->
    <div class="comparison-wrap">
      <div class="comparison-label">
        <span>◀ Original (Dark)</span>
        <span>Enhanced ▶</span>
      </div>
      <div class="slider-container" id="slider-container">
        <img id="result-img" src="" alt="Enhanced">
        <div class="slider-overlay" id="slider-overlay">
          <img id="original-overlay" src="" alt="Original">
        </div>
        <div class="slider-line" id="slider-line"></div>
        <div class="slider-handle" id="slider-handle">⇔</div>
      </div>
    </div>

    <!-- Intermediates -->
    <div class="section-title">Pipeline Intermediates</div>
    <div class="intermediates-grid">
      <div class="inter-card">
        <img id="gray-img" src="" alt="Grayscale">
        <div class="inter-card-label">Grayscale Pred (GSIP)</div>
      </div>
      <div class="inter-card">
        <img id="trans-img" src="" alt="Transmission">
        <div class="inter-card-label">Transmission Map</div>
      </div>
      <div class="inter-card">
        <img id="coarse-img" src="" alt="Coarse">
        <div class="inter-card-label">Coarse Map (ASM)</div>
      </div>
      <div class="inter-card">
        <img id="denoised-img" src="" alt="Denoised">
        <div class="inter-card-label">Denoised (YCbCr)</div>
      </div>
    </div>

  </div><!-- /results -->
</div><!-- /container -->

<script>
  // ── File input & drag-drop ────────────────────────────────────────────────
  const dropZone   = document.getElementById('drop-zone');
  const fileInput  = document.getElementById('file-input');
  const btnEnhance = document.getElementById('btn-enhance');
  const previewWrap= document.getElementById('preview-wrap');
  const previewImg = document.getElementById('preview-img');
  let   currentFile= null;

  dropZone.addEventListener('dragover',  e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const f = e.dataTransfer.files[0];
    if (f && f.type.startsWith('image/')) loadFile(f);
  });

  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) loadFile(fileInput.files[0]);
  });

  function loadFile(file) {
    currentFile = file;
    const reader = new FileReader();
    reader.onload = e => {
      previewImg.src = e.target.result;
      previewWrap.style.display = 'block';
      btnEnhance.style.display  = 'block';
      document.getElementById('results').style.display = 'none';
      document.getElementById('error-box').style.display = 'none';
    };
    reader.readAsDataURL(file);
  }

  // ── Run enhancement ───────────────────────────────────────────────────────
  async function runEnhance() {
    if (!currentFile) return;

    btnEnhance.disabled = true;
    btnEnhance.textContent = '⏳ Enhancing...';
    document.getElementById('progress').style.display = 'block';
    document.getElementById('error-box').style.display = 'none';
    document.getElementById('results').style.display = 'none';

    const formData = new FormData();
    formData.append('image', currentFile);

    try {
      const resp = await fetch('/enhance', { method: 'POST', body: formData });
      const data = await resp.json();

      if (!resp.ok || data.error) throw new Error(data.error || 'Server error');

      // Populate results
      const enhanced = 'data:image/png;base64,' + data.enhanced;
      const original = previewImg.src;

      document.getElementById('result-img').src      = enhanced;
      document.getElementById('original-overlay').src= original;
      document.getElementById('gray-img').src        = 'data:image/png;base64,' + data.gray;
      document.getElementById('trans-img').src       = 'data:image/png;base64,' + data.trans_map;
      document.getElementById('coarse-img').src      = 'data:image/png;base64,' + data.coarse_rgb;
      document.getElementById('denoised-img').src    = 'data:image/png;base64,' + data.denoised_rgb;

      document.getElementById('download-btn').href   = enhanced;
      document.getElementById('results').style.display = 'block';

      initSlider();

    } catch (err) {
      const box = document.getElementById('error-box');
      box.textContent = '⚠ ' + err.message;
      box.style.display = 'block';
    } finally {
      btnEnhance.disabled = false;
      btnEnhance.textContent = '⚡ Enhance Image';
      document.getElementById('progress').style.display = 'none';
    }
  }

  // ── Before/After comparison slider ───────────────────────────────────────
  function initSlider() {
    const container = document.getElementById('slider-container');
    const overlay   = document.getElementById('slider-overlay');
    const handle    = document.getElementById('slider-handle');
    const line      = document.getElementById('slider-line');
    let   dragging  = false;

    function setPos(x) {
      const rect = container.getBoundingClientRect();
      let pct = Math.max(0, Math.min(1, (x - rect.left) / rect.width));
      const pctPc = (pct * 100).toFixed(1) + '%';
      overlay.style.width = pctPc;
      handle.style.left   = pctPc;
      line.style.left     = pctPc;
    }

    container.addEventListener('mousedown',  e => { dragging = true; setPos(e.clientX); });
    container.addEventListener('touchstart', e => { dragging = true; setPos(e.touches[0].clientX); });
    window.addEventListener('mousemove',  e => { if (dragging) setPos(e.clientX); });
    window.addEventListener('touchmove',  e => { if (dragging) setPos(e.touches[0].clientX); });
    window.addEventListener('mouseup',    () => dragging = false);
    window.addEventListener('touchend',   () => dragging = false);

    // Start at 50%
    const rect = container.getBoundingClientRect();
    setPos(rect.left + rect.width * 0.5);
  }
</script>
</body>
</html>
"""

# ─────────────────────────────────────────────────────────────────────────────
# Flask routes
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024   # 50 MB max upload


@app.route('/')
def index():
    return render_template_string(HTML, device=str(device).upper())


@app.route('/enhance', methods=['POST'])
def enhance_route():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    try:
        pil_img = Image.open(file.stream).convert('RGB')
        results = enhance(pil_img)
        return jsonify({k: pil_to_b64(v) for k, v in results.items()})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*50)
    print("  LIVENet Web Interface")
    print("  Open: http://localhost:5000")
    print("="*50 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
