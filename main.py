"""
YOLOv11 Real-Time Object Detection — FastAPI WebSocket Backend
Optimised for maximum CPU FPS:
 - imgsz=320 inference (3-4× faster than 640 on CPU)
 - OpenCV pre-resize before YOLO (saves model resize time)
 - cv2.setNumThreads tuned for inference parallelism
 - Frame-drop: always infer on newest frame only
 - Pre-allocated JPEG encode buffer (quality=72 for speed)
 - Passthrough mode skips inference entirely
 - Adaptive async sender — zero busy-wait idle
"""

import asyncio
import base64
import json
import logging
import queue
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# Use all CPU cores for OpenCV operations (decode, resize, encode)
cv2.setNumThreads(0)   # 0 = auto-detect all cores


# ──────────────────────────────────────────────────────────────────────────────
# YOLO Worker  — one background thread, lock-free ring-buffer hand-off
# ──────────────────────────────────────────────────────────────────────────────
class YOLOWorker:
    """
    CPU-optimised performance
    ─────────────────────────
    • imgsz=320             → 3-4× faster inference vs 640 on CPU
    • Pre-resize in OpenCV    → YOLO skips its own resize step
    • Input  queue depth = 1  → always infer on the newest frame (no queue lag)
    • Output queue depth = 2  → minimal latency, newest result always wins
    • JPEG quality = 72       → fast encode, still visually good
    • Warm-up at imgsz=320    → JIT compiled at actual inference size
    • Stale frame threshold   → raised to 500ms on CPU (inference is slow)
    """

    LATENCY_THRESHOLD_MS = 800   # raised for CPU — inference takes ~500ms
    INPUT_QUEUE_DEPTH    = 1
    OUTPUT_QUEUE_DEPTH   = 2

    def __init__(self, model_path: str = "yolo11n.pt"):
        self.model_path       = model_path
        self.model: Optional[YOLO] = None
        self._in_q:  queue.Queue = queue.Queue(maxsize=self.INPUT_QUEUE_DEPTH)
        self._out_q: queue.Queue = queue.Queue(maxsize=self.OUTPUT_QUEUE_DEPTH)
        self._thread: Optional[threading.Thread] = None
        self._running = False

        self.fps_history: deque = deque(maxlen=60)
        self.conf_threshold: float = 0.40
        self.iou_threshold:  float = 0.45
        self.detection_enabled: bool = True

        # Pre-allocate encode params once
        self._encode_params = [cv2.IMWRITE_JPEG_QUALITY, 72]  # slightly lower = faster encode

    # ── lifecycle ──────────────────────────────────────────────────────────────
    def start(self):
        log.info(f"Loading YOLO model: {self.model_path}")
        self.model = YOLO(self.model_path)
        # warm-up at imgsz=320 — JIT compiles at the exact size we'll use
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        for _ in range(3):
            self.model(dummy, verbose=False, imgsz=320)
        log.info("YOLO model ready — warm-up done.")
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="yolo-worker")
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)

    # ── public API ─────────────────────────────────────────────────────────────
    def submit_frame(self, frame: np.ndarray, ts: float) -> bool:
        """
        Always replace queued frame with the newest one.
        Eliminates queue-lag that causes FPS to drop to 1.
        """
        try:
            self._in_q.get_nowait()   # drain stale frame
        except queue.Empty:
            pass
        try:
            self._in_q.put_nowait((frame, ts))
            return True
        except queue.Full:
            return False

    def get_result(self) -> Optional[dict]:
        try:
            return self._out_q.get_nowait()
        except queue.Empty:
            return None

    # ── worker loop ────────────────────────────────────────────────────────────
    def _loop(self):
        while self._running:
            try:
                frame, ts = self._in_q.get(timeout=0.5)
            except queue.Empty:
                continue

            lag_ms = (time.time() - ts) * 1000
            if lag_ms > self.LATENCY_THRESHOLD_MS:
                log.debug(f"Dropping stale frame ({lag_ms:.0f} ms lag)")
                continue

            t0 = time.perf_counter()

            if self.detection_enabled:
                # Pre-resize to 320×320 in OpenCV (faster than letting YOLO do it)
                small = cv2.resize(frame, (320, 320), interpolation=cv2.INTER_LINEAR)
                results = self.model(
                    small,
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    verbose=False,
                    imgsz=320,      # 3-4× faster than 640 on CPU
                )[0]
                # Plot on original frame size for crisp output
                annotated = results.plot(
                    line_width=1,   # thinner = faster draw
                    font_size=8,
                )
                dets = self._parse(results)
            else:
                # Skip inference entirely — passthrough at full speed
                annotated = frame
                dets = []

            elapsed = time.perf_counter() - t0
            self.fps_history.append(1.0 / max(elapsed, 1e-6))

            _, buf = cv2.imencode(".jpg", annotated, self._encode_params)
            b64    = base64.b64encode(buf).decode()

            payload = {
                "image":        b64,
                "detections":   dets,
                "fps":          round(sum(self.fps_history) / len(self.fps_history), 1),
                "inference_ms": round(elapsed * 1000, 1),
            }

            # Always make room for the newest result (evict oldest if full)
            try:
                self._out_q.put_nowait(payload)
            except queue.Full:
                try:
                    self._out_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._out_q.put_nowait(payload)
                except queue.Full:
                    pass

    @staticmethod
    def _parse(results) -> list[dict]:
        out = []
        if results.boxes is None:
            return out
        for box in results.boxes:
            cls_id = int(box.cls[0])
            out.append({
                "label":      results.names[cls_id],
                "confidence": round(float(box.conf[0]), 3),
                "bbox":       [int(v) for v in box.xyxy[0]],
            })
        return out


# ──────────────────────────────────────────────────────────────────────────────
# App
# ──────────────────────────────────────────────────────────────────────────────
worker = YOLOWorker("yolo11n.pt")


@asynccontextmanager
async def lifespan(app: FastAPI):
    worker.start()
    yield
    worker.stop()


app = FastAPI(title="YOLO Object Detection", lifespan=lifespan)
_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1.0" />
  <title>YOLO Vision Pro — Enterprise Object Detection</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <script src="https://unpkg.com/lucide@latest/dist/umd/lucide.js"></script>
  <style>
    :root {
      --primary: #f97316; /* Orange 500 */
      --primary-hover: #ea580c; /* Orange 600 */
      --bg: #ffffff;
      --surface: #ffffff;
      --border: #e5e7eb;
      --text: #09090b; /* Near Black */
      --text-muted: #52525b; /* Dark Gray */
      --emerald: #10b981;
      --red: #ef4444;
      
      /* Professional Easing */
      --ease-out-expo: cubic-bezier(0.16, 1, 0.3, 1);
      --ease-in-out-circ: cubic-bezier(0.85, 0, 0.15, 1);
    }

    * { font-family: 'Inter', sans-serif; box-sizing: border-box; margin: 0; padding: 0 }

    body {
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      overflow-x: hidden;
    }

    /* ── High-End Professional Animations ── */
    @keyframes slideUpFade {
      0% { opacity: 0; transform: translateY(40px); }
      100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes gradientShift {
      0% { background-position: 0% 50%; }
      50% { background-position: 100% 50%; }
      100% { background-position: 0% 50%; }
    }
    @keyframes scaleIn {
      0% { opacity: 0; transform: scale(0.95); }
      100% { opacity: 1; transform: scale(1); }
    }
    @keyframes lineGrow {
      0% { width: 0%; opacity: 0; }
      100% { width: 100%; opacity: 1; }
    }

    .bg-animated {
      background: linear-gradient(120deg, #ffffff 0%, #fff7ed 50%, #ffffff 100%);
      background-size: 200% 200%;
      animation: gradientShift 15s var(--ease-in-out-circ) infinite;
      position: fixed; inset: 0; z-index: -1;
    }

    .animated-panel {
      opacity: 0;
      animation: slideUpFade 0.8s var(--ease-out-expo) forwards;
    }
    .delay-1 { animation-delay: 0.1s; }
    .delay-2 { animation-delay: 0.2s; }
    .delay-3 { animation-delay: 0.3s; }
    .delay-4 { animation-delay: 0.4s; }

    /* ── Professional Panels & Cards ── */
    .glass-panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.05);
      transition: transform 0.5s var(--ease-out-expo), box-shadow 0.5s var(--ease-out-expo), border-color 0.5s var(--ease-out-expo);
    }
    .glass-panel.hover-effect:hover {
      transform: translateY(-4px);
      box-shadow: 0 20px 40px -15px rgba(249, 115, 22, 0.15);
      border-color: #fdba74; /* Orange 300 */
    }

    .service-card {
      background: #09090b; /* Black */
      color: #ffffff;
      border: 1px solid #27272a;
      border-radius: 16px;
      padding: 24px;
      transition: all 0.5s var(--ease-out-expo);
      position: relative;
      overflow: hidden;
    }
    .service-card::before {
      content: ''; position: absolute; top: 0; left: 0; width: 100%; height: 100%;
      background: linear-gradient(180deg, rgba(249, 115, 22, 0.1) 0%, transparent 100%);
      opacity: 0; transition: opacity 0.5s ease;
    }
    .service-card:hover {
      transform: translateY(-8px) scale(1.02);
      box-shadow: 0 20px 40px -10px rgba(249, 115, 22, 0.3);
      border-color: var(--primary);
    }
    .service-card:hover::before { opacity: 1; }

    /* ── Navigation ── */
    .nav-item {
      cursor: pointer;
      padding: 10px 18px;
      border-radius: 8px;
      color: var(--text-muted);
      font-weight: 600;
      font-size: 0.95rem;
      transition: all 0.4s var(--ease-out-expo);
      display: flex;
      align-items: center;
      gap: 8px;
      position: relative;
    }
    .nav-item:hover {
      color: var(--text);
      background: #f4f4f5;
    }
    .nav-item.active {
      color: var(--primary);
      background: transparent;
    }
    .nav-item.active::after {
      content: ''; position: absolute; bottom: -20px; left: 0; right: 0;
      height: 3px; background: var(--primary); border-radius: 3px 3px 0 0;
      animation: lineGrow 0.5s var(--ease-out-expo) forwards;
    }

    /* ── Video area ── */
    #videoWrap {
      position: relative; width: 100%; aspect-ratio: 16/9;
      overflow: hidden; border-radius: 12px; background: #000000;
      border: 1px solid var(--border);
      box-shadow: 0 25px 50px -12px rgba(0,0,0,0.15);
      transition: border-color 0.5s ease;
    }
    #videoEl { display: none; }
    #outputCanvas {
      width: 100%; height: 100%; object-fit: contain; display: block;
      position: relative; z-index: 1; will-change: contents;
    }
    #camOffOverlay {
      position: absolute; inset: 0; display: flex; flex-direction: column;
      align-items: center; justify-content: center; gap: 16px;
      background: #fafafa;
      color: #71717a; pointer-events: none; z-index: 2;
    }

    /* ── Overlays & Indicators ── */
    #fpsMeter {
      position: absolute; top: 16px; left: 16px; z-index: 3;
      background: rgba(0,0,0,0.85); border-radius: 8px; padding: 6px 12px;
      font-family: 'JetBrains Mono', monospace; font-size: 0.75rem;
      color: #fff; border: 1px solid rgba(255,255,255,0.1);
      pointer-events: none; display: none; font-weight: 600;
      backdrop-filter: blur(4px);
    }

    @keyframes pulse-dot { 0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); } 70% { box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); } 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); } }
    .live-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--emerald); display: inline-block; animation: pulse-dot 2s infinite; }
    .live-dot.off { background: var(--red); animation: none; box-shadow: none; }

    /* ── Controls ── */
    .toggle-wrap { position: relative; width: 48px; height: 26px; cursor: pointer; }
    .toggle-wrap input { opacity: 0; width: 0; height: 0; position: absolute; }
    .toggle-track { position: absolute; inset: 0; border-radius: 13px; background: #e4e4e7; transition: .4s var(--ease-out-expo); border: 1px solid #d4d4d8;}
    .toggle-thumb { position: absolute; top: 2px; left: 2px; width: 20px; height: 20px; border-radius: 50%; background: #fff; transition: .4s var(--ease-out-expo); box-shadow: 0 2px 4px rgba(0,0,0,.15); }
    input:checked~.toggle-track { background: var(--text); border-color: var(--text); }
    input:checked~.toggle-thumb { transform: translateX(22px); }

    .custom-range { -webkit-appearance: none; appearance: none; height: 6px; border-radius: 3px; background: #e4e4e7; outline: none; width: 100%; transition: background 0.3s; }
    .custom-range:hover { background: #d4d4d8; }
    .custom-range::-webkit-slider-thumb { -webkit-appearance: none; width: 18px; height: 18px; border-radius: 50%; background: var(--text); cursor: pointer; box-shadow: 0 2px 5px rgba(0, 0, 0, 0.2); transition: transform 0.2s var(--ease-out-expo), background 0.2s; }
    .custom-range::-webkit-slider-thumb:hover { transform: scale(1.2); background: var(--primary); }

    /* ── Detections ── */
    @keyframes slideInRight { from{opacity:0;transform:translateX(20px)} to{opacity:1;transform:translateX(0)} }
    .det-item { animation: slideInRight .4s var(--ease-out-expo); padding: 12px; border-radius: 10px; background: #09090b; border: 1px solid #27272a; display: flex; align-items: center; gap: 12px; margin-bottom: 8px; transition: border-color 0.3s;}
    .det-item:hover { border-color: var(--primary); }
    .conf-bar { height: 4px; border-radius: 2px; margin-top: 6px; background: #27272a; overflow: hidden; }

    .stat-chip { display: flex; align-items: center; gap: 8px; padding: 6px 14px; border-radius: 8px; background: #ffffff; border: 1px solid var(--border); font-size: 0.8rem; font-weight: 600; color: var(--text); transition: all 0.3s; box-shadow: 0 2px 4px rgba(0,0,0,0.02);}
    .stat-chip:hover { border-color: var(--primary); box-shadow: 0 4px 6px rgba(249, 115, 22, 0.1); transform: translateY(-1px);}
    .perf-badge { font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; }

    /* ── Buttons ── */
    .btn-primary { background: var(--primary); border: none; border-radius: 10px; color: #fff; font-weight: 600; padding: 12px 24px; cursor: pointer; font-size: 0.95rem; transition: all 0.4s var(--ease-out-expo); display: inline-flex; align-items: center; justify-content: center; box-shadow: 0 4px 15px rgba(249, 115, 22, 0.3); position: relative; overflow: hidden; }
    .btn-primary::after { content: ''; position: absolute; top: 0; left: -100%; width: 100%; height: 100%; background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent); transition: 0.5s; }
    .btn-primary:hover { background: var(--primary-hover); transform: translateY(-2px); box-shadow: 0 8px 20px rgba(249, 115, 22, 0.4); }
    .btn-primary:hover::after { left: 100%; }
    .btn-primary:active { transform: translateY(0); box-shadow: 0 4px 10px rgba(249, 115, 22, 0.3); }
    .btn-primary:disabled { opacity: .5; cursor: not-allowed; transform: none; box-shadow: none; }
    
    .btn-outline { background: transparent; border: 2px solid var(--text); border-radius: 10px; color: var(--text); font-weight: 600; padding: 10px 24px; cursor: pointer; font-size: 0.95rem; transition: all 0.4s var(--ease-out-expo); display: inline-flex; align-items: center; justify-content: center; }
    .btn-outline:hover { background: var(--text); color: #fff; transform: translateY(-2px); box-shadow: 0 8px 20px rgba(0, 0, 0, 0.15); }

    /* ── Views ── */
    .page-content { display: none; }
    .page-content.active { display: block; animation: scaleIn 0.5s var(--ease-out-expo) forwards; }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-thumb { background: #d4d4d8; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--primary); }
  </style>
</head>

<body>
  <div class="bg-animated"></div>

  <header class="bg-white/90 backdrop-blur-xl border-b border-gray-200 sticky top-0 z-50 transition-all">
    <div class="max-w-7xl mx-auto px-6 h-20 flex items-center justify-between">
      <div class="flex items-center gap-4">
        <div class="w-12 h-12 bg-black rounded-xl flex items-center justify-center shadow-lg transform transition duration-500 hover:rotate-12 hover:scale-110">
          <i data-lucide="focus" class="w-7 h-7 text-orange-500"></i>
        </div>
        <div>
          <h1 class="font-extrabold text-2xl leading-none text-black tracking-tight">YOLO Vision Pro</h1>
          <p class="text-[0.7rem] text-orange-500 font-bold uppercase tracking-widest mt-1">Enterprise Engine</p>
        </div>
      </div>
      
      <nav class="flex gap-4">
        <button id="nav-overview" class="nav-item active" onclick="switchPage('overview')">
            <i data-lucide="layout-dashboard" class="w-4 h-4"></i> Overview
        </button>
        <button id="nav-image" class="nav-item" onclick="switchPage('image')">
            <i data-lucide="image" class="w-4 h-4"></i> Image
        </button>
        <button id="nav-video" class="nav-item" onclick="switchPage('video')">
            <i data-lucide="film" class="w-4 h-4"></i> Video
        </button>
        <button id="nav-webcam" class="nav-item" onclick="switchPage('webcam')">
            <i data-lucide="video" class="w-4 h-4"></i> Webcam
        </button>
      </nav>
    </div>
  </header>

  <main class="max-w-7xl mx-auto p-6 mt-8">
    
    <div id="page-overview" class="page-content active">
      <div class="flex flex-col gap-8">
        
        <div class="relative overflow-hidden glass-panel p-12 md:p-20 text-center animated-panel delay-1 border-0 shadow-[0_20px_50px_-12px_rgba(0,0,0,0.1)]">
            <div class="absolute -top-32 -left-32 w-72 h-72 bg-orange-400 rounded-full mix-blend-multiply filter blur-[80px] opacity-30 animate-pulse"></div>
            <div class="absolute -bottom-32 -right-32 w-72 h-72 bg-emerald-400 rounded-full mix-blend-multiply filter blur-[80px] opacity-30 animate-pulse" style="animation-delay: 2s;"></div>
            
            <div class="relative z-10">
                <div class="mx-auto w-20 h-20 bg-black rounded-2xl flex items-center justify-center mb-8 transform transition duration-700 hover:rotate-12 hover:scale-110 shadow-2xl">
                    <i data-lucide="zap" class="w-10 h-10 text-orange-500"></i>
                </div>
                
                <h2 class="text-5xl md:text-6xl font-extrabold text-black mb-6 tracking-tight">
                    Welcome to <span class="text-transparent bg-clip-text bg-gradient-to-r from-orange-500 to-red-600">Vision Pro</span>
                </h2>
                
                <p class="text-xl text-gray-600 max-w-2xl mx-auto leading-relaxed mb-12 font-medium">
                    Experience ultra-low latency, real-time object detection powered by our highly optimized YOLOv11 enterprise engine.
                </p>
                
                <div class="flex flex-wrap items-center justify-center gap-4">
                    <button onclick="switchPage('webcam')" class="btn-primary text-lg px-8 py-4 shadow-lg group">
                        <i data-lucide="video" class="w-5 h-5 mr-3 group-hover:animate-bounce"></i> Launch Live Feed
                    </button>
                    <button onclick="switchPage('image')" class="btn-outline text-lg px-8 py-4 hover:bg-black hover:text-white hover:border-black">
                        <i data-lucide="image" class="w-5 h-5 mr-3"></i> Analyze Image
                    </button>
                </div>
            </div>
        </div>

        <div class="animated-panel delay-3 mt-4">
            <h2 class="text-xl font-extrabold text-gray-400 uppercase tracking-widest mb-6 ml-2 text-center">
                Select a Detection Mode
            </h2>
            <div class="grid grid-cols-1 md:grid-cols-3 gap-6">
                
                <div class="service-card cursor-pointer group" onclick="switchPage('webcam')">
                    <div class="w-14 h-14 rounded-2xl bg-gray-800 flex items-center justify-center mb-6 border border-gray-700 group-hover:bg-orange-500 group-hover:border-orange-400 transition-colors duration-300">
                        <i data-lucide="video" class="w-7 h-7 text-white"></i>
                    </div>
                    <h3 class="text-xl font-bold text-white mb-3 relative z-10">Live Web Feed</h3>
                    <p class="text-gray-400 leading-relaxed relative z-10 text-sm">Real-time object tracking via webcam with latency thresholds engineered for smooth streaming.</p>
                </div>
                
                <div class="service-card cursor-pointer group" onclick="switchPage('video')">
                    <div class="w-14 h-14 rounded-2xl bg-gray-800 flex items-center justify-center mb-6 border border-gray-700 group-hover:bg-orange-500 group-hover:border-orange-400 transition-colors duration-300">
                        <i data-lucide="film" class="w-7 h-7 text-white"></i>
                    </div>
                    <h3 class="text-xl font-bold text-white mb-3 relative z-10">Video Analysis</h3>
                    <p class="text-gray-400 leading-relaxed relative z-10 text-sm">Batch process MP4/WebM files to extract analytical data and object timelines smoothly.</p>
                </div>

                <div class="service-card cursor-pointer group" onclick="switchPage('image')">
                    <div class="w-14 h-14 rounded-2xl bg-gray-800 flex items-center justify-center mb-6 border border-gray-700 group-hover:bg-orange-500 group-hover:border-orange-400 transition-colors duration-300">
                        <i data-lucide="image" class="w-7 h-7 text-white"></i>
                    </div>
                    <h3 class="text-xl font-bold text-white mb-3 relative z-10">Static Scanning</h3>
                    <p class="text-gray-400 leading-relaxed relative z-10 text-sm">High-resolution single-frame analysis with detailed confidence scoring for absolute precision.</p>
                </div>

            </div>
        </div>

      </div>
    </div>

    <div id="page-image" class="page-content">
      <div class="glass-panel p-20 text-center max-w-4xl mx-auto mt-12 animated-panel hover-effect">
          <div class="w-28 h-28 bg-orange-50 rounded-[2rem] flex items-center justify-center mx-auto mb-8 transform transition duration-500 hover:rotate-6 hover:scale-110 shadow-inner">
              <i data-lucide="image" class="w-14 h-14 text-orange-600"></i>
          </div>
          <h2 class="text-5xl font-extrabold text-black mb-6 tracking-tight">Static Image Detection</h2>
          <p class="text-gray-600 text-xl mb-12 max-w-2xl mx-auto leading-relaxed">Upload a high-resolution JPG or PNG image to instantly detect and classify objects using our highly optimized YOLOv11 engine.</p>
          <button class="btn-primary text-lg px-12 py-4" onclick="document.getElementById('imageUpload').click()">
              <i data-lucide="upload" class="w-6 h-6 mr-3"></i> Select Image File
          </button>
      </div>
    </div>

    <div id="page-video" class="page-content">
      <div class="glass-panel p-20 text-center max-w-4xl mx-auto mt-12 animated-panel hover-effect">
          <div class="w-28 h-28 bg-black rounded-[2rem] flex items-center justify-center mx-auto mb-8 transform transition duration-500 hover:-rotate-6 hover:scale-110 shadow-2xl shadow-black/20">
              <i data-lucide="film" class="w-14 h-14 text-white"></i>
          </div>
          <h2 class="text-5xl font-extrabold text-black mb-6 tracking-tight">Video Object Detection</h2>
          <p class="text-gray-600 text-xl mb-12 max-w-2xl mx-auto leading-relaxed">Upload an MP4 or WebM video file. The system will process frames efficiently and render bounding boxes dynamically.</p>
          <button class="btn-primary bg-black hover:bg-gray-800 text-lg px-12 py-4 shadow-[0_10px_30px_rgba(0,0,0,0.2)]" onclick="document.getElementById('videoUpload').click()">
              <i data-lucide="upload" class="w-6 h-6 mr-3"></i> Select Video File
          </button>
      </div>
    </div>

    <div id="page-webcam" class="page-content">
      <div class="glass-panel p-20 text-center max-w-4xl mx-auto mt-12 animated-panel hover-effect">
          <div class="relative w-28 h-28 bg-orange-500 rounded-[2rem] flex items-center justify-center mx-auto mb-8 shadow-2xl shadow-orange-500/40 transform transition duration-500 hover:scale-110">
              <i data-lucide="video" class="w-14 h-14 text-white"></i>
              <div class="absolute top-2 right-2 w-4 h-4 bg-white rounded-full animate-ping"></div>
          </div>
          <h2 class="text-5xl font-extrabold text-black mb-6 tracking-tight">Live Webcam Feed</h2>
          <p class="text-gray-600 text-xl mb-12 max-w-2xl mx-auto leading-relaxed">Connect your local camera for high-FPS, real-time object tracking utilizing our CPU-optimized streaming pipeline.</p>
          <button class="btn-primary text-lg px-12 py-4" onclick="initDetectionWorkspace('webcam')">
              <i data-lucide="power" class="w-6 h-6 mr-3"></i> Initialize Camera
          </button>
      </div>
    </div>

    <input type="file" id="videoUpload" accept="video/*" style="display:none" onchange="handleFileUpload(event,'video')">
    <input type="file" id="imageUpload" accept="image/*" style="display:none" onchange="handleFileUpload(event,'image')">


    <div id="detection-workspace" class="hidden animated-panel">
        
        <div class="flex items-center justify-between mb-8 bg-white p-5 rounded-2xl border border-gray-200 shadow-md transform transition hover:scale-[1.01]">
            <div class="flex items-center gap-3">
                <i data-lucide="activity" class="text-orange-500 w-6 h-6"></i>
                <h2 class="font-extrabold text-xl text-black" id="workspace-title">Active Workspace</h2>
            </div>
            <div class="flex items-center gap-4 flex-wrap">
                <div class="stat-chip"><span class="live-dot off" id="liveIndicator"></span><span id="connStatus">Offline</span></div>
                <div class="stat-chip perf-badge text-orange-600"><i data-lucide="zap" class="w-4 h-4"></i><span id="fpsDisplay">-- FPS</span></div>
                <div class="stat-chip perf-badge text-black"><i data-lucide="timer" class="w-4 h-4"></i><span id="msDisplay">-- ms</span></div>
                <div class="stat-chip perf-badge text-green-600"><i data-lucide="wifi" class="w-4 h-4"></i><span id="sendFpsDisplay">-- tx/s</span></div>
                <div class="stat-chip text-black"><i data-lucide="boxes" class="w-4 h-4 text-orange-500"></i><span id="detCount">0 objects</span></div>
            </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-3 gap-8 items-start">
            
            <div class="lg:col-span-2">
                <div id="videoWrap" class="rounded-2xl border-4 border-white transition-all duration-500">
                <video id="videoEl" autoplay playsinline muted loop></video>
                <img id="imageEl" style="display:none" />
                <canvas id="outputCanvas"></canvas>
                <div id="fpsMeter">◉ LIVE</div>
                <div id="camOffOverlay">
                    <i data-lucide="video-off" class="w-20 h-20 opacity-30 text-black mb-4 transform transition hover:scale-110 duration-500"></i>
                    <span id="overlayText" class="text-xl font-bold text-gray-400 tracking-widest uppercase">Feed Inactive</span>
                </div>
                </div>
            </div>

            <div class="space-y-6">
                <div class="glass-panel p-8">
                    <div class="flex items-center gap-3 mb-6">
                        <i data-lucide="settings-2" class="w-6 h-6 text-black"></i>
                        <h3 class="text-sm font-extrabold tracking-widest text-black uppercase">Engine Settings</h3>
                    </div>

                    <div class="flex gap-4 mb-8">
                        <button class="btn-primary flex-1 py-3" id="startBtn" onclick="startMedia()">
                        <i data-lucide="play" class="w-5 h-5 mr-2"></i> Start
                        </button>
                        <button class="btn-outline flex-1 py-3" id="stopBtn" onclick="stopMedia()" disabled>
                        <i data-lucide="square" class="w-5 h-5 mr-2"></i> Stop
                        </button>
                    </div>

                    <div class="flex items-center justify-between mb-8 p-4 bg-gray-50 rounded-xl border border-gray-200 transition-colors hover:border-orange-200">
                        <div>
                        <p class="text-base font-bold text-black">AI Inference</p>
                        <p class="text-sm text-gray-500 mt-1">Toggle YOLO processing</p>
                        </div>
                        <label class="toggle-wrap">
                        <input type="checkbox" id="detectionToggle" checked onchange="sendControl()">
                        <div class="toggle-track"></div>
                        <div class="toggle-thumb"></div>
                        </label>
                    </div>

                    <div class="mb-8">
                        <p class="text-sm font-bold text-black mb-3">Transmission Resolution</p>
                        <select id="resSelect" onchange="changeResolution()" class="w-full bg-white border-2 border-gray-200 rounded-xl text-black px-4 py-3 font-semibold cursor-pointer outline-none focus:border-orange-500 transition-colors shadow-sm">
                        <option value="320x180">320×180 (Maximum Speed)</option>
                        <option value="480x270">480×270 (Balanced)</option>
                        <option value="640x360" selected>640×360 (Default HQ)</option>
                        <option value="854x480">854×480 (HD)</option>
                        <option value="1280x720">1280×720 (Max Quality)</option>
                        </select>
                    </div>

                    <div class="mb-8">
                        <div class="flex justify-between mb-3">
                        <span class="text-sm font-bold text-black">JPEG Compression</span>
                        <span class="text-sm font-mono text-white bg-black px-2 py-0.5 rounded-md font-bold shadow-sm" id="qualVal">0.78</span>
                        </div>
                        <input type="range" class="custom-range" id="qualSlider" min="50" max="95" value="78"
                        oninput="document.getElementById('qualVal').textContent=(this.value/100).toFixed(2)">
                    </div>

                    <div class="mb-8">
                        <div class="flex justify-between mb-3">
                        <span class="text-sm font-bold text-black">Confidence Threshold</span>
                        <span class="text-sm font-mono text-white bg-orange-500 px-2 py-0.5 rounded-md font-bold shadow-sm" id="confVal">0.40</span>
                        </div>
                        <input type="range" class="custom-range" id="confSlider" min="10" max="90" value="40"
                        oninput="updateSlider(this,'confVal');sendControl()">
                    </div>

                    <div>
                        <div class="flex justify-between mb-3">
                        <span class="text-sm font-bold text-black">IoU Threshold</span>
                        <span class="text-sm font-mono text-black border-2 border-gray-200 px-2 py-0.5 rounded-md font-bold" id="iouVal">0.45</span>
                        </div>
                        <input type="range" class="custom-range" id="iouSlider" min="10" max="90" value="45"
                        oninput="updateSlider(this,'iouVal');sendControl()">
                    </div>
                </div>

                <div class="glass-panel p-8 bg-black text-white border-black">
                    <div class="flex items-center justify-between mb-6 pb-4 border-b border-gray-800">
                        <h3 class="text-sm font-extrabold tracking-widest text-white uppercase flex items-center gap-2">
                            <i data-lucide="list" class="w-5 h-5 text-orange-500"></i> Event Log
                        </h3>
                        <button onclick="clearLog()" class="text-xs text-orange-500 font-bold uppercase tracking-wider hover:text-orange-400 transition-colors">Clear</button>
                    </div>
                    <div id="detectionLog" class="max-h-[300px] overflow-y-auto pr-2 space-y-3">
                        <p class="text-sm text-gray-500 text-center mt-12 font-medium">Awaiting detections...</p>
                    </div>
                </div>
            </div>
        </div>
    </div>
  </main>

  <script>
    lucide.createIcons();

    // ────────────────────────────────────────────────────────────────────────────
    // State & Navigation
    // ────────────────────────────────────────────────────────────────────────────
    let ws            = null;
    let stream        = null;
    let capturing     = false;
    let rafId         = null;
    let currentMode   = null;   
    let mediaUrl      = null;
    let lastSendTime  = 0;
    let lastLabels    = {};

    let sendCount     = 0;
    let sendFpsTimer  = 0;
    let clientSendFps = 0;
    let pendingSend   = false;

    let offscreen = null, offCtx = null;
    let SEND_W = 640, SEND_H = 360;
    let TARGET_SEND_MS = 16;   

    const videoEl   = document.getElementById('videoEl');
    const imageEl   = document.getElementById('imageEl');
    const canvas    = document.getElementById('outputCanvas');
    const ctx       = canvas.getContext('2d', { alpha: false });
    const camOverlay = document.getElementById('camOffOverlay');
    const fpsMeter  = document.getElementById('fpsMeter');

    function initOffscreen() {
      offscreen = document.createElement('canvas');
      offscreen.width  = SEND_W;
      offscreen.height = SEND_H;
      offCtx = offscreen.getContext('2d', { alpha: false, desynchronized: true });
    }
    initOffscreen();

    // UI Switching Logic
    function switchPage(pageId) {
        if (capturing) stopMedia();
        if (mediaUrl) { URL.revokeObjectURL(mediaUrl); mediaUrl = null; }
        document.getElementById('videoUpload').value = '';
        document.getElementById('imageUpload').value = '';

        document.querySelectorAll('.page-content').forEach(el => el.classList.remove('active'));
        document.getElementById('detection-workspace').classList.add('hidden');
        
        document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));
        
        document.getElementById('page-' + pageId).classList.add('active');
        document.getElementById('nav-' + pageId).classList.add('active');
    }

    function initDetectionWorkspace(mode) {
        currentMode = mode;
        
        document.querySelectorAll('.page-content').forEach(el => el.classList.remove('active'));
        document.getElementById('detection-workspace').classList.remove('hidden');
        
        const titles = { webcam: 'Live Webcam Tracking', video: 'Video Batch Processing', image: 'Static Image Analysis' };
        document.getElementById('workspace-title').textContent = titles[mode] || 'Detection Workspace';
        
        startMedia();
    }

    function handleFileUpload(event, type) {
      const file = event.target.files[0];
      if (!file) return;
      if (mediaUrl) URL.revokeObjectURL(mediaUrl);
      mediaUrl = URL.createObjectURL(file);
      
      if (type === 'video') {
        videoEl.src = mediaUrl;
        videoEl.load();
        initDetectionWorkspace('video');
      } else {
        imageEl.src = mediaUrl;
        initDetectionWorkspace('image');
      }
    }

    function changeResolution() {
      const [w, h] = document.getElementById('resSelect').value.split('x').map(Number);
      SEND_W = w; SEND_H = h;
      offscreen.width  = w;
      offscreen.height = h;
      TARGET_SEND_MS = w <= 320 ? 12 : w <= 640 ? 16 : 20;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // WebSocket & Media
    // ────────────────────────────────────────────────────────────────────────────
    function connectWS() {
      if (ws && ws.readyState === WebSocket.OPEN) return;
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      ws = new WebSocket(`${proto}://${location.host}/ws/detect`);
      ws.binaryType = 'arraybuffer';

      ws.onopen = () => {
        setStatus(true);
        sendControl();
        fpsMeter.style.display = 'block';
      };

      ws.onmessage = (ev) => {
        const data = JSON.parse(ev.data);
        renderFrame(data.image);
        updateStats(data.fps, data.inference_ms, data.detections);
        updateDetectionLog(data.detections);
      };

      ws.onclose = () => {
        setStatus(false);
        fpsMeter.style.display = 'none';
        if (capturing) setTimeout(connectWS, 1500);
      };
      ws.onerror = () => ws.close();
    }

    async function startMedia() {
      document.getElementById('startBtn').disabled = true;
      document.getElementById('stopBtn').disabled  = false;
      capturing = true;
      camOverlay.style.display = 'none';
      
      document.getElementById('videoWrap').style.borderColor = '#f97316';
      document.getElementById('videoWrap').style.boxShadow = '0 25px 50px -12px rgba(249, 115, 22, 0.25)';
      
      connectWS();

      if (currentMode === 'webcam') {
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 1280, max: 1920 }, height: { ideal: 720,  max: 1080 }, frameRate: { ideal: 60, max: 120 }, facingMode: 'user' },
            audio: false,
          });
          videoEl.srcObject = stream;
          videoEl.setAttribute('playsinline', '');
          await videoEl.play();
          canvas.width  = videoEl.videoWidth  || 1280;
          canvas.height = videoEl.videoHeight || 720;
          scheduleCapture();
        } catch (e) { alert('Camera error: ' + e.message); stopMedia(); }
      } else if (currentMode === 'video') {
        videoEl.style.display = 'none';
        try {
          await videoEl.play();
          canvas.width  = videoEl.videoWidth  || 1280;
          canvas.height = videoEl.videoHeight || 720;
          scheduleCapture();
        } catch (e) { alert('Video error: ' + e.message); stopMedia(); }
      } else if (currentMode === 'image') {
        const go = () => {
          canvas.width  = imageEl.naturalWidth;
          canvas.height = imageEl.naturalHeight;
          scheduleCapture();
        };
        if (imageEl.complete && imageEl.naturalWidth) go();
        else imageEl.onload = go;
      }
    }

    function stopMedia() {
      capturing  = false;
      pendingSend = false;
      if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
      if (ws) { ws.close(); ws = null; }

      if (currentMode === 'webcam' && stream) {
        stream.getTracks().forEach(t => t.stop());
        videoEl.srcObject = null;
      } else if (currentMode === 'video') {
        videoEl.pause();
      }

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      camOverlay.style.display = 'flex';
      
      document.getElementById('videoWrap').style.borderColor = '#ffffff';
      document.getElementById('videoWrap').style.boxShadow = '0 25px 50px -12px rgba(0,0,0,0.15)';
      
      fpsMeter.style.display   = 'none';
      document.getElementById('startBtn').disabled = false;
      document.getElementById('stopBtn').disabled  = true;
      setStatus(false);
    }

    function scheduleCapture() {
      if (!capturing) return;
      rafId = requestAnimationFrame(captureLoop);
    }

    function captureLoop(now) {
      if (!capturing) return;
      rafId = requestAnimationFrame(captureLoop);

      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      if (now - lastSendTime < TARGET_SEND_MS) return;
      if (pendingSend) return;
      if (ws.bufferedAmount > 256 * 1024) return; 

      if (currentMode === 'image') {
        if (!imageEl.complete || !imageEl.naturalWidth) return;
      } else {
        if (videoEl.readyState < 2) return;
      }

      lastSendTime = now;
      pendingSend  = true;

      if (currentMode === 'image') { offCtx.drawImage(imageEl, 0, 0, SEND_W, SEND_H); } 
      else { offCtx.drawImage(videoEl, 0, 0, SEND_W, SEND_H); }

      const quality = parseFloat(document.getElementById('qualSlider').value) / 100;
      const wsCopy  = ws;

      offscreen.toBlob(blob => {
        pendingSend = false;
        if (!blob || !wsCopy || wsCopy.readyState !== WebSocket.OPEN) return;
        wsCopy.send(blob);

        sendCount++;
        if (now - sendFpsTimer >= 1000) {
          clientSendFps = sendCount;
          sendCount = 0;
          sendFpsTimer = now;
          document.getElementById('sendFpsDisplay').textContent = clientSendFps + ' tx/s';
        }
      }, 'image/jpeg', quality);
    }

    function renderFrame(b64) {
      const binary = atob(b64);
      const len    = binary.length;
      const u8     = new Uint8Array(len);
      for (let i = 0; i < len; i++) u8[i] = binary.charCodeAt(i);

      createImageBitmap(new Blob([u8], { type: 'image/jpeg' })).then(bmp => {
        if (canvas.width  !== bmp.width)  canvas.width  = bmp.width;
        if (canvas.height !== bmp.height) canvas.height = bmp.height;
        ctx.drawImage(bmp, 0, 0);
        bmp.close();
      });
    }

    // ────────────────────────────────────────────────────────────────────────────
    // Stats & UI Logs
    // ────────────────────────────────────────────────────────────────────────────
    function updateStats(fps, ms, dets) {
      document.getElementById('fpsDisplay').textContent = fps + ' FPS';
      document.getElementById('msDisplay').textContent  = ms  + ' ms';
      document.getElementById('detCount').textContent   = (dets?.length ?? 0) + ' objects';
    }

    const LABEL_COLORS = ['#f97316','#ea580c','#fb923c','#ffffff','#d4d4d8','#10b981','#fcd34d'];
    const hashStr = s => { let h=0; for (const c of s) h=(h*31+c.charCodeAt(0))&0xffff; return h; };
    const colorFor = label => LABEL_COLORS[hashStr(label) % LABEL_COLORS.length];

    function updateDetectionLog(dets) {
      if (!dets || dets.length === 0) return;

      const agg = {};
      for (const d of dets) {
        if (!agg[d.label]) agg[d.label] = { count: 0, maxConf: 0 };
        agg[d.label].count++;
        agg[d.label].maxConf = Math.max(agg[d.label].maxConf, d.confidence);
      }

      const changed = Object.keys(agg).some(k => !lastLabels[k] || lastLabels[k].count !== agg[k].count);
      if (!changed) return;
      lastLabels = agg;

      const html = Object.entries(agg).map(([label, { count, maxConf }]) => {
        const color = colorFor(label);
        const pct   = Math.round(maxConf * 100);
        return `<div class="det-item">
          <div style="width:14px;height:14px;border-radius:4px;background:${color};flex-shrink:0;box-shadow: 0 0 10px ${color}80"></div>
          <div style="flex:1;min-width:0">
            <div style="display:flex;justify-content:space-between;font-size:0.9rem;font-weight:700;color:#fff">
              <span style="text-transform:capitalize">${label}</span>
              <span class="text-black text-xs bg-orange-500 px-2 py-0.5 rounded font-extrabold shadow-sm">×${count}</span>
            </div>
            <div class="conf-bar"><div style="width:${pct}%;height:100%;background:${color};border-radius:2px;box-shadow: 0 0 8px ${color}60"></div></div>
            <div style="font-size:0.7rem;color:#a1a1aa;margin-top:5px;font-weight:600">${pct}% confidence</div>
          </div>
        </div>`;
      }).join('');

      const ts    = new Date().toLocaleTimeString();
      const entry = document.createElement('div');
      entry.innerHTML = `<div style="font-size:0.7rem;color:#71717a;margin:12px 0 6px;font-weight:800;tracking-widest;uppercase">${ts}</div>${html}`;
      document.getElementById('detectionLog').prepend(entry);
      const log = document.getElementById('detectionLog');
      while (log.children.length > 30) log.removeChild(log.lastChild);
    }

    function clearLog() {
      document.getElementById('detectionLog').innerHTML =
        '<p class="text-sm text-gray-600 text-center mt-12 font-medium">Awaiting detections...</p>';
      lastLabels = {};
    }

    function sendControl() {
      if (!ws || ws.readyState !== WebSocket.OPEN) return;
      ws.send(JSON.stringify({
        conf:    parseFloat(document.getElementById('confSlider').value) / 100,
        iou:     parseFloat(document.getElementById('iouSlider').value)  / 100,
        enabled: document.getElementById('detectionToggle').checked,
      }));
    }

    function updateSlider(el, valId) { document.getElementById(valId).textContent = (el.value / 100).toFixed(2); }

    function setStatus(online) {
      document.getElementById('liveIndicator').className = 'live-dot' + (online ? '' : ' off');
      document.getElementById('connStatus').textContent   = online ? 'Live' : 'Offline';
    }
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(content=_HTML)


@app.get("/health")
async def health():
    avg = (sum(worker.fps_history) / len(worker.fps_history)) if worker.fps_history else 0
    return {"status": "ok", "avg_fps": round(avg, 1)}


# ──────────────────────────────────────────────────────────────────────────────
# WebSocket  /ws/detect
# ──────────────────────────────────────────────────────────────────────────────
@app.websocket("/ws/detect")
async def detect_ws(ws: WebSocket):
    await ws.accept()
    log.info("WebSocket client connected")

    running = True

    # ── receive: binary JPEG frames + JSON control ────────────────────────────
    async def _receive():
        nonlocal running
        try:
            while running:
                msg = await ws.receive()

                if msg["type"] == "websocket.disconnect":
                    break

                # JSON control message
                if msg.get("text"):
                    try:
                        ctrl = json.loads(msg["text"])
                        if "conf"    in ctrl: worker.conf_threshold    = float(ctrl["conf"])
                        if "iou"     in ctrl: worker.iou_threshold     = float(ctrl["iou"])
                        if "enabled" in ctrl: worker.detection_enabled = bool(ctrl["enabled"])
                    except Exception as e:
                        log.warning(f"Bad control msg: {e}")
                    continue

                # Binary frame
                raw = msg.get("bytes")
                if not raw:
                    continue

                # Skip inference if detection disabled — still render passthrough
                arr   = np.frombuffer(raw, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                worker.submit_frame(frame, time.time())

        except Exception as e:
            log.info(f"Receive ended: {e}")
        finally:
            running = False

    # ── send: push results immediately, zero blocking ─────────────────────────
    async def _send():
        # Adaptive sleep: starts short, backs off when idle to avoid busy-wait
        sleep_ms = 0.001
        while running:
            result = worker.get_result()
            if result:
                try:
                    await ws.send_text(json.dumps(result))
                    sleep_ms = 0.001   # reset to aggressive poll after activity
                except Exception:
                    break
            else:
                await asyncio.sleep(sleep_ms)
                sleep_ms = min(sleep_ms * 1.5, 0.008)   # back off up to 8 ms

    try:
        await asyncio.gather(_receive(), _send())
    except WebSocketDisconnect:
        log.info("Client disconnected")
    except Exception as e:
        log.info(f"Session ended: {e}")
    finally:
        running = False
        log.info("WebSocket closed")


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,          # must be 1 — shared worker thread
        loop="auto",        # uses uvloop on Linux/Mac, asyncio on Windows
    )