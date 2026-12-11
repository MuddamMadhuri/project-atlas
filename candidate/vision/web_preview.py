"""Lightweight Localhost Web Preview Server for Project ATLAS — Level 3 (CV).

Streams live annotated MJPEG frames and real-time segmentation telemetry from
`PromptSegmenterTracker.process_frame()` with a live `update_prompt` handler
(`/api/prompt`) so you can switch target descriptions in real time.

Usage:
    python candidate/vision/web_preview.py --prompt "the red rectangular module" --video candidate/vision/sample_clip.mp4 --port 5175
    python candidate/vision/web_preview.py --prompt "the red coffee mug" --live 0 --port 5175
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

import cv2

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import VisionGrounder
from runner import _serialize_track_record, render_overlay
from segmenter_tracker import PromptSegmenterTracker

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PROJECT ATLAS — Level 3 Live Vision Preview</title>
  <style>
    :root { color-scheme: dark; font-family: Inter, system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: #0b111b; color: #e2e8f0; }
    header { display: flex; justify-content: space-between; align-items: center; padding: 14px 24px; background: #111827; border-bottom: 1px solid #1f2937; }
    h1 { margin: 0; font-size: 16px; letter-spacing: 0.04em; color: #f8fafc; }
    .sub { font-size: 12px; color: #94a3b8; margin-top: 2px; }
    .pill { padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; background: #1e293b; color: #38bdf8; }
    main { display: grid; grid-template-columns: 1.6fr 1fr; gap: 18px; padding: 20px 24px; max-width: 1360px; margin: 0 auto; }
    .card { background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 16px; }
    .stream-wrap { display: flex; justify-content: center; align-items: center; background: #05080f; border-radius: 8px; overflow: hidden; min-height: 420px; }
    img#stream { width: 100%; max-width: 760px; height: auto; display: block; }
    form.controls { display: flex; gap: 8px; margin-bottom: 8px; flex-wrap: wrap; }
    .presets { display: flex; gap: 6px; margin-bottom: 10px; flex-wrap: wrap; align-items: center; }
    .presets span { font-size: 11px; color: #94a3b8; }
    .prompt-msg { font-size: 12px; color: #34d399; min-height: 18px; margin-bottom: 8px; }
    input[type=text] { flex: 1; min-width: 200px; padding: 8px 12px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; }
    button { padding: 8px 14px; border-radius: 8px; border: none; font-weight: 600; cursor: pointer; background: #f59e0b; color: #0b111b; }
    button.sec { padding: 4px 10px; font-size: 12px; background: #1e293b; color: #cbd5e1; border: 1px solid #334155; }
    button.sec:hover { border-color: #38bdf8; color: #ffffff; }
    .kv { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }
    .tile { background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 10px 12px; }
    .lbl { font-size: 11px; text-transform: uppercase; color: #94a3b8; }
    .val { font-size: 15px; font-weight: 700; margin-top: 3px; font-family: ui-monospace, monospace; }
    .status-TRACKING { color: #34d399; }
    .status-REACQUIRING { color: #fbbf24; }
    .status-LOST { color: #f87171; }
    pre { background: #05080f; border: 1px solid #1e293b; border-radius: 8px; padding: 12px; font-size: 12px; overflow: auto; max-height: 240px; }
    @media (max-width: 980px) { main { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>PROJECT ATLAS — LEVEL 3 LIVE VISION PREVIEW</h1>
      <div class="sub">Non-blocking VLM Grounding + High-FPS CPU Binary Mask Segmentation &amp; Localization</div>
    </div>
    <div class="pill" id="mode-pill">Initializing...</div>
  </header>
  <main>
    <section class="card">
      <form class="controls" id="prompt-form">
        <input id="prompt-input" type="text" placeholder="Plain-English target description..." />
        <button type="submit">Update Prompt</button>
      </form>
      <div class="presets">
        <span>Quick prompts:</span>
        <button type="button" class="sec preset-btn" data-prompt="a pen">a pen</button>
        <button type="button" class="sec preset-btn" data-prompt="a cell phone">a cell phone</button>
        <button type="button" class="sec preset-btn" data-prompt="a coffee mug">a coffee mug</button>
        <button type="button" class="sec preset-btn" data-prompt="the red rectangular module">red module</button>
      </div>
      <div class="prompt-msg" id="prompt-msg">Active prompt: <strong id="active-prompt-label">--</strong></div>
      <div class="stream-wrap">
        <img id="stream" src="/stream.mjpg" alt="Live Segmentation Stream" />
      </div>
    </section>
    <section class="card">
      <h2 style="margin:0 0 8px 0;font-size:15px;">Real-Time Mask Telemetry</h2>
      <div class="kv">
        <div class="tile"><div class="lbl">Status</div><div class="val" id="t-status">--</div></div>
        <div class="tile"><div class="lbl">Instant FPS</div><div class="val" id="t-fps">--</div></div>
        <div class="tile"><div class="lbl">Centroid (px)</div><div class="val" id="t-centroid">--</div></div>
        <div class="tile"><div class="lbl">Mask Area</div><div class="val" id="t-area">--</div></div>
        <div class="tile"><div class="lbl">Principal Angle</div><div class="val" id="t-angle">--</div></div>
        <div class="tile"><div class="lbl">VLM Sync Age</div><div class="val" id="t-sync">--</div></div>
      </div>
      <h3 style="margin:14px 0 6px 0;font-size:13px;color:#94a3b8;">Latest Frame JSON (tracks.jsonl format)</h3>
      <pre id="t-json">{}</pre>
    </section>
  </main>
  <script>
    const inp = document.getElementById('prompt-input');
    const msgEl = document.getElementById('prompt-msg');
    let promptInitialized = false;

    async function updatePrompt(prompt) {
      const cleaned = (prompt || '').trim();
      if (!cleaned) {
        msgEl.style.color = '#f87171';
        msgEl.textContent = 'Enter a non-empty plain-English prompt.';
        return;
      }
      try {
        const res = await fetch('/api/prompt', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt: cleaned }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          msgEl.style.color = '#f87171';
          msgEl.textContent = data.error || 'Failed to update prompt.';
          return;
        }
        inp.value = data.prompt;
        msgEl.style.color = '#34d399';
        msgEl.textContent = `Active prompt updated to: "${data.prompt}"`;
      } catch (err) {
        msgEl.style.color = '#f87171';
        msgEl.textContent = 'Request failed: ' + err.message;
      }
    }

    document.getElementById('prompt-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      await updatePrompt(inp.value);
    });

    document.querySelectorAll('.preset-btn').forEach((btn) => {
      btn.addEventListener('click', () => updatePrompt(btn.dataset.prompt));
    });

    async function pollTelemetry() {
      try {
        const res = await fetch('/api/telemetry');
        const data = await res.json();
        if (!promptInitialized && data.prompt) {
          inp.value = data.prompt;
          msgEl.style.color = '#94a3b8';
          msgEl.textContent = `Active prompt: "${data.prompt}"`;
          promptInitialized = true;
        }
        document.getElementById('mode-pill').textContent = `${data.source_label} · grounder=${data.grounder_mode} · prompt="${data.prompt}"`;
        const t = data.latest || {};
        const stEl = document.getElementById('t-status');
        stEl.textContent = t.status || '--';
        stEl.className = 'val status-' + (t.status || '');
        document.getElementById('t-fps').textContent = t.fps_instant != null ? `${t.fps_instant} FPS (${t.proc_latency_ms} ms)` : '--';
        document.getElementById('t-centroid').textContent = t.centroid_px ? `[${t.centroid_px[0]}, ${t.centroid_px[1]}]` : 'None';
        document.getElementById('t-area').textContent = t.area_px != null ? `${t.area_px} px (${t.area_pct}%)` : '--';
        document.getElementById('t-angle').textContent = t.orientation_deg != null ? `${t.orientation_deg}°` : '--';
        document.getElementById('t-sync').textContent = t.vlm_sync_age_ms != null ? `${t.vlm_sync_age_ms} ms` : 'pending';
        document.getElementById('t-json').textContent = JSON.stringify(t, null, 2);
      } catch (err) {}
      setTimeout(pollTelemetry, 120);
    }
    pollTelemetry();
  </script>
</body>
</html>
"""


class LiveVisionState:
    """Thread-safe holder for prompt updates, latest JPEG frame, and telemetry JSON."""

    def __init__(self, prompt: str, source_label: str, grounder_mode: str) -> None:
        self.lock = threading.Lock()
        self.prompt = prompt
        self.prompt_version = 1
        self.source_label = source_label
        self.grounder_mode = grounder_mode
        self.latest_jpeg: Optional[bytes] = None
        self.latest_record: Dict[str, Any] = {}
        self.stop_event = threading.Event()


def handle_update_prompt(state: LiveVisionState, new_prompt: str) -> Dict[str, Any]:
    """Thread-safe prompt update handler validating input and bumping prompt version."""
    cleaned = str(new_prompt or "").strip()
    if not cleaned:
        return {"ok": False, "error": "Prompt must be a non-empty string."}
    with state.lock:
        state.prompt = cleaned
        state.prompt_version += 1
        version = state.prompt_version
    return {"ok": True, "prompt": cleaned, "prompt_version": version}


def _capture_worker(
    state: LiveVisionState,
    video_path: Optional[str],
    live_source: Optional[str],
    grounder_mode: str,
    target_fps: float,
) -> None:
    grounder = VisionGrounder(mode=grounder_mode)
    kf_ms = 600.0 if grounder.mode == "local" else 1800.0
    tracker = PromptSegmenterTracker(grounder=grounder, keyframe_interval_ms=kf_ms)
    cap: Optional[cv2.VideoCapture] = None

    def open_cap() -> cv2.VideoCapture:
        if video_path:
            c = cv2.VideoCapture(video_path)
        else:
            arg: Any = int(live_source) if (live_source and live_source.isdigit()) else live_source
            c = cv2.VideoCapture(arg)
        if not c.isOpened():
            raise RuntimeError(f"Failed to open capture source: {video_path or live_source}")
        return c

    try:
        cap = open_cap()
        frame_period = 1.0 / max(1.0, target_fps)
        ts_ms = 0.0
        last_seen_version = 0

        while not state.stop_event.is_set():
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                if video_path:
                    cap.release()
                    cap = open_cap()
                    tracker.status = "REACQUIRING"
                    tracker.model = None
                    tracker.prev_centroid = None
                    tracker.prev_bbox = None
                    tracker.reacquire_hits = 0
                    tracker.last_timestamp_ms = None
                    tracker.last_ground_submit_ms = -1e9
                    grounder.invalidate_inflight()
                    ts_ms = 0.0
                    continue
                time.sleep(0.05)
                continue

            with state.lock:
                cur_prompt = state.prompt
                cur_version = state.prompt_version

            if cur_version != last_seen_version:
                tracker.update_prompt(cur_prompt)
                last_seen_version = cur_version

            res = tracker.process_frame(frame, ts_ms, cur_prompt)
            vis = render_overlay(frame, res, cur_prompt)
            ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok_enc:
                rec = _serialize_track_record(res)
                with state.lock:
                    state.latest_jpeg = buf.tobytes()
                    state.latest_record = rec

            ts_ms += frame_period * 1000.0
            elapsed = time.perf_counter() - t0
            if video_path and elapsed < frame_period:
                time.sleep(frame_period - elapsed)
    finally:
        if cap is not None:
            cap.release()
        grounder.shutdown(wait=True)


def make_handler(state: LiveVisionState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: HTTPStatus, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle_prompt_request(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                data = json.loads(raw.decode("utf-8") or "{}")
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return

            result = handle_update_prompt(state, data.get("prompt", ""))
            status = HTTPStatus.OK if result.get("ok") else HTTPStatus.BAD_REQUEST
            self._send_json(status, result)

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/telemetry":
                with state.lock:
                    payload = {
                        "prompt": state.prompt,
                        "prompt_version": state.prompt_version,
                        "source_label": state.source_label,
                        "grounder_mode": state.grounder_mode,
                        "latest": state.latest_record,
                    }
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/stream.mjpg":
                self.send_response(HTTPStatus.OK)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                try:
                    while not state.stop_event.is_set():
                        with state.lock:
                            jpg = state.latest_jpeg
                        if jpg is not None:
                            self.wfile.write(b"--FRAME\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path.split("?")[0] == "/api/prompt":
                self._handle_prompt_request()
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_PUT(self) -> None:
            if self.path.split("?")[0] == "/api/prompt":
                self._handle_prompt_request()
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Level 3 Live Localhost Web Preview")
    parser.add_argument("--prompt", default="the red rectangular module", help="Target object prompt")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--video", default=str(VISION_DIR / "sample_clip.mp4"), help="Video file to stream in loop")
    src.add_argument("--live", default=None, help="Live camera index (0) or stream URL")
    parser.add_argument("--grounder", choices=["auto", "live", "local", "mock"], default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5175)
    parser.add_argument("--fps", type=float, default=24.0)
    args = parser.parse_args()

    video_arg = None if args.live is not None else args.video
    label = f"live:{args.live}" if args.live is not None else f"video:{Path(args.video).name}"
    probe_grounder = VisionGrounder(mode=args.grounder)
    resolved_mode = probe_grounder.mode
    probe_grounder.shutdown(wait=True)

    state = LiveVisionState(prompt=args.prompt, source_label=label, grounder_mode=resolved_mode)
    worker = threading.Thread(
        target=_capture_worker,
        args=(state, video_arg, args.live, args.grounder, args.fps),
        daemon=True,
    )
    worker.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Level 3 Live Vision Preview listening on http://{args.host}:{args.port}/ ({label})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop_event.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
