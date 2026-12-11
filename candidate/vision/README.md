# Project ATLAS — Level 3: Live Prompt-Driven Object Segmentation & Localization

CPU-only, high-sampling-rate (`>= 15 FPS` at `>= 640x480`) computer vision pipeline that locates, segments, and tracks an arbitrary object described in plain English from either a video file (`--video`) or a live stream / camera / frame directory (`--live`).

Completely independent from the ATLAS-6R simulator (`packages/`).

## Architecture
- [`grounder.py`](grounder.py) — `VisionGrounder`: Pluggable non-blocking async grounding adapter (`ThreadPoolExecutor(max_workers=1)`). Supports OpenAI-compatible (`/v1/chat/completions`) and Gemini REST (`:generateContent`) APIs configured via `.env` / environment variables, plus an offline prompt-aware mock grounder when no API key is configured.
- [`segmenter_tracker.py`](segmenter_tracker.py) — `PromptSegmenterTracker`, `clean_binary_mask`, `extract_mask_geometry`: Learns a discriminative HSV + CIE Lab appearance model from the grounded ROI, runs fast local ROI segmentation, cleans masks with morphological open/close + connected-component selection, extracts centroid, AABB, OBB, area, and principal-axis angle directly from the binary mask, rejects teleport/area spikes, and manages `TRACKING | REACQUIRING | LOST` transitions without hallucinating masks during absence.
- [`runner.py`](runner.py) — Unified CLI & Python API (`run_frame_stream`) writing `out/tracks.jsonl` and `out/annotated.mp4` with optional `--preview`.
- [`test_and_benchmark.py`](test_and_benchmark.py) — Synthetic mask-geometry unit test, async non-blocking & teleport-rejection test, 120-frame end-to-end `--video` & `--live` test, and 200-frame CPU FPS benchmark.

## Setup (Under 2 Minutes)
```bash
cd candidate/vision
pip install -r requirements.txt
```

### Live Evaluator API Configuration (Optional for Offline Dev)
Copy `.env.example` to `.env` (never commit `.env` or real keys) or export environment variables directly:
```bash
cp .env.example .env
# Edit .env or export:
#   VISION_API_URL=https://api.openai.com/v1/chat/completions
#   VISION_API_KEY=<your-live-key>
#   VISION_MODEL=gpt-4o-mini
#   VISION_API_FORMAT=auto   # auto | openai | gemini
```
With `--grounder auto` (the default), the pipeline uses the live VLM API whenever `VISION_API_KEY` is set (and non-placeholder), and automatically falls back to offline `mock` mode otherwise.

## Run Commands

### 1. Run Verification & CPU FPS Benchmark
```bash
python candidate/vision/test_and_benchmark.py
```

### 2. Run on a Video File
```bash
python candidate/vision/runner.py \
  --prompt "the red rectangular module" \
  --video candidate/vision/sample_clip.mp4 \
  --out-dir candidate/vision/out
```

### 3. Run on a Live Camera / Frame Directory / Stream
```bash
# Webcam index 0 with live preview:
python candidate/vision/runner.py --prompt "the red coffee mug" --live 0 --preview

# Directory of incoming frames or RTSP/HTTP stream:
python candidate/vision/runner.py --prompt "the silver wrench" --live path/to/frames_dir
```

## Outputs
- `candidate/vision/out/tracks.jsonl` — Per-frame JSON lines (`frame_idx`, `timestamp_ms`, `status`, `centroid_px`, `centroid_norm`, `bbox`, `orientation_deg`, `area_px`, `area_pct`, `displacement_px`, `velocity_px_s`, `confidence`, `fps_instant`, `proc_latency_ms`, `vlm_sync_age_ms`).
- `candidate/vision/out/annotated.mp4` — Visual overlay with semi-transparent binary mask, cleaned contour, AABB/OBB, centroid crosshair, principal-axis orientation arrow, status badge, and live FPS HUD.

## Measured CPU Benchmark (`test_and_benchmark.py`)
- **Synthetic mask-geometry unit test:** Centroid error `<= 1.0 px`, area error `<= 2.0%`, orientation angle error `<= 1.5°`.
- **120-frame `--video` clip (with distractors, absence frames 45–74, re-entry frames 75–119):** Mean centroid error `0.34 px`, `LOST` (`area_px=0`) on 100% of absence frames, clean `LOST -> REACQUIRING -> TRACKING` on re-entry, `sustained_fps = 77.24 FPS` (`mean = 7.47 ms`, `p95 = 10.852 ms`).
- **200-frame `640x480` CPU benchmark (100 ms async background VLM):** `mean = 5.016 ms`, `p95 = 6.392 ms`, `algo_fps = 199.35 FPS`, `sustained_fps = 116.83 FPS`.
