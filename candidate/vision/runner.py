"""Unified CLI and Python runner for Level 3 Prompt-Driven Segmentation & Localization.

Supports dual input modes through the exact same `PromptSegmenterTracker.process_frame()` API:
  1. Complete video file: `--video path/to/video.mp4`
  2. Live stream: `--live <camera_index | frame_dir | rtsp_or_http_url>`

Writes:
  - `<out-dir>/tracks.jsonl`: Per-frame spatial metrics JSONL
  - `<out-dir>/annotated.mp4`: Annotated visual overlay video
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import VisionGrounder
from segmenter_tracker import PromptSegmenterTracker

STATUS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "TRACKING": (60, 220, 90),      # Green
    "REACQUIRING": (0, 185, 255),   # Amber
    "LOST": (60, 60, 240),          # Red
}


def render_overlay(
    frame_bgr: np.ndarray,
    result: Dict[str, Any],
    description: str,
    display_fps: Optional[float] = None,
) -> np.ndarray:
    """Render binary mask, contour, AABB/OBB, centroid crosshair, orientation arrow, and HUD."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    status = result["status"]
    badge_color = STATUS_COLORS.get(status, (200, 200, 200))

    mask = result.get("mask")
    if mask is not None and result.get("area_px", 0) > 0:
        # Semi-transparent binary mask tint
        tint = np.zeros_like(vis)
        tint[mask > 0] = (0, 220, 140)
        vis = cv2.addWeighted(vis, 1.0, tint, 0.35, 0.0)

        # Cleaned binary contour
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 200), 2)

        # Tight AABB
        bbox = result.get("bbox")
        if bbox is not None:
            bx, by, bw, bh = bbox
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 200, 40), 1)

        # OBB polygon
        obb = result.get("obb_corners")
        if obb is not None:
            pts = np.array(obb, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], True, (255, 140, 0), 2)

        # Centroid crosshair & principal-axis orientation arrow
        centroid = result.get("centroid_px")
        angle_deg = result.get("orientation_deg")
        if centroid is not None:
            cx, cy = int(round(centroid[0])), int(round(centroid[1]))
            cv2.line(vis, (cx - 10, cy), (cx + 10, cy), (255, 255, 255), 2)
            cv2.line(vis, (cx, cy - 10), (cx, cy + 10), (255, 255, 255), 2)
            cv2.circle(vis, (cx, cy), 4, badge_color, -1)

            if angle_deg is not None:
                rad = math.radians(float(angle_deg))
                arrow_len = 36.0
                if bbox is not None:
                    arrow_len = max(28.0, min(float(max(bbox[2], bbox[3])) * 0.6, 80.0))
                ex = int(round(cx + arrow_len * math.cos(rad)))
                ey = int(round(cy + arrow_len * math.sin(rad)))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.25)

    # Top HUD bar
    cv2.rectangle(vis, (0, 0), (w, 54), (20, 22, 28), -1)
    cv2.rectangle(vis, (8, 8), (156, 42), badge_color, -1)
    cv2.putText(vis, status, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (15, 15, 15), 2, cv2.LINE_AA)

    fps_val = display_fps if display_fps is not None else result.get("fps_instant", 0.0)
    sync_age = result.get("vlm_sync_age_ms")
    sync_txt = f"{sync_age:.0f}ms" if sync_age is not None else "pending"
    hud_right = (
        f"FPS:{fps_val:5.1f} | Area:{result.get('area_px', 0)}px | "
        f"Ang:{result.get('orientation_deg') if result.get('orientation_deg') is not None else '--'} | "
        f"VLM:{sync_txt}"
    )
    cv2.putText(vis, hud_right, (168, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)
    prompt_txt = f'Prompt: "{description[:54]}"'
    cv2.putText(vis, prompt_txt, (168, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (175, 200, 225), 1, cv2.LINE_AA)
    return vis


def _serialize_track_record(result: Dict[str, Any]) -> Dict[str, Any]:
    """Build JSONL-safe record omitting the raw binary mask array."""
    return {
        "frame_idx": result["frame_idx"],
        "timestamp_ms": result["timestamp_ms"],
        "status": result["status"],
        "centroid_px": result["centroid_px"],
        "centroid_norm": result["centroid_norm"],
        "bbox": result["bbox"],
        "orientation_deg": result["orientation_deg"],
        "area_px": result["area_px"],
        "area_pct": result["area_pct"],
        "displacement_px": result["displacement_px"],
        "velocity_px_s": result["velocity_px_s"],
        "confidence": result["confidence"],
        "fps_instant": result["fps_instant"],
        "proc_latency_ms": result["proc_latency_ms"],
        "vlm_sync_age_ms": result["vlm_sync_age_ms"],
    }


def _iter_video_frames(
    video_path: str,
    max_frames: Optional[int] = None,
) -> Tuple[Iterator[Tuple[np.ndarray, float]], float, Tuple[int, int]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video file: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    def _gen() -> Iterator[Tuple[np.ndarray, float]]:
        idx = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = idx * (1000.0 / fps)
                yield frame, ts_ms
                idx += 1
        finally:
            cap.release()

    return _gen(), fps, (w, h)


def _iter_live_frames(
    live_source: str,
    max_frames: Optional[int] = None,
) -> Tuple[Iterator[Tuple[np.ndarray, float]], float, Tuple[int, int]]:
    src_path = Path(live_source)
    if src_path.exists() and src_path.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted([p for p in src_path.iterdir() if p.suffix.lower() in exts])
        if not files:
            raise FileNotFoundError(f"No image frames found in live directory: {live_source}")
        first = cv2.imread(str(files[0]))
        if first is None:
            raise RuntimeError(f"Failed to read initial frame: {files[0]}")
        h, w = first.shape[:2]
        fps = 30.0

        def _dir_gen() -> Iterator[Tuple[np.ndarray, float]]:
            t0 = time.perf_counter()
            for idx, fp in enumerate(files):
                if max_frames is not None and idx >= max_frames:
                    break
                frame = cv2.imread(str(fp))
                if frame is None:
                    continue
                ts_ms = (time.perf_counter() - t0) * 1000.0
                yield frame, ts_ms

        return _dir_gen(), fps, (w, h)

    # Camera index or stream URL (RTSP / HTTP)
    cap_arg: Any = int(live_source) if live_source.isdigit() else live_source
    cap = cv2.VideoCapture(cap_arg)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open live stream/camera: {live_source}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    def _stream_gen() -> Iterator[Tuple[np.ndarray, float]]:
        t0 = time.perf_counter()
        idx = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = (time.perf_counter() - t0) * 1000.0
                yield frame, ts_ms
                idx += 1
        finally:
            cap.release()

    return _stream_gen(), fps, (w, h)


def run_frame_stream(
    frames: Iterable[Tuple[np.ndarray, float]],
    prompt: str,
    out_dir: Path,
    fps_hint: float = 30.0,
    frame_size: Optional[Tuple[int, int]] = None,
    grounder_mode: str = "auto",
    preview: bool = False,
    grounder: Optional[VisionGrounder] = None,
) -> Dict[str, Any]:
    """Run the full segmentation/tracking pipeline over any frame stream."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "tracks.jsonl"
    video_out_path = out_dir / "annotated.mp4"

    own_grounder = grounder is None
    if grounder is None:
        grounder = VisionGrounder(mode=grounder_mode)

    tracker = PromptSegmenterTracker(grounder=grounder)
    writer: Optional[cv2.VideoWriter] = None
    records: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    wall_t0 = time.perf_counter()

    try:
        with tracks_path.open("w", encoding="utf-8") as fh:
            for frame, ts_ms in frames:
                if writer is None:
                    h, w = frame.shape[:2]
                    vw, vh = frame_size if frame_size else (w, h)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(video_out_path), fourcc, fps_hint, (vw, vh))

                res = tracker.process_frame(frame, ts_ms, prompt)
                rec = _serialize_track_record(res)
                records.append(rec)
                latencies_ms.append(float(res["proc_latency_ms"]))
                fh.write(json.dumps(rec) + "\n")

                vis = render_overlay(frame, res, prompt)
                if writer is not None:
                    if (vis.shape[1], vis.shape[0]) != (vw, vh):
                        vis_out = cv2.resize(vis, (vw, vh))
                    else:
                        vis_out = vis
                    writer.write(vis_out)

                if preview:
                    cv2.imshow("ATLAS Level 3 Vision", vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
    finally:
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()
        if own_grounder:
            grounder.shutdown(wait=True)

    wall_total_sec = max(1e-6, time.perf_counter() - wall_t0)
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    sustained_fps = float(len(records)) / wall_total_sec if records else 0.0
    algo_fps = 1000.0 / max(1e-6, mean_ms) if mean_ms > 0 else 0.0

    return {
        "frames_processed": len(records),
        "grounder_mode": grounder.mode,
        "tracks_path": str(tracks_path),
        "annotated_video_path": str(video_out_path),
        "mean_latency_ms": round(mean_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "algo_fps": round(algo_fps, 2),
        "sustained_fps": round(sustained_fps, 2),
        "records": records,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Project ATLAS Level 3 — Live Prompt-Driven Object Segmentation & Localization"
    )
    parser.add_argument("--prompt", required=True, help="Plain-English target object description")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--video", help="Path to input video file (e.g., clip.mp4)")
    src_group.add_argument("--live", help="Live camera index (0), frame directory, or stream URL")
    parser.add_argument(
        "--grounder",
        choices=["auto", "live", "local", "mock"],
        default="auto",
        help="Grounding mode (auto uses live API if VISION_API_KEY is set, else local/mock)",
    )
    parser.add_argument(
        "--out-dir",
        default=str(VISION_DIR / "out"),
        help="Output directory for tracks.jsonl and annotated.mp4",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit")
    parser.add_argument("--preview", action="store_true", help="Display live OpenCV preview window")

    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)

    if args.video:
        frames, fps_hint, size = _iter_video_frames(args.video, max_frames=args.max_frames)
    else:
        frames, fps_hint, size = _iter_live_frames(args.live, max_frames=args.max_frames)

    summary = run_frame_stream(
        frames=frames,
        prompt=args.prompt,
        out_dir=out_dir,
        fps_hint=fps_hint,
        frame_size=size,
        grounder_mode=args.grounder,
        preview=args.preview,
    )

    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k != "records"
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
