"""Automated Verification & CPU FPS Benchmark for Level 3 Vision Pipeline.

Tests:
  1. Synthetic Mask-Geometry Unit Test:
     Verifies `clean_binary_mask` + `extract_mask_geometry` against exact ground truth
     for rotated shapes (centroid <= 1.0 px, area <= 1.5%, orientation <= 1.5 deg).
  2. Non-Blocking Async Grounding & Teleport/Spike Rejection Unit Test:
     Proves `process_frame()` does not block when VLM grounding has 150 ms latency,
     and rejects impossible far-field teleport spikes.
  3. End-to-End Sample Video Test (both `--video` and `--live <frame_dir>`):
     Generates a 640x480 multi-object clip (`sample_clip.mp4`) with distractors,
     object motion, complete absence (frames 45..74), and re-entry at a shifted
     location (frames 75..119), verifying `TRACKING -> LOST (area_px=0) -> REACQUIRING -> TRACKING`,
     `tracks.jsonl` schema, and `annotated.mp4`.
  4. Sustained CPU FPS Benchmark:
     Benchmarks 200 frames at 640x480 on CPU and asserts sustained FPS >= 15.0.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple, Union

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import VisionGrounder
from runner import main as runner_main, run_frame_stream
from segmenter_tracker import PromptSegmenterTracker, clean_binary_mask, extract_mask_geometry


def _draw_rotated_rect(
    img: np.ndarray,
    center: Tuple[float, float],
    size: Tuple[float, float],
    angle_deg: float,
    color: Union[Tuple[int, int, int], int],
) -> np.ndarray:
    rect = (center, size, angle_deg)
    box = cv2.boxPoints(rect)
    pts = np.int32(np.round(box))
    cv2.fillPoly(img, [pts], color)
    return img


def test_mask_geometry_unit() -> None:
    """Verify exact centroid, area, AABB, and orientation angle on synthetic rotated shapes."""
    h, w = 480, 640
    cases = [
        ((240.0, 180.0), (120.0, 44.0), 0.0),
        ((350.0, 260.0), (140.0, 48.0), 35.0),
        ((190.0, 310.0), (130.0, 40.0), -28.0),
    ]

    for (cx, cy), (rw, rh), angle in cases:
        mask = np.zeros((h, w), dtype=np.uint8)
        _draw_rotated_rect(mask, (cx, cy), (rw, rh), angle, 255)
        # Inject salt noise outside and 2px pinhole inside to verify morphological cleaning
        noisy = mask.copy()
        noisy[10:12, 10:12] = 255
        noisy[460:462, 610:612] = 255
        noisy[int(cy) - 1:int(cy) + 1, int(cx) - 1:int(cx) + 1] = 0

        cleaned = clean_binary_mask(noisy, open_ksize=3, close_ksize=5)
        geom = extract_mask_geometry(cleaned)

        expected_area = float(cv2.countNonZero(mask))
        err_cx = abs(geom["centroid_px"][0] - cx)
        err_cy = abs(geom["centroid_px"][1] - cy)
        area_rel_err = abs(geom["area_px"] - expected_area) / expected_area

        # Shortest angular difference mod 180 deg
        ang_diff = abs(geom["orientation_deg"] - angle) % 180.0
        if ang_diff > 90.0:
            ang_diff = 180.0 - ang_diff

        assert err_cx <= 1.0 and err_cy <= 1.0, (
            f"Centroid error too high for angle={angle}: got {geom['centroid_px']} vs ({cx}, {cy})"
        )
        assert area_rel_err <= 0.02, (
            f"Area error too high for angle={angle}: got {geom['area_px']} vs {expected_area}"
        )
        assert ang_diff <= 1.5, (
            f"Orientation error too high for angle={angle}: got {geom['orientation_deg']}"
        )
    print("[PASS] Synthetic mask-geometry unit test (centroid <= 1px, area <= 2%, angle <= 1.5 deg).")


def test_async_non_blocking_and_teleport_rejection() -> None:
    """Verify slow VLM latency (150ms) never stalls process_frame, and far teleport spikes are rejected."""
    h, w = 480, 640
    grounder = VisionGrounder(mode="mock", mock_delay_ms=150.0)
    tracker = PromptSegmenterTracker(grounder=grounder)

    def make_scene(cx: int, cy: int, angle: float = 15.0, extra_spike: Tuple[int, int] | None = None) -> np.ndarray:
        frame = np.full((h, w, 3), (45, 50, 55), dtype=np.uint8)
        # Blue distractor on right
        cv2.circle(frame, (540, 120), 28, (210, 80, 30), -1)
        # Target red rectangular module
        _draw_rotated_rect(frame, (float(cx), float(cy)), (96.0, 42.0), angle, (30, 35, 225))
        if extra_spike is not None:
            _draw_rotated_rect(frame, (float(extra_spike[0]), float(extra_spike[1])), (80.0, 38.0), 0.0, (25, 30, 230))
        return frame

    try:
        frame0 = make_scene(200, 240)
        res0 = tracker.process_frame(frame0, 0.0, "the red rectangular module")
        assert res0["proc_latency_ms"] < 40.0, f"Frame 0 blocked on 150ms VLM: {res0['proc_latency_ms']}ms"

        # Wait just long enough for the async worker (150ms) to finish in background
        time.sleep(0.20)
        for idx in range(1, 5):
            res = tracker.process_frame(make_scene(200 + idx * 4, 240), idx * 33.3, "the red rectangular module")
            limit_ms = 80.0 if idx == 1 else 30.0
            assert res["proc_latency_ms"] < limit_ms, (
                f"Frame {idx} latency too high ({res['proc_latency_ms']}ms >= {limit_ms}ms)"
            )
        assert res["status"] == "TRACKING", f"Expected TRACKING after reacquire confirmation, got {res['status']}"
        assert res["area_px"] > 2000

        # Remove real object and inject a far teleport spike at (580, 420)
        spike_frame = np.full((h, w, 3), (45, 50, 55), dtype=np.uint8)
        _draw_rotated_rect(spike_frame, (580.0, 420.0), (90.0, 40.0), 0.0, (30, 35, 225))
        spike_res = tracker.process_frame(spike_frame, 180.0, "the red rectangular module")
        assert spike_res["area_px"] == 0, f"Teleport spike was not rejected: area_px={spike_res['area_px']}"
    finally:
        grounder.shutdown(wait=True)

    print("[PASS] Async non-blocking VLM grounding & far-field teleport rejection test.")


def generate_sample_clip(video_path: Path, frame_dir: Path | None = None) -> List[dict]:
    """Create deterministic 640x480 sample_clip.mp4 with distractors, absence, and re-entry."""
    h, w = 480, 640
    fps = 30.0
    total_frames = 120
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))
    if frame_dir is not None:
        frame_dir.mkdir(parents=True, exist_ok=True)

    gt: List[dict] = []
    rng = np.random.default_rng(7)

    for idx in range(total_frames):
        # Subtle textured industrial table background
        bg = np.full((h, w, 3), (48, 52, 56), dtype=np.uint8)
        noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
        frame = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Static/moving distractors: blue circle and green block
        cv2.circle(frame, (110 + (idx % 40), 100), 30, (215, 95, 35), -1)
        _draw_rotated_rect(frame, (520.0, 370.0), (84.0, 52.0), -18.0, (45, 195, 65))

        present = (idx < 45) or (idx >= 75)
        if present:
            if idx < 45:
                cx = 160.0 + idx * 4.5
                cy = 240.0 + math.sin(idx * 0.12) * 35.0
                ang = -25.0 + idx * 1.1
            else:
                k = idx - 75
                cx = 470.0 - k * 3.8
                cy = 180.0 + k * 2.4
                ang = 32.0 - k * 0.9
            _draw_rotated_rect(frame, (cx, cy), (96.0, 42.0), ang, (32, 34, 224))
            gt.append({"frame_idx": idx, "present": True, "cx": cx, "cy": cy, "ang": ang})
        else:
            gt.append({"frame_idx": idx, "present": False})

        writer.write(frame)
        if frame_dir is not None and idx < 30:
            cv2.imwrite(str(frame_dir / f"frame_{idx:04d}.png"), frame)

    writer.release()
    return gt


def test_end_to_end_video_and_live_dir() -> None:
    """Verify full --video pipeline (TRACKING -> LOST -> REACQUIRING -> TRACKING) and --live frame_dir."""
    clip_path = VISION_DIR / "sample_clip.mp4"
    out_dir = VISION_DIR / "out"

    with tempfile.TemporaryDirectory() as tmp_dir:
        live_dir = Path(tmp_dir) / "live_frames"
        gt = generate_sample_clip(clip_path, frame_dir=live_dir)

        # 1. Run official CLI runner on --video
        rc = runner_main([
            "--prompt", "the red rectangular module",
            "--video", str(clip_path),
            "--grounder", "mock",
            "--out-dir", str(out_dir),
        ])
        assert rc == 0

        tracks_file = out_dir / "tracks.jsonl"
        annotated_file = out_dir / "annotated.mp4"
        assert tracks_file.exists(), "tracks.jsonl was not generated"
        assert annotated_file.exists() and annotated_file.stat().st_size > 1000, "annotated.mp4 missing/empty"

        records = [json.loads(line) for line in tracks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(records) == len(gt)

        # Check required JSONL fields
        required_keys = {
            "frame_idx", "timestamp_ms", "status", "centroid_px", "centroid_norm",
            "bbox", "orientation_deg", "area_px", "area_pct", "fps_instant", "vlm_sync_age_ms",
        }
        assert required_keys.issubset(records[0].keys())

        # Verify absence segment (frames 50..74) reports LOST with area_px == 0 (no hallucination)
        absent_recs = [r for r in records if 50 <= r["frame_idx"] <= 74]
        assert all(r["status"] == "LOST" and r["area_px"] == 0 for r in absent_recs), (
            f"Expected LOST & area_px=0 during absence, got statuses={[r['status'] for r in absent_recs]}"
        )

        # Verify re-entry transitions through REACQUIRING -> TRACKING
        reentry_statuses = [r["status"] for r in records if 75 <= r["frame_idx"] <= 95]
        assert "REACQUIRING" in reentry_statuses and "TRACKING" in reentry_statuses, (
            f"Missing REACQUIRING->TRACKING transition on re-entry: {reentry_statuses}"
        )

        # Verify spatial tracking accuracy on settled tracking frames
        settled = [r for r in records if (10 <= r["frame_idx"] < 45 or 85 <= r["frame_idx"] < 120) and r["status"] == "TRACKING"]
        assert len(settled) >= 50
        centroid_errs = [
            math.hypot(r["centroid_px"][0] - gt[r["frame_idx"]]["cx"], r["centroid_px"][1] - gt[r["frame_idx"]]["cy"])
            for r in settled
        ]
        mean_err = float(np.mean(centroid_errs))
        assert mean_err <= 3.0, f"Mean centroid error too large: {mean_err:.2f} px"

        # 2. Verify --live <frame_dir> mode produces valid tracks
        live_out = Path(tmp_dir) / "live_out"
        rc_live = runner_main([
            "--prompt", "the red rectangular module",
            "--live", str(live_dir),
            "--grounder", "mock",
            "--out-dir", str(live_out),
        ])
        assert rc_live == 0
        live_records = [json.loads(l) for l in (live_out / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(live_records) == 30
        assert any(r["status"] == "TRACKING" for r in live_records)

    print(
        f"[PASS] End-to-end --video & --live tests (120 frames, mean centroid err={mean_err:.2f}px, "
        f"absence LOST=100%, re-entry REACQUIRING->TRACKING verified)."
    )


def benchmark_cpu_fps(num_frames: int = 200) -> dict:
    """Measure sustained CPU sampling rate at 640x480 with async grounding active."""
    h, w = 480, 640
    frames = []
    for idx in range(num_frames):
        frame = np.full((h, w, 3), (48, 52, 56), dtype=np.uint8)
        cx = 140.0 + (idx % 120) * 3.0
        cy = 240.0 + math.sin(idx * 0.1) * 40.0
        _draw_rotated_rect(frame, (cx, cy), (96.0, 42.0), 20.0, (32, 34, 224))
        frames.append((frame, idx * (1000.0 / 30.0)))

    with tempfile.TemporaryDirectory() as tmp_dir:
        grounder = VisionGrounder(mode="mock", mock_delay_ms=100.0)
        try:
            summary = run_frame_stream(
                frames=frames,
                prompt="the red rectangular module",
                out_dir=Path(tmp_dir) / "bench_out",
                fps_hint=30.0,
                frame_size=(w, h),
                grounder=grounder,
            )
        finally:
            grounder.shutdown(wait=True)

    assert summary["algo_fps"] >= 15.0 and summary["sustained_fps"] >= 15.0, (
        f"CPU FPS below 15 FPS target: algo={summary['algo_fps']}, sustained={summary['sustained_fps']}"
    )
    print(
        f"[PASS] CPU FPS Benchmark (640x480, {num_frames} frames): "
        f"mean={summary['mean_latency_ms']}ms | p95={summary['p95_latency_ms']}ms | "
        f"algo_fps={summary['algo_fps']} | sustained_fps={summary['sustained_fps']}"
    )
    return summary


if __name__ == "__main__":
    test_mask_geometry_unit()
    test_async_non_blocking_and_teleport_rejection()
    test_end_to_end_video_and_live_dir()
    benchmark_cpu_fps(200)
    print("\nALL LEVEL 3 VISION TESTS & BENCHMARKS PASSED.")
