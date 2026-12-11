"""High-FPS CPU segmentation, mask cleaning, geometry extraction, and tracking.

Pure local computer vision pipeline decoupled from slow async VLM grounding:
  - Learns a discriminative HSV + CIE Lab appearance model from the latest
    grounding ROI (core foreground vs. surrounding background ring).
  - Segments and cleans the binary mask every frame via morphological open/close
    and connected-component selection.
  - Computes centroid, tight AABB, OBB, principal-axis orientation angle, and area
    strictly from the cleaned binary segmentation mask.
  - Enforces teleport/area-spike rejection and absence detection (`LOST` with
    `area_px = 0` and no hallucinated mask; clean `LOST -> REACQUIRING -> TRACKING`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from grounder import GroundingResult, VisionGrounder


def clean_binary_mask(
    raw_mask: np.ndarray,
    open_ksize: int = 3,
    close_ksize: int = 5,
) -> np.ndarray:
    """Clean a raw uint8 binary mask (0/255) using morphological open then close."""
    mask = (raw_mask > 0).astype(np.uint8) * 255
    if open_ksize >= 3:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    if close_ksize >= 3:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    return mask


def extract_mask_geometry(binary_mask: np.ndarray) -> Dict[str, Any]:
    """Compute exact spatial metrics directly from a cleaned binary mask (0/255)."""
    h, w = binary_mask.shape[:2]
    mask_u8 = (binary_mask > 0).astype(np.uint8) * 255
    moments = cv2.moments(mask_u8, binaryImage=True)
    m00 = float(moments["m00"])

    if m00 <= 0.0:
        return {
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "obb_corners": None,
            "orientation_deg": None,
        }

    cx = float(moments["m10"]) / m00
    cy = float(moments["m01"]) / m00
    area_px = int(round(m00))
    area_pct = round(100.0 * float(area_px) / float(max(1, h * w)), 4)

    bx, by, bw, bh = cv2.boundingRect(mask_u8)

    # Principal-axis angle from second-order central moments in image coords (+X right, +Y down)
    mu20 = float(moments["mu20"])
    mu02 = float(moments["mu02"])
    mu11 = float(moments["mu11"])
    if abs(mu20 - mu02) < 1e-9 and abs(mu11) < 1e-9:
        theta_deg = 0.0
    else:
        theta_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
        theta_deg = math.degrees(theta_rad)
        # Normalize to [-90.0, 90.0)
        if theta_deg >= 90.0:
            theta_deg -= 180.0
        elif theta_deg < -90.0:
            theta_deg += 180.0

    pts = cv2.findNonZero(mask_u8)
    obb_corners: Optional[List[List[float]]] = None
    if pts is not None and len(pts) >= 3:
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)
        obb_corners = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in box]

    return {
        "area_px": area_px,
        "area_pct": area_pct,
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / float(w), 5), round(cy / float(h), 5)],
        "bbox": [int(bx), int(by), int(bw), int(bh)],
        "obb_corners": obb_corners,
        "orientation_deg": round(theta_deg, 2),
    }


@dataclass
class TargetAppearanceModel:
    """Discriminative HSV + CIE Lab foreground appearance model learned from grounding ROI."""

    hs_ratio_lut: np.ndarray  # (24, 16) float32 foreground-vs-background likelihood weights
    fg_lab_med: np.ndarray    # (3,) float32 median [L, a, b]
    fg_lab_scale: np.ndarray  # (3,) float32 scale [L, a, b]
    bg_lab_med: np.ndarray    # (3,) float32 median [L, a, b]
    is_chromatic: bool
    ref_area_px: float
    ref_bbox_wh: Tuple[int, int]


def build_appearance_model(
    frame_bgr: np.ndarray,
    bbox_norm: Tuple[float, float, float, float],
) -> Optional[TargetAppearanceModel]:
    """Learn foreground vs. local background appearance from a grounded bounding box."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 2, int(round(bbox_norm[0] * w))))
    y1 = max(0, min(h - 2, int(round(bbox_norm[1] * h))))
    x2 = max(x1 + 2, min(w, int(round(bbox_norm[2] * w))))
    y2 = max(y1 + 2, min(h, int(round(bbox_norm[3] * h))))

    bw = x2 - x1
    bh = y2 - y1
    if bw < 4 or bh < 4:
        return None

    # Inner core (60% of bbox) represents pure target foreground
    pad_x = int(round(bw * 0.20))
    pad_y = int(round(bh * 0.20))
    cx1 = min(x2 - 1, x1 + pad_x)
    cy1 = min(y2 - 1, y1 + pad_y)
    cx2 = max(cx1 + 2, x2 - pad_x)
    cy2 = max(cy1 + 2, y2 - pad_y)

    # Local background ring outside bbox
    margin_x = max(8, int(round(bw * 0.45)))
    margin_y = max(8, int(round(bh * 0.45)))
    rx1 = max(0, x1 - margin_x)
    ry1 = max(0, y1 - margin_y)
    rx2 = min(w, x2 + margin_x)
    ry2 = min(h, y2 + margin_y)

    patch_bgr = frame_bgr[ry1:ry2, rx1:rx2]
    patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    patch_lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)

    fg_mask = np.zeros(patch_bgr.shape[:2], dtype=np.uint8)
    fg_mask[(cy1 - ry1):(cy2 - ry1), (cx1 - rx1):(cx2 - rx1)] = 255

    bg_mask = np.full(patch_bgr.shape[:2], 255, dtype=np.uint8)
    bg_mask[(y1 - ry1):(y2 - ry1), (x1 - rx1):(x2 - rx1)] = 0

    fg_hsv_pixels = patch_hsv[fg_mask > 0]
    fg_lab_pixels = patch_lab[fg_mask > 0]
    bg_lab_pixels = patch_lab[bg_mask > 0]

    if len(fg_lab_pixels) < 4:
        return None
    if len(bg_lab_pixels) < 16:
        bg_lab_pixels = patch_lab.reshape(-1, 3)

    fg_lab_med = np.median(fg_lab_pixels, axis=0).astype(np.float32)
    bg_lab_med = np.median(bg_lab_pixels, axis=0).astype(np.float32)
    mad = np.median(np.abs(fg_lab_pixels - fg_lab_med), axis=0).astype(np.float32)
    fg_lab_scale = np.maximum(mad * 1.4826, np.array([14.0, 9.0, 9.0], dtype=np.float32))

    # 2D Hue-Saturation histogram ratio (24 x 16 bins)
    h_bins, s_bins = 24, 16
    fg_hist = cv2.calcHist([patch_hsv], [0, 1], fg_mask, [h_bins, s_bins], [0, 180, 0, 256])
    bg_hist = cv2.calcHist([patch_hsv], [0, 1], bg_mask, [h_bins, s_bins], [0, 180, 0, 256])

    fg_prob = (fg_hist + 0.5) / float(fg_hist.sum() + 0.5 * h_bins * s_bins)
    bg_prob = (bg_hist + 0.5) / float(bg_hist.sum() + 0.5 * h_bins * s_bins)
    ratio = np.clip(np.log(fg_prob / bg_prob), 0.0, 4.0) / 4.0

    is_chromatic = float(np.median(fg_hsv_pixels[:, 1])) >= 42.0

    return TargetAppearanceModel(
        hs_ratio_lut=ratio.astype(np.float32),
        fg_lab_med=fg_lab_med,
        fg_lab_scale=fg_lab_scale,
        bg_lab_med=bg_lab_med,
        is_chromatic=is_chromatic,
        ref_area_px=float(bw * bh) * 0.78,
        ref_bbox_wh=(bw, bh),
    )


def _compute_likelihood_map(
    roi_bgr: np.ndarray,
    model: TargetAppearanceModel,
) -> np.ndarray:
    """Compute per-pixel foreground likelihood in [0.0, 1.0] inside an ROI."""
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)

    inv_s0, inv_s1, inv_s2 = (1.0 / model.fg_lab_scale).tolist()
    fl0, fl1, fl2 = model.fg_lab_med.tolist()
    bl0, bl1, bl2 = model.bg_lab_med.tolist()

    l_ch = roi_lab[:, :, 0]
    a_ch = roi_lab[:, :, 1]
    b_ch = roi_lab[:, :, 2]

    fg_sq = (
        ((l_ch - fl0) * inv_s0) ** 2
        + ((a_ch - fl1) * inv_s1) ** 2
        + ((b_ch - fl2) * inv_s2) ** 2
    )
    bg_sq = (
        ((l_ch - bl0) * inv_s0) ** 2
        + ((a_ch - bl1) * inv_s1) ** 2
        + ((b_ch - bl2) * inv_s2) ** 2
    )

    lab_sim = np.exp(-0.35 * fg_sq)
    bg_penalty = np.clip(np.sqrt(bg_sq) - 0.55 * np.sqrt(fg_sq) + 0.4, 0.0, 1.0)
    lab_score = lab_sim * bg_penalty

    if not model.is_chromatic:
        return np.clip(lab_score, 0.0, 1.0).astype(np.float32)

    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h_idx = (roi_hsv[:, :, 0].astype(np.int32) * 24) // 180
    s_idx = roi_hsv[:, :, 1].astype(np.int32) >> 4
    hs_score = model.hs_ratio_lut[h_idx, s_idx]

    combined = 0.55 * lab_score + 0.45 * hs_score
    return np.clip(combined, 0.0, 1.0).astype(np.float32)


class PromptSegmenterTracker:
    """High-FPS prompt-driven segmentation & temporal tracker."""

    def __init__(
        self,
        grounder: VisionGrounder,
        keyframe_interval_ms: float = 1800.0,
        reacquire_interval_ms: float = 350.0,
        max_proc_width: int = 640,
        min_fg_score: float = 0.42,
        occlusion_grace_frames: int = 2,
    ) -> None:
        self.grounder = grounder
        self.keyframe_interval_ms = float(keyframe_interval_ms)
        self.reacquire_interval_ms = float(reacquire_interval_ms)
        self.max_proc_width = int(max_proc_width)
        self.min_fg_score = float(min_fg_score)
        self.occlusion_grace_frames = int(occlusion_grace_frames)

        self.status: str = "REACQUIRING"
        self.model: Optional[TargetAppearanceModel] = None
        self.frame_idx: int = 0
        self.last_timestamp_ms: Optional[float] = None
        self.last_ground_submit_ms: float = -1e9

        self.prev_centroid: Optional[Tuple[float, float]] = None
        self.ema_velocity: Tuple[float, float] = (0.0, 0.0)
        self.ema_area: float = 0.0
        self.prev_bbox: Optional[Tuple[int, int, int, int]] = None
        self.missed_frames: int = 0
        self.reacquire_hits: int = 0
        self.last_confidence: float = 0.0
        self.active_prompt: Optional[str] = None
        self._consecutive_not_found: int = 0

    def update_prompt(self, new_prompt: str) -> None:
        """Reset appearance model and discard stale VLM results when the target prompt changes."""
        cleaned = (new_prompt or "").strip()
        if cleaned == self.active_prompt:
            return
        self.active_prompt = cleaned
        self.status = "REACQUIRING"
        self.model = None
        self.prev_centroid = None
        self.prev_bbox = None
        self.ema_velocity = (0.0, 0.0)
        self.ema_area = 0.0
        self.missed_frames = 0
        self.reacquire_hits = 0
        self.last_confidence = 0.0
        self._consecutive_not_found = 0
        self.last_ground_submit_ms = -1e9
        self.grounder.invalidate_inflight()

    def _maybe_schedule_grounding(
        self,
        frame_bgr: np.ndarray,
        prompt: str,
        timestamp_ms: float,
    ) -> None:
        if self.grounder.is_busy:
            return
        since_submit = timestamp_ms - self.last_ground_submit_ms
        if self.model is None:
            interval = self.reacquire_interval_ms
        elif self.status in {"LOST", "REACQUIRING"}:
            interval = self.reacquire_interval_ms
        else:
            interval = self.keyframe_interval_ms

        if self.frame_idx == 0 or since_submit >= interval:
            if self.grounder.submit_async(frame_bgr, prompt, self.frame_idx, timestamp_ms):
                self.last_ground_submit_ms = timestamp_ms

    def _apply_grounding_result(self, res: GroundingResult, frame_shape: Tuple[int, int]) -> None:
        h, w = frame_shape
        if res.error:
            return

        if not res.found or res.bbox_norm is None:
            self._consecutive_not_found += 1
            # Grounder confirms target absent (immediate if local track missed, or after 2 consecutive VLM misses)
            if self.status != "TRACKING" or self.missed_frames > 0 or self._consecutive_not_found >= 2:
                self.status = "LOST"
                self.model = None
                self.prev_centroid = None
                self.prev_bbox = None
                self.reacquire_hits = 0
                self.ema_velocity = (0.0, 0.0)
            return

        self._consecutive_not_found = 0

        ref_frame = res.frame_bgr
        if ref_frame is None:
            return
        new_model = build_appearance_model(ref_frame, res.bbox_norm)
        if new_model is None:
            return

        self.model = new_model
        self.last_confidence = float(res.confidence)

        x1, y1, x2, y2 = res.bbox_norm
        gcx = 0.5 * (x1 + x2) * w
        gcy = 0.5 * (y1 + y2) * h
        gbw = max(8, int(round((x2 - x1) * w)))
        gbh = max(8, int(round((y2 - y1) * h)))

        if self.status in {"LOST", "REACQUIRING"} or self.prev_centroid is None:
            self.prev_centroid = (gcx, gcy)
            self.prev_bbox = (int(round(x1 * w)), int(round(y1 * h)), gbw, gbh)
            self.ema_area = new_model.ref_area_px
            self.ema_velocity = (0.0, 0.0)
            self.status = "REACQUIRING"
            self.reacquire_hits = 0
        else:
            # Check if local tracker drifted far from fresh VLM grounding
            dist = math.hypot(gcx - self.prev_centroid[0], gcy - self.prev_centroid[1])
            if dist > max(gbw, gbh) * 1.4:
                self.prev_centroid = (gcx, gcy)
                self.prev_bbox = (int(round(x1 * w)), int(round(y1 * h)), gbw, gbh)
                self.ema_velocity = (0.0, 0.0)
                self.status = "REACQUIRING"
                self.reacquire_hits = 0

    def _segment_frame(
        self,
        work_bgr: np.ndarray,
        dt_sec: float,
    ) -> Tuple[np.ndarray, float]:
        """Run fast local segmentation and temporal gating; returns (clean_mask, confidence)."""
        h, w = work_bgr.shape[:2]
        empty = np.zeros((h, w), dtype=np.uint8)
        if self.model is None:
            return empty, 0.0

        diag = math.hypot(w, h)
        min_area = max(60, int(0.00045 * h * w))
        max_area = int(0.75 * h * w)

        # Determine search ROI (use local ROI when TRACKING or confirming REACQUIRING hit)
        use_local_roi = (
            (self.status == "TRACKING" or (self.status == "REACQUIRING" and self.reacquire_hits >= 1))
            and self.prev_centroid is not None
            and self.prev_bbox is not None
        )

        if use_local_roi:
            pred_cx = self.prev_centroid[0] + self.ema_velocity[0] * dt_sec
            pred_cy = self.prev_centroid[1] + self.ema_velocity[1] * dt_sec
            pred_cx = max(0.0, min(float(w - 1), pred_cx))
            pred_cy = max(0.0, min(float(h - 1), pred_cy))

            bw, bh = self.prev_bbox[2], self.prev_bbox[3]
            half_w = max(64, int(round(bw * 1.35)))
            half_h = max(64, int(round(bh * 1.35)))
            rx1 = max(0, int(round(pred_cx)) - half_w)
            ry1 = max(0, int(round(pred_cy)) - half_h)
            rx2 = min(w, int(round(pred_cx)) + half_w)
            ry2 = min(h, int(round(pred_cy)) + half_h)
            roi_bgr = work_bgr[ry1:ry2, rx1:rx2]
            roi_scale_x, roi_scale_y = 1.0, 1.0
        else:
            pred_cx = self.prev_centroid[0] if self.prev_centroid else 0.5 * w
            pred_cy = self.prev_centroid[1] if self.prev_centroid else 0.5 * h
            rx1, ry1, rx2, ry2 = 0, 0, w, h
            if w >= 480:
                roi_bgr = cv2.pyrDown(work_bgr)
                roi_scale_x = float(w) / float(roi_bgr.shape[1])
                roi_scale_y = float(h) / float(roi_bgr.shape[0])
            else:
                roi_bgr = work_bgr
                roi_scale_x, roi_scale_y = 1.0, 1.0

        if roi_bgr.size == 0:
            return empty, 0.0

        likelihood = _compute_likelihood_map(roi_bgr, self.model)
        raw_bin = (likelihood >= self.min_fg_score).astype(np.uint8) * 255
        clean_roi = clean_binary_mask(raw_bin, open_ksize=3, close_ksize=5)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(clean_roi, connectivity=8)
        if num_labels <= 1:
            return empty, 0.0

        max_jump_px = max(95.0, 0.25 * diag)
        ref_area = self.ema_area if self.ema_area > 0 else self.model.ref_area_px
        area_scale = roi_scale_x * roi_scale_y

        best_lbl = -1
        best_score = -1e9
        best_conf = 0.0

        for lbl in range(1, num_labels):
            area = int(round(stats[lbl, cv2.CC_STAT_AREA] * area_scale))
            if area < min_area or area > max_area:
                continue

            # Area spike rejection when actively tracking
            if self.status == "TRACKING" and ref_area > 0:
                area_ratio = float(area) / ref_area
                if area_ratio > 3.5 or area_ratio < 0.22:
                    continue

            ccx = float(centroids[lbl][0]) * roi_scale_x + rx1
            ccy = float(centroids[lbl][1]) * roi_scale_y + ry1
            jump_dist = math.hypot(ccx - pred_cx, ccy - pred_cy)

            # Impossible teleport rejection when tracking or confirming re-acquisition
            if (
                self.status == "TRACKING"
                or (self.status == "REACQUIRING" and self.reacquire_hits >= 1)
            ) and jump_dist > max_jump_px:
                continue

            comp_mask = labels == lbl
            mean_lk = float(likelihood[comp_mask].mean())
            if mean_lk < self.min_fg_score:
                continue

            area_consistency = 1.0 - min(1.0, abs(float(area) - ref_area) / max(1.0, ref_area))
            dist_norm = jump_dist / max(1.0, diag)
            prox_weight = 2.2 if self.status == "TRACKING" else 0.35

            score = mean_lk * 2.5 + area_consistency * 0.8 - prox_weight * dist_norm
            if score > best_score:
                best_score = score
                best_lbl = lbl
                best_conf = min(1.0, mean_lk)

        if best_lbl < 1:
            return empty, 0.0

        # Build clean global binary mask containing ONLY the validated target component
        comp_u8 = np.where(labels == best_lbl, np.uint8(255), np.uint8(0))
        if roi_scale_x != 1.0 or roi_scale_y != 1.0:
            comp_u8 = cv2.resize(comp_u8, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_NEAREST)
        full_mask = empty
        full_mask[ry1:ry2, rx1:rx2] = comp_u8
        return full_mask, best_conf

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: float,
        description: str,
    ) -> Dict[str, Any]:
        """Process one BGR video/stream frame and return cleaned mask + spatial metrics."""
        t_start = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]

        # Scale working resolution if larger than max_proc_width for consistent CPU FPS
        if orig_w > self.max_proc_width:
            scale = float(self.max_proc_width) / float(orig_w)
            work_w = self.max_proc_width
            work_h = max(1, int(round(orig_h * scale)))
            work_bgr = cv2.resize(frame_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            work_bgr = frame_bgr
            work_w, work_h = orig_w, orig_h

        dt_sec = (
            max(1e-3, (float(timestamp_ms) - self.last_timestamp_ms) / 1000.0)
            if self.last_timestamp_ms is not None
            else (1.0 / 30.0)
        )

        # Detect live prompt change and reset tracker state cleanly
        if self.active_prompt is None:
            self.active_prompt = (description or "").strip()
        elif (description or "").strip() != self.active_prompt:
            self.update_prompt(description)

        # 1. Poll any completed async grounding result (strictly non-blocking)
        completed = self.grounder.poll_result()
        if completed is not None:
            if not completed.prompt or completed.prompt.strip() == self.active_prompt:
                self._apply_grounding_result(completed, (orig_h, orig_w))

        # 2. Schedule new async grounding on startup, periodic keyframes, or lost/reacquiring
        self._maybe_schedule_grounding(work_bgr, self.active_prompt or description, float(timestamp_ms))

        # 3. Fast local segmentation on working resolution
        # Temporarily map prev_centroid/prev_bbox to work resolution if scaled
        scale_x = float(work_w) / float(orig_w)
        scale_y = float(work_h) / float(orig_h)
        saved_centroid = self.prev_centroid
        saved_bbox = self.prev_bbox
        saved_vel = self.ema_velocity
        saved_area = self.ema_area

        if scale_x != 1.0 and self.prev_centroid is not None:
            self.prev_centroid = (self.prev_centroid[0] * scale_x, self.prev_centroid[1] * scale_y)
            self.ema_velocity = (self.ema_velocity[0] * scale_x, self.ema_velocity[1] * scale_y)
            self.ema_area = self.ema_area * scale_x * scale_y
            if self.prev_bbox is not None:
                bx, by, bw, bh = self.prev_bbox
                self.prev_bbox = (
                    int(round(bx * scale_x)),
                    int(round(by * scale_y)),
                    max(4, int(round(bw * scale_x))),
                    max(4, int(round(bh * scale_y))),
                )

        work_mask, seg_conf = self._segment_frame(work_bgr, dt_sec)

        # Restore original-scale tracking state before updating from full-res geometry
        self.prev_centroid = saved_centroid
        self.prev_bbox = saved_bbox
        self.ema_velocity = saved_vel
        self.ema_area = saved_area

        if (work_w, work_h) != (orig_w, orig_h):
            clean_mask = cv2.resize(work_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        else:
            clean_mask = work_mask

        geom = extract_mask_geometry(clean_mask)
        displacement_px = 0.0
        velocity_px_s = [0.0, 0.0]

        if geom["area_px"] > 0 and geom["centroid_px"] is not None:
            cx, cy = geom["centroid_px"]
            if self.prev_centroid is not None and self.status == "TRACKING":
                dx = cx - self.prev_centroid[0]
                dy = cy - self.prev_centroid[1]
                displacement_px = round(math.hypot(dx, dy), 2)
                vx = dx / dt_sec
                vy = dy / dt_sec
                velocity_px_s = [round(vx, 2), round(vy, 2)]
                self.ema_velocity = (
                    0.6 * vx + 0.4 * self.ema_velocity[0],
                    0.6 * vy + 0.4 * self.ema_velocity[1],
                )
            else:
                self.ema_velocity = (0.0, 0.0)

            self.prev_centroid = (cx, cy)
            self.prev_bbox = tuple(geom["bbox"])
            self.ema_area = (
                0.7 * float(geom["area_px"]) + 0.3 * self.ema_area
                if self.ema_area > 0
                else float(geom["area_px"])
            )
            self.missed_frames = 0
            self.last_confidence = round(float(seg_conf), 3)

            if self.status == "LOST":
                # First frame after absence enters REACQUIRING before confirming TRACKING
                self.status = "REACQUIRING"
                self.reacquire_hits = 1
            elif self.status == "REACQUIRING":
                self.reacquire_hits += 1
                if self.reacquire_hits >= 2:
                    self.status = "TRACKING"
        else:
            # Object absent or rejected: never hallucinate a mask
            self.missed_frames += 1
            self.reacquire_hits = 0
            self.last_confidence = 0.0
            self.ema_velocity = (0.0, 0.0)
            if self.status == "TRACKING" and self.missed_frames <= self.occlusion_grace_frames:
                self.status = "REACQUIRING"
            elif self.model is not None or self.missed_frames > self.occlusion_grace_frames:
                self.status = "LOST"

        proc_ms = (time.perf_counter() - t_start) * 1000.0
        fps_instant = round(1000.0 / max(1e-3, proc_ms), 2)
        vlm_sync_age_ms = (
            round(float(timestamp_ms) - self.grounder.last_sync_timestamp_ms, 2)
            if self.grounder.last_sync_timestamp_ms is not None
            else None
        )

        out = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(float(timestamp_ms), 2),
            "status": self.status,
            "centroid_px": geom["centroid_px"],
            "centroid_norm": geom["centroid_norm"],
            "bbox": geom["bbox"],
            "obb_corners": geom["obb_corners"],
            "orientation_deg": geom["orientation_deg"],
            "area_px": geom["area_px"],
            "area_pct": geom["area_pct"],
            "displacement_px": displacement_px,
            "velocity_px_s": velocity_px_s,
            "confidence": self.last_confidence,
            "fps_instant": fps_instant,
            "proc_latency_ms": round(proc_ms, 3),
            "vlm_sync_age_ms": vlm_sync_age_ms,
            "mask": clean_mask,
        }

        self.frame_idx += 1
        self.last_timestamp_ms = float(timestamp_ms)
        return out
