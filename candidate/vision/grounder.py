"""Pluggable asynchronous Vision-Language Grounding adapter for Level 3.

Supports:
  1. Live VLM/LLM REST APIs (OpenAI-compatible /v1/chat/completions and Gemini REST :generateContent)
     configured strictly via environment variables / `.env`:
       - VISION_API_URL
       - VISION_API_KEY
       - VISION_MODEL
       - VISION_API_FORMAT (auto | openai | gemini)
  2. Offline / Mock grounding mode (zero paid API keys required) using a
     prompt-aware HSV + morphological salience grounder or caller-supplied mock JSON.

All network/grounding work executes asynchronously on a single background worker
thread (`ThreadPoolExecutor(max_workers=1)`) so the main segmentation/tracking loop
never blocks.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from dotenv import load_dotenv

# Color keyword -> list of OpenCV HSV bounds [(h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi)]
# OpenCV H in [0, 179], S in [0, 255], V in [0, 255].
COLOR_HSV_TABLE: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "red": [((0, 70, 50), (10, 255, 255)), ((168, 70, 50), (179, 255, 255))],
    "crimson": [((0, 70, 40), (10, 255, 255)), ((165, 70, 40), (179, 255, 255))],
    "orange": [((11, 80, 60), (24, 255, 255))],
    "yellow": [((22, 80, 70), (36, 255, 255))],
    "green": [((38, 60, 45), (85, 255, 255))],
    "cyan": [((84, 70, 60), (102, 255, 255))],
    "teal": [((80, 60, 50), (100, 255, 255))],
    "blue": [((98, 70, 50), (132, 255, 255))],
    "purple": [((130, 50, 45), (162, 255, 255))],
    "magenta": [((145, 70, 50), (170, 255, 255))],
    "pink": [((150, 40, 100), (175, 255, 255))],
    "white": [((0, 0, 200), (179, 45, 255))],
    "silver": [((0, 0, 130), (179, 55, 235))],
    "gray": [((0, 0, 70), (179, 50, 190))],
    "grey": [((0, 0, 70), (179, 50, 190))],
    "black": [((0, 0, 0), (179, 80, 55))],
}

GROUNDING_SYSTEM_PROMPT = (
    "You are a precision robotic vision grounding model. "
    "Locate the single object in the image that best matches the user's description. "
    "Respond ONLY with valid JSON (no markdown fences) matching this exact schema:\n"
    '{"found": true|false, "bbox_norm": [x1, y1, x2, y2], "confidence": 0.0..1.0, '
    '"label": "short object label", "color_hint": "primary color"}\n'
    "Coordinates [x1, y1, x2, y2] MUST be normalized to [0.0, 1.0] where (0,0) is top-left "
    "and (1,1) is bottom-right, with x1 < x2 and y1 < y2. "
    'If the described object is absent or not clearly visible, return {"found": false, "bbox_norm": null, "confidence": 0.0, "label": "", "color_hint": ""}.'
)


@dataclass
class GroundingResult:
    """Structured output returned by VisionGrounder."""

    found: bool
    bbox_norm: Optional[Tuple[float, float, float, float]]
    confidence: float
    label: str
    color_hint: str
    frame_idx: int
    timestamp_ms: float
    source: str
    latency_ms: float = 0.0
    error: Optional[str] = None
    frame_bgr: Optional[np.ndarray] = None
    prompt: str = ""


def _is_placeholder_key(key: str) -> bool:
    cleaned = (key or "").strip().lower()
    return (
        not cleaned
        or cleaned in {"your_api_key_here", "changeme", "none", "null", "placeholder"}
        or cleaned.startswith("your_")
    )


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Parse JSON from a raw VLM text response, tolerating code fences."""
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _normalize_bbox(raw_box: Any) -> Optional[Tuple[float, float, float, float]]:
    """Validate and normalize [x1, y1, x2, y2] into [0.0, 1.0]."""
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None
    vals = [float(v) for v in raw_box]
    # Support VLMs that emit 0..1000 integer coordinates
    if max(vals) > 1.5:
        vals = [v / 1000.0 for v in vals]
    x1, y1, x2, y2 = vals
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))
    if x2 - x1 < 0.005 or y2 - y1 < 0.005:
        return None
    return (x1, y1, x2, y2)


def _encode_frame_b64(frame_bgr: np.ndarray, max_dim: int = 512) -> str:
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    if scale < 1.0:
        resized = cv2.resize(
            frame_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = frame_bgr
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame for VLM grounding.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _offline_prompt_ground(
    frame_bgr: np.ndarray,
    prompt: str,
    frame_idx: int,
    timestamp_ms: float,
    delay_ms: float = 0.0,
) -> GroundingResult:
    """Deterministic offline prompt-aware color + shape grounder for dev/testing without API keys."""
    t0 = time.perf_counter()
    if delay_ms > 0:
        time.sleep(delay_ms / 1000.0)

    h, w = frame_bgr.shape[:2]
    lower = (prompt or "").lower()
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    matched_colors = [c for c in COLOR_HSV_TABLE if re.search(r"\b" + re.escape(c) + r"\b", lower)]
    mask = np.zeros((h, w), dtype=np.uint8)

    if matched_colors:
        for cname in matched_colors:
            for lo, hi in COLOR_HSV_TABLE[cname]:
                part = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
                mask = cv2.bitwise_or(mask, part)
    else:
        # Generic foreground salience fallback when prompt specifies no known color word:
        # pick high-saturation or high-contrast regions against the median background color.
        bg_bgr = np.median(frame_bgr.reshape(-1, 3), axis=0)
        diff = np.linalg.norm(frame_bgr.astype(np.float32) - bg_bgr.astype(np.float32), axis=2)
        mask = (diff > 28.0).astype(np.uint8) * 255

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(60, int(0.0005 * h * w))
    max_area = int(0.75 * h * w)

    # Spatial hint keywords (left, right, top, bottom, center)
    prefer_left = "left" in lower
    prefer_right = "right" in lower
    prefer_top = "top" in lower or "upper" in lower
    prefer_bottom = "bottom" in lower or "lower" in lower

    # Shape hint keywords
    want_circle = any(k in lower for k in ("circle", "round", "ball", "mug", "cup", "cap", "disc", "disk"))
    want_rect = any(k in lower for k in ("rect", "rectangular", "box", "block", "module", "square", "wrench"))

    best_score = -1e9
    best_bbox: Optional[Tuple[float, float, float, float]] = None

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = [int(v) for v in stats[lbl]]
        if area < min_area or area > max_area:
            continue
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        nx, ny = cx / float(w), cy / float(h)

        # Base score prefers substantial clean objects
        score = float(area) / float(h * w) * 10.0

        # Shape matching bonus
        fill_ratio = float(area) / float(max(1, bw * bh))
        if want_circle and 0.65 <= fill_ratio <= 0.88:
            score += 1.5
        if want_rect and fill_ratio >= 0.82:
            score += 1.5

        # Spatial hints
        if prefer_left:
            score += (1.0 - nx) * 2.0
        if prefer_right:
            score += nx * 2.0
        if prefer_top:
            score += (1.0 - ny) * 2.0
        if prefer_bottom:
            score += ny * 2.0

        if score > best_score:
            best_score = score
            # Add tiny 4px margin around tight contour box as a simulated VLM bbox
            pad_x = 4
            pad_y = 4
            x1 = max(0, x - pad_x) / float(w)
            y1 = max(0, y - pad_y) / float(h)
            x2 = min(w, x + bw + pad_x) / float(w)
            y2 = min(h, y + bh + pad_y) / float(h)
            best_bbox = (x1, y1, x2, y2)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if best_bbox is None:
        return GroundingResult(
            found=False,
            bbox_norm=None,
            confidence=0.0,
            label="",
            color_hint=matched_colors[0] if matched_colors else "",
            frame_idx=frame_idx,
            timestamp_ms=timestamp_ms,
            source="offline-mock",
            latency_ms=elapsed_ms,
            frame_bgr=frame_bgr,
            prompt=prompt,
        )

    return GroundingResult(
        found=True,
        bbox_norm=best_bbox,
        confidence=0.9,
        label=prompt[:48],
        color_hint=matched_colors[0] if matched_colors else "",
        frame_idx=frame_idx,
        timestamp_ms=timestamp_ms,
        source="offline-mock",
        latency_ms=elapsed_ms,
        frame_bgr=frame_bgr,
        prompt=prompt,
    )


class VisionGrounder:
    """Pluggable async plain-English VLM/LLM grounding client.

    Never blocks the caller's frame loop: `submit_async()` schedules at most one
    concurrent request on a single background worker thread, and `poll_result()`
    returns completed results non-blockingly.
    """

    def __init__(
        self,
        mode: str = "auto",
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        api_format: Optional[str] = None,
        timeout_sec: float = 15.0,
        mock_delay_ms: float = 0.0,
        mock_fn: Optional[Callable[[np.ndarray, str, int, float], GroundingResult]] = None,
        env_path: Optional[str] = None,
    ) -> None:
        vision_dir = Path(__file__).resolve().parent
        dotenv_target = Path(env_path) if env_path else (vision_dir / ".env")
        if dotenv_target.exists():
            load_dotenv(dotenv_path=str(dotenv_target), override=False)
        else:
            load_dotenv(override=False)

        self.api_url = (api_url or os.getenv("VISION_API_URL") or "https://api.openai.com/v1/chat/completions").strip()
        self.api_key = (api_key or os.getenv("VISION_API_KEY") or "").strip()
        self.model = (model or os.getenv("VISION_MODEL") or "gpt-4o-mini").strip()
        self.api_format = (api_format or os.getenv("VISION_API_FORMAT") or "auto").strip().lower()
        self.timeout_sec = float(os.getenv("VISION_TIMEOUT_SEC", timeout_sec))
        self.mock_delay_ms = float(mock_delay_ms)
        self.mock_fn = mock_fn

        requested = (mode or "auto").strip().lower()
        env_default = (os.getenv("VISION_GROUNDER_MODE") or "").strip().lower()
        if requested == "live":
            if _is_placeholder_key(self.api_key):
                raise ValueError("VISION_API_KEY must be set in environment or .env when mode='live'.")
            self.mode = "live"
        elif requested in {"mock", "local"}:
            self.mode = requested
        else:
            if not _is_placeholder_key(self.api_key):
                self.mode = "live"
            elif env_default in {"local", "mock"}:
                self.mode = env_default
            else:
                self.mode = "mock"

        self.local_model_id = (os.getenv("VISION_LOCAL_MODEL") or "google/owlvit-base-patch32").strip()
        self._local_lock = threading.Lock()
        self._local_processor: Any = None
        self._local_model: Any = None
        self._local_device: str = "cpu"

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="atlas-vlm")
        self._lock = threading.Lock()
        self._inflight: Optional[Future] = None
        self._last_submit_ms: float = -1e9
        self.last_sync_timestamp_ms: Optional[float] = None
        self.total_requests: int = 0
        self.total_failures: int = 0

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._inflight is not None and not self._inflight.done()

    def _detect_format(self) -> str:
        if self.api_format in {"openai", "gemini"}:
            return self.api_format
        url_l = self.api_url.lower()
        if "generativelanguage.googleapis.com" in url_l or ":generatecontent" in url_l:
            return "gemini"
        return "openai"

    def _call_live_api(
        self,
        frame_bgr: np.ndarray,
        prompt: str,
        frame_idx: int,
        timestamp_ms: float,
    ) -> GroundingResult:
        t0 = time.perf_counter()
        b64_img = _encode_frame_b64(frame_bgr, max_dim=512)
        fmt = self._detect_format()
        user_msg = f'Locate object matching description: "{prompt}"'

        try:
            if fmt == "gemini":
                url = self.api_url
                if "{model}" in url:
                    url = url.replace("{model}", self.model)
                headers = {"Content-Type": "application/json"}
                if "key=" not in url:
                    headers["x-goog-api-key"] = self.api_key
                payload = {
                    "contents": [
                        {
                            "parts": [
                                {"text": f"{GROUNDING_SYSTEM_PROMPT}\n\n{user_msg}"},
                                {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                            ]
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.0,
                        "responseMimeType": "application/json",
                    },
                }
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_sec)
                resp.raise_for_status()
                body = resp.json()
                text = body["candidates"][0]["content"]["parts"][0]["text"]
            else:
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                }
                payload = {
                    "model": self.model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user_msg},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{b64_img}", "detail": "low"},
                                },
                            ],
                        },
                    ],
                }
                resp = requests.post(self.api_url, headers=headers, json=payload, timeout=self.timeout_sec)
                resp.raise_for_status()
                body = resp.json()
                text = body["choices"][0]["message"]["content"]

            parsed = _extract_json_object(text)
            found = bool(parsed.get("found", False))
            bbox_norm = _normalize_bbox(parsed.get("bbox_norm")) if found else None
            if found and bbox_norm is None:
                found = False

            return GroundingResult(
                found=found,
                bbox_norm=bbox_norm,
                confidence=float(parsed.get("confidence", 0.85 if found else 0.0)),
                label=str(parsed.get("label", "")),
                color_hint=str(parsed.get("color_hint", "")),
                frame_idx=frame_idx,
                timestamp_ms=timestamp_ms,
                source=f"live:{fmt}:{self.model}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                frame_bgr=frame_bgr,
                prompt=prompt,
            )
        except Exception as exc:
            return GroundingResult(
                found=False,
                bbox_norm=None,
                confidence=0.0,
                label="",
                color_hint="",
                frame_idx=frame_idx,
                timestamp_ms=timestamp_ms,
                source=f"live:{fmt}:{self.model}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=str(exc),
                frame_bgr=frame_bgr,
                prompt=prompt,
            )

    def _ensure_local_model(self) -> None:
        with self._local_lock:
            if self._local_model is not None:
                return
            import torch
            from transformers import OwlViTForObjectDetection, OwlViTProcessor

            self._local_device = "cuda" if torch.cuda.is_available() else "cpu"
            self._local_processor = OwlViTProcessor.from_pretrained(self.local_model_id)
            self._local_model = OwlViTForObjectDetection.from_pretrained(self.local_model_id).to(self._local_device)
            self._local_model.eval()

    @staticmethod
    def _clean_query_phrase(prompt: str) -> str:
        cleaned = re.sub(
            r"^\s*(?:please\s+)?(?:detect|find|locate|segment|track|identify|show)\s+",
            "",
            (prompt or "").strip(),
            flags=re.IGNORECASE,
        )
        return cleaned.strip() or (prompt or "").strip()

    def _call_local_owlvit(
        self,
        frame_bgr: np.ndarray,
        prompt: str,
        frame_idx: int,
        timestamp_ms: float,
    ) -> GroundingResult:
        t0 = time.perf_counter()
        try:
            import torch
            from PIL import Image

            self._ensure_local_model()
            h, w = frame_bgr.shape[:2]
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            query = self._clean_query_phrase(prompt)

            inputs = self._local_processor(text=[[query]], images=pil_img, return_tensors="pt")
            inputs = {k: v.to(self._local_device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._local_model(**inputs)

            target_sizes = torch.tensor([[h, w]], device=self._local_device)
            results = self._local_processor.post_process_object_detection(
                outputs=outputs,
                target_sizes=target_sizes,
                threshold=0.07,
            )[0]

            scores = results["scores"]
            boxes = results["boxes"]
            if len(scores) == 0:
                return GroundingResult(
                    found=False,
                    bbox_norm=None,
                    confidence=0.0,
                    label="",
                    color_hint="",
                    frame_idx=frame_idx,
                    timestamp_ms=timestamp_ms,
                    source=f"local:{self.local_model_id}",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    frame_bgr=frame_bgr,
                    prompt=prompt,
                )

            best_idx = int(torch.argmax(scores).item())
            best_score = float(scores[best_idx].item())
            x1, y1, x2, y2 = [float(v) for v in boxes[best_idx].tolist()]
            bbox_norm = _normalize_bbox([x1 / float(w), y1 / float(h), x2 / float(w), y2 / float(h)])
            if bbox_norm is None:
                return GroundingResult(
                    found=False,
                    bbox_norm=None,
                    confidence=0.0,
                    label="",
                    color_hint="",
                    frame_idx=frame_idx,
                    timestamp_ms=timestamp_ms,
                    source=f"local:{self.local_model_id}",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    frame_bgr=frame_bgr,
                    prompt=prompt,
                )

            return GroundingResult(
                found=True,
                bbox_norm=bbox_norm,
                confidence=min(1.0, best_score),
                label=query[:48],
                color_hint="",
                frame_idx=frame_idx,
                timestamp_ms=timestamp_ms,
                source=f"local:{self.local_model_id}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                frame_bgr=frame_bgr,
                prompt=prompt,
            )
        except Exception as exc:
            return GroundingResult(
                found=False,
                bbox_norm=None,
                confidence=0.0,
                label="",
                color_hint="",
                frame_idx=frame_idx,
                timestamp_ms=timestamp_ms,
                source=f"local:{self.local_model_id}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=str(exc),
                frame_bgr=frame_bgr,
                prompt=prompt,
            )

    def ground_sync(
        self,
        frame_bgr: np.ndarray,
        prompt: str,
        frame_idx: int = 0,
        timestamp_ms: float = 0.0,
    ) -> GroundingResult:
        """Run grounding synchronously (executed inside worker thread or tests)."""
        if self.mode == "live":
            return self._call_live_api(frame_bgr, prompt, frame_idx, timestamp_ms)
        if self.mode == "local":
            return self._call_local_owlvit(frame_bgr, prompt, frame_idx, timestamp_ms)
        if self.mock_fn is not None:
            return self.mock_fn(frame_bgr, prompt, frame_idx, timestamp_ms)
        return _offline_prompt_ground(frame_bgr, prompt, frame_idx, timestamp_ms, delay_ms=self.mock_delay_ms)

    def submit_async(
        self,
        frame_bgr: np.ndarray,
        prompt: str,
        frame_idx: int,
        timestamp_ms: float,
    ) -> bool:
        """Schedule background grounding without blocking if worker is idle."""
        with self._lock:
            if self._inflight is not None and not self._inflight.done():
                return False
            frame_copy = frame_bgr.copy()
            self.total_requests += 1
            self._last_submit_ms = timestamp_ms
            self._inflight = self._executor.submit(
                self.ground_sync, frame_copy, prompt, frame_idx, timestamp_ms
            )
            return True

    def poll_result(self) -> Optional[GroundingResult]:
        """Non-blocking poll for the latest completed background grounding result."""
        with self._lock:
            if self._inflight is None or not self._inflight.done():
                return None
            fut = self._inflight
            self._inflight = None

        try:
            res = fut.result()
        except Exception as exc:
            self.total_failures += 1
            return GroundingResult(
                found=False,
                bbox_norm=None,
                confidence=0.0,
                label="",
                color_hint="",
                frame_idx=-1,
                timestamp_ms=0.0,
                source=self.mode,
                error=str(exc),
            )

        if res.error:
            self.total_failures += 1
        else:
            self.last_sync_timestamp_ms = res.timestamp_ms
        return res

    def invalidate_inflight(self) -> None:
        """Discard any in-flight grounding future and reset sync age on prompt change."""
        with self._lock:
            self._inflight = None
            self.last_sync_timestamp_ms = None

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)
