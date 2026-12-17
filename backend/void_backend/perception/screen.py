"""Screen capture and analysis for VOID.

Optional dependencies (``mss``, ``opencv-python-headless``, ``rapidocr-onnxruntime``)
are imported lazily where possible so the base install stays lightweight.
"""

from __future__ import annotations

import base64
import io
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import mss

    MSS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without the vision extra
    mss = None  # type: ignore[assignment]
    MSS_AVAILABLE = False

try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    CV2_AVAILABLE = False

logger = logging.getLogger("void.perception.screen")


@dataclass
class ScreenRegion:
    """A rectangular region of the screen."""

    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def to_mss_dict(self) -> dict[str, int]:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom


@dataclass
class CaptureResult:
    """Result of a screen capture."""

    image: Image.Image
    region: ScreenRegion
    timestamp: float
    monitor_index: int


def resize_for_vision(image: Image.Image, max_dimension: int = 1280) -> Image.Image:
    """Downscale an image so its longest side is at most ``max_dimension``."""
    if max_dimension <= 0:
        return image
    width, height = image.size
    longest = max(width, height)
    if longest <= max_dimension:
        return image
    scale = max_dimension / float(longest)
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def image_to_data_url(image: Image.Image, *, max_dimension: int = 1280, quality: int = 85) -> str:
    """Encode a screenshot as a compact JPEG data URL for vision models."""
    resized = resize_for_vision(image, max_dimension)
    buffer = io.BytesIO()
    resized.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


class ScreenCapture:
    """Screen capture using MSS with a small time-bounded cache."""

    def __init__(self, cache_ttl: float = 0.5) -> None:
        if not MSS_AVAILABLE:
            raise RuntimeError("mss is required for screen capture but is not installed")
        self._sct = mss.mss()
        self._monitors = self._sct.monitors[1:]  # Skip "all monitors" entry
        self._last_captures: dict[int, tuple[float, Image.Image]] = {}
        self._cache_ttl = max(0.0, float(cache_ttl))

    @property
    def monitors(self) -> list[dict]:
        """List of monitor info dicts."""
        return [
            {
                "index": i,
                "left": m["left"],
                "top": m["top"],
                "width": m["width"],
                "height": m["height"],
            }
            for i, m in enumerate(self._monitors)
        ]

    def capture_monitor(self, monitor_index: int = 0, use_cache: bool = True) -> CaptureResult:
        """Capture an entire monitor."""
        if monitor_index < 0 or monitor_index >= len(self._monitors):
            raise ValueError(f"Monitor index {monitor_index} out of range (0-{len(self._monitors) - 1})")

        monitor = self._monitors[monitor_index]
        region = ScreenRegion(
            left=monitor["left"],
            top=monitor["top"],
            width=monitor["width"],
            height=monitor["height"],
        )

        now = time.time()
        if use_cache and self._cache_ttl > 0 and monitor_index in self._last_captures:
            cached_time, cached_img = self._last_captures[monitor_index]
            if now - cached_time < self._cache_ttl:
                return CaptureResult(
                    image=cached_img.copy(),
                    region=region,
                    timestamp=cached_time,
                    monitor_index=monitor_index,
                )

        screenshot = self._sct.grab(monitor)
        img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)
        self._last_captures[monitor_index] = (now, img.copy())

        return CaptureResult(
            image=img,
            region=region,
            timestamp=now,
            monitor_index=monitor_index,
        )

    def capture_region(self, region: ScreenRegion) -> CaptureResult:
        """Capture a specific screen region."""
        now = time.time()
        screenshot = self._sct.grab(region.to_mss_dict())
        img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)
        return CaptureResult(image=img, region=region, timestamp=now, monitor_index=-1)

    def capture_all_monitors(self) -> list[CaptureResult]:
        """Capture all monitors."""
        return [self.capture_monitor(i) for i in range(len(self._monitors))]

    def save_capture(self, result: CaptureResult, path: Path | str) -> None:
        """Save capture to file."""
        result.image.save(path)

    def close(self) -> None:
        """Clean up resources."""
        self._sct.close()
        self._last_captures.clear()


class ScreenAnalyzer:
    """Analyze screen captures for changes, text, and UI elements."""

    def __init__(self) -> None:
        self._previous_frames: dict[int, np.ndarray] = {}
        self._ocr_engine: Any = None
        self._ocr_failed = False

    def detect_changes(
        self, current: Image.Image, monitor_index: int, threshold: float = 0.01
    ) -> tuple[bool, float]:
        """Detect if screen has changed significantly since last capture."""
        if not CV2_AVAILABLE:
            return True, 1.0  # Assume changed if no CV2

        current_array = np.array(current.convert("L"))  # Grayscale
        current_array = cv2.resize(current_array, (320, 180))  # Downsample for speed

        if monitor_index not in self._previous_frames:
            self._previous_frames[monitor_index] = current_array
            return True, 1.0

        prev_array = self._previous_frames[monitor_index]
        diff = cv2.absdiff(current_array, prev_array)
        change_ratio = float(np.count_nonzero(diff > 30) / diff.size)

        self._previous_frames[monitor_index] = current_array
        return bool(change_ratio > threshold), change_ratio

    @property
    def ocr_available(self) -> bool:
        """Whether the optional OCR engine can be imported (loaded lazily)."""
        if self._ocr_engine is not None:
            return True
        if self._ocr_failed:
            return False
        try:
            import rapidocr_onnxruntime  # noqa: F401
        except ImportError:
            return False
        return True

    def _load_ocr_engine(self) -> Any:
        if self._ocr_engine is not None:
            return self._ocr_engine
        if self._ocr_failed:
            return None
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr_engine = RapidOCR()
        except Exception as exc:  # noqa: BLE001 - OCR is optional
            logger.warning("OCR engine unavailable: %s", exc)
            self._ocr_failed = True
            self._ocr_engine = None
        return self._ocr_engine

    def extract_text_ocr(self, image: Image.Image, region: ScreenRegion | None = None) -> list[dict]:
        """Extract text regions using RapidOCR (lazy-loaded, CPU-friendly ONNX).

        Returns a list of ``{"text", "confidence", "bounds"}`` dicts; empty when
        OCR is unavailable or nothing is detected.
        """
        engine = self._load_ocr_engine()
        if engine is None:
            return []
        target = image
        offset_x = 0
        offset_y = 0
        if region is not None:
            offset_x, offset_y = region.left, region.top
            target = image.crop((region.left, region.top, region.right, region.bottom))
        try:
            result, _elapsed = engine(np.array(target.convert("RGB")))
        except Exception as exc:  # noqa: BLE001 - OCR must not crash callers
            logger.warning("OCR failed: %s", exc)
            return []
        if not result:
            return []
        items: list[dict] = []
        for entry in result:
            try:
                box, text, score = entry[0], str(entry[1]), float(entry[2])
            except (IndexError, TypeError, ValueError):
                continue
            if not text.strip():
                continue
            xs = [int(point[0]) for point in box]
            ys = [int(point[1]) for point in box]
            left, top = min(xs), min(ys)
            width = max(1, max(xs) - left)
            height = max(1, max(ys) - top)
            items.append(
                {
                    "text": text.strip(),
                    "confidence": round(score, 3),
                    "bounds": ScreenRegion(
                        left=left + offset_x, top=top + offset_y, width=width, height=height
                    ),
                }
            )
        return items

    def find_template(
        self, image: Image.Image, template: Image.Image, threshold: float = 0.8
    ) -> list[ScreenRegion]:
        """Find template matches in image."""
        if not CV2_AVAILABLE:
            return []

        img_array = np.array(image)
        tmpl_array = np.array(template)

        img_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if img_array.ndim == 3 else img_array
        tmpl_gray = cv2.cvtColor(tmpl_array, cv2.COLOR_RGB2GRAY) if tmpl_array.ndim == 3 else tmpl_array

        result = cv2.matchTemplate(img_gray, tmpl_gray, cv2.TM_CCOEFF_NORMED)
        locations = np.where(result >= threshold)

        matches = []
        h, w = tmpl_gray.shape
        for pt in zip(*locations[::-1], strict=False):
            matches.append(ScreenRegion(left=int(pt[0]), top=int(pt[1]), width=int(w), height=int(h)))

        return matches

    def detect_ui_elements(self, image: Image.Image) -> list[dict]:
        """Detect common UI elements (buttons, text fields, windows)."""
        if not CV2_AVAILABLE:
            return []

        img_array = np.array(image)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        elements = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100 or area > 50000:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0

            element_type = "unknown"
            if 0.8 <= aspect_ratio <= 1.2 and 20 <= w <= 100 and 20 <= h <= 100:
                element_type = "button"
            elif aspect_ratio > 3 and h < 40:
                element_type = "text_field"
            elif w > 200 and h > 150:
                element_type = "window"

            elements.append(
                {
                    "type": element_type,
                    "bounds": ScreenRegion(left=x, top=y, width=w, height=h),
                    "area": area,
                    "aspect_ratio": aspect_ratio,
                }
            )

        return elements


def create_screen_capture(cache_ttl: float = 0.5) -> ScreenCapture:
    """Factory function."""
    return ScreenCapture(cache_ttl=cache_ttl)


def create_screen_analyzer() -> ScreenAnalyzer:
    """Factory function."""
    return ScreenAnalyzer()
