"""Screen capture and analysis for VOID."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import mss

    MSS_AVAILABLE = True
except ImportError:
    mss = None  # type: ignore[assignment]
    MSS_AVAILABLE = False

try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:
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


class ScreenCapture:
    """High-performance screen capture using MSS."""

    def __init__(self) -> None:
        if not MSS_AVAILABLE:
            raise RuntimeError("mss is required for screen capture but is not installed")
        self._sct = mss.mss()
        self._monitors = self._sct.monitors[1:]  # Skip "all monitors" entry
        self._last_captures: dict[int, tuple[float, Image.Image]] = {}  # monitor -> (time, image)
        self._cache_ttl = 0.5  # seconds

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
        """Capture entire monitor."""
        if monitor_index >= len(self._monitors):
            raise ValueError(f"Monitor index {monitor_index} out of range (0-{len(self._monitors) - 1})")

        monitor = self._monitors[monitor_index]
        region = ScreenRegion(
            left=monitor["left"],
            top=monitor["top"],
            width=monitor["width"],
            height=monitor["height"],
        )

        # Check cache
        now = time.time()
        if use_cache and monitor_index in self._last_captures:
            cached_time, cached_img = self._last_captures[monitor_index]
            if now - cached_time < self._cache_ttl:
                return CaptureResult(
                    image=cached_img.copy(),
                    region=region,
                    timestamp=cached_time,
                    monitor_index=monitor_index,
                )

        # Capture
        screenshot = self._sct.grab(monitor)
        img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)

        # Update cache
        self._last_captures[monitor_index] = (now, img.copy())

        return CaptureResult(
            image=img,
            region=region,
            timestamp=now,
            monitor_index=monitor_index,
        )

    def capture_region(self, region: ScreenRegion) -> CaptureResult:
        """Capture specific screen region."""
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
        change_ratio = np.count_nonzero(diff > 30) / diff.size

        self._previous_frames[monitor_index] = current_array
        return change_ratio > threshold, change_ratio

    def extract_text_ocr(self, image: Image.Image, region: ScreenRegion | None = None) -> list[dict]:
        """Extract text using OCR (requires pytesseract or paddleocr)."""
        # Placeholder - would integrate with pytesseract or PaddleOCR
        # For now, return empty list
        return []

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
            matches.append(ScreenRegion(left=pt[0], top=pt[1], width=w, height=h))

        return matches

    def detect_ui_elements(self, image: Image.Image) -> list[dict]:
        """Detect common UI elements (buttons, text fields, windows)."""
        if not CV2_AVAILABLE:
            return []

        img_array = np.array(image)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

        # Edge detection for rectangular elements
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        elements = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100 or area > 50000:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0

            # Classify by shape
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


def create_screen_capture() -> ScreenCapture:
    """Factory function."""
    return ScreenCapture()


def create_screen_analyzer() -> ScreenAnalyzer:
    """Factory function."""
    return ScreenAnalyzer()
