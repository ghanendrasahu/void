"""Vision service: lazy screen capture, OCR and multimodal data URLs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .perception.screen import (
    CaptureResult,
    ScreenAnalyzer,
    ScreenCapture,
    ScreenRegion,
    image_to_data_url,
    resize_for_vision,
)

logger = logging.getLogger("void.vision")

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
_MAX_IMAGE_BYTES = 10 * 1024 * 1024


class ScreenshotInputError(Exception):
    """Raised when screenshot/OCR input arguments are invalid."""


class VisionService:
    """Owns screen capture + analyzer instances; imports optional deps lazily."""

    def __init__(
        self,
        max_dimension: int = 1280,
        cache_ttl: float = 0.5,
        image_roots: list[Path] | None = None,
    ) -> None:
        self.max_dimension = max(256, int(max_dimension))
        self.cache_ttl = max(0.0, float(cache_ttl))
        # When set, OCR image_path must live under one of these directories.
        self.image_roots = [Path(root).resolve() for root in image_roots] if image_roots else None
        self._capture: ScreenCapture | None = None
        self._analyzer: ScreenAnalyzer | None = None

    def _get_capture(self) -> ScreenCapture:
        if self._capture is None:
            try:
                self._capture = ScreenCapture(cache_ttl=self.cache_ttl)
            except RuntimeError as exc:
                raise RuntimeError(str(exc)) from exc
        return self._capture

    def _get_analyzer(self) -> ScreenAnalyzer:
        if self._analyzer is None:
            self._analyzer = ScreenAnalyzer()
        return self._analyzer

    # ----------------------------------------------------------------- capture
    def monitors(self) -> list[dict[str, Any]]:
        return self._get_capture().monitors

    def _capture_image(
        self, monitor: int = 0, region: dict[str, Any] | None = None
    ) -> tuple[CaptureResult, ScreenRegion]:
        capture = self._get_capture()
        if region:
            left = int(region.get("left", 0))
            top = int(region.get("top", 0))
            width = int(region.get("width", 0))
            height = int(region.get("height", 0))
            if width <= 0 or height <= 0:
                raise ScreenshotInputError("region width and height must be positive")
            monitors = capture.monitors
            if not monitors:
                raise RuntimeError("No monitors detected")
            bounds = monitors[min(max(0, monitor), len(monitors) - 1)]
            if (
                left < bounds["left"]
                or top < bounds["top"]
                or left + width > bounds["left"] + bounds["width"]
                or top + height > bounds["top"] + bounds["height"]
            ):
                raise ScreenshotInputError("region is outside the selected monitor")
            screen_region = ScreenRegion(left=left, top=top, width=width, height=height)
            return capture.capture_region(screen_region), screen_region
        result = capture.capture_monitor(monitor)
        return result, result.region

    def screenshot(
        self,
        *,
        monitor: int = 0,
        region: dict[str, Any] | None = None,
        include_base64: bool = False,
    ) -> dict[str, Any]:
        result, screen_region = self._capture_image(monitor, region)
        resized = resize_for_vision(result.image, self.max_dimension)
        payload: dict[str, Any] = {
            "monitor": monitor,
            "width": result.image.width,
            "height": result.image.height,
            "vision_width": resized.width,
            "vision_height": resized.height,
            "region": {
                "left": screen_region.left,
                "top": screen_region.top,
                "width": screen_region.width,
                "height": screen_region.height,
            },
            "timestamp": result.timestamp,
        }
        if include_base64:
            payload["image_base64"] = image_to_data_url(result.image, max_dimension=self.max_dimension)
        return payload

    def screenshot_data_url(self, *, monitor: int = 0, region: dict[str, Any] | None = None) -> str:
        result, _ = self._capture_image(monitor, region)
        return image_to_data_url(result.image, max_dimension=self.max_dimension)

    # --------------------------------------------------------------------- OCR
    def ocr(
        self,
        *,
        monitor: int = 0,
        region: dict[str, Any] | None = None,
        image_path: str | None = None,
    ) -> dict[str, Any]:
        analyzer = self._get_analyzer()
        if image_path:
            path = Path(image_path).expanduser()
            if path.suffix.lower() not in _IMAGE_SUFFIXES:
                raise ScreenshotInputError("image_path must be a PNG/JPEG/BMP/WEBP image")
            if self.image_roots is not None:
                resolved = path.resolve()
                if not any(resolved.is_relative_to(root) for root in self.image_roots):
                    raise ScreenshotInputError("image_path must be inside the VOID data directory")
            if not path.is_file():
                raise ScreenshotInputError("image_path does not exist")
            if path.stat().st_size > _MAX_IMAGE_BYTES:
                raise ScreenshotInputError("image_path is too large (max 10 MB)")
            from PIL import Image

            with Image.open(path) as opened:
                image = opened.convert("RGB")
            items = analyzer.extract_text_ocr(image)
        else:
            result, screen_region = self._capture_image(monitor, region)
            image = resize_for_vision(result.image, self.max_dimension)
            items = analyzer.extract_text_ocr(image)
            if screen_region is not None and result.image.size != image.size:
                # OCR coordinates refer to the resized image; scale them back.
                scale = result.image.width / float(image.width)
                if scale != 1.0:
                    for item in items:
                        bounds: ScreenRegion = item["bounds"]
                        item["bounds"] = ScreenRegion(
                            left=int(bounds.left * scale),
                            top=int(bounds.top * scale),
                            width=int(bounds.width * scale),
                            height=int(bounds.height * scale),
                        )
        texts = [item["text"] for item in items]
        return {
            "text": "\n".join(texts),
            "items": [
                {
                    "text": item["text"],
                    "confidence": item["confidence"],
                    "bounds": {
                        "left": item["bounds"].left,
                        "top": item["bounds"].top,
                        "width": item["bounds"].width,
                        "height": item["bounds"].height,
                    },
                }
                for item in items
            ],
            "available": analyzer.ocr_available,
        }

    def close(self) -> None:
        if self._capture is not None:
            self._capture.close()
            self._capture = None
