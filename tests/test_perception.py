"""Tests for VOID computer vision perception (Phase 3)."""

from __future__ import annotations

from PIL import Image
from void_backend.perception.screen import ScreenAnalyzer, ScreenRegion


def _solid_image(color: tuple[int, int, int], size: tuple[int, int] = (100, 100)) -> Image.Image:
    return Image.new("RGB", size, color)


class TestScreenRegion:
    def test_right_and_bottom(self):
        region = ScreenRegion(left=10, top=20, width=30, height=40)
        assert region.right == 40
        assert region.bottom == 60

    def test_contains(self):
        region = ScreenRegion(left=0, top=0, width=100, height=100)
        assert region.contains(50, 50) is True
        assert region.contains(-1, 50) is False
        assert region.contains(100, 50) is False
        assert region.contains(50, 100) is False


class TestScreenAnalyzer:
    def test_detect_changes_returns_true_on_first_frame(self):
        analyzer = ScreenAnalyzer()
        changed, ratio = analyzer.detect_changes(_solid_image((255, 255, 255)), monitor_index=0)
        assert changed is True
        assert ratio == 1.0

    def test_detect_changes_identical_frames_no_change(self):
        analyzer = ScreenAnalyzer()
        img = _solid_image((128, 128, 128))
        analyzer.detect_changes(img, monitor_index=0)
        changed, ratio = analyzer.detect_changes(img, monitor_index=0)
        assert changed is False
        assert ratio == 0.0

    def test_detect_changes_different_frames_detected(self):
        analyzer = ScreenAnalyzer()
        analyzer.detect_changes(_solid_image((0, 0, 0)), monitor_index=0)
        changed, ratio = analyzer.detect_changes(_solid_image((255, 255, 255)), monitor_index=0)
        assert changed is True
        assert ratio > 0.5

    def test_detect_changes_returns_plain_python_bool_and_float(self):
        """Regression: numpy >= 2.3 returns numpy scalars from count_nonzero.

        ``np.count_nonzero(arr)`` with ``axis=None`` started returning a NumPy
        scalar instead of a Python ``int`` in NumPy 2.3. That made the
        ``ratio > threshold`` comparison yield ``np.bool_`` instead of
        ``bool``, so callers asserting ``changed is True`` / ``is False``
        failed. The public contract of ``detect_changes`` is plain Python
        scalars.
        """
        analyzer = ScreenAnalyzer()
        analyzer.detect_changes(_solid_image((0, 0, 0)), monitor_index=0)

        changed, ratio = analyzer.detect_changes(_solid_image((0, 0, 0)), monitor_index=0)
        assert type(changed) is bool
        assert type(ratio) is float

        changed, ratio = analyzer.detect_changes(_solid_image((255, 255, 255)), monitor_index=0)
        assert type(changed) is bool
        assert type(ratio) is float

    def test_extract_text_ocr_returns_empty_without_ocr_engine(self):
        analyzer = ScreenAnalyzer()
        result = analyzer.extract_text_ocr(_solid_image((255, 255, 255)))
        assert result == []

    def test_find_template_returns_empty_without_cv2(self):
        from void_backend.perception.screen import CV2_AVAILABLE

        if CV2_AVAILABLE:
            # cv2 is available; skip the "not available" assertion
            pass
        analyzer = ScreenAnalyzer()
        # If cv2 not available, returns empty list
        if not CV2_AVAILABLE:
            result = analyzer.find_template(_solid_image((0, 0, 0)), _solid_image((0, 0, 0)))
            assert result == []

    def test_detect_ui_elements_returns_empty_without_cv2(self):
        from void_backend.perception.screen import CV2_AVAILABLE

        if not CV2_AVAILABLE:
            analyzer = ScreenAnalyzer()
            result = analyzer.detect_ui_elements(_solid_image((255, 255, 255)))
            assert result == []
