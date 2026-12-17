"""Custom Qt widgets for the VOID companion."""

from __future__ import annotations

import contextlib
import math
from enum import StrEnum
from pathlib import Path

from PySide6.QtCore import (
    QPoint,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSpinBox,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .config import resolve_api_token


class AgentState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    PLANNING = "planning"
    OBSERVING = "observing"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    ERROR = "error"
    PAUSED = "paused"

    @property
    def label(self) -> str:
        return self.value.replace("_", " ").capitalize()


# Ring-of-fire embers for the idle state. Each entry is
# (angle offset in radians, radial offset in px, ember size in px,
#  flicker phase, heat). Fixed values keep the ring organic yet deterministic
# across repaints.
_FIRE_PARTICLES: tuple[tuple[float, float, float, float, float], ...] = tuple(
    (
        i * (2 * math.pi / 14),
        (i % 5) - 2.0,
        1.2 + (i * 3) % 4 * 0.5,
        (i * 0.9) % (2 * math.pi),
        0.15 + (i * 5) % 7 * 0.12,
    )
    for i in range(14)
)

# Fire palette, from a dying ember to the white-hot core.
_FIRE_PALETTE = (
    QColor(140, 16, 8),
    QColor(214, 58, 10),
    QColor(255, 138, 18),
    QColor(255, 208, 64),
    QColor(255, 252, 230),
)


def _fire_color(heat: float) -> QColor:
    """Interpolate the fire palette: 0 = deep red, 1 = white hot."""
    heat = max(0.0, min(1.0, heat))
    scaled = heat * (len(_FIRE_PALETTE) - 1)
    index = min(int(scaled), len(_FIRE_PALETTE) - 2)
    frac = scaled - index
    low, high = _FIRE_PALETTE[index], _FIRE_PALETTE[index + 1]
    return QColor(
        round(low.red() + (high.red() - low.red()) * frac),
        round(low.green() + (high.green() - low.green()) * frac),
        round(low.blue() + (high.blue() - low.blue()) * frac),
    )


class VoidIcon(QWidget):
    """Floating VOID icon with state animations and drag handling."""

    clicked = Signal()
    double_clicked = Signal()
    right_clicked = Signal(QPoint)  # global position

    def __init__(self, settings, parent: QWidget | None = None):
        super().__init__(parent)
        self._settings = settings
        self._state = AgentState.IDLE
        self._drag_start: QPoint | None = None
        self._logo_renderer: QSvgRenderer | None = None
        self._logo_pixmap: QPixmap | None = None
        self._anim: QPropertyAnimation | None = None
        self._pulse_timer: QTimer | None = None
        self._ring_angle = 0
        self._scan_offset = 0
        self._progress = 0.0
        self._pulse_phase = 0.0
        self._hint_phase = 0.0
        self._bob_offset = 0.0
        self._bob_phase = 0.0
        self._hint_timer: QTimer | None = None
        self._bob_timer: QTimer | None = None

        # Single/double click handling: a single click is confirmed only if no
        # second click arrives within the debounce window.
        self._click_timer: QTimer | None = None
        self._click_debounce_ms = 250

        # Tooltip
        self.setToolTip("VOID — double-click to open")

        # Window flags: frameless, transparent, always on top, tool window
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMouseTracking(True)
        self.setFixedSize(settings.icon_size, settings.icon_size)

        # Shadow effect for depth — only applied when not using translucent
        # background mode, because QGraphicsDropShadowEffect breaks
        # UpdateLayeredWindowIndirect on Windows.
        if not self.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground):
            shadow = QGraphicsDropShadowEffect(self)
            shadow.setBlurRadius(16)
            shadow.setOffset(0, 2)
            shadow.setColor(QColor(0, 0, 0, 140))
            self.setGraphicsEffect(shadow)

        self._load_logo()
        self._setup_animations()

    # ------------------------------------------------------------------ scale
    def set_icon_size(self, size: int) -> None:
        """Resize the icon live and re-render the logo at the new size."""
        clamped = max(64, min(256, int(size)))
        if clamped == self.width() and clamped == self.height():
            self._settings.icon_size = clamped
            return
        self._settings.icon_size = clamped
        self.setFixedSize(clamped, clamped)
        self._load_logo()
        self.update()

    def apply_always_on_top(self, enabled: bool) -> None:
        """Toggle the stay-on-top window flag without losing visibility."""
        has_flag = bool(self.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        if has_flag == bool(enabled):
            return
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, bool(enabled))
        if was_visible:
            self.show()

    def _load_logo(self) -> None:
        size = self._settings.icon_size
        self._logo_renderer = None
        self._logo_pixmap = None
        # Try official logo first
        if self._settings.logo_path:
            path = self._settings.logo_path
            if path.lower().endswith(".svg"):
                self._logo_renderer = QSvgRenderer(path)
                self._logo_pixmap = QPixmap(size, size)
                self._logo_pixmap.fill(Qt.GlobalColor.transparent)
                painter = QPainter(self._logo_pixmap)
                self._logo_renderer.render(painter, QRectF(0, 0, size, size))
                painter.end()
                return
            else:
                pix = QPixmap(path)
                if not pix.isNull():
                    self._logo_pixmap = pix.scaled(
                        size,
                        size,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    return

        # User-provided character portrait mark (transparent, tightly cropped).
        # This is the primary floating icon; the ring of fire renders beneath it.
        custom = Path(__file__).parent / "assets" / "void_logo_custom.png"
        if custom.is_file():
            pix = QPixmap(str(custom))
            if not pix.isNull():
                self._logo_pixmap = pix.scaled(
                    size,
                    size,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                return

        # Fallback to bundled SVG asset
        try:
            from importlib.resources import files

            asset = files("void_companion.assets").joinpath("void_logo.svg")
            if asset.is_file():
                self._logo_renderer = QSvgRenderer(str(asset))
                self._logo_pixmap = QPixmap(size, size)
                self._logo_pixmap.fill(Qt.GlobalColor.transparent)
                painter = QPainter(self._logo_pixmap)
                self._logo_renderer.render(painter, QRectF(0, 0, size, size))
                painter.end()
                return
        except Exception:
            pass

        # Direct file path fallback (for development)
        try:
            base = Path(__file__).parent / "assets" / "void_logo.svg"
            if base.is_file():
                self._logo_renderer = QSvgRenderer(str(base))
                self._logo_pixmap = QPixmap(size, size)
                self._logo_pixmap.fill(Qt.GlobalColor.transparent)
                painter = QPainter(self._logo_pixmap)
                self._logo_renderer.render(painter, QRectF(0, 0, size, size))
                painter.end()
                return
        except Exception:
            pass

        # Official VOID logo PNG (user-provided asset)
        try:
            official = Path(__file__).parent / "assets" / "void_logo_official.png"
            if official.is_file():
                pix = QPixmap(str(official))
                if not pix.isNull():
                    self._logo_pixmap = pix.scaled(
                        size,
                        size,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    return
        except Exception:
            pass

        # Last-resort procedural logo
        self._logo_pixmap = self._create_fallback_logo(size)

    @staticmethod
    def _create_fallback_logo(size: int) -> QPixmap:
        pix = QPixmap(size, size)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = QPoint(size // 2, size // 2)
        radius = size // 2 - 2
        # Outer ring
        pen = QPen(QColor(theme.ACCENT), 3)
        painter.setPen(pen)
        painter.drawEllipse(center, radius, radius)
        # Inner fill
        painter.setBrush(QBrush(QColor(theme.SURFACE)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(center, radius - 2, radius - 2)
        # Text
        font = QFont("Segoe UI", max(12, size // 3), QFont.Weight.Bold)
        painter.setFont(font)
        painter.setPen(QColor(theme.ACCENT_TEXT))
        painter.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, "VOID")
        painter.end()
        return pix

    def _setup_animations(self) -> None:
        # Pulse animation for listening state
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(50)
        self._pulse_timer.timeout.connect(self._on_pulse_tick)

        # Ring animation for thinking / planning
        self._ring_timer = QTimer(self)
        self._ring_timer.setInterval(30)
        self._ring_timer.timeout.connect(self._on_ring_tick)

        # Scan animation for observing
        self._scan_timer = QTimer(self)
        self._scan_timer.setInterval(40)
        self._scan_timer.timeout.connect(self._on_scan_tick)

        # Progress animation for executing / verifying
        self._progress_timer = QTimer(self)
        self._progress_timer.setInterval(30)
        self._progress_timer.timeout.connect(self._on_progress_tick)

        # Idle "peek": a slow breathing halo so the resting icon reads as
        # alive and invites a double-click, without opening any window.
        # 30 ms (~33 fps) is visually identical to 16 ms for the ember ring but
        # cuts idle repaints by more than half for a companion that idles all day.
        self._hint_timer = QTimer(self)
        self._hint_timer.setInterval(30)
        self._hint_timer.timeout.connect(self._on_hint_tick)

        # Floating bob timer — moves the icon up and down slightly so it
        # feels alive while resting on the desktop.
        self._bob_timer = QTimer(self)
        self._bob_timer.setInterval(30)
        self._bob_timer.timeout.connect(self._on_bob_tick)

    def start_hint(self) -> None:
        """Start the idle breathing hint (only while idle and offline-free)."""
        if self._hint_timer is not None and not self._hint_timer.isActive():
            self._hint_timer.start()
        self.start_bob()

    def stop_hint(self) -> None:
        """Stop the idle breathing hint."""
        if self._hint_timer is not None:
            self._hint_timer.stop()
        self.stop_bob()
        self._hint_phase = 0.0
        self._bob_offset = 0.0
        self.update()

    def start_bob(self) -> None:
        """Start the idle up/down bobbing animation."""
        if self._bob_timer is not None and not self._bob_timer.isActive():
            self._bob_timer.start()

    def stop_bob(self) -> None:
        """Stop the idle bobbing animation."""
        if self._bob_timer is not None:
            self._bob_timer.stop()

    def _on_hint_tick(self) -> None:
        # 0.035 per 60 ms, retimed to the 16 ms idle timer.
        self._hint_phase = (self._hint_phase + 0.0093) % (2 * math.pi)
        self.update()

    def _on_bob_tick(self) -> None:
        """Sine-wave up/down bobbing for the idle floating icon."""
        self._bob_phase = (getattr(self, "_bob_phase", 0.0) + 0.025) % (2 * math.pi)
        self._bob_offset = 4 * math.sin(self._bob_phase)
        self.update()

    def _stop_timers(self) -> None:
        for timer in (
            self._pulse_timer,
            self._ring_timer,
            self._scan_timer,
            self._progress_timer,
            self._bob_timer,
        ):
            if timer is not None:
                timer.stop()

    def _on_pulse_tick(self) -> None:
        self._pulse_phase = (self._pulse_phase + 0.08) % (2 * math.pi)
        self.update()

    def _on_ring_tick(self) -> None:
        self._ring_angle = (self._ring_angle + 8) % 360
        self.update()

    def _on_scan_tick(self) -> None:
        self._scan_offset = (self._scan_offset + 4) % (self.height() + 20)
        self.update()

    def _on_progress_tick(self) -> None:
        self._progress = (self._progress + 0.02) % 1.0
        self.update()

    # -------------------------------------------------------------------- state
    def set_state(self, state: AgentState) -> None:
        self._state = state
        self._stop_timers()

        if state == AgentState.LISTENING:
            self._pulse_phase = 0.0
            self._pulse_timer.start()
        elif state in (AgentState.THINKING, AgentState.PLANNING):
            self._ring_angle = 0
            self._ring_timer.start()
        elif state == AgentState.OBSERVING:
            self._scan_offset = 0
            self._scan_timer.start()
        elif state in (AgentState.EXECUTING, AgentState.VERIFYING):
            self._progress = 0.0
            self._progress_timer.start()

        # The idle hint only makes sense when nothing else is happening.
        if state == AgentState.IDLE:
            self.start_hint()
        else:
            self.stop_hint()

        self.update()

    def state(self) -> AgentState:
        return self._state

    # ---------------------------------------------------------------- paint
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()

        # Floating bob offset — only while idle, so the icon feels alive.
        bob_offset = self._bob_offset if self._state == AgentState.IDLE else 0

        margin = 2
        inner = rect.adjusted(margin + int(bob_offset), margin, -margin, -margin)
        path = QPainterPath()
        path.addRoundedRect(inner, 18, 18)

        # Reserve room for the idle fire ring: draw the mark at ~70 % of the
        # inner square so the ring sits outside it rather than beneath the mark.
        mark_diameter = min(inner.width(), inner.height()) * 0.7
        mark_radius = mark_diameter / 2

        # Idle breathing halo + floating bob draw attention without opening anything.
        if self._state == AgentState.IDLE:
            # Ring of fire goes down first so the mark stays on top of it.
            self._paint_ring_of_fire(painter, inner, mark_radius)
            self._paint_hint(painter, rect)

        # Base fill — transparent (no circle, no dark backdrop).
        base = QColor(0, 0, 0, 0)
        if self._state == AgentState.PAUSED:
            base = QColor(theme.SURFACE)
        elif self._state in (AgentState.ERROR, AgentState.FAILED):
            base = QColor("#2a1311")
        painter.fillPath(path, base)

        # Draw ONLY the mark — no circle backdrop. Letterboxed so a non-square
        # mark (e.g. the character portrait) is never stretched into a square.
        if self._logo_pixmap:
            logo_rect = self._letterboxed_logo_rect(inner.center(), mark_diameter)
            painter.drawPixmap(logo_rect.toRect(), self._logo_pixmap)

        # Soft outer glow (blur-like halo) around the mark so it doesn't look cut off.
        self._paint_outer_glow(painter, inner)

        # State overlays
        if self._state == AgentState.LISTENING:
            self._paint_listening(painter, inner)
        elif self._state in (AgentState.THINKING, AgentState.PLANNING):
            self._paint_thinking(painter, inner)
        elif self._state == AgentState.OBSERVING:
            self._paint_observing(painter, inner)
        elif self._state in (AgentState.EXECUTING, AgentState.VERIFYING):
            self._paint_executing(painter, inner)
        elif self._state == AgentState.AWAITING_APPROVAL:
            self._paint_awaiting_approval(painter, inner)
        elif self._state == AgentState.COMPLETED:
            self._paint_completed(painter, inner)
        elif self._state in (AgentState.ERROR, AgentState.FAILED):
            self._paint_error(painter, inner)
        elif self._state == AgentState.PAUSED:
            self._paint_paused(painter, inner)

        # No border — clean floating mark with optional outer glow only.

    def _letterboxed_logo_rect(self, center: QPoint, diameter: float) -> QRectF:
        """Centered letterboxed rect that preserves the mark's aspect ratio.

        Draws the mark at `diameter` on its longest axis and scales the other
        axis proportionally, so a non-square mark (e.g. the character portrait)
        is never stretched into a square.
        """
        if not self._logo_pixmap:
            return QRectF(0, 0, 0, 0)
        pm = self._logo_pixmap
        pm_w = float(pm.width())
        pm_h = float(pm.height())
        if pm_w >= pm_h:
            w = diameter
            h = diameter * pm_h / pm_w
        else:
            h = diameter
            w = diameter * pm_w / pm_h
        return QRectF(
            center.x() - w / 2,
            center.y() - h / 2,
            w,
            h,
        )

    def _paint_outer_glow(self, painter: QPainter, rect: QRect) -> None:
        """Soft glow ring around the mark — like a subtle blur glow.

        Draws several thin concentric rings with fading alpha so the V mark
        reads as a soft glowing shape instead of a hard-edged sticker.
        """
        glow_phase = (math.sin(self._hint_phase) + 1) / 2  # 0..1 breathe
        center = rect.center()
        radius = min(rect.width(), rect.height()) // 2
        for frac in (0.62, 0.78, 0.94):
            alpha = int(14 * frac * glow_phase)
            if alpha <= 0:
                continue
            color = QColor(theme.ACCENT)
            color.setAlpha(alpha)
            pen = QPen(color, 1)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            r = int(radius * frac)
            painter.drawEllipse(center, r, r)

    def _paint_ring_of_fire(self, painter: QPainter, rect: QRect, mark_radius: float) -> None:
        """Rotating ember ring hugging the mark, drawn beneath it.

        The ring sits *outside* the mark (radius = mark_radius + padding), so
        it renders beneath the visible mark silhouette instead of inside it.
        Each ember has its own angle, radius, size, heat and flicker phase, so
        the ring reads as fire rather than a stamped dot pattern. The whole
        ring rotates slowly with the idle phase, while individual embers pulse
        faster than the rotation for an organic shimmer.
        """
        center = rect.center()
        # Clamp against the true edge distance of the paint area so embers at
        # bob extremes never clip the window border.
        half = min(rect.width(), rect.height()) / 2
        ring_radius = min(mark_radius + 12, half - 8)
        painter.setPen(Qt.PenStyle.NoPen)
        for angle, radial, size, phase, heat in _FIRE_PARTICLES:
            theta = angle + self._hint_phase * 2.5
            flicker = 0.5 + 0.5 * math.sin(self._hint_phase * 12 + phase)
            radius = ring_radius + radial
            x = center.x() + radius * math.cos(theta)
            y = center.y() + radius * math.sin(theta)
            color = _fire_color(heat + 0.35 * flicker)
            # Soft halo first, then the hot core, so each ember reads as flame.
            halo = QColor(color)
            halo.setAlpha(int(40 + 70 * flicker))
            painter.setBrush(QBrush(halo))
            glow = size * (1.4 + 0.6 * flicker)
            painter.drawEllipse(QRectF(x - glow, y - glow, glow * 2, glow * 2))
            color.setAlpha(int(90 + 140 * flicker))
            painter.setBrush(QBrush(color))
            core = size * (0.7 + 0.6 * flicker)
            painter.drawEllipse(QRectF(x - core, y - core, core * 2, core * 2))

    def _paint_hint(self, painter: QPainter, rect: QRect) -> None:
        """Soft breathing halo behind the resting icon.

        This is the only motion the companion shows while idle, and it never
        opens a window — it just signals that the icon is ready.
        """
        alpha = int(28 + 22 * (0.5 + 0.5 * math.sin(self._hint_phase)))
        color = QColor(theme.ACCENT)
        color.setAlpha(alpha)
        pen = QPen(color, 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        inset = 1
        painter.drawRoundedRect(rect.adjusted(inset, inset, -inset, -inset), 18, 18)

    def _paint_listening(self, painter: QPainter, rect: QRect) -> None:
        alpha = int(60 + 40 * abs(math.sin(self._pulse_phase)))
        color = QColor(theme.ACCENT)
        color.setAlpha(alpha)
        pen = QPen(color, 3)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        inner = rect.adjusted(6, 6, -6, -6)
        path = QPainterPath()
        path.addRoundedRect(inner, 14, 14)
        painter.drawPath(path)

    def _paint_thinking(self, painter: QPainter, rect: QRect) -> None:
        pen = QPen(QColor(theme.ACCENT_TEXT), 3)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        inner = rect.adjusted(8, 8, -8, -8)
        start_angle = self._ring_angle * 16
        painter.drawArc(inner, start_angle, 270 * 16)

    def _paint_observing(self, painter: QPainter, rect: QRect) -> None:
        pen = QPen(QColor(theme.ACCENT_TEXT), 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        y = rect.top() + (self._scan_offset % rect.height())
        painter.drawLine(rect.left() + 6, y, rect.right() - 6, y)

    def _paint_executing(self, painter: QPainter, rect: QRect) -> None:
        pen_bg = QPen(QColor(theme.BORDER), 3)
        pen_bg.setCosmetic(True)
        painter.setPen(pen_bg)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        inner = rect.adjusted(8, 8, -8, -8)
        painter.drawEllipse(inner)

        pen_fg = QPen(QColor(theme.ACCENT), 3)
        pen_fg.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen_fg.setCosmetic(True)
        painter.setPen(pen_fg)
        painter.drawArc(inner, 90 * 16, int(-360 * self._progress * 16))

    def _paint_awaiting_approval(self, painter: QPainter, rect: QRect) -> None:
        # Static amber ring: an action is waiting for the user's decision.
        pen = QPen(QColor(theme.WARNING), 3)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        inner = rect.adjusted(6, 6, -6, -6)
        painter.drawEllipse(inner)

    def _paint_completed(self, painter: QPainter, rect: QRect) -> None:
        pen = QPen(QColor(theme.SUCCESS), 3)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setCosmetic(True)
        painter.setPen(pen)
        cx, cy = rect.center().x(), rect.center().y()
        size = min(rect.width(), rect.height()) // 3
        painter.drawLine(cx - size // 2, cy, cx - size // 4, cy + size // 3)
        painter.drawLine(cx - size // 4, cy + size // 3, cx + size // 2, cy - size // 3)

    def _paint_error(self, painter: QPainter, rect: QRect) -> None:
        pen = QPen(QColor(theme.DANGER), 3)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setCosmetic(True)
        painter.setPen(pen)
        margin = rect.width() // 3
        painter.drawLine(
            rect.left() + margin, rect.top() + margin, rect.right() - margin, rect.bottom() - margin
        )
        painter.drawLine(
            rect.left() + margin, rect.bottom() - margin, rect.right() - margin, rect.top() + margin
        )

    def _paint_paused(self, painter: QPainter, rect: QRect) -> None:
        pen = QPen(QColor(theme.TEXT_FAINT), 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        cx, cy = rect.center().x(), rect.center().y()
        h = rect.height() // 3
        painter.drawLine(cx - 6, cy - h, cx - 6, cy + h)
        painter.drawLine(cx + 6, cy - h, cx + 6, cy + h)

    # ---------------------------------------------------------------- mouse
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            if self._click_timer is None:
                self._click_timer = QTimer(self)
                self._click_timer.setSingleShot(True)
                self._click_timer.timeout.connect(self._emit_single_click)
            self._click_timer.start(self._click_debounce_ms)
            self._drag_start = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
        elif event.button() == Qt.MouseButton.RightButton:
            self.right_clicked.emit(event.globalPosition().toPoint())
            event.accept()

    def _emit_single_click(self) -> None:
        """Emit clicked once the double-click debounce window has passed."""
        self._click_timer = None
        self.clicked.emit()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if event.buttons() & Qt.MouseButton.LeftButton and self._drag_start is not None:
            new_pos = event.globalPosition().toPoint() - self._drag_start
            self._clamp_to_screens(new_pos)
            self.move(new_pos)
            self._settings.position = {"x": new_pos.x(), "y": new_pos.y()}
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            if self._drag_start is not None:
                # Persist the position once per drag, not on every mouse move.
                with contextlib.suppress(OSError):
                    self._settings.save()
            self._drag_start = None
            event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            if self._click_timer is not None:
                self._click_timer.stop()
                self._click_timer = None
            self.double_clicked.emit()
            event.accept()

    def enterEvent(self, event) -> None:  # noqa: N802
        if self._settings.show_tooltip:
            QToolTip.showText(
                event.globalPosition().toPoint(),
                "VOID — double-click to open",
                self,
            )
        QApplication.instance().setOverrideCursor(Qt.CursorShape.PointingHandCursor)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        QToolTip.hideText()
        QApplication.instance().restoreOverrideCursor()
        super().leaveEvent(event)

    def _clamp_to_screens(self, pos: QPoint) -> None:
        """Ensure the icon stays within the visible area of all screens."""
        screen_geoms = [s.availableGeometry() for s in QApplication.screens()]
        if not screen_geoms:
            return
        union = screen_geoms[0]
        for g in screen_geoms[1:]:
            union = union.united(g)
        size = self.size()
        if pos.x() < union.left():
            pos.setX(union.left())
        if pos.y() < union.top():
            pos.setY(union.top())
        if pos.x() + size.width() > union.right():
            pos.setX(union.right() - size.width())
        if pos.y() + size.height() > union.bottom():
            pos.setY(union.bottom() - size.height())


class QuickCommandPanel(QDialog):
    """Compact floating command panel shown on single-click."""

    command_submitted = Signal(str)
    expand_requested = Signal()
    voice_requested = Signal()

    def __init__(self, settings, parent: QWidget | None = None):
        super().__init__(parent)
        self._settings = settings
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setModal(False)
        self.setStyleSheet(theme.panel_qss())

        # Main container with rounded corners and shadow
        self._container = QFrame(self)
        self._container.setObjectName("panelContainer")
        shadow = QGraphicsDropShadowEffect(self._container)
        shadow.setBlurRadius(20)
        shadow.setOffset(0, 4)
        shadow.setColor(QColor(0, 0, 0, 170))
        self._container.setGraphicsEffect(shadow)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._container)

        inner = QVBoxLayout(self._container)
        inner.setContentsMargins(theme.SPACE_4, theme.SPACE_3 + 2, theme.SPACE_4, theme.SPACE_3 + 2)
        inner.setSpacing(theme.SPACE_2 + 2)

        # Header: title + status + dashboard button
        header = QHBoxLayout()
        header.setSpacing(theme.SPACE_2)
        self._status_label = QLabel("VOID")
        self._status_label.setObjectName("panelTitle")
        header.addWidget(self._status_label)

        self._state_label = QLabel("Idle")
        self._state_label.setObjectName("panelStatus")
        header.addWidget(self._state_label)
        header.addStretch()

        self._expand_btn = QPushButton("Dashboard")
        self._expand_btn.setObjectName("panelGhostButton")
        self._expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._expand_btn.clicked.connect(self.expand_requested.emit)
        header.addWidget(self._expand_btn)
        inner.addLayout(header)

        # Current task line
        self._task_label = QLabel("Ready")
        self._task_label.setObjectName("panelTask")
        self._task_label.setWordWrap(True)
        inner.addWidget(self._task_label)

        # Connection hint (hidden while online)
        self._connection_label = QLabel("")
        self._connection_label.setObjectName("panelConnection")
        self._connection_label.setWordWrap(True)
        self._connection_label.hide()
        inner.addWidget(self._connection_label)

        # Input row
        input_row = QHBoxLayout()
        input_row.setSpacing(theme.SPACE_2)
        self._input = QLineEdit()
        self._input.setObjectName("panelInput")
        self._input.setPlaceholderText("Type a command…")
        self._input.setClearButtonEnabled(True)
        self._input.setAccessibleName("Command")
        self._input.returnPressed.connect(self._on_send)
        self._input.textChanged.connect(self._on_input_changed)
        input_row.addWidget(self._input, 1)

        self._mic_btn = QPushButton()
        self._mic_btn.setObjectName("panelIconButton")
        self._mic_btn.setFixedSize(38, 38)
        self._mic_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mic_btn.setToolTip("Voice command")
        self._mic_btn.setAccessibleName("Voice command")
        self._mic_btn.setIcon(self.style().standardIcon(self.style().StandardPixmap.SP_MediaPlay))
        self._mic_btn.setIconSize(QSize(16, 16))
        self._mic_btn.clicked.connect(self.voice_requested.emit)
        input_row.addWidget(self._mic_btn)

        self._send_btn = QPushButton("Send")
        self._send_btn.setObjectName("panelSendButton")
        self._send_btn.setFixedHeight(38)
        self._send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._send_btn.setEnabled(False)
        self._send_btn.setDefault(True)
        self._send_btn.clicked.connect(self._on_send)
        input_row.addWidget(self._send_btn)
        inner.addLayout(input_row)

        hint = QLabel("Enter to send · Esc to close")
        hint.setObjectName("panelStatus")
        inner.addWidget(hint)

        self._container.adjustSize()
        self.setFixedWidth(340)

    def _on_input_changed(self, text: str) -> None:
        self._send_btn.setEnabled(bool(text.strip()))

    def _on_send(self) -> None:
        text = self._input.text().strip()
        if not text:
            return
        self.command_submitted.emit(text)
        self._input.clear()
        self.hide()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            return
        super().keyPressEvent(event)

    def set_status_text(self, text: str) -> None:
        self._status_label.setText(text)

    def set_task_text(self, text: str) -> None:
        self._task_label.setText(text)

    def set_state_text(self, state: str) -> None:
        self._state_label.setText(state.replace("_", " ").capitalize())
        color = theme.state_color(state)
        self._state_label.setStyleSheet(f"color: {color};")

    def set_connection(self, online: bool, detail: str = "") -> None:
        """Show or hide the offline hint."""
        if online:
            self._connection_label.hide()
            self._connection_label.setText("")
            return
        message = "Backend offline."
        if detail:
            message += f" {detail.strip()}"
        self._connection_label.setText(message[:220])
        self._connection_label.show()

    def show_at(self, global_pos: QPoint) -> None:
        """Position the panel near the icon, clamped to screen."""
        self._clamp_and_move(global_pos)
        self._input.clear()
        super().show()
        self.raise_()
        self.activateWindow()
        self._input.setFocus()

    def _clamp_and_move(self, anchor: QPoint) -> None:
        screens = QApplication.screens()
        if not screens:
            self.move(anchor)
            return
        screen = QApplication.screenAt(anchor)
        if not screen:
            screen = screens[0]
        avail = screen.availableGeometry()

        x = anchor.x() - self.width() // 2
        y = anchor.y() + 8

        if x < avail.left():
            x = avail.left() + 8
        if x + self.width() > avail.right():
            x = avail.right() - self.width() - 8
        if y + self.height() > avail.bottom():
            y = anchor.y() - self.height() - 8
            if y < avail.top():
                y = avail.top() + 8

        self.move(x, y)


class DashboardWindow(QDialog):
    """Full VOID dashboard window opened on double-click."""

    command_submitted = Signal(str)
    approval_requested = Signal(str, bool)

    def __init__(self, settings, api_client, parent: QWidget | None = None):
        super().__init__(parent)
        self._settings = settings
        self._api = api_client
        self._online = True
        self.setWindowTitle("VOID Dashboard")
        self.setWindowFlags(
            Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.FramelessWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setStyleSheet(theme.dashboard_qss())
        self.resize(760, 560)

        # Container
        self._container = QFrame(self)
        self._container.setObjectName("dashContainer")
        shadow = QGraphicsDropShadowEffect(self._container)
        shadow.setBlurRadius(28)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(0, 0, 0, 180))
        self._container.setGraphicsEffect(shadow)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._container)

        inner = QVBoxLayout(self._container)
        inner.setContentsMargins(theme.SPACE_6, theme.SPACE_4 + 4, theme.SPACE_6, theme.SPACE_6)
        inner.setSpacing(theme.SPACE_4)

        # Title bar
        title_bar = QHBoxLayout()
        title_bar.setSpacing(theme.SPACE_3)
        title = QLabel("VOID")
        title.setObjectName("dashTitle")
        title_bar.addWidget(title)

        self._subtitle = QLabel("Autonomous desktop intelligence")
        self._subtitle.setObjectName("dashSubtitle")
        title_bar.addWidget(self._subtitle)
        title_bar.addStretch()

        self._state_label = QLabel("Connecting…")
        self._state_label.setObjectName("dashState")
        title_bar.addWidget(self._state_label)

        close_btn = QPushButton("✕")
        close_btn.setObjectName("dashCloseButton")
        close_btn.setFixedSize(32, 32)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setAccessibleName("Close dashboard")
        close_btn.clicked.connect(self.close)
        title_bar.addWidget(close_btn)
        inner.addLayout(title_bar)

        # Offline banner (hidden while connected)
        self._offline_label = QLabel("")
        self._offline_label.setObjectName("dashOffline")
        self._offline_label.setWordWrap(True)
        self._offline_label.hide()
        inner.addWidget(self._offline_label)

        # Quick command input
        input_row = QHBoxLayout()
        input_row.setSpacing(theme.SPACE_2 + 2)
        self._dash_input = QLineEdit()
        self._dash_input.setObjectName("dashInput")
        self._dash_input.setPlaceholderText("Type a command, for example: open notepad")
        self._dash_input.setClearButtonEnabled(True)
        self._dash_input.setAccessibleName("Command")
        self._dash_input.returnPressed.connect(self._on_dash_send)
        self._dash_input.textChanged.connect(self._on_input_changed)
        input_row.addWidget(self._dash_input, 1)

        self._dash_send = QPushButton("Execute")
        self._dash_send.setObjectName("dashSendButton")
        self._dash_send.setFixedHeight(44)
        self._dash_send.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dash_send.setEnabled(False)
        self._dash_send.clicked.connect(self._on_dash_send)
        input_row.addWidget(self._dash_send)
        inner.addLayout(input_row)

        # Recent tasks list
        self._tasks_label = QLabel("RECENT TASKS")
        self._tasks_label.setObjectName("dashSectionTitle")
        inner.addWidget(self._tasks_label)

        self._tasks_list = QVBoxLayout()
        self._tasks_list.setSpacing(theme.SPACE_2)
        inner.addLayout(self._tasks_list)

        self._empty_label = QLabel("Loading tasks…")
        self._empty_label.setObjectName("taskEmpty")
        inner.addWidget(self._empty_label)
        inner.addStretch()

    # ---------------------------------------------------------------- actions
    def _on_input_changed(self, text: str) -> None:
        self._dash_send.setEnabled(bool(text.strip()))

    def _on_dash_send(self) -> None:
        text = self._dash_input.text().strip()
        if not text:
            return
        self._dash_input.clear()
        self.command_submitted.emit(text)

    # ----------------------------------------------------------------- status
    def set_connection(self, online: bool, detail: str = "") -> None:
        self._online = bool(online)
        if online:
            self._offline_label.hide()
            self._offline_label.setText("")
            return
        message = "Backend offline — start the VOID backend and make sure the API token is available."
        if detail:
            message = f"{message} ({detail.strip()[:160]})"
        self._offline_label.setText(message)
        self._offline_label.show()

    def _clear_tasks(self) -> None:
        while self._tasks_list.count():
            item = self._tasks_list.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def update_status(self, data: dict) -> None:
        state = str(data.get("state", "idle"))
        self._state_label.setText(state.replace("_", " ").capitalize())
        color = theme.state_color(state)
        self._state_label.setStyleSheet(
            f"color: {color}; background: {theme.SURFACE_RAISED}; border: 1px solid {theme.BORDER};"
            f" border-radius: {theme.RADIUS_SM}px; padding: 4px 10px; font-weight: 600;"
        )

        self._clear_tasks()
        tasks = data.get("recent_tasks") or []
        if not tasks:
            self._empty_label.setText("No tasks yet. Send a command above to get started.")
            self._empty_label.show()
            return
        self._empty_label.hide()
        for task in tasks[:10]:
            self._tasks_list.addWidget(self._task_row(task))

    def _task_row(self, task: dict) -> QWidget:
        row = QFrame()
        row.setObjectName("taskRow")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(theme.SPACE_3, theme.SPACE_2 + 2, theme.SPACE_3, theme.SPACE_2 + 2)
        row_layout.setSpacing(theme.SPACE_3)

        text = str(task.get("text", ""))[:90]
        text_label = QLabel(text)
        text_label.setObjectName("taskText")
        row_layout.addWidget(text_label, 1)

        status = str(task.get("status", "queued"))
        if status == "awaiting_approval":
            approve_btn = QPushButton("Approve")
            approve_btn.setObjectName("taskApproveButton")
            approve_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            approve_btn.clicked.connect(
                lambda _=False, tid=str(task.get("id", "")): self.approval_requested.emit(tid, True)
            )
            row_layout.addWidget(approve_btn)

            deny_btn = QPushButton("Deny")
            deny_btn.setObjectName("taskDenyButton")
            deny_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            deny_btn.clicked.connect(
                lambda _=False, tid=str(task.get("id", "")): self.approval_requested.emit(tid, False)
            )
            row_layout.addWidget(deny_btn)

        status_label = QLabel(status.replace("_", " "))
        status_label.setObjectName("taskStatus")
        status_label.setStyleSheet(f"color: {theme.status_color(status)};")
        row_layout.addWidget(status_label)
        return row

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        screen = QApplication.primaryScreen()
        if screen:
            geom = screen.availableGeometry()
            self.move(geom.center() - self.rect().center())


class LauncherMenu(QMenu):
    """Compact action launcher shown on double-click of the floating icon.

    Replaces the old dashboard-first flow: the resting screen shows only the
    icon, and a double-click reveals the handful of actions a user actually
    reaches for.
    """

    quick_command_requested = Signal()
    open_dashboard_requested = Signal()
    open_settings_requested = Signal()
    voice_requested = Signal()
    hide_requested = Signal()

    def __init__(self, settings, parent: QWidget | None = None):
        super().__init__(parent)
        self._settings = settings
        self.setStyleSheet(theme.menu_qss())
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.Popup | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self.add_action("Quick Command", self.quick_command_requested.emit)
        self.add_action("Voice Command", self.voice_requested.emit)
        self.addSeparator()
        self.add_action("Dashboard", self.open_dashboard_requested.emit)
        self.addSeparator()
        self.add_action("Settings", self.open_settings_requested.emit)
        self.addSeparator()
        self.add_action("Hide Companion", self.hide_requested.emit)

    def add_action(self, text: str, callback):
        action = super().addAction(text)
        action.triggered.connect(callback)
        return action


class SettingsDialog(QDialog):
    """Companion settings dialog."""

    icon_size_changed = Signal(int)
    always_on_top_changed = Signal(bool)
    speak_responses_changed = Signal(bool)
    api_url_changed = Signal(str)

    def __init__(self, settings, parent: QWidget | None = None):
        super().__init__(parent)
        self._settings = settings
        self.setWindowTitle("VOID Settings")
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setStyleSheet(theme.settings_qss())
        self.setFixedWidth(420)

        container = QFrame(self)
        container.setObjectName("settingsContainer")
        shadow = QGraphicsDropShadowEffect(container)
        shadow.setBlurRadius(20)
        shadow.setOffset(0, 4)
        shadow.setColor(QColor(0, 0, 0, 170))
        container.setGraphicsEffect(shadow)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(container)

        inner = QVBoxLayout(container)
        inner.setContentsMargins(theme.SPACE_6 - 4, theme.SPACE_4 + 2, theme.SPACE_6 - 4, theme.SPACE_4 + 2)
        inner.setSpacing(theme.SPACE_3 + 2)

        title = QLabel("Settings")
        title.setObjectName("settingsTitle")
        inner.addWidget(title)

        # Always on top
        self._always_top = QPushButton(
            "Always on Top: ON" if settings.always_on_top else "Always on Top: OFF"
        )
        self._always_top.setObjectName("settingsToggle")
        self._always_top.setCheckable(True)
        self._always_top.setChecked(settings.always_on_top)
        self._always_top.setCursor(Qt.CursorShape.PointingHandCursor)
        self._always_top.toggled.connect(self._on_always_top)
        inner.addWidget(self._always_top)

        # Show tooltip
        self._tooltip = QPushButton("Tooltip: ON" if settings.show_tooltip else "Tooltip: OFF")
        self._tooltip.setObjectName("settingsToggle")
        self._tooltip.setCheckable(True)
        self._tooltip.setChecked(settings.show_tooltip)
        self._tooltip.setCursor(Qt.CursorShape.PointingHandCursor)
        self._tooltip.toggled.connect(self._on_tooltip)
        inner.addWidget(self._tooltip)

        # Speak replies
        self._speak = QPushButton("Speak Replies: ON" if settings.speak_responses else "Speak Replies: OFF")
        self._speak.setObjectName("settingsToggle")
        self._speak.setCheckable(True)
        self._speak.setChecked(settings.speak_responses)
        self._speak.setCursor(Qt.CursorShape.PointingHandCursor)
        self._speak.toggled.connect(self._on_speak_responses)
        inner.addWidget(self._speak)

        # Icon size
        size_row = QHBoxLayout()
        size_row.setSpacing(theme.SPACE_2)
        size_label = QLabel("Icon Size")
        size_label.setObjectName("settingsLabel")
        size_row.addWidget(size_label)
        size_row.addStretch()
        dec = QPushButton("−")
        dec.setObjectName("settingsToggle")
        dec.setFixedSize(32, 32)
        dec.setCursor(Qt.CursorShape.PointingHandCursor)
        dec.setAccessibleName("Decrease icon size")
        dec.clicked.connect(lambda: self._adjust_size(-8))
        size_row.addWidget(dec)

        self._size_input = QSpinBox()
        self._size_input.setObjectName("settingsSpin")
        self._size_input.setRange(64, 256)
        self._size_input.setSingleStep(8)
        self._size_input.setSuffix(" px")
        self._size_input.setValue(settings.icon_size)
        self._size_input.setAccessibleName("Icon size in pixels")
        self._size_input.valueChanged.connect(self._on_size_changed)
        size_row.addWidget(self._size_input)

        inc = QPushButton("+")
        inc.setObjectName("settingsToggle")
        inc.setFixedSize(32, 32)
        inc.setCursor(Qt.CursorShape.PointingHandCursor)
        inc.setAccessibleName("Increase icon size")
        inc.clicked.connect(lambda: self._adjust_size(8))
        size_row.addWidget(inc)
        inner.addLayout(size_row)

        # API URL
        url_label = QLabel("Backend URL")
        url_label.setObjectName("settingsLabel")
        inner.addWidget(url_label)
        self._url_input = QLineEdit(settings.api_url)
        self._url_input.setObjectName("settingsInput")
        self._url_input.setPlaceholderText("http://127.0.0.1:8765")
        self._url_input.setAccessibleName("Backend URL")
        self._url_input.editingFinished.connect(self._on_url_edited)
        inner.addWidget(self._url_input)

        # Token hint
        token = resolve_api_token(settings)
        self._token_hint = QLabel(
            "API token: found"
            if token
            else "API token: not found — start the backend once or set VOID_API_TOKEN"
        )
        self._token_hint.setObjectName("settingsLabel")
        self._token_hint.setWordWrap(True)
        inner.addWidget(self._token_hint)

        # Close button
        close_btn = QPushButton("Done")
        close_btn.setObjectName("settingsPrimary")
        close_btn.setFixedHeight(38)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.accept)
        inner.addWidget(close_btn)

    def _on_always_top(self, checked: bool) -> None:
        self._settings.always_on_top = checked
        self._settings.save()
        self._always_top.setText("Always on Top: ON" if checked else "Always on Top: OFF")
        self.always_on_top_changed.emit(checked)

    def _on_tooltip(self, checked: bool) -> None:
        self._settings.show_tooltip = checked
        self._settings.save()
        self._tooltip.setText("Tooltip: ON" if checked else "Tooltip: OFF")

    def _on_speak_responses(self, checked: bool) -> None:
        self._settings.speak_responses = checked
        self._settings.save()
        self._speak.setText("Speak Replies: ON" if checked else "Speak Replies: OFF")
        self.speak_responses_changed.emit(checked)

    def _adjust_size(self, delta: int) -> None:
        new_size = max(64, min(256, self._settings.icon_size + delta))
        self._size_input.setValue(new_size)

    def _on_size_changed(self, value: int) -> None:
        self._settings.icon_size = int(value)
        self._settings.save()
        self.icon_size_changed.emit(int(value))

    def _on_url_edited(self) -> None:
        url = self._url_input.text().strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            self._url_input.setText(self._settings.api_url)
            return
        if url != self._settings.api_url:
            self._settings.api_url = url
            self._settings.save()
            self.api_url_changed.emit(url)


class TrayMenu(QMenu):
    """System tray context menu."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet(theme.menu_qss())

    def add_action(self, text: str, callback, icon: QIcon | None = None):
        action = super().addAction(text)
        if icon:
            action.setIcon(icon)
        action.triggered.connect(callback)
        return action
