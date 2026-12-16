"""Custom Qt widgets for the VOID companion."""

from __future__ import annotations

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
    QMenu,
    QPushButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)


class AgentState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    OBSERVING = "observing"
    EXECUTING = "executing"
    COMPLETED = "completed"
    ERROR = "error"
    PAUSED = "paused"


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

        # Single/double click handling: a single click is confirmed only if no
        # second click arrives within the debounce window.
        self._click_timer: QTimer | None = None
        self._click_debounce_ms = 250

        # Tooltip
        self.setToolTip("VOID — Autonomous Intelligence")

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

        # Shadow effect for depth
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(18)
        shadow.setOffset(0, 3)
        shadow.setColor(QColor(0, 0, 0, 160))
        self.setGraphicsEffect(shadow)

        self._load_logo()
        self._setup_animations()

    def _load_logo(self) -> None:
        size = self._settings.icon_size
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
        pen = QPen(QColor("#8b0000"), 3)
        painter.setPen(pen)
        painter.drawEllipse(center, radius, radius)
        # Inner fill
        painter.setBrush(QBrush(QColor("#0a0303")))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(center, radius - 2, radius - 2)
        # Text
        font = QFont("Segoe UI", max(12, size // 3), QFont.Weight.Bold)
        painter.setFont(font)
        painter.setPen(QColor("#cc1100"))
        painter.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, "VOID")
        painter.end()
        return pix

    def _setup_animations(self) -> None:
        # Pulse animation for listening state
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(50)
        self._pulse_timer.timeout.connect(self._on_pulse_tick)

        # Ring animation for thinking
        self._ring_timer = QTimer(self)
        self._ring_timer.setInterval(30)
        self._ring_timer.timeout.connect(self._on_ring_tick)

        # Scan animation for observing
        self._scan_timer = QTimer(self)
        self._scan_timer.setInterval(40)
        self._scan_timer.timeout.connect(self._on_scan_tick)

        # Progress animation for executing
        self._progress_timer = QTimer(self)
        self._progress_timer.setInterval(30)
        self._progress_timer.timeout.connect(self._on_progress_tick)

    def _on_pulse_tick(self) -> None:
        self._pulse_phase = (getattr(self, "_pulse_phase", 0) + 0.08) % (2 * 3.14159)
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
        # Stop all timers
        self._pulse_timer.stop()
        self._ring_timer.stop()
        self._scan_timer.stop()
        self._progress_timer.stop()

        if state == AgentState.LISTENING:
            self._pulse_phase = 0.0
            self._pulse_timer.start()
        elif state == AgentState.THINKING:
            self._ring_angle = 0
            self._ring_timer.start()
        elif state == AgentState.OBSERVING:
            self._scan_offset = 0
            self._scan_timer.start()
        elif state == AgentState.EXECUTING:
            self._progress = 0.0
            self._progress_timer.start()
        elif state == AgentState.COMPLETED:
            # Brief success flash handled by parent
            pass
        elif state == AgentState.ERROR or state == AgentState.PAUSED:
            pass

        self.update()

    def state(self) -> AgentState:
        return self._state

    # ---------------------------------------------------------------- paint
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()

        # Draw background circle
        margin = 2
        inner = rect.adjusted(margin, margin, -margin, -margin)
        path = QPainterPath()
        path.addRoundedRect(inner, 18, 18)

        # Base fill
        if self._state == AgentState.PAUSED:
            base = QColor("#0d0d0d")
        elif self._state == AgentState.ERROR:
            base = QColor("#2a0505")
        else:
            base = QColor("#000000")
        painter.fillPath(path, base)

        # Draw logo backdrop (dark crimson circle for contrast)
        if self._logo_pixmap:
            backdrop_size = min(inner.width(), inner.height()) - 6
            backdrop_rect = QRectF(
                inner.center().x() - backdrop_size / 2,
                inner.center().y() - backdrop_size / 2,
                backdrop_size,
                backdrop_size,
            )
            painter.setBrush(QBrush(QColor("#1a0505")))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(backdrop_rect)

            # Draw logo
            logo_rect = inner
            logo_size = min(inner.width(), inner.height()) - 10
            logo_rect = QRect(
                inner.center().x() - logo_size // 2,
                inner.center().y() - logo_size // 2,
                logo_size,
                logo_size,
            )
            painter.drawPixmap(logo_rect, self._logo_pixmap)

        # State overlays
        if self._state == AgentState.LISTENING:
            self._paint_listening(painter, inner)
        elif self._state == AgentState.THINKING:
            self._paint_thinking(painter, inner)
        elif self._state == AgentState.OBSERVING:
            self._paint_observing(painter, inner)
        elif self._state == AgentState.EXECUTING:
            self._paint_executing(painter, inner)
        elif self._state == AgentState.COMPLETED:
            self._paint_completed(painter, inner)
        elif self._state == AgentState.ERROR:
            self._paint_error(painter, inner)
        elif self._state == AgentState.PAUSED:
            self._paint_paused(painter, inner)

        # Subtle border
        pen = QPen(QColor("#8b0000"), 1.5)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    def _paint_listening(self, painter: QPainter, rect: QRect) -> None:
        # Subtle pulsing red ring
        phase = getattr(self, "_pulse_phase", 0.0)
        alpha = int(60 + 40 * abs(__import__("math").sin(phase)))
        color = QColor(204, 17, 0, alpha)
        pen = QPen(color, 3)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        margin = 6
        inner = rect.adjusted(margin, margin, -margin, -margin)
        path = QPainterPath()
        path.addRoundedRect(inner, 14, 14)
        painter.drawPath(path)

    def _paint_thinking(self, painter: QPainter, rect: QRect) -> None:
        # Animated red arc ring
        pen = QPen(QColor("#cc1100"), 3)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        margin = 8
        inner = rect.adjusted(margin, margin, -margin, -margin)
        # Draw 270° arc rotating
        start_angle = self._ring_angle * 16
        span = 270 * 16
        painter.drawArc(inner, start_angle, span)

    def _paint_observing(self, painter: QPainter, rect: QRect) -> None:
        # Horizontal scanning line
        pen = QPen(QColor(204, 17, 0, 180), 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        y = rect.top() + (self._scan_offset % rect.height())
        painter.drawLine(rect.left() + 6, y, rect.right() - 6, y)

    def _paint_executing(self, painter: QPainter, rect: QRect) -> None:
        # Circular progress ring
        pen_bg = QPen(QColor("#2a0505"), 3)
        pen_bg.setCosmetic(True)
        painter.setPen(pen_bg)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        margin = 8
        inner = rect.adjusted(margin, margin, -margin, -margin)
        painter.drawEllipse(inner)

        pen_fg = QPen(QColor("#cc1100"), 3)
        pen_fg.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen_fg.setCosmetic(True)
        painter.setPen(pen_fg)
        start_angle = 90 * 16
        span = int(-360 * self._progress * 16)
        painter.drawArc(inner, start_angle, span)

    def _paint_completed(self, painter: QPainter, rect: QRect) -> None:
        # Brief green checkmark
        pen = QPen(QColor("#00cc44"), 3)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setCosmetic(True)
        painter.setPen(pen)
        cx, cy = rect.center().x(), rect.center().y()
        size = min(rect.width(), rect.height()) // 3
        painter.drawLine(cx - size // 2, cy, cx - size // 4, cy + size // 3)
        painter.drawLine(cx - size // 4, cy + size // 3, cx + size // 2, cy - size // 3)

    def _paint_error(self, painter: QPainter, rect: QRect) -> None:
        # Red X
        pen = QPen(QColor("#ff3333"), 3)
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
        # Dimmed appearance - already handled by base fill
        # Add two vertical bars (pause symbol)
        pen = QPen(QColor("#555555"), 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        cx, cy = rect.center().x(), rect.center().y()
        h = rect.height() // 3
        painter.drawLine(cx - 6, cy - h, cx - 6, cy + h)
        painter.drawLine(cx + 6, cy - h, cx + 6, cy + h)

    # ---------------------------------------------------------------- mouse
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            # Start a debounce timer to confirm a single click unless a
            # second click (double click) arrives first.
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
            self._settings.save()
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = None
            event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            # Cancel the pending single click and emit double click instead
            if self._click_timer is not None:
                self._click_timer.stop()
                self._click_timer = None
            self.double_clicked.emit()
            event.accept()

    def enterEvent(self, event) -> None:  # noqa: N802
        if self._settings.show_tooltip:
            QToolTip.showText(event.globalPosition().toPoint(), "VOID — Autonomous Intelligence", self)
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
        # Union of all screens
        union = screen_geoms[0]
        for g in screen_geoms[1:]:
            union = union.united(g)
        # Keep fully inside union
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

        # Main container with rounded corners and shadow
        self._container = QFrame(self)
        self._container.setObjectName("panelContainer")
        self._container.setStyleSheet(
            """
            QFrame#panelContainer {
                background: #0d0d0d;
                border: 1px solid #330000;
                border-radius: 14px;
            }
        """
        )
        shadow = QGraphicsDropShadowEffect(self._container)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(0, 0, 0, 200))
        self._container.setGraphicsEffect(shadow)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._container)

        inner = QVBoxLayout(self._container)
        inner.setContentsMargins(16, 14, 16, 14)
        inner.setSpacing(10)

        # Header: status + expand
        header = QHBoxLayout()
        self._status_label = QLabel("VOID")
        self._status_label.setStyleSheet("color: #cc1100; font-weight: 600; font-size: 13px;")
        header.addWidget(self._status_label)
        header.addStretch()
        self._expand_btn = QPushButton("Dashboard")
        self._expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._expand_btn.setStyleSheet(
            """
            QPushButton {
                background: transparent;
                color: #888;
                border: 1px solid #330000;
                border-radius: 6px;
                padding: 4px 10px;
                font-size: 11px;
            }
            QPushButton:hover { color: #cc1100; border-color: #550000; }
        """
        )
        self._expand_btn.clicked.connect(self.expand_requested.emit)
        header.addWidget(self._expand_btn)
        inner.addLayout(header)

        # Current task line
        self._task_label = QLabel("Idle")
        self._task_label.setStyleSheet("color: #666; font-size: 11px;")
        self._task_label.setWordWrap(True)
        inner.addWidget(self._task_label)

        # Input row
        input_row = QHBoxLayout()
        input_row.setSpacing(8)
        self._input = QLabel("Type or speak a command…")
        self._input.setStyleSheet(
            """
            background: #151515;
            border: 1px solid #2a0000;
            border-radius: 8px;
            padding: 8px 12px;
            color: #ccc;
            font-size: 12px;
        """
        )
        self._input.setMinimumHeight(36)
        self._input.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        input_row.addWidget(self._input, 1)

        self._mic_btn = QPushButton()
        self._mic_btn.setFixedSize(36, 36)
        self._mic_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mic_btn.setStyleSheet(
            """
            QPushButton {
                background: #1a0505;
                border: 1px solid #440000;
                border-radius: 8px;
            }
            QPushButton:hover { background: #2a0808; border-color: #cc1100; }
        """
        )
        self._mic_btn.setIcon(self.style().standardIcon(self.style().StandardPixmap.SP_MediaPlay))
        self._mic_btn.setIconSize(QSize(18, 18))
        self._mic_btn.clicked.connect(self.voice_requested.emit)
        input_row.addWidget(self._mic_btn)

        self._send_btn = QPushButton("Send")
        self._send_btn.setFixedSize(60, 36)
        self._send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._send_btn.setStyleSheet(
            """
            QPushButton {
                background: #cc1100;
                color: #fff;
                border: none;
                border-radius: 8px;
                font-weight: 600;
                font-size: 12px;
            }
            QPushButton:hover { background: #e01100; }
            QPushButton:pressed { background: #990d00; }
        """
        )
        self._send_btn.clicked.connect(self._on_send)
        input_row.addWidget(self._send_btn)
        inner.addLayout(input_row)

        self._container.adjustSize()
        self.setFixedWidth(340)

    def _on_send(self) -> None:
        text = self._input.text().strip()
        if text and text != "Type or speak a command…":
            self.command_submitted.emit(text)
            self._input.clear()
            self.hide()

    def set_status_text(self, text: str) -> None:
        self._status_label.setText(text)

    def set_task_text(self, text: str) -> None:
        self._task_label.setText(text)

    def show_at(self, global_pos: QPoint) -> None:
        """Position the panel near the icon, clamped to screen."""
        self._clamp_and_move(global_pos)
        super().show()
        self.raise_()
        self.activateWindow()

    def _clamp_and_move(self, anchor: QPoint) -> None:
        # Try below the anchor, fallback above, left, right
        screens = QApplication.screens()
        if not screens:
            self.move(anchor)
            return
        screen = QApplication.screenAt(anchor)
        if not screen:
            screen = screens[0]
        avail = screen.availableGeometry()

        # Preferred: below and centered horizontally
        x = anchor.x() - self.width() // 2
        y = anchor.y() + 8

        if x < avail.left():
            x = avail.left() + 8
        if x + self.width() > avail.right():
            x = avail.right() - self.width() - 8
        if y + self.height() > avail.bottom():
            # Try above
            y = anchor.y() - self.height() - 8
            if y < avail.top():
                y = avail.top() + 8

        self.move(x, y)


class DashboardWindow(QDialog):
    """Full VOID dashboard window opened on double-click."""

    def __init__(self, settings, api_client, parent: QWidget | None = None):
        super().__init__(parent)
        self._settings = settings
        self._api = api_client
        self.setWindowTitle("VOID Dashboard")
        self.setWindowFlags(
            Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.FramelessWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.resize(720, 520)

        # Container
        self._container = QFrame(self)
        self._container.setObjectName("dashContainer")
        self._container.setStyleSheet(
            """
            QFrame#dashContainer {
                background: #0a0a0a;
                border: 1px solid #330000;
                border-radius: 16px;
            }
        """
        )
        shadow = QGraphicsDropShadowEffect(self._container)
        shadow.setBlurRadius(32)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(0, 0, 0, 220))
        self._container.setGraphicsEffect(shadow)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._container)

        inner = QVBoxLayout(self._container)
        inner.setContentsMargins(24, 20, 24, 20)
        inner.setSpacing(16)

        # Title bar
        title_bar = QHBoxLayout()
        title = QLabel("VOID Dashboard")
        title.setStyleSheet("color: #cc1100; font-size: 18px; font-weight: 700; letter-spacing: 1px;")
        title_bar.addWidget(title)
        title_bar.addStretch()
        close_btn = QPushButton("✕")
        close_btn.setFixedSize(28, 28)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setStyleSheet(
            """
            QPushButton { background: transparent; color: #888; border: none; font-size: 14px; }
            QPushButton:hover { color: #cc1100; }
        """
        )
        close_btn.clicked.connect(self.close)
        title_bar.addWidget(close_btn)
        inner.addLayout(title_bar)

        # Status row
        self._state_label = QLabel("State: Idle")
        self._state_label.setStyleSheet("color: #aaa; font-size: 13px;")
        inner.addWidget(self._state_label)

        # Quick command input (same as panel but embedded)
        input_row = QHBoxLayout()
        self._dash_input = QLabel("Type a command…")
        self._dash_input.setStyleSheet(
            """
            background: #121212;
            border: 1px solid #2a0000;
            border-radius: 10px;
            padding: 10px 14px;
            color: #ddd;
            font-size: 13px;
        """
        )
        self._dash_input.setMinimumHeight(44)
        self._dash_input.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        input_row.addWidget(self._dash_input, 1)
        dash_send = QPushButton("Execute")
        dash_send.setFixedSize(100, 44)
        dash_send.setCursor(Qt.CursorShape.PointingHandCursor)
        dash_send.setStyleSheet(
            """
            QPushButton {
                background: #cc1100; color: #fff; border: none; border-radius: 10px;
                font-weight: 600; font-size: 13px;
            }
            QPushButton:hover { background: #e01100; }
        """
        )
        dash_send.clicked.connect(self._on_dash_send)
        input_row.addWidget(dash_send)
        inner.addLayout(input_row)

        # Recent tasks list
        self._tasks_label = QLabel("Recent Tasks")
        self._tasks_label.setStyleSheet("color: #cc1100; font-size: 12px; font-weight: 600; margin-top: 8px;")
        inner.addWidget(self._tasks_label)

        self._tasks_list = QVBoxLayout()
        self._tasks_list.setSpacing(6)
        inner.addLayout(self._tasks_list)
        inner.addStretch()

    def _on_dash_send(self) -> None:
        text = self._dash_input.text().strip()
        if text and text != "Type a command…":
            self._dash_input.clear()
            # Fire and forget via API (run on a dedicated thread since this widget
            # runs on the main Qt thread with no running asyncio loop)
            import threading

            def _send():
                import asyncio

                asyncio.run(self._api.send_command(text))

            threading.Thread(target=_send, daemon=True).start()

    def update_status(self, data: dict) -> None:
        state = data.get("state", "idle")
        self._state_label.setText(f"State: {state.capitalize()}")
        # Update tasks
        while self._tasks_list.count():
            item = self._tasks_list.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for task in data.get("recent_tasks", [])[:10]:
            label = QLabel(f"• {task['text'][:80]} — {task['status']}")
            label.setStyleSheet("color: #999; font-size: 12px;")
            self._tasks_list.addWidget(label)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        # Center on primary screen
        screen = QApplication.primaryScreen()
        if screen:
            geom = screen.availableGeometry()
            self.move(geom.center() - self.rect().center())


class SettingsDialog(QDialog):
    """Companion settings dialog."""

    def __init__(self, settings, parent: QWidget | None = None):
        super().__init__(parent)
        self._settings = settings
        self.setWindowTitle("VOID Settings")
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(400)

        container = QFrame(self)
        container.setStyleSheet(
            """
            QFrame { background: #0d0d0d; border: 1px solid #330000; border-radius: 14px; }
        """
        )
        shadow = QGraphicsDropShadowEffect(container)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(0, 0, 0, 200))
        container.setGraphicsEffect(shadow)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(container)

        inner = QVBoxLayout(container)
        inner.setContentsMargins(20, 18, 20, 18)
        inner.setSpacing(14)

        title = QLabel("Settings")
        title.setStyleSheet("color: #cc1100; font-size: 16px; font-weight: 700;")
        inner.addWidget(title)

        # Always on top
        self._always_top = QPushButton(
            "Always on Top: ON" if settings.always_on_top else "Always on Top: OFF"
        )
        self._always_top.setCheckable(True)
        self._always_top.setChecked(settings.always_on_top)
        self._always_top.setStyleSheet(self._toggle_style())
        self._always_top.toggled.connect(self._on_always_top)
        inner.addWidget(self._always_top)

        # Show tooltip
        self._tooltip = QPushButton("Tooltip: ON" if settings.show_tooltip else "Tooltip: OFF")
        self._tooltip.setCheckable(True)
        self._tooltip.setChecked(settings.show_tooltip)
        self._tooltip.setStyleSheet(self._toggle_style())
        self._tooltip.toggled.connect(self._on_tooltip)
        inner.addWidget(self._tooltip)

        # Icon size
        size_row = QHBoxLayout()
        size_label = QLabel("Icon Size:")
        size_label.setStyleSheet("color: #aaa;")
        size_row.addWidget(size_label)
        self._size_input = QLabel(str(settings.icon_size))
        self._size_input.setStyleSheet("color: #ccc; font-family: monospace; min-width: 40px;")
        size_row.addWidget(self._size_input)
        size_row.addStretch()
        dec = QPushButton("−")
        dec.setFixedSize(28, 28)
        dec.clicked.connect(lambda: self._adjust_size(-8))
        inc = QPushButton("+")
        inc.setFixedSize(28, 28)
        inc.clicked.connect(lambda: self._adjust_size(8))
        size_row.addWidget(dec)
        size_row.addWidget(inc)
        inner.addLayout(size_row)

        # API URL
        url_row = QHBoxLayout()
        url_label = QLabel("Backend URL:")
        url_label.setStyleSheet("color: #aaa;")
        url_row.addWidget(url_label)
        self._url_input = QLabel(settings.api_url)
        self._url_input.setStyleSheet("color: #666; font-family: monospace; font-size: 11px;")
        self._url_input.setWordWrap(True)
        url_row.addWidget(self._url_input, 1)
        inner.addLayout(url_row)

        # Close button
        close_btn = QPushButton("Close")
        close_btn.setFixedHeight(36)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setStyleSheet(
            """
            QPushButton {
                background: #cc1100;
                color: #fff;
                border: none;
                border-radius: 8px;
                font-weight: 600;
            }
            QPushButton:hover { background: #e01100; }
        """
        )
        close_btn.clicked.connect(self.accept)
        inner.addWidget(close_btn)

    def _toggle_style(self) -> str:
        return """
            QPushButton {
                background: #151515; border: 1px solid #330000; border-radius: 8px;
                padding: 10px 14px; color: #ccc; text-align: left; font-size: 13px;
            }
            QPushButton:checked { border-color: #cc1100; color: #fff; background: #1a0505; }
            QPushButton:hover { border-color: #550000; }
        """

    def _on_always_top(self, checked: bool) -> None:
        self._settings.always_on_top = checked
        self._settings.save()
        self._always_top.setText("Always on Top: ON" if checked else "Always on Top: OFF")

    def _on_tooltip(self, checked: bool) -> None:
        self._settings.show_tooltip = checked
        self._settings.save()
        self._tooltip.setText("Tooltip: ON" if checked else "Tooltip: OFF")

    def _adjust_size(self, delta: int) -> None:
        new_size = max(64, min(256, self._settings.icon_size + delta))
        self._settings.icon_size = new_size
        self._settings.save()
        self._size_input.setText(str(new_size))
        # Parent will handle resize


class TrayMenu(QMenu):
    """System tray context menu."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet(
            """
            QMenu { background: #0d0d0d; border: 1px solid #330000; border-radius: 8px; padding: 6px; }
            QMenu::item { padding: 8px 20px; color: #ddd; border-radius: 4px; }
            QMenu::item:selected { background: #1a0505; color: #fff; }
            QMenu::separator { height: 1px; background: #330000; margin: 6px 12px; }
        """
        )

    def add_action(self, text: str, callback, icon: QIcon | None = None):
        action = super().addAction(text)
        if icon:
            action.setIcon(icon)
        action.triggered.connect(callback)
        return action
